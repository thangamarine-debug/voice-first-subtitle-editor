"""Word-level segmentation of Tamil speech into short, Reels/Shorts-friendly subtitle blocks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from srt_utils import SubtitleLine

_SENTENCE_END_CHARS = (".", "!", "?", "।", "॥", "…")
_CLAUSE_END_CHARS = (",", ";", ":")
_WRAPPER_CLOSERS = ('"', "'", "”", "’", ")", "]", "}")
_PURE_PUNCT_CHARS = set(".,!?;:।॥…\"'“”‘’()[]{}-–—")


@dataclass
class WordToken:
    """Represents a single word with Whisper-estimated timestamps."""

    start: float
    end: float
    text: str


def _is_pure_punctuation(text: str) -> bool:
    stripped = text.strip()
    return bool(stripped) and all(ch in _PURE_PUNCT_CHARS for ch in stripped)


def _strip_trailing_wrappers(text: str) -> str:
    trimmed = text.strip()
    while trimmed and trimmed[-1] in _WRAPPER_CLOSERS:
        trimmed = trimmed[:-1]
    return trimmed


def _ends_with_sentence_punct(text: str) -> bool:
    core = _strip_trailing_wrappers(text)
    return core.endswith(_SENTENCE_END_CHARS)


def _ends_with_clause_punct(text: str) -> bool:
    core = _strip_trailing_wrappers(text)
    return core.endswith(_CLAUSE_END_CHARS)


def _normalize_words(words: Sequence[WordToken]) -> list[WordToken]:
    """Drop empty tokens and merge standalone punctuation tokens onto the preceding word."""
    normalized: list[WordToken] = []
    pending_prefix = ""

    for raw in words:
        token_text = raw.text.strip()
        if not token_text:
            continue

        start = max(0.0, float(raw.start))
        end = max(start, float(raw.end))

        if _is_pure_punctuation(token_text):
            if normalized:
                normalized[-1].text = f"{normalized[-1].text}{token_text}"
                normalized[-1].end = max(normalized[-1].end, end)
            else:
                pending_prefix = f"{pending_prefix}{token_text}"
            continue

        if pending_prefix:
            token_text = f"{pending_prefix}{token_text}"
            pending_prefix = ""

        normalized.append(WordToken(start=start, end=end, text=token_text))

    if pending_prefix and normalized:
        normalized[-1].text = f"{normalized[-1].text}{pending_prefix}"

    return normalized


def _words_until_natural_stop(
    words: Sequence[WordToken],
    start_idx: int,
    strong_pause: float,
    limit: int = 10,
) -> int:
    """Count words from `start_idx` up to the next sentence boundary or strong pause."""
    count = 0
    n = len(words)
    for idx in range(start_idx, min(n, start_idx + limit)):
        count += 1
        if _ends_with_sentence_punct(words[idx].text):
            break
        if idx + 1 < n and (words[idx + 1].start - words[idx].end) >= strong_pause:
            break
    return count


def _should_break_block(
    words: Sequence[WordToken],
    idx: int,
    current: Sequence[WordToken],
    block_start: float,
    *,
    min_words: int,
    max_words: int,
    min_duration: float,
    max_duration: float,
    strong_pause: float,
    medium_pause: float,
) -> bool:
    """Decide whether to close the current subtitle block after `words[idx]`."""
    if idx >= len(words) - 1:
        return True

    count = len(current)
    curr_word = current[-1]
    next_word = words[idx + 1]

    block_end = max(block_start, curr_word.end)
    dur = block_end - block_start
    pause = next_word.start - curr_word.end
    next_dur = max(block_start, next_word.end) - block_start

    # 1. Natural sentence break.
    if _ends_with_sentence_punct(curr_word.text):
        return True

    # 2. Significant speech pause.
    if pause >= 0.75:
        return True
    if pause >= strong_pause and (count >= 2 or dur >= 0.7):
        return True

    # 3. Duration ceiling (aim for 1-3 seconds wherever practical).
    if next_dur > max_duration:
        return True

    # 4. Word-count ceiling (3-5 words per block).
    if count >= max_words:
        return True

    # 5. Clause punctuation or medium pause once enough words/duration exist.
    if count >= min_words and (_ends_with_clause_punct(curr_word.text) or pause >= medium_pause):
        if dur >= 0.85 or count >= 4:
            return True

    # 6. Lookahead balancing to avoid awkward 1-word trailing blocks.
    remaining = _words_until_natural_stop(words, idx + 1, strong_pause)
    if count == min_words:
        if remaining == min_words and dur >= 0.8:
            return True
        if dur >= 2.1:
            return True
    elif count >= 4:
        if remaining == 1 and next_dur <= max_duration and pause < medium_pause:
            return False
        if dur >= min_duration or remaining >= 2:
            return True

    return False


def segment_words_into_subtitles(
    words: Sequence[WordToken],
    *,
    start_index: int = 1,
    min_timestamp: float = 0.0,
    min_words: int = 3,
    max_words: int = 5,
    min_duration: float = 1.0,
    max_duration: float = 3.0,
    strong_pause: float = 0.45,
    medium_pause: float = 0.25,
) -> list[SubtitleLine]:
    """Group word-level Tamil tokens into sequential, non-overlapping short subtitle lines."""
    normalized = _normalize_words(words)
    if not normalized:
        return []

    subtitles: list[SubtitleLine] = []
    current: list[WordToken] = []
    prev_end = max(0.0, float(min_timestamp))
    current_start = 0.0

    for idx, token in enumerate(normalized):
        if not current:
            current_start = max(prev_end, token.start)
        current.append(token)

        if _should_break_block(
            normalized,
            idx,
            current,
            current_start,
            min_words=min_words,
            max_words=max_words,
            min_duration=min_duration,
            max_duration=max_duration,
            strong_pause=strong_pause,
            medium_pause=medium_pause,
        ):
            block_end = max(current_start, current[-1].end)
            subtitles.append(
                SubtitleLine(
                    index=start_index + len(subtitles),
                    start=current_start,
                    end=block_end,
                    text=" ".join(w.text for w in current),
                )
            )
            prev_end = block_end
            current = []

    return subtitles
