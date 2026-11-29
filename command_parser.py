"""Parser and planner for text-entered and voice-recognized Tamil/English subtitle edit commands."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import unicodedata
from typing import Literal, Sequence

from srt_utils import SubtitleLine

PlanStatus = Literal["proposal", "undo", "redo", "confirm", "cancel", "ambiguous", "error"]


@dataclass
class CommandResult:
    """Outcome of applying a typed edit command."""

    success: bool
    message: str
    lines: list[SubtitleLine]


@dataclass
class CorrectionPlan:
    """Structured preview/decision produced from a voice or text correction command."""

    status: PlanStatus
    recognized_command: str
    message: str
    lines: list[SubtitleLine]
    action: str | None = None
    target_line: int | None = None
    original_word: str | None = None
    matched_word: str | None = None
    replacement_word: str | None = None
    original_text: str | None = None
    proposed_text: str | None = None


_ORDINAL_MAP = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
    "sixth": 6,
    "6th": 6,
    "seventh": 7,
    "7th": 7,
    "eighth": 8,
    "8th": 8,
    "ninth": 9,
    "9th": 9,
    "tenth": 10,
    "10th": 10,
    "eleventh": 11,
    "11th": 11,
    "twelfth": 12,
    "12th": 12,
    "last": -1,
}

_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    # Tamil cardinals and ordinals
    "முதல்": 1,
    "முதலாவது": 1,
    "முதலாம்": 1,
    "ஒன்று": 1,
    "ஒன்னு": 1,
    "ஒண்ணு": 1,
    "ஒண்ணாவது": 1,
    "ஒன்றாவது": 1,
    "ஒன்னாவது": 1,
    "இரண்டு": 2,
    "ரெண்டு": 2,
    "இரண்டாவது": 2,
    "ரெண்டாவது": 2,
    "இரண்டாம்": 2,
    "மூன்று": 3,
    "மூணு": 3,
    "மூன்றாவது": 3,
    "மூணாவது": 3,
    "மூன்றாம்": 3,
    "நான்கு": 4,
    "நாலு": 4,
    "நான்காவது": 4,
    "நாலாவது": 4,
    "நான்காம்": 4,
    "ஐந்து": 5,
    "அஞ்சு": 5,
    "ஐந்தாவது": 5,
    "அஞ்சாவது": 5,
    "ஐந்தாம்": 5,
    "ஆறு": 6,
    "ஆறாவது": 6,
    "ஆறாம்": 6,
    "ஏழு": 7,
    "ஏழாவது": 7,
    "ஏழாம்": 7,
    "எட்டு": 8,
    "எட்டாவது": 8,
    "எட்டாம்": 8,
    "ஒன்பது": 9,
    "ஒன்பதாவது": 9,
    "ஒன்பதாம்": 9,
    "பத்து": 10,
    "பத்தாவது": 10,
    "பத்தாம்": 10,
    "பதினொன்று": 11,
    "பதினொன்றாவது": 11,
    "பன்னிரண்டு": 12,
    "பன்னிரண்டாவது": 12,
    "பதிமூன்று": 13,
    "பதிமூன்றாவது": 13,
    "பதினான்கு": 14,
    "பதினான்காவது": 14,
    "பதினைந்து": 15,
    "பதினைந்தாவது": 15,
    "பதினாறு": 16,
    "பதினாறாவது": 16,
    "பதினேழு": 17,
    "பதினேழாவது": 17,
    "பதினெட்டு": 18,
    "பதினெட்டாவது": 18,
    "பத்தொன்பது": 19,
    "பத்தொன்பதாவது": 19,
    "இருபது": 20,
    "இருபதாவது": 20,
}

_NUM_TOKEN_PATTERN = (
    r"(?:\d+(?:\s*[-–]?\s*(?:st|nd|rd|th|வது|ஆம்))?"
    r"|one|two|three|four|five|six|seven|eight|nine|ten"
    r"|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty"
    r"|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth"
    r"|முதல்|முதலாவது|முதலாம்|ஒன்று|ஒன்னு|ஒன்றாவது|ஒன்னாவது"
    r"|இரண்டு|ரெண்டு|இரண்டாவது|ரெண்டாவது|இரண்டாம்"
    r"|மூன்று|மூணு|மூன்றாவது|மூணாவது|மூன்றாம்"
    r"|நான்கு|நாலு|நான்காவது|நாலாவது|நான்காம்"
    r"|ஐந்து|அஞ்சு|ஐந்தாவது|அஞ்சாவது|ஐந்தாம்"
    r"|ஆறு|ஆறாவது|ஆறாம்|ஏழு|ஏழாவது|ஏழாம்"
    r"|எட்டு|எட்டாவது|எட்டாம்|ஒன்பது|ஒன்பதாவது|ஒன்பதாம்"
    r"|பத்து|பத்தாவது|பத்தாம்|பதினொன்று|பதினொன்றாவது|பன்னிரண்டு|பன்னிரண்டாவது)"
)

_SUBTITLE_NOUN = (
    r"(?:subtitles?|sub[\s-]?titles?|lines?|rows?|captions?|"
    r"வரி(?:யில்|யில|ல)?|சப்டைட்டிலில்|சப்டைட்டில்ல|சப்டைட்டில்(?:ஸ்)?|"
    r"லைன்(?:கள்|ல்|ல)?)"
)
_LOCATIVE_SUFFIX = r"(?:\s*[-–]?\s*(?:ல்|இல்|ல|லே|la|il|le))?"

_LINE_REF = (
    rf"(?:(?:the\s+)?({_NUM_TOKEN_PATTERN})\s*{_SUBTITLE_NOUN}{_LOCATIVE_SUFFIX}"
    rf"|{_SUBTITLE_NOUN}(?:\s+(?:number|no\.?|எண்|நம்பர்))?\s*[-:]?\s*({_NUM_TOKEN_PATTERN}){_LOCATIVE_SUFFIX})"
)

_UNDO_PATTERNS = (
    r"^undo(?:\s+(?:the\s+)?(?:last|previous)\s+(?:correction|edit|change))?(?:\s+பண்ணு)?$",
    r"^undo\s+(?:that|it)$",
    r"^revert(?:\s+(?:the\s+)?(?:last|previous)\s+(?:correction|edit|change))?$",
    r"^கடைசி\s+(?:மாற்றத்தை|திருத்தத்தை)\s+(?:நீக்கு|ரத்து\s*செய்)$",
    r"^முந்தைய\s+நிலைக்கு\s+(?:செல்|மாற்று)$",
    r"^அன்டூ$",
)

_REDO_PATTERNS = (
    r"^redo(?:\s+(?:the\s+)?(?:last|previous)\s+(?:correction|edit|change))?(?:\s+பண்ணு)?$",
    r"^மீண்டும்\s+(?:செய்|மாற்று)$",
    r"^ரீடூ$",
)

_CONFIRM_TOKENS = {
    "apply",
    "confirm",
    "yes",
    "yes apply",
    "apply it",
    "ok",
    "okay",
    "save",
    "proceed",
    "do it",
    "சரி",
    "ஆம்",
    "ஆமாம்",
    "செயல்படுத்து",
    "அப்ளை",
    "ஓகே",
}

_CANCEL_TOKENS = {
    "cancel",
    "no",
    "reject",
    "abort",
    "discard",
    "stop",
    "don't apply",
    "do not apply",
    "வேண்டாம்",
    "ரத்து",
    "ரத்து செய்",
    "கேண்சல்",
    "நிறுத்து",
}


def _strip_quotes(text: str) -> str:
    """Remove matching surrounding single or double quotes and trim whitespace."""
    value = text.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"', "“", "”", "‘", "’"):
        return value[1:-1].strip()
    if value.startswith("“") and value.endswith("”") and len(value) >= 2:
        return value[1:-1].strip()
    if value.startswith("‘") and value.endswith("’") and len(value) >= 2:
        return value[1:-1].strip()
    return value


def _strip_edge_punctuation(text: str) -> str:
    """Ignore Unicode punctuation attached to the edges of a parsed command token."""
    value = text.strip()
    start = 0
    end = len(value)
    while start < end and unicodedata.category(value[start]).startswith("P"):
        start += 1
    while end > start and unicodedata.category(value[end - 1]).startswith("P"):
        end -= 1
    return value[start:end].strip()


def _parse_number(token: str | None) -> int | None:
    """Parse digits, English number/ordinal words, or Tamil number/ordinal words."""
    if not token:
        return None
    cleaned = token.strip().lower()
    if cleaned in _NUMBER_WORDS:
        return _NUMBER_WORDS[cleaned]
    if cleaned in _ORDINAL_MAP and _ORDINAL_MAP[cleaned] > 0:
        return _ORDINAL_MAP[cleaned]
    cleaned = re.sub(r"(\d+)\s*[-–]?(?:st|nd|rd|th|வது|ஆம்)$", r"\1", cleaned)
    if cleaned.isdigit():
        return int(cleaned)
    return None


def _parse_ordinal(token: str) -> int | None:
    """Parse an ordinal ('2nd', 'second', 'last') or integer into a 1-based position."""
    cleaned = token.strip().lower()
    if cleaned in _ORDINAL_MAP:
        return _ORDINAL_MAP[cleaned]
    return _parse_number(cleaned)


def _extract_line_num_from_match(group_a: str | None, group_b: str | None) -> int | None:
    return _parse_number(group_a) or _parse_number(group_b)


def _clone_lines(lines: Sequence[SubtitleLine]) -> list[SubtitleLine]:
    """Return a deep copy of subtitle lines with sequential 1-based indices and intact timestamps."""
    return [
        SubtitleLine(index=i, start=line.start, end=line.end, text=line.text)
        for i, line in enumerate(lines, start=1)
    ]


def _normalize_command(raw: str) -> str:
    """Normalize spacing and ignore punctuation around the complete command."""
    cmd = re.sub(r"\s+", " ", raw.strip())
    cmd = re.sub(
        r"^(?:please|can you|could you|would you|hey|ok|okay|தயவுசெய்து|"
        r"கொஞ்சம்|தயவு செய்து)\s+",
        "",
        cmd,
        flags=re.IGNORECASE,
    )
    return _strip_edge_punctuation(cmd)


def classify_confirmation_command(command_text: str) -> Literal["confirm", "cancel"] | None:
    """Recognize spoken/typed confirmation or cancellation phrases."""
    norm = re.sub(r"[.!?,]+$", "", command_text.strip().lower()).strip()
    if norm in _CONFIRM_TOKENS:
        return "confirm"
    if norm in _CANCEL_TOKENS:
        return "cancel"
    return None


def _count_occurrences(text: str, needle: str) -> int:
    return len(_find_word_spans(text, needle))


_SPOKEN_REPLACE_VERB = (
    r"(?:மாற்று|மாற்றுங்க|மாற்றுங்கள்|மாத்து|மாத்துங்க|மாத்துங்கள்|மாத்துங்கோ|"
    r"திருத்து|திருத்துங்க|சரி\s*செய்|சரி\s*பண்ணு|change|replace)"
)
_SPOKEN_WORD_REFERENCE = (
    r"(?:(?:(?:அந்த|இந்த)\s+)?"
    r"(?:வார்த்தையை|வார்த்தைய|சொல்லை|சொல்ல|பதத்தை|"
    r"word(?:\s*[-–]?\s*ஐ)?|phrase(?:\s*[-–]?\s*ஐ)?)|அதை|அதனை|அத)"
)


def _parse_conversational_tamil_replacement(core: str) -> tuple[str, str] | None:
    """Extract old and new words or phrases from a conversational Tamil replacement request."""
    pattern = re.compile(
        rf"^(?P<old>.+?)\s+(?:அப்படின்னு|அப்படினு|அப்படி\s+என்று|என்று|என்னு|என்ன|ன்னு|னு)\s*"
        rf"(?:(?:இருக்கு|இருக்கே|இருக்குது|இருக்கிறது|இருக்குனு|இருக்குன்னு|இருக்கா|"
        rf"இருக்குல|இருக்குல்ல|இருக்குதா|உள்ளது)"
        rf"(?:\s+இல்லையா|\s+இல்ல)??\s*)?,?\s*{_SPOKEN_WORD_REFERENCE}\s+"
        # A colloquial suffix such as the joined "ன்னு" in "மாறணும்னு" belongs
        # to the replacement. Only treat a separated connector as command grammar.
        rf"(?P<new>.+?)(?:\s+(?:என்று|என|ஆக|என்னு|என்ன|ன்னு|னு))?\s+{_SPOKEN_REPLACE_VERB}$",
        re.IGNORECASE,
    )
    match = pattern.match(core.strip())
    if not match:
        return None
    old = _strip_edge_punctuation(_strip_quotes(match.group("old")))
    new = _strip_edge_punctuation(_strip_quotes(match.group("new")))
    # Older conversational commands commonly attach the quotative "ன்னு"
    # directly to a replacement ("சூழ்நிலைன்னு மாத்து"). Keep that shorthand
    # interpretation unless the ending is a productive colloquial word ending
    # that carries meaning as part of the replacement ("மாறணும்னு", "முடியாதுன்னு").
    colloquial_endings = (
        "ணும்னு",
        "வேணும்னு",
        "துன்னு",
        "அப்படின்னு",
        "அப்படினு",
        "றேன்னு",
        "றேனு",
        "ட்டேன்னு",
        "ட்டான்னு",
    )
    if new.endswith("ன்னு") and not new.endswith(colloquial_endings):
        new = new[:-len("ன்னு")].rstrip()
    return (old, new) if old and new else None


def _comparison_word(token: str) -> str:
    """Normalize a single word for conservative ASR typo matching."""
    normalized = unicodedata.normalize("NFC", token).casefold()
    return "".join(ch for ch in normalized if not unicodedata.category(ch).startswith("P"))


def _word_token_spans(text: str) -> list[tuple[int, int, str]]:
    """Return Unicode letter/mark/number tokens with their original character spans."""
    spans: list[tuple[int, int, str]] = []
    token_start: int | None = None
    for index, char in enumerate(text):
        category = unicodedata.category(char)
        is_word_character = category[0] in {"L", "M", "N"} or category == "Pc"
        if is_word_character:
            if token_start is None:
                token_start = index
        elif token_start is not None:
            surface = text[token_start:index]
            spans.append((token_start, index, _comparison_word(surface)))
            token_start = None
    if token_start is not None:
        surface = text[token_start:]
        spans.append((token_start, len(text), _comparison_word(surface)))
    return spans


def _find_word_spans(text: str, needle: str) -> list[tuple[int, int]]:
    """Find exact word/phrase matches across joined or separated Tamil token forms."""
    source_tokens = _word_token_spans(text)
    needle_tokens = [token for _, _, token in _word_token_spans(_strip_edge_punctuation(needle)) if token]
    if not needle_tokens:
        return []

    needle_key = "".join(needle_tokens)
    matches: list[tuple[int, int]] = []
    max_width = min(len(source_tokens), max(1, len(needle_key)))
    for start_index in range(len(source_tokens)):
        joined_key = ""
        for end_index in range(start_index, min(len(source_tokens), start_index + max_width)):
            joined_key += source_tokens[end_index][2]
            if joined_key == needle_key:
                matches.append((source_tokens[start_index][0], source_tokens[end_index][1]))
                break
            if len(joined_key) > len(needle_key):
                break
    return matches


def _fuzzy_word_candidates(text: str, heard_word: str) -> list[str]:
    """Return close source phrases in the selected subtitle for a likely ASR error."""
    heard_tokens = [token for _, _, token in _word_token_spans(_strip_edge_punctuation(heard_word)) if token]
    heard = "".join(heard_tokens)
    source_tokens = _word_token_spans(text)
    if not heard or len(heard) < 4 or not source_tokens:
        return []

    scored: dict[str, tuple[float, str]] = {}
    max_length_delta = max(1, len(heard) // 5)
    max_width = min(len(source_tokens), max(1, len(heard)))
    for start_index in range(len(source_tokens)):
        joined_candidate = ""
        for end_index in range(start_index, min(len(source_tokens), start_index + max_width)):
            joined_candidate += source_tokens[end_index][2]
            length_delta = len(joined_candidate) - len(heard)
            if length_delta > max_length_delta:
                break
            if abs(length_delta) > max_length_delta or joined_candidate == heard:
                continue
            score = SequenceMatcher(None, heard, joined_candidate, autojunk=False).ratio()
            if score >= 0.78:
                surface = text[source_tokens[start_index][0] : source_tokens[end_index][1]]
                previous = scored.get(joined_candidate)
                if previous is None or score > previous[0]:
                    scored[joined_candidate] = (score, surface)

    if not scored:
        return []
    best_score = max(score for score, _ in scored.values())
    return sorted(
        surface
        for score, surface in scored.values()
        if best_score - score <= 0.06
    )


def _replace_word_or_phrase(
    text: str, old: str, new: str, *, replace_all: bool = False
) -> tuple[str, bool]:
    """Replace exact Unicode word/phrase spans while retaining adjacent punctuation."""
    matches = _find_word_spans(text, old)
    if not matches:
        return text, False
    selected = matches if replace_all else matches[:1]
    updated = text
    for start, end in reversed(selected):
        updated = updated[:start] + new + updated[end:]
    return updated, True


def _replace_word_by_index(text: str, position: int, new_word: str) -> tuple[str, bool, str, str | None]:
    """Replace the 1-based (or -1 for last) whitespace-delimited word in `text`."""
    words = text.split()
    if not words:
        return text, False, "Line is empty.", None

    idx = len(words) - 1 if position == -1 else position - 1
    if idx < 0 or idx >= len(words):
        return (
            text,
            False,
            f"Word position {position} is out of range (line has {len(words)} words).",
            None,
        )

    old_word = words[idx]
    words[idx] = new_word
    return " ".join(words), True, f"Replaced word '{old_word}' with '{new_word}'.", old_word


def _validate_line_index(line_num: int | None, total: int) -> tuple[int | None, str | None]:
    """Convert a 1-based line number to 0-based index, or return an error message."""
    if line_num is None:
        return None, "Could not understand the subtitle number."
    if line_num < 1 or line_num > total:
        return None, f"Subtitle {line_num} does not exist (valid range: 1 to {total})."
    return line_num - 1, None


def _strip_leading_or_trailing_location(
    cmd: str,
) -> tuple[int | None, str]:
    """Extract a leading or trailing subtitle location reference if present."""
    lead = re.match(rf"^(?:in\s+|on\s+|at\s+|for\s+)?{_LINE_REF}\s*[,:]?\s+(.+)$", cmd, re.IGNORECASE)
    if lead:
        line_num = _extract_line_num_from_match(lead.group(1), lead.group(2))
        if line_num is not None:
            return line_num, lead.group(3).strip()

    trail = re.match(rf"^(.+?)\s+(?:in|on|at|for|from)\s+{_LINE_REF}$", cmd, re.IGNORECASE)
    if trail:
        line_num = _extract_line_num_from_match(trail.group(2), trail.group(3))
        if line_num is not None:
            return line_num, trail.group(1).strip()

    return None, cmd


def _plan_word_replacement(
    updated: list[SubtitleLine],
    raw_cmd: str,
    line_num: int | None,
    old_raw: str,
    new_raw: str,
    *,
    allow_ambiguous_occurrences: bool,
) -> CorrectionPlan:
    old = _strip_edge_punctuation(_strip_quotes(old_raw))
    new = _strip_edge_punctuation(_strip_quotes(new_raw))
    if not old or not new:
        return CorrectionPlan(
            status="ambiguous",
            recognized_command=raw_cmd,
            message=(
                "Which original word and replacement word did you mean? "
                "No subtitle was changed."
            ),
            lines=updated,
            target_line=line_num,
        )

    if line_num is None:
        return CorrectionPlan(
            status="ambiguous",
            recognized_command=raw_cmd,
            message=(
                "Which subtitle number contains this word? Say the number or use that "
                "subtitle's microphone button. No subtitle was changed."
            ),
            lines=updated,
            original_word=old,
            replacement_word=new,
        )

    idx, err = _validate_line_index(line_num, len(updated))
    if err or idx is None:
        return CorrectionPlan(
            status="error",
            recognized_command=raw_cmd,
            message=err or "Invalid subtitle number.",
            lines=updated,
            target_line=line_num,
            original_word=old,
            replacement_word=new,
        )

    orig_text = updated[idx].text
    replacement_source = old
    exact_spans = _find_word_spans(orig_text, replacement_source)
    occurrences = len(exact_spans)
    if exact_spans:
        first_start, first_end = exact_spans[0]
        replacement_source = orig_text[first_start:first_end]
    if occurrences == 0:
        fuzzy_candidates = _fuzzy_word_candidates(orig_text, old)
        if len(fuzzy_candidates) > 1:
            options = ", ".join(f"'{candidate}'" for candidate in fuzzy_candidates[:3])
            return CorrectionPlan(
                status="ambiguous",
                recognized_command=raw_cmd,
                message=(
                    f"I heard '{old}', but it is not in subtitle {idx + 1}. "
                    f"Did you mean {options}? Please clarify which word to replace. "
                    "No subtitle was changed."
                ),
                lines=updated,
                target_line=idx + 1,
                original_word=old,
                replacement_word=new,
                original_text=orig_text,
            )
        if len(fuzzy_candidates) == 1:
            replacement_source = fuzzy_candidates[0]
            occurrences = _count_occurrences(orig_text, replacement_source)
    if occurrences == 0:
        return CorrectionPlan(
            status="error",
            recognized_command=raw_cmd,
            message=(
                f"Could not find '{old}' in subtitle {idx + 1} (\"{orig_text}\"). "
                f"Which word shown in subtitle {idx + 1} did you mean?"
            ),
            lines=updated,
            target_line=idx + 1,
            original_word=old,
            replacement_word=new,
            original_text=orig_text,
        )
    if occurrences > 1 and not allow_ambiguous_occurrences:
        heard_note = (
            f" I matched the spoken word '{old}' to subtitle word '{replacement_source}'."
            if replacement_source != old
            else ""
        )
        return CorrectionPlan(
            status="ambiguous",
            recognized_command=raw_cmd,
            message=(
                f"Ambiguous command: '{replacement_source}' appears {occurrences} times "
                f"in subtitle {idx + 1}.{heard_note} "
                "Which occurrence should change? Include surrounding words or edit that line directly."
            ),
            lines=updated,
            target_line=idx + 1,
            original_word=old,
            matched_word=replacement_source if replacement_source != old else None,
            replacement_word=new,
            original_text=orig_text,
        )

    new_text, _ = _replace_word_or_phrase(orig_text, replacement_source, new)
    updated[idx].text = new_text
    heard_note = (
        f" (heard as '{old}', matched subtitle word '{replacement_source}')"
        if replacement_source != old
        else ""
    )
    return CorrectionPlan(
        status="proposal",
        recognized_command=raw_cmd,
        message=f"Replace '{replacement_source}' with '{new}' in subtitle {idx + 1}{heard_note}.",
        lines=updated,
        action="replace_word",
        target_line=idx + 1,
        original_word=old,
        matched_word=replacement_source if replacement_source != old else None,
        replacement_word=new,
        original_text=orig_text,
        proposed_text=new_text,
    )


def plan_edit_command(
    lines: Sequence[SubtitleLine],
    command_text: str,
    *,
    default_line_number: int | None = None,
    allow_ambiguous_occurrences: bool = False,
) -> CorrectionPlan:
    """Parse a Tamil, English, or mixed voice/text command into a CorrectionPlan without mutating `lines`."""
    updated = _clone_lines(lines)
    raw_cmd = command_text.strip()
    cmd = _normalize_command(raw_cmd)

    if not cmd:
        return CorrectionPlan("error", raw_cmd, "Enter or record an edit command first.", updated)

    for pat in _UNDO_PATTERNS:
        if re.match(pat, cmd, re.IGNORECASE):
            return CorrectionPlan("undo", raw_cmd, "Undo the last correction.", updated, action="undo")

    for pat in _REDO_PATTERNS:
        if re.match(pat, cmd, re.IGNORECASE):
            return CorrectionPlan("redo", raw_cmd, "Redo the last undone correction.", updated, action="redo")

    if not updated:
        return CorrectionPlan("error", raw_cmd, "No subtitles loaded to edit.", updated)

    # Global replace: "replace <old> with <new> everywhere" / "change all <old> to <new>"
    m = re.match(
        r"^(?:replace|change)\s+(?:all\s+)?(.+?)\s+(?:with|to)\s+(.+?)\s+(?:everywhere|in all lines|across all lines|in all subtitles)$",
        cmd,
        re.IGNORECASE,
    ) or re.match(
        r"^(?:replace|change)\s+all\s+(.+?)\s+(?:with|to)\s+(.+)$",
        cmd,
        re.IGNORECASE,
    )
    if m:
        old = _strip_quotes(m.group(1))
        new = _strip_quotes(m.group(2))
        if not old:
            return CorrectionPlan("error", raw_cmd, "Specify the word or phrase to replace.", updated)
        changed_lines = 0
        for line in updated:
            new_text, ok = _replace_word_or_phrase(line.text, old, new, replace_all=True)
            if ok:
                line.text = new_text
                changed_lines += 1
        if changed_lines == 0:
            return CorrectionPlan("error", raw_cmd, f"'{old}' was not found in any subtitle line.", updated)
        return CorrectionPlan(
            status="proposal",
            recognized_command=raw_cmd,
            message=f"Replace '{old}' with '{new}' across {changed_lines} subtitle(s).",
            lines=updated,
            action="replace_all",
            original_word=old,
            replacement_word=new,
        )

    # Merge two adjacent lines: "merge line 3 and line 4"
    m = re.match(
        r"^merge\s+(?:lines?|subtitles?)\s+(\d+)\s+(?:and|with|&)\s+(?:(?:line|subtitle)\s+)?(\d+)$",
        cmd,
        re.IGNORECASE,
    )
    if m:
        idx1, err1 = _validate_line_index(_parse_number(m.group(1)), len(updated))
        if err1 or idx1 is None:
            return CorrectionPlan("error", raw_cmd, err1 or "Invalid subtitle number.", updated)
        idx2, err2 = _validate_line_index(_parse_number(m.group(2)), len(updated))
        if err2 or idx2 is None:
            return CorrectionPlan("error", raw_cmd, err2 or "Invalid subtitle number.", updated)
        if idx2 != idx1 + 1:
            return CorrectionPlan(
                "error",
                raw_cmd,
                "Only adjacent subtitles can be merged (for example: merge line 3 and line 4).",
                updated,
            )
        orig_text = f"{updated[idx1].text.strip()} | {updated[idx2].text.strip()}"
        merged_text = f"{updated[idx1].text.strip()} {updated[idx2].text.strip()}".strip()
        updated[idx1].text = merged_text
        updated[idx1].end = max(updated[idx1].end, updated[idx2].end)
        del updated[idx2]
        return CorrectionPlan(
            status="proposal",
            recognized_command=raw_cmd,
            message=f"Merge subtitle {idx1 + 1} and subtitle {idx2 + 1}.",
            lines=_clone_lines(updated),
            action="merge_lines",
            target_line=idx1 + 1,
            original_text=orig_text,
            proposed_text=merged_text,
        )

    # Delete an entire line: "delete line 3" / "remove subtitle 3"
    m = re.match(rf"^(?:delete|remove)\s+{_LINE_REF}$", cmd, re.IGNORECASE)
    if m:
        line_num = _extract_line_num_from_match(m.group(1), m.group(2))
        idx, err = _validate_line_index(line_num, len(updated))
        if err or idx is None:
            return CorrectionPlan("error", raw_cmd, err or "Invalid subtitle number.", updated)
        if len(updated) == 1:
            return CorrectionPlan("error", raw_cmd, "Cannot delete the only remaining subtitle.", updated)
        removed_text = updated[idx].text
        del updated[idx]
        return CorrectionPlan(
            status="proposal",
            recognized_command=raw_cmd,
            message=f"Delete subtitle {idx + 1}.",
            lines=_clone_lines(updated),
            action="delete_line",
            target_line=idx + 1,
            original_text=removed_text,
            proposed_text="(deleted)",
        )

    # Direct full-line replacement: "set line 2 to <text>" / "change subtitle 2 to <text>"
    m_direct_set = re.match(
        rf"^(?:set|change|update|edit|replace)\s+{_LINE_REF}\s+(?:to|with|as)\s+(.+)$",
        cmd,
        re.IGNORECASE,
    )
    if m_direct_set:
        line_num = _extract_line_num_from_match(m_direct_set.group(1), m_direct_set.group(2))
        idx, err = _validate_line_index(line_num, len(updated))
        if err or idx is None:
            return CorrectionPlan("error", raw_cmd, err or "Invalid subtitle number.", updated)
        new_text = _strip_quotes(m_direct_set.group(3))
        if not new_text:
            return CorrectionPlan("error", raw_cmd, "Provide the new text for the subtitle.", updated)
        orig_text = updated[idx].text
        updated[idx].text = new_text
        return CorrectionPlan(
            status="proposal",
            recognized_command=raw_cmd,
            message=f"Replace subtitle {idx + 1} text.",
            lines=updated,
            action="set_line",
            target_line=idx + 1,
            original_text=orig_text,
            proposed_text=new_text,
        )

    # Direct append / prepend with explicit target line:
    # "append <text> to [the end of] line 3" / "prepend <text> to [the start of] line 1"
    m_direct_append = re.match(
        rf"^(?:append|add)\s+(.+?)\s+(?:to\s+(?:the\s+)?end\s+of|at\s+the\s+end\s+of|to)\s+{_LINE_REF}$",
        cmd,
        re.IGNORECASE,
    )
    if m_direct_append and not re.search(r"\b(?:start|beginning|before)\b", m_direct_append.group(1), re.IGNORECASE):
        addition = _strip_quotes(m_direct_append.group(1))
        line_num = _extract_line_num_from_match(m_direct_append.group(2), m_direct_append.group(3))
        idx, err = _validate_line_index(line_num, len(updated))
        if err or idx is None:
            return CorrectionPlan("error", raw_cmd, err or "Invalid subtitle number.", updated)
        orig_text = updated[idx].text
        sep = " " if orig_text and addition else ""
        new_text = f"{orig_text.rstrip()}{sep}{addition}".strip()
        updated[idx].text = new_text
        return CorrectionPlan(
            status="proposal",
            recognized_command=raw_cmd,
            message=f"Append '{addition}' to subtitle {idx + 1}.",
            lines=updated,
            action="append",
            target_line=idx + 1,
            replacement_word=addition,
            original_text=orig_text,
            proposed_text=new_text,
        )

    m_direct_prepend = re.match(
        rf"^prepend\s+(.+?)\s+(?:to\s+(?:the\s+)?(?:start|beginning)\s+of|to|before)\s+{_LINE_REF}$",
        cmd,
        re.IGNORECASE,
    ) or re.match(
        rf"^add\s+(.+?)\s+(?:to\s+(?:the\s+)?(?:start|beginning)\s+of|before)\s+{_LINE_REF}$",
        cmd,
        re.IGNORECASE,
    )
    if m_direct_prepend:
        addition = _strip_quotes(m_direct_prepend.group(1))
        line_num = _extract_line_num_from_match(m_direct_prepend.group(2), m_direct_prepend.group(3))
        idx, err = _validate_line_index(line_num, len(updated))
        if err or idx is None:
            return CorrectionPlan("error", raw_cmd, err or "Invalid subtitle number.", updated)
        orig_text = updated[idx].text
        sep = " " if orig_text and addition else ""
        new_text = f"{addition}{sep}{orig_text.lstrip()}".strip()
        updated[idx].text = new_text
        return CorrectionPlan(
            status="proposal",
            recognized_command=raw_cmd,
            message=f"Prepend '{addition}' to subtitle {idx + 1}.",
            lines=updated,
            action="prepend",
            target_line=idx + 1,
            replacement_word=addition,
            original_text=orig_text,
            proposed_text=new_text,
        )

    # Extract explicit line reference (leading or trailing), falling back to `default_line_number`.
    explicit_line, core = _strip_leading_or_trailing_location(cmd)
    effective_line = explicit_line if explicit_line is not None else default_line_number

    spoken_pair = _parse_conversational_tamil_replacement(core)
    if spoken_pair:
        return _plan_word_replacement(
            updated,
            raw_cmd,
            effective_line,
            spoken_pair[0],
            spoken_pair[1],
            allow_ambiguous_occurrences=allow_ambiguous_occurrences,
        )

    # 1. Replace Nth word: "change the 2nd word to <new>" / "replace word 2 with <new>"
    m = re.match(
        r"^(?:change|replace)\s+(?:the\s+)?(\d+(?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last)\s+word\s+(?:to|with)\s+(.+)$",
        core,
        re.IGNORECASE,
    ) or re.match(
        r"^(?:change|replace)\s+word\s+(\d+)\s+(?:to|with)\s+(.+)$",
        core,
        re.IGNORECASE,
    )
    if m:
        pos = _parse_ordinal(m.group(1))
        new_word = _strip_quotes(m.group(2))
        if effective_line is None:
            return CorrectionPlan(
                "ambiguous",
                raw_cmd,
                "Ambiguous command: specify which subtitle number to update.",
                updated,
                replacement_word=new_word,
            )
        idx, err = _validate_line_index(effective_line, len(updated))
        if err or idx is None:
            return CorrectionPlan("error", raw_cmd, err or "Invalid subtitle number.", updated)
        orig_text = updated[idx].text
        new_text, ok, detail, old_word = _replace_word_by_index(orig_text, pos or 0, new_word)
        if not ok:
            return CorrectionPlan("error", raw_cmd, f"Subtitle {idx + 1}: {detail}", updated, target_line=idx + 1)
        updated[idx].text = new_text
        return CorrectionPlan(
            status="proposal",
            recognized_command=raw_cmd,
            message=f"Subtitle {idx + 1}: {detail}",
            lines=updated,
            action="replace_ordinal_word",
            target_line=idx + 1,
            original_word=old_word,
            replacement_word=new_word,
            original_text=orig_text,
            proposed_text=new_text,
        )

    # 2. Tamil & mixed Tamil-English word replacement:
    #    "<old> என்ற வார்த்தையை <new> என்று மாற்று"
    #    "<old> என்பதை <new> என்று மாற்று"
    #    "<old> க்கு பதிலாக <new> என்று மாற்று"
    tamil_replace_patterns = (
        r"^(.+?)\s+(?:(?:என்ற|என்ன)\s+(?:வார்த்தையை|சொல்லை|பதத்தை)|வார்த்தையை|சொல்லை|என்பதை|என்றதை)\s+(.+?)\s+(?:என்று|என|ஆக|என்னு|என்ன|ன்னு|னு)\s+(?:மாற்றுக|மாற்று|மாத்தவும்|மாத்து|திருத்து|சரி\s*செய்|சரிசெய்|replace\s*(?:செய்|பண்ணு))$",
        r"^(.+?)\s+(?:(?:என்ற|என்ன)\s+(?:வார்த்தையை|சொல்லை|பதத்தை)|வார்த்தையை|சொல்லை|என்பதை|என்றதை)\s+(.+?)\s+(?:மாற்றுக|மாற்று|மாத்தவும்|மாத்து|திருத்து|சரி\s*செய்|சரிசெய்)$",
        r"^(.+?)[- ]?(?:க்குப்|க்கு)\s*பதிலாக\s+(.+?)\s*(?:என்று|என|ஆக)?\s*(?:மாற்றுக|மாற்று|மாத்தவும்|மாத்து|போடு|வை)$",
        r"^(.+?)\s*[-–]?(?:அ|ஆ|ah|ai)\s+(.+?)\s*[-–]?(?:னு|ன்னு|nu|nnu)\s+(?:மாத்து|மாற்று|mathu|change\s*pannu|replace\s*pannu)$",
    )
    for pat in tamil_replace_patterns:
        m = re.match(pat, core, re.IGNORECASE)
        if m:
            return _plan_word_replacement(
                updated,
                raw_cmd,
                effective_line,
                m.group(1),
                m.group(2),
                allow_ambiguous_occurrences=allow_ambiguous_occurrences,
            )

    # 3. English word/phrase replacement:
    #    "replace <old> with <new>" / "change the word <old> to <new>"
    m = re.match(
        r"^(?:change|replace|fix|correct)\s+(?:(?:the\s+)?(?:word|phrase|text)\s+)?(.+?)\s+(?:to|with|into|as)\s+(.+)$",
        core,
        re.IGNORECASE,
    )
    if m:
        return _plan_word_replacement(
            updated,
            raw_cmd,
            effective_line,
            m.group(1),
            m.group(2),
            allow_ambiguous_occurrences=allow_ambiguous_occurrences,
        )

    # 4. Remove word/phrase (English or Tamil)
    m = re.match(
        r"^(?:remove|delete)\s+(?:(?:the\s+)?(?:word|phrase)\s+)?(.+)$",
        core,
        re.IGNORECASE,
    ) or re.match(
        r"^(.+?)\s+(?:என்ற\s+(?:வார்த்தையை|சொல்லை)|வார்த்தையை|என்பதை)?\s*(?:நீக்கு|அழி|எடு|remove\s*(?:செய்|பண்ணு))$",
        core,
        re.IGNORECASE,
    )
    if m:
        target = _strip_quotes(m.group(1))
        if effective_line is None:
            return CorrectionPlan(
                "ambiguous",
                raw_cmd,
                "Ambiguous command: specify which subtitle number to remove the word from.",
                updated,
                original_word=target,
            )
        idx, err = _validate_line_index(effective_line, len(updated))
        if err or idx is None:
            return CorrectionPlan("error", raw_cmd, err or "Invalid subtitle number.", updated)
        orig_text = updated[idx].text
        occurrences = _count_occurrences(orig_text, target)
        if occurrences == 0:
            return CorrectionPlan(
                "error",
                raw_cmd,
                f"Could not find '{target}' in subtitle {idx + 1} (\"{orig_text}\").",
                updated,
                target_line=idx + 1,
                original_word=target,
                original_text=orig_text,
            )
        if occurrences > 1 and not allow_ambiguous_occurrences:
            return CorrectionPlan(
                "ambiguous",
                raw_cmd,
                f"Ambiguous command: '{target}' appears {occurrences} times in subtitle {idx + 1}.",
                updated,
                target_line=idx + 1,
                original_word=target,
                original_text=orig_text,
            )
        new_text, _ = _replace_word_or_phrase(orig_text, target, "")
        new_text = re.sub(r"\s{2,}", " ", new_text).strip()
        updated[idx].text = new_text
        return CorrectionPlan(
            status="proposal",
            recognized_command=raw_cmd,
            message=f"Remove '{target}' from subtitle {idx + 1}.",
            lines=updated,
            action="remove_word",
            target_line=idx + 1,
            original_word=target,
            replacement_word="",
            original_text=orig_text,
            proposed_text=new_text,
        )

    # 5. Append / Prepend
    m = re.match(
        r"^(?:append|add)\s+(.+?)(?:\s+to\s+(?:the\s+)?end(?:\s+of)?|\s+at\s+the\s+end)?$",
        core,
        re.IGNORECASE,
    )
    # Only treat bare `add <text>` when `to the start/beginning` is NOT present.
    if m and not re.search(r"\b(?:start|beginning|before)\b", core, re.IGNORECASE):
        addition = _strip_quotes(m.group(1))
        if effective_line is None:
            return CorrectionPlan(
                "ambiguous",
                raw_cmd,
                "Ambiguous command: specify which subtitle number to append to.",
                updated,
                replacement_word=addition,
            )
        idx, err = _validate_line_index(effective_line, len(updated))
        if err or idx is None:
            return CorrectionPlan("error", raw_cmd, err or "Invalid subtitle number.", updated)
        orig_text = updated[idx].text
        sep = " " if orig_text and addition else ""
        new_text = f"{orig_text.rstrip()}{sep}{addition}".strip()
        updated[idx].text = new_text
        return CorrectionPlan(
            status="proposal",
            recognized_command=raw_cmd,
            message=f"Append '{addition}' to subtitle {idx + 1}.",
            lines=updated,
            action="append",
            target_line=idx + 1,
            replacement_word=addition,
            original_text=orig_text,
            proposed_text=new_text,
        )

    m = re.match(
        r"^(?:prepend|add)\s+(.+?)(?:\s+to\s+(?:the\s+)?(?:start|beginning)(?:\s+of)?|\s+before)?$",
        core,
        re.IGNORECASE,
    )
    if m:
        addition = _strip_quotes(m.group(1))
        if effective_line is None:
            return CorrectionPlan(
                "ambiguous",
                raw_cmd,
                "Ambiguous command: specify which subtitle number to prepend to.",
                updated,
                replacement_word=addition,
            )
        idx, err = _validate_line_index(effective_line, len(updated))
        if err or idx is None:
            return CorrectionPlan("error", raw_cmd, err or "Invalid subtitle number.", updated)
        orig_text = updated[idx].text
        sep = " " if orig_text and addition else ""
        new_text = f"{addition}{sep}{orig_text.lstrip()}".strip()
        updated[idx].text = new_text
        return CorrectionPlan(
            status="proposal",
            recognized_command=raw_cmd,
            message=f"Prepend '{addition}' to subtitle {idx + 1}.",
            lines=updated,
            action="prepend",
            target_line=idx + 1,
            replacement_word=addition,
            original_text=orig_text,
            proposed_text=new_text,
        )

    # 6. Full-line replacement (only when an explicit line or per-line mic is given with `set/change/to/:` or Tamil `என்று மாற்று`)
    m_full = None
    if explicit_line is not None:
        # e.g. "set line 3 to <text>" or "line 3: <text>" -> core after stripping location may start with `to/with/as` or be direct text if `:` was used
        m_full = re.match(r"^(?:set|change|update|edit|replace)?\s*(?:to|with|as)\s+(.+)$", core, re.IGNORECASE)
        if not m_full and re.match(rf"^(?:in\s+|on\s+|at\s+|for\s+)?{_LINE_REF}\s*:", cmd, re.IGNORECASE):
            m_full = re.match(r"^(.+)$", core)
    elif default_line_number is not None:
        m_full = re.match(r"^(?:set|change|update|edit|replace)\s+(?:this\s+|line\s+)?(?:to|with|as)\s+(.+)$", core, re.IGNORECASE)

    if not m_full:
        m_full = re.match(
            r"^(?:முழுவதையும்\s+)?(.+?)\s+(?:என்று|என|ஆக)\s+(?:மாற்றுக|மாற்று|மாத்தவும்|மாத்து)$",
            core,
            re.IGNORECASE,
        )

    if m_full:
        if effective_line is None:
            return CorrectionPlan(
                "ambiguous",
                raw_cmd,
                "Ambiguous command: specify which subtitle number to replace.",
                updated,
            )
        idx, err = _validate_line_index(effective_line, len(updated))
        if err or idx is None:
            return CorrectionPlan("error", raw_cmd, err or "Invalid subtitle number.", updated)
        new_text = _strip_quotes(m_full.group(1))
        if not new_text:
            return CorrectionPlan("error", raw_cmd, "Provide the new text for the subtitle.", updated)
        orig_text = updated[idx].text
        updated[idx].text = new_text
        return CorrectionPlan(
            status="proposal",
            recognized_command=raw_cmd,
            message=f"Replace subtitle {idx + 1} text.",
            lines=updated,
            action="set_line",
            target_line=idx + 1,
            original_text=orig_text,
            proposed_text=new_text,
        )

    return CorrectionPlan(
        status="ambiguous",
        recognized_command=raw_cmd,
        message=(
            "I could not clearly parse that command. Which subtitle, original word, "
            "and replacement word did you mean? Try e.g.: "
            "'இரண்டாவது subtitle-ல் <old> என்ற வார்த்தையை <new> என்று மாற்று', "
            "'Replace <old> with <new> in subtitle 2', or 'Undo the last correction'."
        ),
        lines=updated,
    )


def apply_edit_command(lines: Sequence[SubtitleLine], command_text: str) -> CommandResult:
    """Parse and apply a typed edit command directly (preserving backward compatibility)."""
    plan = plan_edit_command(lines, command_text, allow_ambiguous_occurrences=True)
    if plan.status == "proposal":
        return CommandResult(True, plan.message, plan.lines)
    return CommandResult(False, plan.message, plan.lines)
