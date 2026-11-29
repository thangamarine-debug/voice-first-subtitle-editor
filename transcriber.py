"""Local Whisper transcription module focused on Tamil audio and video."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Literal

from srt_utils import SubtitleLine
from subtitle_segmenter import WordToken, segment_words_into_subtitles

ModelSize = Literal["tiny", "base", "small", "medium", "large-v3"]
AVAILABLE_MODELS: tuple[ModelSize, ...] = ("tiny", "base", "small", "medium", "large-v3")
VOICE_COMMAND_PROMPT = (
    "Natural spoken Tamil and Tamil-English subtitle correction commands: subtitle, line, word, "
    "phrase, replace, change, correct, undo, redo, apply, confirm, cancel; சப்டைட்டில், வரி, "
    "வார்த்தை, சொல், phrase, மாற்று, மாத்து, திருத்து, அன்டூ, ரீடூ, சரி, ஆம், வேண்டாம், ரத்து செய். "
    "Keep colloquial Tamil exactly as spoken; do not formalize it. Spoken forms include: "
    "மாறணும்னு, செய்யணும், போகணும், என்ன பண்ற, முடியாதுன்னு, அப்படின்னு, சொல்லிட்டேன், "
    "இப்போ, வந்துருச்சு, பாத்துக்கிட்டு, எடுத்துக்கோங்க, பண்ணிக்கலாம்."
)


def detect_backend() -> str:
    """Return the available local Whisper backend ('faster-whisper' or 'openai-whisper')."""
    try:
        import faster_whisper  # noqa: F401
        return "faster-whisper"
    except ImportError:
        pass

    try:
        import whisper  # noqa: F401
        return "openai-whisper"
    except ImportError as exc:
        raise RuntimeError(
            "No local Whisper library found. Install dependencies with: "
            "pip install -r requirements.txt"
        ) from exc


def load_whisper_model(model_size: ModelSize = "small"):
    """Load a local Whisper model using faster-whisper (preferred) or openai-whisper."""
    backend = detect_backend()
    if backend == "faster-whisper":
        from faster_whisper import WhisperModel

        device = "cpu"
        compute_type = "int8"
        try:
            import torch

            if torch.cuda.is_available():
                device = "cuda"
                compute_type = "float16"
        except ImportError:
            pass

        return backend, WhisperModel(model_size, device=device, compute_type=compute_type)

    import whisper

    return backend, whisper.load_model(model_size)


def _append_sequential_fallback(
    lines: list[SubtitleLine],
    start: float,
    end: float,
    text: str,
) -> None:
    """Append a segment with non-overlapping sequential timestamps when word timestamps are absent."""
    prev_end = lines[-1].end if lines else 0.0
    safe_start = max(prev_end, max(0.0, float(start)))
    safe_end = max(safe_start, float(end))
    lines.append(
        SubtitleLine(
            index=len(lines) + 1,
            start=safe_start,
            end=safe_end,
            text=text,
        )
    )


def _build_subtitles_from_segments(raw_segments: list[tuple[float, float, str, list[WordToken]]]) -> list[SubtitleLine]:
    """Convert raw Whisper segments (with optional word tokens) into short, sequential SubtitleLines."""
    lines: list[SubtitleLine] = []
    buffered_words: list[WordToken] = []

    def flush_words() -> None:
        nonlocal buffered_words
        if not buffered_words:
            return
        min_ts = lines[-1].end if lines else 0.0
        chunked = segment_words_into_subtitles(
            buffered_words,
            start_index=len(lines) + 1,
            min_timestamp=min_ts,
        )
        lines.extend(chunked)
        buffered_words = []

    for seg_start, seg_end, seg_text, seg_words in raw_segments:
        if seg_words:
            buffered_words.extend(seg_words)
            continue

        flush_words()
        clean_text = seg_text.strip()
        if clean_text:
            _append_sequential_fallback(lines, seg_start, seg_end, clean_text)

    flush_words()
    return lines


def transcribe_tamil_bytes(
    file_bytes: bytes,
    filename: str,
    model_size: ModelSize = "small",
    loaded_model: tuple[str, object] | None = None,
) -> list[SubtitleLine]:
    """Transcribe Tamil audio or video bytes locally into short word-timestamped SubtitleLine items."""
    backend, model = loaded_model if loaded_model is not None else load_whisper_model(model_size)
    suffix = Path(filename).suffix or ".wav"

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        raw_segments: list[tuple[float, float, str, list[WordToken]]] = []
        if backend == "faster-whisper":
            segments, _info = model.transcribe(
                tmp_path,
                language="ta",
                task="transcribe",
                beam_size=5,
                word_timestamps=True,
            )
            for seg in segments:
                seg_words = [
                    WordToken(start=float(w.start), end=float(w.end), text=str(w.word))
                    for w in (getattr(seg, "words", None) or [])
                    if str(getattr(w, "word", "")).strip()
                ]
                raw_segments.append(
                    (float(seg.start), float(seg.end), str(seg.text), seg_words)
                )
        else:
            result = model.transcribe(
                tmp_path,
                language="ta",
                task="transcribe",
                fp16=False,
                word_timestamps=True,
            )
            for seg in result.get("segments", []):
                seg_words = [
                    WordToken(
                        start=float(w.get("start", seg.get("start", 0.0))),
                        end=float(w.get("end", seg.get("end", 0.0))),
                        text=str(w.get("word", "")),
                    )
                    for w in (seg.get("words") or [])
                    if str(w.get("word", "")).strip()
                ]
                raw_segments.append(
                    (
                        float(seg.get("start", 0.0)),
                        float(seg.get("end", 0.0)),
                        str(seg.get("text", "")),
                        seg_words,
                    )
                )

        return _build_subtitles_from_segments(raw_segments)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def transcribe_voice_command_bytes(
    audio_bytes: bytes,
    filename: str = "voice_command.wav",
    model_size: ModelSize = "medium",
    loaded_model: tuple[str, object] | None = None,
    language: str | None = None,
) -> str:
    """Transcribe a short Tamil, English, or mixed voice command using the loaded local Whisper model."""
    backend, model = loaded_model if loaded_model is not None else load_whisper_model(model_size)
    suffix = Path(filename).suffix or ".wav"

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        if backend == "faster-whisper":
            segments, _info = model.transcribe(
                tmp_path,
                language=language,
                task="transcribe",
                beam_size=5,
                temperature=0.0,
                initial_prompt=VOICE_COMMAND_PROMPT,
                condition_on_previous_text=False,
            )
            parts = [str(seg.text).strip() for seg in segments if str(seg.text).strip()]
            return " ".join(parts).strip()

        result = model.transcribe(
            tmp_path,
            language=language,
            task="transcribe",
            fp16=False,
            temperature=0.0,
            initial_prompt=VOICE_COMMAND_PROMPT,
            condition_on_previous_text=False,
        )
        return str(result.get("text", "")).strip()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def transcribe_replacement_bytes(
    audio_bytes: bytes,
    filename: str = "replacement.wav",
    model_size: ModelSize = "medium",
    loaded_model: tuple[str, object] | None = None,
    language: str | None = None,
) -> str:
    """Transcribe replacement speech locally without a command-oriented prompt."""
    backend, model = loaded_model if loaded_model is not None else load_whisper_model(model_size)
    suffix = Path(filename).suffix or ".wav"

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        if backend == "faster-whisper":
            segments, _info = model.transcribe(
                tmp_path,
                language=language,
                task="transcribe",
                beam_size=5,
                temperature=0.0,
                condition_on_previous_text=False,
            )
            return " ".join(
                str(segment.text).strip()
                for segment in segments
                if str(segment.text).strip()
            ).strip()

        result = model.transcribe(
            tmp_path,
            language=language,
            task="transcribe",
            fp16=False,
            temperature=0.0,
            condition_on_previous_text=False,
        )
        return str(result.get("text", "")).strip()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
