"""Utilities for formatting and serializing Tamil subtitles to SRT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass
class SubtitleLine:
    """Represents a single timestamped subtitle entry."""

    index: int
    start: float
    end: float
    text: str


def format_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp (HH:MM:SS,mmm)."""
    total_ms = max(0, round(seconds * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def subtitles_to_srt(lines: Iterable[SubtitleLine]) -> str:
    """Serialize subtitle lines into a UTF-8 SRT string with 1-based numbering."""
    blocks: list[str] = []
    for idx, line in enumerate(lines, start=1):
        start_ts = format_timestamp(line.start)
        end_ts = format_timestamp(max(line.end, line.start))
        clean_text = line.text.strip()
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{clean_text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")
