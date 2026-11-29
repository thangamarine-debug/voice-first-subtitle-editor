"""Safe, Unicode-aware planning for exact subtitle text selections."""

from __future__ import annotations

import unicodedata
from typing import Any, Sequence

from command_parser import CorrectionPlan
from srt_utils import SubtitleLine


def _utf16_offset_to_index(text: str, offset: int) -> int:
    """Convert a browser UTF-16 offset to a Python code-point index."""
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValueError("Selection offsets must be non-negative integers.")

    units = 0
    for index, char in enumerate(text):
        if units == offset:
            return index
        char_units = 2 if ord(char) > 0xFFFF else 1
        if units < offset < units + char_units:
            raise ValueError("Selection boundary splits a Unicode surrogate pair.")
        units += char_units
    if units == offset:
        return len(text)
    raise ValueError("Selection boundary is outside the subtitle text.")


def _index_to_utf16_offset(text: str, index: int) -> int:
    return sum(2 if ord(char) > 0xFFFF else 1 for char in text[:index])


def _is_grapheme_extension(char: str) -> bool:
    return unicodedata.category(char).startswith("M") or char in {"\u200c", "\u200d"}


def capture_text_selection(
    text: str,
    start_utf16: int,
    end_utf16: int,
    *,
    line_number: int,
    editor_version: int,
) -> dict[str, Any] | None:
    """Create a stable selection snapshot from browser textarea offsets.

    Tamil vowel signs and other combining marks are kept with the base code
    point so a selection cannot accidentally replace only part of a grapheme.
    """
    start = _utf16_offset_to_index(text, start_utf16)
    end = _utf16_offset_to_index(text, end_utf16)
    if start == end:
        return None
    if start > end:
        start, end = end, start

    while start > 0 and start < len(text) and _is_grapheme_extension(text[start]):
        start -= 1
    while end < len(text) and _is_grapheme_extension(text[end]):
        end += 1

    selected_text = text[start:end]
    if not selected_text:
        return None
    return {
        "line_number": int(line_number),
        "start_index": start,
        "end_index": end,
        "start_utf16": _index_to_utf16_offset(text, start),
        "end_utf16": _index_to_utf16_offset(text, end),
        "selected_text": selected_text,
        "source_text": text,
        "editor_version": int(editor_version),
    }


def plan_selected_text_replacement(
    lines: Sequence[SubtitleLine],
    selection: dict[str, Any] | None,
    replacement_text: str,
    *,
    editor_version: int,
) -> CorrectionPlan:
    """Plan a replacement for exactly one previously selected substring."""
    updated = [
        SubtitleLine(index=index, start=line.start, end=line.end, text=line.text)
        for index, line in enumerate(lines, start=1)
    ]
    if not selection:
        return CorrectionPlan("error", replacement_text, "Select a word or phrase in a subtitle first.", updated)

    try:
        line_number = int(selection["line_number"])
        start = int(selection["start_index"])
        end = int(selection["end_index"])
        selected_text = str(selection["selected_text"])
        source_text = str(selection["source_text"])
        selected_version = int(selection["editor_version"])
    except (KeyError, TypeError, ValueError):
        return CorrectionPlan("error", replacement_text, "The saved text selection is invalid. Select the text again.", updated)

    if selected_version != editor_version:
        return CorrectionPlan("error", replacement_text, "The subtitle changed after selection. Select the text again.", updated, target_line=line_number)
    if not 1 <= line_number <= len(updated):
        return CorrectionPlan("error", replacement_text, "The selected subtitle no longer exists. Select the text again.", updated, target_line=line_number)

    line = updated[line_number - 1]
    if line.text != source_text:
        return CorrectionPlan("error", replacement_text, "The subtitle text changed after selection. Select the text again.", updated, target_line=line_number)
    if start < 0 or end <= start or end > len(line.text) or line.text[start:end] != selected_text:
        return CorrectionPlan("error", replacement_text, "The selected text is stale or no longer matches. Select it again.", updated, target_line=line_number)

    replacement = replacement_text.strip()
    if not replacement:
        return CorrectionPlan("error", replacement_text, "No replacement text was recognized. Edit the replacement or cancel.", updated, target_line=line_number)
    if replacement == selected_text:
        return CorrectionPlan("error", replacement_text, "The replacement is unchanged. Edit it or cancel.", updated, target_line=line_number, original_word=selected_text, replacement_word=replacement)

    original_text = line.text
    proposed_text = original_text[:start] + replacement + original_text[end:]
    line.text = proposed_text
    return CorrectionPlan(
        status="proposal",
        recognized_command=replacement_text,
        message=f"Replace the selected text in subtitle {line_number}.",
        lines=updated,
        action="replace_selected_text",
        target_line=line_number,
        original_word=selected_text,
        replacement_word=replacement,
        original_text=original_text,
        proposed_text=proposed_text,
    )
