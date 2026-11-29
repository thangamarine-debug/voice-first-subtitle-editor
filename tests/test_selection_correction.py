"""Tests for exact Select & Speak subtitle replacement and session persistence."""

from __future__ import annotations

from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace
import unittest
import unicodedata
from unittest.mock import patch

import app as subtitle_app
from selection_correction import capture_text_selection, plan_selected_text_replacement
from srt_utils import SubtitleLine, subtitles_to_srt


def _js_offset(text: str, codepoint_index: int) -> int:
    return len(text[:codepoint_index].encode("utf-16-le")) // 2


def _selection(text: str, selected: str, *, occurrence: int = 0, version: int = 4) -> dict:
    start = -1
    for _ in range(occurrence + 1):
        start = text.find(selected, start + 1)
    if start < 0:
        raise AssertionError(f"{selected!r} is not present in {text!r}")
    end = start + len(selected)
    result = capture_text_selection(
        text,
        _js_offset(text, start),
        _js_offset(text, end),
        line_number=1,
        editor_version=version,
    )
    if result is None:
        raise AssertionError("Expected a non-empty browser selection")
    return result


class TestSelectSpeakCorrection(unittest.TestCase):
    def test_single_word_replacement_preserves_surrounding_text_and_timestamps(self) -> None:
        original = "காத்திருக்காதே நேரம் மாறும் சூனில"
        selection = _selection(original, "சூனில")
        lines = [SubtitleLine(index=1, start=2.25, end=4.5, text=original)]

        plan = plan_selected_text_replacement(lines, selection, "சூழ்நிலை", editor_version=4)

        self.assertEqual(plan.status, "proposal")
        self.assertEqual(plan.proposed_text, "காத்திருக்காதே நேரம் மாறும் சூழ்நிலை")
        self.assertEqual((plan.lines[0].start, plan.lines[0].end), (2.25, 4.5))
        self.assertEqual(lines[0].text, original)

    def test_multi_word_phrase_replacement_preserves_colloquial_tamil(self) -> None:
        original = "நான் மாறும் என்று நினைக்கிறேன்"
        selection = _selection(original, "மாறும் என்று")

        plan = plan_selected_text_replacement(
            [SubtitleLine(index=1, start=0.0, end=3.0, text=original)],
            selection,
            "மாறணும்னு",
            editor_version=4,
        )

        self.assertEqual(plan.status, "proposal")
        self.assertEqual(plan.proposed_text, "நான் மாறணும்னு நினைக்கிறேன்")

    def test_repeated_word_replaces_only_the_selected_occurrence(self) -> None:
        original = "சூனில் வந்தது; சூனில் மாறியது"
        selection = _selection(original, "சூனில்", occurrence=1)

        plan = plan_selected_text_replacement(
            [SubtitleLine(index=1, start=1.0, end=4.0, text=original)],
            selection,
            "சூழ்நிலை",
            editor_version=4,
        )

        self.assertEqual(plan.status, "proposal")
        self.assertEqual(plan.proposed_text, "சூனில் வந்தது; சூழ்நிலை மாறியது")

    def test_tamil_unicode_combining_marks_are_selected_as_a_unit(self) -> None:
        word = unicodedata.normalize("NFD", "வாழ்க்கை")
        original = f"உன் {word} மாறும்"
        selection = _selection(original, word)

        plan = plan_selected_text_replacement(
            [SubtitleLine(index=1, start=0.0, end=2.0, text=original)],
            selection,
            "வாழ்க்கையில்",
            editor_version=4,
        )

        self.assertEqual(plan.status, "proposal")
        self.assertEqual(plan.original_word, word)
        self.assertEqual(plan.proposed_text, "உன் வாழ்க்கையில் மாறும்")

    def test_utf16_offsets_handle_emoji_before_mixed_tamil_english_text(self) -> None:
        original = "🎬 தமிழ்-English subtitle"
        selected = "English subtitle"
        selection = _selection(original, selected)

        plan = plan_selected_text_replacement(
            [SubtitleLine(index=1, start=0.0, end=2.5, text=original)],
            selection,
            "spoken replacement",
            editor_version=4,
        )

        self.assertEqual(plan.status, "proposal")
        self.assertEqual(plan.proposed_text, "🎬 தமிழ்-spoken replacement")

    def test_selection_boundaries_expand_to_include_tamil_vowel_marks(self) -> None:
        decomposed = unicodedata.normalize("NFD", "கை")
        original = f"{decomposed} வேலை"
        base_index = original.index(decomposed[0])
        # Select only the base code point; the attached Tamil vowel sign is included safely.
        selection = capture_text_selection(
            original,
            _js_offset(original, base_index),
            _js_offset(original, base_index + 1),
            line_number=1,
            editor_version=4,
        )

        self.assertIsNotNone(selection)
        self.assertEqual(selection["selected_text"], decomposed)

    def test_stale_or_wrong_version_selection_is_rejected(self) -> None:
        original = "இந்த சூனில் சரி"
        selection = _selection(original, "சூனில்")
        line = SubtitleLine(index=1, start=0.0, end=2.0, text=original)

        stale = plan_selected_text_replacement([line], selection, "சூழ்நிலை", editor_version=5)
        self.assertEqual(stale.status, "error")
        self.assertIn("changed after selection", stale.message)

        changed = SubtitleLine(index=1, start=0.0, end=2.0, text="இந்த சொல் சரி")
        stale_text = plan_selected_text_replacement([changed], selection, "சூழ்நிலை", editor_version=4)
        self.assertEqual(stale_text.status, "error")
        self.assertIn("text changed", stale_text.message)

    def test_empty_selection_and_empty_replacement_are_rejected(self) -> None:
        original = "இந்த சொல் சரி"
        line = SubtitleLine(index=1, start=0.0, end=2.0, text=original)

        no_selection = plan_selected_text_replacement([line], None, "புதிய", editor_version=4)
        self.assertEqual(no_selection.status, "error")
        selection = _selection(original, "சொல்")
        no_replacement = plan_selected_text_replacement([line], selection, "  ", editor_version=4)
        self.assertEqual(no_replacement.status, "error")
        self.assertEqual(no_replacement.lines[0].text, original)

    def test_user_edited_recognition_is_used_verbatim_in_the_new_preview(self) -> None:
        original = "இப்போ சூனில்"
        selection = _selection(original, "சூனில்")
        lines = [SubtitleLine(index=1, start=0.0, end=2.0, text=original)]

        recognized_plan = plan_selected_text_replacement(
            lines,
            selection,
            "சூழல்",
            editor_version=4,
        )
        edited_plan = plan_selected_text_replacement(
            lines,
            selection,
            "சூழ்நிலை வந்துருச்சு",
            editor_version=4,
        )

        self.assertEqual(recognized_plan.status, "proposal")
        self.assertEqual(edited_plan.status, "proposal")
        self.assertEqual(edited_plan.replacement_word, "சூழ்நிலை வந்துருச்சு")
        self.assertEqual(edited_plan.proposed_text, "இப்போ சூழ்நிலை வந்துருச்சு")
        self.assertEqual(lines[0].text, original)

    def test_selection_apply_undo_redo_and_srt_export(self) -> None:
        class FakeSessionState(dict):
            def __getattr__(self, name):
                try:
                    return self[name]
                except KeyError as exc:
                    raise AttributeError(name) from exc

            def __setattr__(self, name, value):
                self[name] = value

        original = "அவர் மாறும் என்று சொன்னார்"
        lines = [SubtitleLine(index=1, start=3.0, end=5.75, text=original)]
        selection = _selection(original, "மாறும் என்று")
        plan = plan_selected_text_replacement(lines, selection, "மாறணும்னு", editor_version=4)
        state = FakeSessionState({
            "subtitles": lines,
            "history": [],
            "redo_stack": [],
            "editor_version": 4,
            "pending_correction": None,
            "select_speak_selection": selection,
            "pending_selection_replacement": {"selection": selection},
            "active_mic_line": 1,
            "mic_session_id": 0,
            "feedback": None,
        })
        with patch.object(subtitle_app, "st", SimpleNamespace(session_state=state)):
            subtitle_app._commit_subtitle_change(plan.lines, "Applied selected replacement")
            self.assertEqual(state["subtitles"][0].text, "அவர் மாறணும்னு சொன்னார்")
            self.assertEqual((state["subtitles"][0].start, state["subtitles"][0].end), (3.0, 5.75))
            self.assertIsNone(state["select_speak_selection"])
            subtitle_app._undo_last_edit()
            self.assertEqual(state["subtitles"][0].text, original)
            subtitle_app._redo_last_edit()
            self.assertEqual(state["subtitles"][0].text, "அவர் மாறணும்னு சொன்னார்")

        exported = subtitles_to_srt(state["subtitles"])
        self.assertIn("00:00:03,000 --> 00:00:05,750", exported)
        self.assertIn("அவர் மாறணும்னு சொன்னார்", exported)

    def test_component_selection_persists_across_rerun_and_duplicate_event_is_ignored(self) -> None:
        class FakeSessionState(dict):
            def __getattr__(self, name):
                try:
                    return self[name]
                except KeyError as exc:
                    raise AttributeError(name) from exc

            def __setattr__(self, name, value):
                self[name] = value

        text = "முதல் சூனில் கடைசி சூனில்"
        line = SubtitleLine(index=1, start=0.0, end=2.0, text=text)
        start = _js_offset(text, text.rindex("சூனில்"))
        state = FakeSessionState({
            "editor_version": 4,
            "selection_component_events": {},
            "select_speak_selection": None,
            "pending_selection_replacement": None,
            "feedback": None,
        })
        fake_st = SimpleNamespace(session_state=state)
        event = {
            "eventId": "event-1",
            "lineNumber": 1,
            "editorVersion": 4,
            "text": text,
            "start": start,
            "end": start + len("சூனில்"),
            "selectedText": "சூனில்",
        }

        with patch.object(subtitle_app, "st", fake_st):
            subtitle_app._process_selection_component_value(
                line=line,
                line_number=1,
                component_key="component-1",
                value=event,
            )
            stored = dict(state["select_speak_selection"])
            changed_event = dict(event, selectedText="wrong")
            subtitle_app._process_selection_component_value(
                line=line,
                line_number=1,
                component_key="component-1",
                value=changed_event,
            )

        self.assertEqual(state["select_speak_selection"], stored)
        self.assertEqual(stored["selected_text"], "சூனில்")
        self.assertEqual(stored["start_index"], text.rindex("சூனில்"))

    def test_select_speak_audio_bypasses_parser_and_keeps_selection_for_preview(self) -> None:
        class FakeSessionState(dict):
            def __getattr__(self, name):
                try:
                    return self[name]
                except KeyError as exc:
                    raise AttributeError(name) from exc

            def __setattr__(self, name, value):
                self[name] = value

        original = "காத்திருக்காதே நேரம் மாறும் சூனில"
        lines = [SubtitleLine(index=1, start=0.5, end=3.5, text=original)]
        selection = _selection(original, "சூனில")
        state = FakeSessionState({
            "subtitles": lines,
            "select_speak_selection": selection,
            "pending_selection_replacement": None,
            "pending_selection_revision": 0,
            "editor_version": 4,
            "active_mic_line": 1,
            "mic_session_id": 0,
            "processed_audio_hashes": {},
            "voice_debug": {},
            "feedback": None,
        })
        fake_st = SimpleNamespace(
            session_state=state,
            rerun=lambda: None,
        )

        with patch.object(subtitle_app, "st", fake_st), patch.object(
            subtitle_app, "get_cached_model", return_value=("faster-whisper", object())
        ), patch.object(
            subtitle_app, "transcribe_replacement_bytes", return_value="சூழ்நிலை"
        ), patch.object(
            subtitle_app, "plan_edit_command", side_effect=AssertionError("parser must be bypassed")
        ):
            subtitle_app._handle_select_speak_audio(
                b"simulated audio bytes",
                "medium",
                "ta",
                default_line_number=1,
            )

        self.assertEqual(state["subtitles"][0].text, original)
        self.assertEqual(state["select_speak_selection"], selection)
        self.assertEqual(state["pending_selection_replacement"]["recognized_text"], "சூழ்நிலை")
        self.assertEqual(state["voice_debug"]["parser_status"], "bypassed (Select & Speak)")
        self.assertEqual(
            state["voice_debug"]["correction_preview"]["proposed_text"],
            "காத்திருக்காதே நேரம் மாறும் சூழ்நிலை",
        )


if __name__ == "__main__":
    unittest.main()
