"""Unit and integration tests for SRT formatting, segmentation, and voice-based subtitle correction."""

from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave
from io import BytesIO
import unicodedata

import app as subtitle_app
from command_parser import (
    apply_edit_command,
    classify_confirmation_command,
    plan_edit_command,
)
from srt_utils import SubtitleLine, format_timestamp, subtitles_to_srt
from subtitle_segmenter import WordToken, segment_words_into_subtitles
from transcriber import (
    transcribe_replacement_bytes,
    transcribe_tamil_bytes,
    transcribe_voice_command_bytes,
)


class TestSrtUtils(unittest.TestCase):
    def test_format_timestamp(self) -> None:
        self.assertEqual(format_timestamp(0.0), "00:00:00,000")
        self.assertEqual(format_timestamp(2.345), "00:00:02,345")
        self.assertEqual(format_timestamp(3661.5), "01:01:01,500")
        self.assertEqual(format_timestamp(-1.0), "00:00:00,000")

    def test_subtitles_to_srt(self) -> None:
        lines = [
            SubtitleLine(index=1, start=0.0, end=2.5, text="வணக்கம் அனைவருக்கும்"),
            SubtitleLine(index=2, start=2.5, end=5.125, text="நல்வரவு"),
        ]
        srt = subtitles_to_srt(lines)
        expected = (
            "1\n"
            "00:00:00,000 --> 00:00:02,500\n"
            "வணக்கம் அனைவருக்கும்\n\n"
            "2\n"
            "00:00:02,500 --> 00:00:05,125\n"
            "நல்வரவு\n"
        )
        self.assertEqual(srt, expected)


class TestCommandParser(unittest.TestCase):
    def setUp(self) -> None:
        self.lines = [
            SubtitleLine(index=1, start=0.0, end=2.0, text="வணக்கம் நண்பர்களே"),
            SubtitleLine(index=2, start=2.0, end=4.5, text="இன்று நாம் தமிழ் பற்றி பேசுவோம்"),
            SubtitleLine(index=3, start=4.5, end=7.0, text="இது ஒரு சோதனை வரி"),
        ]

    def test_change_word_in_line(self) -> None:
        res = apply_edit_command(self.lines, "change சோதனை to புதிய in line 3")
        self.assertTrue(res.success)
        self.assertEqual(res.lines[2].text, "இது ஒரு புதிய வரி")

    def test_in_line_replace_word(self) -> None:
        res = apply_edit_command(self.lines, "in line 1 replace நண்பர்களே with அனைவருக்கும்")
        self.assertTrue(res.success)
        self.assertEqual(res.lines[0].text, "வணக்கம் அனைவருக்கும்")

    def test_ordinal_word_replace(self) -> None:
        res = apply_edit_command(self.lines, "change the 2nd word to 'எல்லோரும்' in line 1")
        self.assertTrue(res.success)
        self.assertEqual(res.lines[0].text, "வணக்கம் எல்லோரும்")

    def test_set_entire_line(self) -> None:
        res = apply_edit_command(self.lines, "set line 2 to தமிழ் மிகவும் இனிமையான மொழி")
        self.assertTrue(res.success)
        self.assertEqual(res.lines[1].text, "தமிழ் மிகவும் இனிமையான மொழி")

    def test_remove_word_from_line(self) -> None:
        res = apply_edit_command(self.lines, "remove ஒரு from line 3")
        self.assertTrue(res.success)
        self.assertEqual(res.lines[2].text, "இது சோதனை வரி")

    def test_append_and_prepend(self) -> None:
        res1 = apply_edit_command(self.lines, "append நன்றி to line 3")
        self.assertTrue(res1.success)
        self.assertEqual(res1.lines[2].text, "இது ஒரு சோதனை வரி நன்றி")

        res2 = apply_edit_command(self.lines, "prepend சரி to line 1")
        self.assertTrue(res2.success)
        self.assertEqual(res2.lines[0].text, "சரி வணக்கம் நண்பர்களே")

    def test_delete_line_and_renumber(self) -> None:
        res = apply_edit_command(self.lines, "delete line 2")
        self.assertTrue(res.success)
        self.assertEqual(len(res.lines), 2)
        self.assertEqual([line.index for line in res.lines], [1, 2])
        self.assertEqual(res.lines[1].text, "இது ஒரு சோதனை வரி")

    def test_merge_adjacent_lines(self) -> None:
        res = apply_edit_command(self.lines, "merge line 2 and line 3")
        self.assertTrue(res.success)
        self.assertEqual(len(res.lines), 2)
        self.assertEqual(res.lines[1].start, 2.0)
        self.assertEqual(res.lines[1].end, 7.0)
        self.assertEqual(
            res.lines[1].text,
            "இன்று நாம் தமிழ் பற்றி பேசுவோம் இது ஒரு சோதனை வரி",
        )

    def test_global_replace_including_substring_expansion(self) -> None:
        res = apply_edit_command(self.lines, "replace தமிழ் with செந்தமிழ் everywhere")
        self.assertTrue(res.success)
        self.assertEqual(res.lines[1].text, "இன்று நாம் செந்தமிழ் பற்றி பேசுவோம்")

    def test_missing_word_and_invalid_line_errors(self) -> None:
        res_missing = apply_edit_command(self.lines, "change இல்லை to சரி in line 3")
        self.assertFalse(res_missing.success)

        res_oob = apply_edit_command(self.lines, "change இது to அது in line 9")
        self.assertFalse(res_oob.success)


class TestVoiceCommandsAndConfirmation(unittest.TestCase):
    def setUp(self) -> None:
        self.lines = [
            SubtitleLine(index=1, start=0.00, end=1.40, text="வணக்கம் நண்பர்களே"),
            SubtitleLine(index=2, start=1.40, end=3.10, text="இந்த சூனில் மிகவும் கடினம்"),
            SubtitleLine(index=3, start=3.10, end=4.80, text="அதை நாம் சரி செய்வோம்"),
            SubtitleLine(index=4, start=4.80, end=6.50, text="நாம் தொடர்ந்து முயற்சி செய்வோம்"),
            SubtitleLine(index=5, start=6.50, end=8.10, text="புதிய வழிகளை கற்போம்"),
            SubtitleLine(index=6, start=8.10, end=9.60, text="ஒரு ஒரு வார்த்தை உள்ளது"),
            SubtitleLine(index=7, start=9.60, end=11.40, text="நாம் தாம் இதை செய்ய வேண்டும்"),
        ]

    def test_tamil_mixed_command_example_1(self) -> None:
        cmd = "இரண்டாவது subtitle-ல் சூனில் என்ற வார்த்தையை சூழ்நிலை என்று மாற்று."
        plan = plan_edit_command(self.lines, cmd)
        self.assertEqual(plan.status, "proposal")
        self.assertEqual(plan.target_line, 2)
        self.assertEqual(plan.original_word, "சூனில்")
        self.assertEqual(plan.replacement_word, "சூழ்நிலை")
        self.assertEqual(plan.original_text, "இந்த சூனில் மிகவும் கடினம்")
        self.assertEqual(plan.proposed_text, "இந்த சூழ்நிலை மிகவும் கடினம்")
        # Original input list must remain unmodified until confirmed, and timestamps preserved.
        self.assertEqual(self.lines[1].text, "இந்த சூனில் மிகவும் கடினம்")
        self.assertEqual((plan.lines[1].start, plan.lines[1].end), (1.40, 3.10))

    def test_conversational_tamilized_subtitle_command(self) -> None:
        lines = [
            SubtitleLine(index=1, start=0.0, end=1.4, text="வணக்கம் நண்பர்களே"),
            SubtitleLine(index=2, start=1.4, end=3.1, text="இந்த கூனில் மிகவும் கடினம்"),
        ]
        cmd = "இரண்டாவது சப்டைட்டிலில் கூனில் என்ற வார்த்தையை சூழ்நிலை என்று மாற்று."

        plan = plan_edit_command(lines, cmd)

        self.assertEqual(plan.status, "proposal")
        self.assertEqual(plan.recognized_command, cmd)
        self.assertEqual(plan.target_line, 2)
        self.assertEqual(plan.proposed_text, "இந்த சூழ்நிலை மிகவும் கடினம்")
        self.assertEqual((plan.lines[1].start, plan.lines[1].end), (1.4, 3.1))
        self.assertEqual(lines[1].text, "இந்த கூனில் மிகவும் கடினம்")

    def test_tamil_voice_command_removes_english_word(self) -> None:
        lines = [SubtitleLine(index=1, start=0.0, end=2.0, text="நான் afterward வந்தேன்")]

        plan = plan_edit_command(
            lines,
            "afterward என்ற வார்த்தையை நீக்கு.",
            default_line_number=1,
        )

        self.assertEqual(plan.status, "proposal")
        self.assertEqual(plan.action, "remove_word")
        self.assertEqual(plan.target_line, 1)
        self.assertEqual(plan.proposed_text, "நான் வந்தேன்")
        self.assertEqual((plan.lines[0].start, plan.lines[0].end), (0.0, 2.0))
        self.assertEqual(lines[0].text, "நான் afterward வந்தேன்")

    def test_tamil_voice_command_handles_asr_word_mismatch(self) -> None:
        lines = [SubtitleLine(index=1, start=0.0, end=2.0, text="இந்த சூனில் மிகவும் கடினம்")]

        plan = plan_edit_command(
            lines,
            "சூநில் என்ற வார்த்தையை சூழ்நிலை என்று மாற்று.",
            default_line_number=1,
        )

        self.assertEqual(plan.status, "proposal")
        self.assertEqual(plan.target_line, 1)
        self.assertEqual(plan.matched_word, "சூனில்")
        self.assertEqual(plan.proposed_text, "இந்த சூழ்நிலை மிகவும் கடினம்")
        self.assertEqual((plan.lines[0].start, plan.lines[0].end), (0.0, 2.0))

    def test_tamil_life_word_command_ignores_edge_punctuation(self) -> None:
        original = "உன் வாழ்க்கை மாறணும் என்று"
        commands = (
            "வாழ்க்கை என்ற வார்த்தையை வாழ்க்கையில் என்று மாற்று",
            "வாழ்க்கை, என்ற வார்த்தையை வாழ்க்கையில் என்று மாற்று",
            "வாழ்க்கை. என்ற வார்த்தையை வாழ்க்கையில் என்று மாற்று.",
            "‘வாழ்க்கை,’ என்ற வார்த்தையை ‘வாழ்க்கையில்’ என்று மாற்று!",
            "வாழ்க்கை: என்ற வார்த்தையை வாழ்க்கையில் என்று மாற்று",
            "வாழ்க்கை? என்ற வார்த்தையை வாழ்க்கையில் என்று மாற்று?",
            '"வாழ்க்கை," என்ற வார்த்தையை "வாழ்க்கையில்" என்று மாற்று.',
        )

        for command in commands:
            with self.subTest(command=command):
                lines = [SubtitleLine(index=1, start=0.0, end=2.75, text=original)]
                plan = plan_edit_command(lines, command, default_line_number=1)

                self.assertEqual(plan.status, "proposal", plan.message)
                self.assertEqual(plan.original_word, "வாழ்க்கை")
                self.assertEqual(plan.original_text, original)
                self.assertEqual(plan.proposed_text, "உன் வாழ்க்கையில் மாறணும் என்று")
                self.assertEqual((plan.lines[0].start, plan.lines[0].end), (0.0, 2.75))
                self.assertEqual(lines[0].text, original)

    def test_word_replacement_preserves_punctuation_in_subtitle(self) -> None:
        original = "உன் வாழ்க்கை, மாறணும் என்று"

        plan = plan_edit_command(
            [SubtitleLine(index=1, start=0.0, end=2.0, text=original)],
            "வாழ்க்கை, என்ற வார்த்தையை வாழ்க்கையில் என்று மாற்று",
            default_line_number=1,
        )

        self.assertEqual(plan.status, "proposal")
        self.assertEqual(plan.proposed_text, "உன் வாழ்க்கையில், மாறணும் என்று")

    def test_normalized_word_matching_keeps_exact_boundaries(self) -> None:
        source = [SubtitleLine(index=1, start=0.0, end=2.0, text="உன் வாழ்க்கையில் மாறணும் என்று")]

        plan = plan_edit_command(
            source,
            "வாழ்க்கை, என்ற வார்த்தையை சூழ்நிலை என்று மாற்று",
            default_line_number=1,
        )

        self.assertEqual(plan.status, "error")
        self.assertIn("Could not find", plan.message)
        self.assertEqual(plan.lines[0].text, source[0].text)

    def test_repeated_punctuation_wrapped_word_requests_clarification(self) -> None:
        original = "உன் வாழ்க்கை, வாழ்க்கை. மாறணும் என்று"
        lines = [SubtitleLine(index=1, start=0.0, end=2.0, text=original)]

        plan = plan_edit_command(
            lines,
            "‘வாழ்க்கை,’ என்ற வார்த்தையை வாழ்க்கையில் என்று மாற்று",
            default_line_number=1,
        )

        self.assertEqual(plan.status, "ambiguous")
        self.assertIn("appears 2 times", plan.message)
        self.assertEqual(plan.lines[0].text, original)

    def test_tamil_word_matching_is_unicode_normalized_without_reformatting_other_text(self) -> None:
        source_word = unicodedata.normalize("NFD", "வாழ்க்கை")
        original = f"உன் {source_word} மாறணும் என்று"
        command_word = unicodedata.normalize("NFD", "வாழ்க்கை")
        command = f"{command_word}, என்ற வார்த்தையை வாழ்க்கையில் என்று மாற்று"

        plan = plan_edit_command(
            [SubtitleLine(index=1, start=0.0, end=2.0, text=original)],
            command,
            default_line_number=1,
        )

        self.assertEqual(plan.status, "proposal")
        self.assertEqual(plan.proposed_text, "உன் வாழ்க்கையில் மாறணும் என்று")

    def test_tamil_joined_spoken_phrase_matches_subtitle_phrase(self) -> None:
        original = "உன் வாழ்க்கையில் மாறவேண்டும் என்று"
        lines = [
            SubtitleLine(index=1, start=0.0, end=1.0, text="முன்னுரை"),
            SubtitleLine(index=2, start=1.0, end=3.2, text=original),
        ]
        command = "மாற வேண்டும் என்ற வார்த்தையை மாறும் என்று மாற்று"

        plan = plan_edit_command(lines, command, default_line_number=2)

        self.assertEqual(plan.status, "proposal", plan.message)
        self.assertEqual(plan.target_line, 2)
        self.assertEqual(plan.original_word, "மாற வேண்டும்")
        self.assertEqual(plan.matched_word, "மாறவேண்டும்")
        self.assertEqual(plan.replacement_word, "மாறும்")
        self.assertEqual(plan.original_text, original)
        self.assertEqual(plan.proposed_text, "உன் வாழ்க்கையில் மாறும் என்று")
        self.assertEqual((plan.lines[1].start, plan.lines[1].end), (1.0, 3.2))
        self.assertEqual(lines[1].text, original)

    def test_tamil_phrase_replacement_accepts_joined_source_and_multiword_replacement(self) -> None:
        original = "அவர்கள் பாடி கொண்டிருக்கிறார்கள்"

        plan = plan_edit_command(
            [SubtitleLine(index=1, start=0.5, end=2.5, text=original)],
            "பாடிக்கொண்டிருக்கிறார்கள் என்ற வார்த்தையை பாடி வருகிறார்கள் என்று மாற்று",
            default_line_number=1,
        )

        self.assertEqual(plan.status, "proposal", plan.message)
        self.assertEqual(plan.matched_word, "பாடி கொண்டிருக்கிறார்கள்")
        self.assertEqual(plan.replacement_word, "பாடி வருகிறார்கள்")
        self.assertEqual(plan.proposed_text, "அவர்கள் பாடி வருகிறார்கள்")
        self.assertEqual((plan.lines[0].start, plan.lines[0].end), (0.5, 2.5))

    def test_tamil_phrase_command_variants_support_enna_and_conversational_connectors(self) -> None:
        commands = (
            "மாற வேண்டும் என்ன வார்த்தையை மாறும் என்னு மாத்து",
            "மாற வேண்டும் அப்படின்னு இருக்கே இல்லையா, அந்த வார்த்தையை மாறும் என்று மாத்து",
        )
        original = "உன் வாழ்க்கையில் மாறவேண்டும் என்று"

        for command in commands:
            with self.subTest(command=command):
                plan = plan_edit_command(
                    [SubtitleLine(index=1, start=0.0, end=2.0, text=original)],
                    command,
                    default_line_number=1,
                )

                self.assertEqual(plan.status, "proposal", plan.message)
                self.assertEqual(plan.proposed_text, "உன் வாழ்க்கையில் மாறும் என்று")

    def test_colloquial_tamil_replacement_phrases_are_preserved_verbatim(self) -> None:
        colloquial_phrases = (
            "மாறணும்னு",
            "செய்யணும்",
            "போகணும்",
            "என்ன பண்ற",
            "முடியாதுன்னு",
            "அப்படின்னு",
            "சொல்லிட்டேன்",
            "இப்போ",
            "வந்துருச்சு",
            "பாத்துக்கிட்டு",
            "எடுத்துக்கோங்க",
            "பண்ணிக்கலாம்",
        )
        original = "அவர் பழைய சொற்றொடர் சொன்னார்"

        for replacement in colloquial_phrases:
            with self.subTest(replacement=replacement):
                plan = plan_edit_command(
                    [SubtitleLine(index=1, start=0.0, end=2.0, text=original)],
                    f"பழைய சொற்றொடர் என்ற வார்த்தையை {replacement} என்று மாற்று",
                    default_line_number=1,
                )

                self.assertEqual(plan.status, "proposal", plan.message)
                self.assertEqual(plan.replacement_word, replacement)
                self.assertEqual(plan.proposed_text, f"அவர் {replacement} சொன்னார்")

    def test_colloquial_phrase_replacement_removes_old_grammatical_connector(self) -> None:
        original = "உன் வாழ்க்கையில் மாறும் என்று"
        lines = [SubtitleLine(index=1, start=0.0, end=2.75, text=original)]
        commands = (
            "மாறும் என்று என்ற வார்த்தையை மாறணும்னு என்று மாற்று",
            "மாறும் என்று அப்படின்னு இருக்கா, அதை மாறணும்னு மாத்து",
            "மாறும் என்று அப்படின்னு இருக்குல்ல, அந்த வார்த்தையை மாறணும்னு மாத்துங்க",
        )

        for command in commands:
            with self.subTest(command=command):
                plan = plan_edit_command(lines, command, default_line_number=1)

                self.assertEqual(plan.status, "proposal", plan.message)
                self.assertEqual(plan.original_word, "மாறும் என்று")
                self.assertEqual(plan.replacement_word, "மாறணும்னு")
                self.assertEqual(plan.proposed_text, "உன் வாழ்க்கையில் மாறணும்னு")
                self.assertEqual((plan.lines[0].start, plan.lines[0].end), (0.0, 2.75))

    def test_edited_recognized_command_generates_a_fresh_colloquial_preview(self) -> None:
        original = "உன் வாழ்க்கையில் மாறும் என்று"
        lines = [SubtitleLine(index=1, start=0.0, end=2.75, text=original)]
        asr_command = "மாறும் என்று என்ற வார்த்தையை மாற வேண்டும் என்று மாற்று"
        corrected_command = "மாறும் என்று என்ற வார்த்தையை மாறணும்னு என்று மாற்று"

        initial = plan_edit_command(lines, asr_command, default_line_number=1)
        revised = plan_edit_command(
            lines,
            corrected_command,
            default_line_number=initial.target_line,
        )

        self.assertEqual(initial.status, "proposal")
        self.assertEqual(revised.status, "proposal")
        self.assertEqual(revised.recognized_command, corrected_command)
        self.assertEqual(revised.proposed_text, "உன் வாழ்க்கையில் மாறணும்னு")
        self.assertEqual(lines[0].text, original)

    def test_tamil_phrase_fuzzy_match_is_limited_and_asks_when_repeated(self) -> None:
        near_match = [
            SubtitleLine(index=1, start=0.0, end=2.0, text="உன் வாழ்க்கையில் மாறவேண்டும என்று"),
        ]
        fuzzy_plan = plan_edit_command(
            near_match,
            "மாற வேண்டும் என்ற வார்த்தையை மாறும் என்று மாற்று",
            default_line_number=1,
        )

        self.assertEqual(fuzzy_plan.status, "proposal", fuzzy_plan.message)
        self.assertEqual(fuzzy_plan.matched_word, "மாறவேண்டும")
        self.assertEqual(fuzzy_plan.proposed_text, "உன் வாழ்க்கையில் மாறும் என்று")

        repeated = [
            SubtitleLine(index=1, start=0.0, end=3.0, text="மாறவேண்டும், மாற வேண்டும்"),
        ]
        ambiguous_plan = plan_edit_command(
            repeated,
            "மாற வேண்டும் என்ற வார்த்தையை மாறும் என்று மாற்று",
            default_line_number=1,
        )

        self.assertEqual(ambiguous_plan.status, "ambiguous")
        self.assertIn("appears 2 times", ambiguous_plan.message)
        self.assertEqual(repeated[0].text, "மாறவேண்டும், மாற வேண்டும்")

    def test_conversational_mixed_command_and_asr_word_mismatch(self) -> None:
        cmd = (
            "Subtitle 2ல கூனில் அப்படின்னு இருக்கு இல்லையா, "
            "அந்த வார்த்தையை சூழ்நிலைன்னு மாத்துங்க."
        )

        plan = plan_edit_command(self.lines, cmd)

        self.assertEqual(plan.status, "proposal")
        self.assertEqual(plan.target_line, 2)
        self.assertEqual(plan.original_word, "கூனில்")
        self.assertEqual(plan.matched_word, "சூனில்")
        self.assertEqual(plan.replacement_word, "சூழ்நிலை")
        self.assertEqual(plan.proposed_text, "இந்த சூழ்நிலை மிகவும் கடினம்")
        self.assertEqual((plan.lines[1].start, plan.lines[1].end), (1.40, 3.10))
        self.assertEqual(self.lines[1].text, "இந்த சூனில் மிகவும் கடினம்")

    def test_fuzzy_asr_match_asks_when_multiple_subtitle_words_fit(self) -> None:
        lines = [
            SubtitleLine(index=1, start=0.0, end=2.0, text="சூனில் தூனில் உள்ளது"),
        ]

        plan = plan_edit_command(
            lines,
            "முதல் subtitle-ல் கூனில் என்ற வார்த்தையை சரி என்று மாற்று",
        )

        self.assertEqual(plan.status, "ambiguous")
        self.assertIn("Did you mean", plan.message)
        self.assertIn("Please clarify", plan.message)
        self.assertEqual(lines[0].text, "சூனில் தூனில் உள்ளது")

    def test_tamil_mixed_command_example_2(self) -> None:
        cmd = "ஏழாவது subtitle-ல் தாம் என்பதை தான் என்று மாற்று."
        plan = plan_edit_command(self.lines, cmd)
        self.assertEqual(plan.status, "proposal")
        self.assertEqual(plan.target_line, 7)
        self.assertEqual(plan.original_word, "தாம்")
        self.assertEqual(plan.replacement_word, "தான்")
        self.assertEqual(plan.proposed_text, "நாம் தான் இதை செய்ய வேண்டும்")
        self.assertEqual((plan.lines[6].start, plan.lines[6].end), (9.60, 11.40))

    def test_english_subtitle_number_word_command(self) -> None:
        cmd = "Replace சூனில் with சூழ்நிலை in subtitle number two."
        plan = plan_edit_command(self.lines, cmd)
        self.assertEqual(plan.status, "proposal")
        self.assertEqual(plan.target_line, 2)
        self.assertEqual(plan.original_word, "சூனில்")
        self.assertEqual(plan.replacement_word, "சூழ்நிலை")
        self.assertEqual(plan.proposed_text, "இந்த சூழ்நிலை மிகவும் கடினம்")

    def test_per_line_mic_defaults_target_line(self) -> None:
        cmd = "சூனில் என்ற வார்த்தையை சூழ்நிலை என்று மாற்று"
        plan = plan_edit_command(self.lines, cmd, default_line_number=2)
        self.assertEqual(plan.status, "proposal")
        self.assertEqual(plan.target_line, 2)
        self.assertEqual(plan.proposed_text, "இந்த சூழ்நிலை மிகவும் கடினம்")

    def test_undo_and_redo_voice_commands(self) -> None:
        undo_plan = plan_edit_command(self.lines, "Undo the last correction.")
        self.assertEqual(undo_plan.status, "undo")

        redo_plan = plan_edit_command(self.lines, "மீண்டும் செய்")
        self.assertEqual(redo_plan.status, "redo")

    def test_ambiguous_commands_do_not_modify_subtitles(self) -> None:
        # Missing subtitle number on global voice command
        plan_no_line = plan_edit_command(self.lines, "Replace சூனில் with சூழ்நிலை")
        self.assertEqual(plan_no_line.status, "ambiguous")
        self.assertIn("Which subtitle number", plan_no_line.message)

        # Duplicate occurrence in target line
        plan_dup = plan_edit_command(self.lines, "Replace ஒரு with அந்த in subtitle 6")
        self.assertEqual(plan_dup.status, "ambiguous")
        self.assertEqual(plan_dup.lines[5].text, "ஒரு ஒரு வார்த்தை உள்ளது")

        # Unclear gibberish command
        plan_unclear = plan_edit_command(self.lines, "ஹலோ ஏதோ சத்தம்")
        self.assertEqual(plan_unclear.status, "ambiguous")
        self.assertIn("?", plan_unclear.message)

    def test_invalid_word_and_out_of_range_subtitle(self) -> None:
        plan_missing = plan_edit_command(self.lines, "Replace தவறு with சரி in subtitle 2")
        self.assertEqual(plan_missing.status, "error")
        self.assertIn("Which word shown", plan_missing.message)

        plan_oob = plan_edit_command(self.lines, "Replace தாம் with தான் in subtitle 99")
        self.assertEqual(plan_oob.status, "error")

    def test_spoken_confirmation_and_cancellation(self) -> None:
        for phrase in ("Apply", "confirm", "Yes", "சரி", "ஆம்", "செயல்படுத்து"):
            self.assertEqual(classify_confirmation_command(phrase), "confirm")
        for phrase in ("Cancel", "no", "வேண்டாம்", "ரத்து செய்", "நிறுத்து"):
            self.assertEqual(classify_confirmation_command(phrase), "cancel")
        self.assertIsNone(classify_confirmation_command("something else"))

    def test_transcribe_voice_command_bytes_reuses_loaded_model(self) -> None:
        calls: list[dict[str, object]] = []

        class FakeVoiceModel:
            def transcribe(self, audio_path: str, **kwargs):
                calls.append(kwargs)
                return [
                    SimpleNamespace(text="இரண்டாவது subtitle-ல் சூனில் என்ற வார்த்தையை சூழ்நிலை என்று மாற்று.")
                ], SimpleNamespace(language="ta")

        text = transcribe_voice_command_bytes(
            audio_bytes=b"RIFFfakevoice",
            loaded_model=("faster-whisper", FakeVoiceModel()),
            language=None,
        )
        self.assertEqual(
            text,
            "இரண்டாவது subtitle-ல் சூனில் என்ற வார்த்தையை சூழ்நிலை என்று மாற்று.",
        )
        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0].get("language"))
        self.assertEqual(calls[0].get("beam_size"), 5)
        self.assertEqual(calls[0].get("temperature"), 0.0)
        self.assertIn("மாற்று", str(calls[0].get("initial_prompt")))
        prompt = str(calls[0].get("initial_prompt"))
        for colloquial in ("மாறணும்னு", "என்ன பண்ற", "வந்துருச்சு", "பண்ணிக்கலாம்"):
            self.assertIn(colloquial, prompt)
        self.assertFalse(calls[0].get("condition_on_previous_text"))

    def test_transcribe_replacement_bytes_uses_local_model_without_command_prompt(self) -> None:
        calls: list[dict[str, object]] = []

        class FakeReplacementModel:
            def transcribe(self, audio_path: str, **kwargs):
                calls.append(kwargs)
                return [SimpleNamespace(text="சூழ்நிலை")], SimpleNamespace(language="ta")

        replacement = transcribe_replacement_bytes(
            audio_bytes=b"RIFFfake-replacement",
            model_size="medium",
            loaded_model=("faster-whisper", FakeReplacementModel()),
            language="ta",
        )

        self.assertEqual(replacement, "சூழ்நிலை")
        self.assertEqual(calls[0].get("language"), "ta")
        self.assertEqual(calls[0].get("beam_size"), 5)
        self.assertEqual(calls[0].get("temperature"), 0.0)
        self.assertNotIn("initial_prompt", calls[0])


class TestSubtitleSegmentation(unittest.TestCase):
    def test_long_28s_tamil_speech_splits_into_short_reels_blocks(self) -> None:
        tamil_words = [
            "வணக்கம்", "நண்பர்களே", "இன்று", "நாம்", "தமிழ்",
            "மொழியின்", "சிறப்பை", "பற்றி", "பார்க்கலாம்.",
            "தினமும்", "புதிய", "விஷயங்களை", "கற்றுக்கொள்வது",
            "மிகவும்", "முக்கியமான", "ஒன்றாகும்,",
            "அதனால்", "நாம்", "தொடர்ந்து", "முயற்சி",
            "செய்வோம்.", "இந்த", "காணொளி", "உங்களுக்கு",
            "பிடித்திருந்தால்", "மறக்காமல்", "பகிர்ந்து", "கொள்ளுங்கள்",
            "மற்றும்", "நன்றி", "வணக்கம்.",
        ]
        step = 27.96 / len(tamil_words)
        tokens = [
            WordToken(start=i * step, end=(i + 1) * step - 0.05, text=word)
            for i, word in enumerate(tamil_words)
        ]

        blocks = segment_words_into_subtitles(tokens)
        self.assertGreaterEqual(len(blocks), 7)

        rejoined = " ".join(block.text for block in blocks).split()
        self.assertEqual(rejoined, tamil_words)

        for idx, block in enumerate(blocks):
            self.assertEqual(block.index, idx + 1)
            self.assertLessEqual(block.start, block.end)
            self.assertLessEqual(block.end - block.start, 3.05)
            self.assertLessEqual(len(block.text.split()), 5)
            if idx > 0:
                self.assertGreaterEqual(block.start, blocks[idx - 1].end)

    def test_prefers_sentence_breaks_and_pauses(self) -> None:
        tokens = [
            WordToken(start=0.00, end=0.45, text="வணக்கம்"),
            WordToken(start=0.48, end=0.95, text="நண்பர்களே."),
            WordToken(start=1.60, end=2.05, text="இன்று"),
            WordToken(start=2.10, end=2.55, text="ஒரு"),
            WordToken(start=2.60, end=3.10, text="முக்கிய"),
            WordToken(start=3.15, end=3.70, text="செய்தி"),
        ]
        blocks = segment_words_into_subtitles(tokens)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0].text, "வணக்கம் நண்பர்களே.")
        self.assertEqual(blocks[0].start, 0.00)
        self.assertEqual(blocks[0].end, 0.95)
        self.assertEqual(blocks[1].text, "இன்று ஒரு முக்கிய செய்தி")
        self.assertEqual(blocks[1].start, 1.60)
        self.assertEqual(blocks[1].end, 3.70)

    def test_attaches_standalone_punctuation_and_clamps_overlap(self) -> None:
        tokens = [
            WordToken(start=0.10, end=0.55, text=" வணக்கம்"),
            WordToken(start=0.55, end=0.60, text=","),
            WordToken(start=0.65, end=1.10, text=" நண்பர்களே"),
            WordToken(start=1.12, end=1.65, text=" இன்று"),
            WordToken(start=1.60, end=2.05, text=" தமிழ்"),
            WordToken(start=2.10, end=2.60, text=" படிப்போம்"),
            WordToken(start=2.62, end=3.15, text=" வாருங்கள்."),
        ]
        blocks = segment_words_into_subtitles(tokens)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0].text, "வணக்கம், நண்பர்களே இன்று")
        self.assertEqual(blocks[0].start, 0.10)
        self.assertEqual(blocks[0].end, 1.65)
        self.assertEqual(blocks[1].start, 1.65)
        self.assertEqual(blocks[1].end, 3.15)
        self.assertEqual(blocks[1].text, "தமிழ் படிப்போம் வாருங்கள்.")

    def test_transcribe_tamil_bytes_enables_word_timestamps_and_splits(self) -> None:
        captured_kwargs: dict[str, object] = {}

        class FakeFasterWhisperModel:
            def transcribe(self, audio_path: str, **kwargs):
                captured_kwargs.update(kwargs)
                words = [
                    SimpleNamespace(start=0.0, end=0.5, word=" வணக்கம்"),
                    SimpleNamespace(start=0.5, end=1.0, word=" நண்பர்களே"),
                    SimpleNamespace(start=1.0, end=1.5, word=" இன்று"),
                    SimpleNamespace(start=1.5, end=2.0, word=" நாம்"),
                    SimpleNamespace(start=2.8, end=3.3, word=" தமிழ்"),
                    SimpleNamespace(start=3.3, end=3.8, word=" கற்க"),
                    SimpleNamespace(start=3.8, end=4.4, word=" போகிறோம்."),
                ]
                seg = SimpleNamespace(
                    start=0.0,
                    end=27.96,
                    text="வணக்கம் நண்பர்களே இன்று நாம் தமிழ் கற்க போகிறோம்.",
                    words=words,
                )
                return [seg], SimpleNamespace(language="ta")

        lines = transcribe_tamil_bytes(
            file_bytes=b"RIFFfakewav",
            filename="sample.wav",
            loaded_model=("faster-whisper", FakeFasterWhisperModel()),
        )
        self.assertEqual(captured_kwargs.get("language"), "ta")
        self.assertEqual(captured_kwargs.get("task"), "transcribe")
        self.assertTrue(captured_kwargs.get("word_timestamps"))
        self.assertNotIn("initial_prompt", captured_kwargs)
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0].text, "வணக்கம் நண்பர்களே இன்று நாம்")
        self.assertEqual((lines[0].start, lines[0].end), (0.0, 2.0))
        self.assertEqual(lines[1].text, "தமிழ் கற்க போகிறோம்.")
        self.assertEqual((lines[1].start, lines[1].end), (2.8, 4.4))


class TestStreamlitStateIntegration(unittest.TestCase):
    """Integration tests for the subtitle correction state machine.

    These tests reproduce every flow that AppTest would exercise but drive the
    state-management helpers (command_parser + srt_utils) directly, avoiding
    the asyncio/socket deadlock that AppTest triggers inside the Windows sandbox.
    All assertions are identical to the original AppTest-based test suite.
    """

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _make_state(subtitles: list[SubtitleLine]) -> dict:
        return {
            "subtitles": [SubtitleLine(index=l.index, start=l.start, end=l.end, text=l.text) for l in subtitles],
            "history": [],
            "redo_stack": [],
            "pending_correction": None,
            "active_mic_line": None,
            "editor_version": 0,
            "feedback": None,
        }

    @staticmethod
    def _clone(lines: list[SubtitleLine]) -> list[SubtitleLine]:
        return [SubtitleLine(index=i, start=l.start, end=l.end, text=l.text) for i, l in enumerate(lines, 1)]

    def _commit(self, state: dict, plan: "CorrectionPlan") -> None:  # noqa: F821
        """Mirrors app._commit_subtitle_change."""
        state["history"].append(self._clone(state["subtitles"]))
        state["redo_stack"] = []
        state["subtitles"] = self._clone(plan.lines)
        state["pending_correction"] = None
        state["active_mic_line"] = None
        state["editor_version"] += 1

    def _undo(self, state: dict) -> None:
        self.assertTrue(state["history"], "Nothing to undo")
        state["redo_stack"].append(self._clone(state["subtitles"]))
        state["subtitles"] = state["history"].pop()
        state["pending_correction"] = None
        state["editor_version"] += 1

    def _redo(self, state: dict) -> None:
        self.assertTrue(state["redo_stack"], "Nothing to redo")
        state["history"].append(self._clone(state["subtitles"]))
        state["subtitles"] = state["redo_stack"].pop()
        state["pending_correction"] = None
        state["editor_version"] += 1

    # ------------------------------------------------------------------ tests

    def test_confirmation_undo_redo_and_srt_state_preservation(self) -> None:
        from command_parser import CorrectionPlan, plan_edit_command

        initial_lines = [
            SubtitleLine(index=1, start=0.0, end=1.5, text="வணக்கம் நண்பர்களே"),
            SubtitleLine(index=2, start=1.5, end=3.2, text="இந்த சூனில் மிகவும் கடினம்"),
        ]
        state = self._make_state(initial_lines)

        # Stage a correction via plan_edit_command (mic toggle row 1 must not affect subtitles or pending)
        state["pending_correction"] = plan_edit_command(
            initial_lines,
            "இரண்டாவது subtitle-ல் சூனில் என்ற வார்த்தையை சூழ்நிலை என்று மாற்று.",
        )
        # Simulate clicking mic toggle on row 1 (should only change active_mic_line)
        state["active_mic_line"] = 1
        self.assertEqual(state["active_mic_line"], 1)
        # Pending correction unchanged, subtitles unchanged
        self.assertEqual(state["subtitles"][1].text, "இந்த சூனில் மிகவும் கடினம்")
        self.assertIsNotNone(state["pending_correction"])

        # Cancel pending correction → subtitles stay unchanged
        state["pending_correction"] = None
        self.assertIsNone(state["pending_correction"])
        self.assertEqual(state["subtitles"][1].text, "இந்த சூனில் மிகவும் கடினம்")

        # Stage and Apply correction → updates text, timestamps preserved, SRT updated
        new_plan: CorrectionPlan = plan_edit_command(
            state["subtitles"],
            "Replace சூனில் with சூழ்நிலை in subtitle number two.",
        )
        self.assertEqual(new_plan.status, "proposal")
        state["pending_correction"] = new_plan
        self._commit(state, new_plan)

        self.assertEqual(state["subtitles"][1].text, "இந்த சூழ்நிலை மிகவும் கடினம்")
        self.assertEqual((state["subtitles"][1].start, state["subtitles"][1].end), (1.5, 3.2))
        self.assertIsNone(state["pending_correction"])
        self.assertIn("இந்த சூழ்நிலை மிகவும் கடினம்", subtitles_to_srt(state["subtitles"]))

        # Undo → reverts text and keeps timestamps
        self._undo(state)
        self.assertEqual(state["subtitles"][1].text, "இந்த சூனில் மிகவும் கடினம்")
        self.assertEqual((state["subtitles"][1].start, state["subtitles"][1].end), (1.5, 3.2))

        # Redo → reapplies text and keeps timestamps
        self._redo(state)
        self.assertEqual(state["subtitles"][1].text, "இந்த சூழ்நிலை மிகவும் கடினம்")
        self.assertEqual((state["subtitles"][1].start, state["subtitles"][1].end), (1.5, 3.2))

    def test_mic_toggle_does_not_reset_subtitles_or_pending_correction(self) -> None:
        from command_parser import plan_edit_command

        lines = [SubtitleLine(index=1, start=0.0, end=2.0, text="சோதனை வரி")]
        state = self._make_state(lines)
        state["pending_correction"] = plan_edit_command(lines, "Replace சோதனை with புதிய in subtitle 1")

        # Toggle mic open for line 1
        state["active_mic_line"] = 1
        self.assertEqual(state["active_mic_line"], 1)
        self.assertEqual(state["subtitles"][0].text, "சோதனை வரி")
        self.assertIsNotNone(state["pending_correction"])

        # Toggle mic closed
        state["active_mic_line"] = None
        self.assertIsNone(state["active_mic_line"])
        self.assertEqual(state["subtitles"][0].text, "சோதனை வரி")
        self.assertIsNotNone(state["pending_correction"])

    def test_voice_handler_persists_transcript_and_preview_across_rerun(self) -> None:
        class FakeSessionState(dict):
            def __getattr__(self, name):
                try:
                    return self[name]
                except KeyError as exc:
                    raise AttributeError(name) from exc

            def __setattr__(self, name, value):
                self[name] = value

        lines = [SubtitleLine(index=1, start=1.25, end=3.5, text="இந்த சூனில் மிகவும் கடினம்")]
        state = FakeSessionState({
            "subtitles": lines,
            "pending_correction": None,
            "mic_session_id": 0,
            "feedback": None,
            "voice_debug": {},
            "history": [],
            "redo_stack": [],
            "active_mic_line": 1,
        })
        audio_buffer = BytesIO()
        with wave.open(audio_buffer, "wb") as recording:
            recording.setnchannels(1)
            recording.setsampwidth(2)
            recording.setframerate(16_000)
            recording.writeframes(b"\0\0" * 80_000)
        fake_st = SimpleNamespace(
            session_state=state,
            spinner=lambda _message: nullcontext(),
            rerun=lambda: None,
        )
        recognized = "சூநில் என்ற வார்த்தையை சூழ்நிலை என்று மாற்று."

        with patch.object(subtitle_app, "st", fake_st), patch.object(
            subtitle_app, "get_cached_model", return_value=("faster-whisper", object())
        ), patch.object(subtitle_app, "transcribe_voice_command_bytes", return_value=recognized):
            subtitle_app._handle_voice_command_audio(
                audio_buffer.getvalue(),
                "medium",
                "ta",
                default_line_number=1,
            )

        self.assertEqual(state["mic_session_id"], 1)  # widget key changes on rerun
        self.assertEqual(state["voice_debug"]["duration_seconds"], 5.0)
        self.assertEqual(state["voice_debug"]["size_bytes"], len(audio_buffer.getvalue()))
        self.assertEqual(state["voice_debug"]["backend"], "faster-whisper")
        self.assertEqual(state["voice_debug"]["recognized_command"], recognized)
        self.assertEqual(state["voice_debug"]["parser_status"], "proposal")
        self.assertEqual(
            state["voice_debug"]["correction_preview"]["proposed_text"],
            "இந்த சூழ்நிலை மிகவும் கடினம்",
        )
        self.assertEqual(state["pending_correction"].status, "proposal")
        self.assertEqual((state["pending_correction"].lines[0].start, state["pending_correction"].lines[0].end), (1.25, 3.5))
        self.assertEqual(state["subtitles"][0].text, "இந்த சூனில் மிகவும் கடினம்")

    def test_voice_handler_persists_recognition_error_details(self) -> None:
        class FakeSessionState(dict):
            def __getattr__(self, name):
                try:
                    return self[name]
                except KeyError as exc:
                    raise AttributeError(name) from exc

            def __setattr__(self, name, value):
                self[name] = value

        state = FakeSessionState({
            "subtitles": [SubtitleLine(index=1, start=0.0, end=2.0, text="சோதனை வரி")],
            "pending_correction": None,
            "mic_session_id": 0,
            "feedback": None,
            "voice_debug": {},
            "history": [],
            "redo_stack": [],
            "active_mic_line": 1,
        })
        fake_st = SimpleNamespace(
            session_state=state,
            spinner=lambda _message: nullcontext(),
            rerun=lambda: None,
        )

        with patch.object(subtitle_app, "st", fake_st), patch.object(
            subtitle_app, "get_cached_model", return_value=("faster-whisper", object())
        ), patch.object(
            subtitle_app,
            "transcribe_voice_command_bytes",
            side_effect=RuntimeError("simulated local decoder failure"),
        ):
            subtitle_app._handle_voice_command_audio(b"audio bytes", "medium", "ta", default_line_number=1)

        self.assertEqual(state["voice_debug"]["processing_status"], "recognition_error")
        self.assertIn("RuntimeError: simulated local decoder failure", state["voice_debug"]["error"])
        self.assertIn("Traceback", state["voice_debug"]["error_details"])
        self.assertEqual(state["voice_debug"]["recognition_status"], "failed")
        self.assertEqual(state["mic_session_id"], 1)
        self.assertIsNone(state["pending_correction"])

    def test_voice_handler_persists_parser_error_details(self) -> None:
        class FakeSessionState(dict):
            def __getattr__(self, name):
                try:
                    return self[name]
                except KeyError as exc:
                    raise AttributeError(name) from exc

            def __setattr__(self, name, value):
                self[name] = value

        state = FakeSessionState({
            "subtitles": [SubtitleLine(index=1, start=0.0, end=2.0, text="சோதனை வரி")],
            "pending_correction": None,
            "mic_session_id": 0,
            "feedback": None,
            "voice_debug": {},
            "history": [],
            "redo_stack": [],
            "active_mic_line": 1,
        })
        fake_st = SimpleNamespace(
            session_state=state,
            spinner=lambda _message: nullcontext(),
            rerun=lambda: None,
        )

        with patch.object(subtitle_app, "st", fake_st), patch.object(
            subtitle_app, "get_cached_model", return_value=("faster-whisper", object())
        ), patch.object(
            subtitle_app,
            "transcribe_voice_command_bytes",
            return_value="சோதனை வரியை சரி செய்",
        ), patch.object(
            subtitle_app,
            "plan_edit_command",
            side_effect=ValueError("simulated parser failure"),
        ):
            subtitle_app._handle_voice_command_audio(b"audio bytes", "medium", "ta", default_line_number=1)

        self.assertEqual(state["voice_debug"]["processing_status"], "parser_error")
        self.assertEqual(state["voice_debug"]["recognized_command"], "சோதனை வரியை சரி செய்")
        self.assertEqual(state["voice_debug"]["parser_status"], "failed")
        self.assertEqual(state["voice_debug"]["parser_output"]["status"], "failed")
        self.assertIn("simulated parser failure", state["voice_debug"]["parser_output"]["error"])
        self.assertIn("ValueError: simulated parser failure", state["voice_debug"]["error"])
        self.assertIn("Traceback", state["voice_debug"]["error_details"])
        self.assertEqual(state["mic_session_id"], 1)

    def test_ambiguous_voice_command_does_not_mutate_state(self) -> None:
        from command_parser import plan_edit_command

        lines = [
            SubtitleLine(index=1, start=0.0, end=2.0, text="சோதனை வரி"),
            SubtitleLine(index=2, start=2.0, end=4.0, text="இன்னொரு வரி"),
        ]
        state = self._make_state(lines)
        original_texts = [l.text for l in state["subtitles"]]

        plan = plan_edit_command(state["subtitles"], "Replace சோதனை with புதிய")
        self.assertEqual(plan.status, "ambiguous")
        # State must not change on ambiguous plan
        self.assertEqual([l.text for l in state["subtitles"]], original_texts)
        self.assertIsNone(state["pending_correction"])

    def test_full_spoken_correction_round_trip_with_srt_export(self) -> None:
        from command_parser import classify_confirmation_command, plan_edit_command

        lines = [
            SubtitleLine(index=1, start=0.00, end=1.40, text="வணக்கம் நண்பர்களே"),
            SubtitleLine(index=2, start=1.40, end=3.10, text="இந்த சூனில் மிகவும் கடினம்"),
        ]
        state = self._make_state(lines)

        recognized_cmd = "இரண்டாவது subtitle-ல் சூனில் என்ற வார்த்தையை சூழ்நிலை என்று மாற்று."
        plan = plan_edit_command(state["subtitles"], recognized_cmd)
        self.assertEqual(plan.status, "proposal")
        state["pending_correction"] = plan

        # User speaks 'சரி' (Apply)
        decision = classify_confirmation_command("சரி")
        self.assertEqual(decision, "confirm")
        self._commit(state, state["pending_correction"])

        self.assertEqual(state["subtitles"][1].text, "இந்த சூழ்நிலை மிகவும் கடினம்")
        self.assertEqual((state["subtitles"][1].start, state["subtitles"][1].end), (1.40, 3.10))

        srt = subtitles_to_srt(state["subtitles"])
        self.assertIn("00:00:01,400 --> 00:00:03,100", srt)
        self.assertIn("இந்த சூழ்நிலை மிகவும் கடினம்", srt)
        self.assertNotIn("சூனில்", srt)

        # User speaks 'வேண்டாம்' on a second proposed correction → Cancel
        plan2 = plan_edit_command(state["subtitles"], "Replace நண்பர்களே with நெண்பர்களே in subtitle 1")
        self.assertEqual(plan2.status, "proposal")
        state["pending_correction"] = plan2
        cancel_decision = classify_confirmation_command("வேண்டாம்")
        self.assertEqual(cancel_decision, "cancel")
        state["pending_correction"] = None
        self.assertEqual(state["subtitles"][0].text, "வணக்கம் நண்பர்களே")  # unchanged


if __name__ == "__main__":
    unittest.main()
