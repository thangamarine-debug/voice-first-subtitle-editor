"""Streamlit app for local Tamil Whisper transcription and voice-first subtitle editing."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import time
import traceback
import wave

import streamlit as st
import streamlit.components.v1 as components

from command_parser import (
    CorrectionPlan,
    classify_confirmation_command,
    plan_edit_command,
)
from srt_utils import SubtitleLine, format_timestamp, subtitles_to_srt
from selection_correction import capture_text_selection, plan_selected_text_replacement
from transcriber import (
    AVAILABLE_MODELS,
    ModelSize,
    load_whisper_model,
    transcribe_replacement_bytes,
    transcribe_tamil_bytes,
    transcribe_voice_command_bytes,
)

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}
SUPPORTED_EXTENSIONS = sorted(ext.lstrip(".") for ext in AUDIO_EXTENSIONS | VIDEO_EXTENSIONS)

VOICE_LANG_OPTIONS: dict[str, str | None] = {
    "Auto (Tamil / English)": None,
    "Tamil (ta)": "ta",
    "English (en)": "en",
}

selectable_subtitle_editor = components.declare_component(
    "selectable_subtitle_editor",
    path=str(Path(__file__).parent / "components" / "selectable_subtitle" / "frontend"),
)


@st.cache_resource(show_spinner=False)
def get_cached_model(model_size: ModelSize):
    """Cache the loaded local Whisper model across Streamlit reruns."""
    return load_whisper_model(model_size)


def _init_state() -> None:
    defaults = {
        "subtitles": [],
        "history": [],
        "redo_stack": [],
        "editor_version": 0,
        "source_filename": "",
        "feedback": None,
        "pending_correction": None,
        "pending_correction_revision": 0,
        "correction_mode": "Select & Speak",
        "select_speak_selection": None,
        "selection_component_events": {},
        "pending_selection_replacement": None,
        "pending_selection_revision": 0,
        "active_mic_line": None,
        "mic_session_id": 0,
        "processed_audio_hashes": {},
        "voice_debug_mode": False,
        "voice_debug": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _clone_subtitles(lines: list[SubtitleLine]) -> list[SubtitleLine]:
    return [
        SubtitleLine(index=i, start=line.start, end=line.end, text=line.text)
        for i, line in enumerate(lines, start=1)
    ]


def _clear_selection_state() -> None:
    st.session_state.select_speak_selection = None
    st.session_state.pending_selection_replacement = None


def _commit_subtitle_change(new_lines: list[SubtitleLine], feedback_msg: str) -> None:
    """Push current subtitles onto the Undo stack, clear Redo, and apply `new_lines`."""
    st.session_state.history.append(_clone_subtitles(st.session_state.subtitles))
    st.session_state.redo_stack = []
    st.session_state.subtitles = _clone_subtitles(new_lines)
    st.session_state.editor_version += 1
    st.session_state.pending_correction = None
    _clear_selection_state()
    st.session_state.active_mic_line = None
    st.session_state.mic_session_id += 1
    st.session_state.feedback = ("success", feedback_msg)


def _undo_last_edit() -> None:
    if not st.session_state.history:
        st.session_state.feedback = ("warning", "Nothing to undo.")
        return
    st.session_state.redo_stack.append(_clone_subtitles(st.session_state.subtitles))
    st.session_state.subtitles = st.session_state.history.pop()
    st.session_state.editor_version += 1
    st.session_state.pending_correction = None
    _clear_selection_state()
    st.session_state.feedback = ("info", "Undid the last correction.")


def _redo_last_edit() -> None:
    if not st.session_state.redo_stack:
        st.session_state.feedback = ("warning", "Nothing to redo.")
        return
    st.session_state.history.append(_clone_subtitles(st.session_state.subtitles))
    st.session_state.subtitles = st.session_state.redo_stack.pop()
    st.session_state.editor_version += 1
    st.session_state.pending_correction = None
    _clear_selection_state()
    st.session_state.feedback = ("info", "Redid the correction.")


def _consume_new_audio(audio_file, widget_key: str) -> bytes | None:
    """Return bytes only when `audio_file` contains an unprocessed recording."""
    if audio_file is None:
        return None
    audio_bytes = audio_file.getvalue()
    if not audio_bytes:
        return None
    digest = hashlib.sha256(audio_bytes).hexdigest()
    if st.session_state.processed_audio_hashes.get(widget_key) == digest:
        return None
    st.session_state.processed_audio_hashes[widget_key] = digest
    return audio_bytes


def _audio_debug_metadata(audio_bytes: bytes) -> dict[str, object]:
    """Return safe, local metadata for a recorded audio payload without retaining the audio."""
    metadata: dict[str, object] = {
        "size_bytes": len(audio_bytes),
        "duration_seconds": None,
        "audio_format": "unknown",
    }
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as recording:
            sample_rate = recording.getframerate()
            frame_count = recording.getnframes()
            metadata["audio_format"] = "WAV"
            metadata["sample_rate_hz"] = sample_rate
            if sample_rate > 0:
                metadata["duration_seconds"] = round(frame_count / sample_rate, 3)
    except (wave.Error, EOFError, OSError):
        # Streamlit audio_input normally returns WAV. Keep byte-size diagnostics even if
        # a browser or test supplies another format that the standard library cannot read.
        pass
    return metadata


def _update_voice_debug(**updates: object) -> dict[str, object]:
    """Persist the latest voice-command diagnostics in Streamlit session state."""
    diagnostics = dict(st.session_state.get("voice_debug", {}))
    diagnostics.update(updates)
    st.session_state.voice_debug = diagnostics
    return diagnostics


def _render_voice_debug_panel() -> None:
    """Show the latest local recognition and parser diagnostics when Debug Mode is enabled."""
    if not st.session_state.get("voice_debug_mode", False):
        return

    diagnostics = st.session_state.get("voice_debug", {})
    with st.expander("Voice Correction Debug Mode", expanded=True):
        if not diagnostics:
            st.info("Record a voice command to see its local processing diagnostics here.")
            return

        duration = diagnostics.get("duration_seconds")
        duration_label = f"{duration:.3f} sec" if isinstance(duration, (int, float)) else "Unavailable"
        st.markdown(
            f"**Audio:** {duration_label} · {diagnostics.get('size_bytes', 0)} bytes "
            f"· {diagnostics.get('audio_format', 'unknown')}"
        )
        st.markdown(
            f"**Model:** local {diagnostics.get('model_size', 'unknown')} · "
            f"{diagnostics.get('backend', 'unknown backend')} · "
            f"language={diagnostics.get('language', 'Auto')}"
        )
        st.markdown(
            f"**Processing:** {diagnostics.get('processing_status', 'not started')} · "
            f"model: {diagnostics.get('model_status', 'not started')} · "
            f"recognition: {diagnostics.get('recognition_status', 'not started')} · "
            f"parser: {diagnostics.get('parser_status', 'not run')}"
        )
        st.caption(f"Processing time: {diagnostics.get('processing_seconds', '—')} sec")
        st.markdown("**Recognized voice command**")
        st.code(diagnostics.get("recognized_command") or "(empty)", language="text")
        st.markdown("**Command parser output**")
        st.json(diagnostics.get("parser_output", {"status": "not run"}))
        st.markdown("**Correction preview**")
        preview = diagnostics.get("correction_preview")
        if preview:
            st.json(preview)
        else:
            st.info("No correction preview was produced.")
        if diagnostics.get("error"):
            st.error(diagnostics["error"])
            if diagnostics.get("error_details"):
                st.code(diagnostics["error_details"], language="text")


def _handle_voice_command_audio(
    audio_bytes: bytes,
    model_size: ModelSize,
    voice_lang: str | None,
    *,
    default_line_number: int | None = None,
) -> None:
    """Transcribe spoken audio with the cached local Whisper model and stage preview or action."""
    started_at = time.perf_counter()
    debug = {
        **_audio_debug_metadata(audio_bytes),
        "model_size": model_size,
        "backend": "loading local model",
        "language": voice_lang or "Auto",
        "default_line_number": default_line_number,
        "processing_status": "loading_model",
        "model_status": "loading",
        "recognition_status": "waiting",
        "parser_status": "not run",
        "recognized_command": "",
        "parser_output": {"status": "not run"},
        "correction_preview": None,
        "error": None,
        "error_details": None,
    }
    st.session_state.voice_debug = debug
    with st.spinner("Recognizing voice command locally..."):
        try:
            loaded_model = get_cached_model(model_size)
            backend = loaded_model[0] if isinstance(loaded_model, tuple) and loaded_model else "unknown backend"
            _update_voice_debug(
                backend=backend,
                model_status="loaded",
                processing_status="transcribing",
                recognition_status="running",
            )
            recognized_text = transcribe_voice_command_bytes(
                audio_bytes=audio_bytes,
                model_size=model_size,
                loaded_model=loaded_model,
                language=voice_lang,
            )
        except Exception as exc:
            _update_voice_debug(
                processing_status="recognition_error",
                model_status="failed" if st.session_state.voice_debug.get("model_status") == "loading" else "loaded",
                recognition_status="failed",
                error=f"Voice recognition failed: {type(exc).__name__}: {exc}",
                error_details=traceback.format_exc(),
                processing_seconds=round(time.perf_counter() - started_at, 3),
            )
            st.session_state.feedback = ("error", f"Voice recognition failed: {exc}")
            st.session_state.mic_session_id += 1
            st.rerun()
            return

    recognized_text = recognized_text.strip()
    _update_voice_debug(
        recognized_command=recognized_text,
        recognition_status="complete" if recognized_text else "no speech detected",
        processing_status="parsing" if recognized_text else "no speech detected",
    )
    if not recognized_text:
        _update_voice_debug(
            parser_status="not run",
            parser_output={"status": "not run", "reason": "No speech was recognized."},
            processing_seconds=round(time.perf_counter() - started_at, 3),
        )
        st.session_state.mic_session_id += 1
        st.session_state.feedback = (
            "warning",
            "Could not hear any speech in that recording. Please try speaking closer to the microphone.",
        )
        st.rerun()
        return

    try:
        if st.session_state.pending_correction is not None:
            decision = classify_confirmation_command(recognized_text)
            if decision == "confirm":
                pending: CorrectionPlan = st.session_state.pending_correction
                _update_voice_debug(
                    parser_status="spoken confirmation",
                    parser_output={"status": "confirm", "message": "Applied the pending correction."},
                    correction_preview={
                        "target_line": pending.target_line,
                        "original_text": pending.original_text,
                        "proposed_text": pending.proposed_text,
                    },
                    processing_status="applied by spoken confirmation",
                    processing_seconds=round(time.perf_counter() - started_at, 3),
                )
                _commit_subtitle_change(pending.lines, f"Applied (spoken confirmation): {pending.message}")
                st.rerun()
                return
            if decision == "cancel":
                st.session_state.pending_correction = None
                st.session_state.mic_session_id += 1
                _update_voice_debug(
                    parser_status="spoken confirmation",
                    parser_output={"status": "cancel", "message": "Cancelled the pending correction."},
                    processing_status="cancelled by spoken confirmation",
                    processing_seconds=round(time.perf_counter() - started_at, 3),
                )
                st.session_state.feedback = ("info", f"Cancelled pending correction (heard: \"{recognized_text}\").")
                st.rerun()
                return

        plan = plan_edit_command(
            st.session_state.subtitles,
            recognized_text,
            default_line_number=default_line_number,
        )
    except Exception as exc:
        _update_voice_debug(
            parser_status="failed",
            parser_output={
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            },
            processing_status="parser_error",
            error=f"Command parsing failed: {type(exc).__name__}: {exc}",
            error_details=traceback.format_exc(),
            processing_seconds=round(time.perf_counter() - started_at, 3),
        )
        st.session_state.mic_session_id += 1
        st.session_state.feedback = ("error", f"Command parsing failed: {exc}")
        st.rerun()
        return

    parser_output = {
        "status": plan.status,
        "action": plan.action,
        "message": plan.message,
        "target_line": plan.target_line,
        "matched_word": plan.matched_word,
        "original_word": plan.original_word,
        "replacement_word": plan.replacement_word,
    }
    correction_preview = None
    if plan.status == "proposal":
        correction_preview = {
            "target_line": plan.target_line,
            "matched_word": plan.matched_word,
            "original_word": plan.original_word,
            "replacement_word": plan.replacement_word,
            "original_text": plan.original_text,
            "proposed_text": plan.proposed_text,
        }
        if plan.target_line is not None and 1 <= plan.target_line <= len(st.session_state.subtitles):
            target = st.session_state.subtitles[plan.target_line - 1]
            correction_preview["timestamps"] = (
                f"{format_timestamp(target.start)} --> {format_timestamp(target.end)}"
            )
    _update_voice_debug(
        parser_status=plan.status,
        parser_output=parser_output,
        correction_preview=correction_preview,
        processing_status=f"parsed: {plan.status}",
        processing_seconds=round(time.perf_counter() - started_at, 3),
    )
    st.session_state.mic_session_id += 1

    if plan.status == "undo":
        _undo_last_edit()
    elif plan.status == "redo":
        _redo_last_edit()
    elif plan.status == "proposal":
        st.session_state.pending_correction = plan
        st.session_state.pending_correction_revision = (
            int(st.session_state.get("pending_correction_revision", 0)) + 1
        )
        st.session_state.feedback = None
    elif plan.status == "ambiguous":
        st.session_state.feedback = (
            "warning",
            f"Recognized command: \"{recognized_text}\" — {plan.message}",
        )
    else:
        st.session_state.feedback = (
            "error",
            f"Recognized command: \"{recognized_text}\" — {plan.message}",
        )
    st.rerun()


def _selection_identity(selection: dict | None) -> tuple | None:
    if not selection:
        return None
    return tuple(
        selection.get(key)
        for key in (
            "line_number",
            "start_index",
            "end_index",
            "selected_text",
            "source_text",
            "editor_version",
        )
    )


def _process_selection_component_value(
    *,
    line: SubtitleLine,
    line_number: int,
    component_key: str,
    value: object,
) -> None:
    """Persist editable component text and its exact browser selection across reruns."""
    if not isinstance(value, dict):
        return
    event_id = str(value.get("eventId", ""))
    if not event_id:
        return

    try:
        event_line = int(value.get("lineNumber", line_number))
        event_version = int(value.get("editorVersion", st.session_state.editor_version))
    except (TypeError, ValueError):
        event_line = -1
        event_version = -1
    if event_line != line_number or event_version != st.session_state.editor_version:
        st.session_state.select_speak_selection = None
        st.session_state.pending_selection_replacement = None
        st.session_state.feedback = ("warning", "A stale subtitle selection was ignored. Select the text again.")
        st.rerun()
        return

    event_ids = dict(st.session_state.get("selection_component_events", {}))
    if event_ids.get(component_key) == event_id:
        return
    event_ids[component_key] = event_id
    st.session_state.selection_component_events = event_ids

    text = str(value.get("text", line.text))
    line.text = text
    try:
        selection = capture_text_selection(
            text,
            int(value.get("start", 0)),
            int(value.get("end", 0)),
            line_number=line_number,
            editor_version=st.session_state.editor_version,
        )
    except (TypeError, ValueError):
        selection = None
        st.session_state.feedback = ("warning", "That selection did not map to the subtitle text. Select it again.")

    pending = st.session_state.get("pending_selection_replacement")
    pending_selection = pending.get("selection") if isinstance(pending, dict) else None
    if pending_selection and _selection_identity(selection) != _selection_identity(pending_selection):
        st.session_state.pending_selection_replacement = None
        st.session_state.feedback = (
            "warning",
            "The selection changed, so the previous replacement preview was cancelled. Record the replacement again.",
        )
        st.rerun()
        return

    st.session_state.select_speak_selection = selection


def _handle_select_speak_audio(
    audio_bytes: bytes,
    model_size: ModelSize,
    voice_lang: str | None,
    *,
    default_line_number: int,
) -> None:
    """Recognize replacement-only speech locally and stage an exact-selection preview."""
    started_at = time.perf_counter()
    selection = st.session_state.get("select_speak_selection")
    subtitles: list[SubtitleLine] = st.session_state.subtitles

    debug = {
        **_audio_debug_metadata(audio_bytes),
        "model_size": model_size,
        "backend": "loading local model",
        "language": voice_lang or "Auto",
        "default_line_number": default_line_number,
        "processing_status": "validating selected text",
        "model_status": "not started",
        "recognition_status": "waiting",
        "parser_status": "bypassed (Select & Speak)",
        "recognized_command": "",
        "parser_output": {"status": "bypassed", "mode": "Select & Speak"},
        "correction_preview": None,
        "error": None,
        "error_details": None,
    }
    st.session_state.voice_debug = debug

    def fail(message: str, status: str = "selection_error", details: str | None = None) -> None:
        _update_voice_debug(
            processing_status=status,
            recognition_status="not run",
            error=message,
            error_details=details,
            processing_seconds=round(time.perf_counter() - started_at, 3),
        )
        st.session_state.feedback = ("warning", message)
        st.session_state.active_mic_line = None
        st.session_state.mic_session_id += 1
        st.rerun()

    if not selection:
        fail("Select a word or phrase in this subtitle before recording its replacement.")
        return
    if selection.get("line_number") != default_line_number:
        fail(f"The selected text is in subtitle {selection.get('line_number')}. Use that subtitle's microphone.")
        return
    if not 1 <= default_line_number <= len(subtitles):
        fail("The selected subtitle no longer exists. Select the text again.")
        return
    if (
        selection.get("editor_version") != st.session_state.editor_version
        or selection.get("source_text") != subtitles[default_line_number - 1].text
    ):
        fail("The subtitle changed after selection. Select the text again.")
        return

    try:
        loaded_model = get_cached_model(model_size)
        backend = loaded_model[0] if isinstance(loaded_model, tuple) and loaded_model else "unknown backend"
        _update_voice_debug(
            backend=backend,
            model_status="loaded",
            processing_status="transcribing replacement only",
            recognition_status="running",
        )
        recognized_text = transcribe_replacement_bytes(
            audio_bytes=audio_bytes,
            model_size=model_size,
            loaded_model=loaded_model,
            language=voice_lang,
        ).strip()
    except Exception as exc:
        fail(
            f"Replacement recognition failed: {type(exc).__name__}: {exc}",
            status="recognition_error",
            details=traceback.format_exc(),
        )
        return

    if not recognized_text:
        fail("No replacement text was recognized. Try again or type the replacement.", status="no speech detected")
        return

    plan = plan_selected_text_replacement(
        subtitles,
        selection,
        recognized_text,
        editor_version=st.session_state.editor_version,
    )
    _update_voice_debug(
        recognized_command=recognized_text,
        recognition_status="complete",
        parser_status="bypassed (Select & Speak)",
        parser_output={"status": "bypassed", "mode": "Select & Speak", "replacement_text": recognized_text},
        correction_preview=(
            {
                "target_line": plan.target_line,
                "selected_text": plan.original_word,
                "replacement_text": plan.replacement_word,
                "original_text": plan.original_text,
                "proposed_text": plan.proposed_text,
            }
            if plan.status == "proposal"
            else None
        ),
        processing_status=f"replacement preview: {plan.status}",
        processing_seconds=round(time.perf_counter() - started_at, 3),
        error=None if plan.status == "proposal" else plan.message,
    )
    if plan.status == "proposal":
        st.session_state.pending_selection_replacement = {
            "selection": dict(selection),
            "recognized_text": recognized_text,
        }
        st.session_state.pending_selection_revision = (
            int(st.session_state.get("pending_selection_revision", 0)) + 1
        )
        st.session_state.feedback = None
    else:
        st.session_state.feedback = ("warning", plan.message)
    st.session_state.active_mic_line = None
    st.session_state.mic_session_id += 1
    st.rerun()


def _render_selection_replacement_preview() -> None:
    """Show the local recognition result, editable replacement, and exact-selection preview."""
    pending = st.session_state.get("pending_selection_replacement")
    if not isinstance(pending, dict):
        return

    selection = pending.get("selection")
    recognized_text = str(pending.get("recognized_text", ""))
    subtitles: list[SubtitleLine] = st.session_state.subtitles
    revision = int(st.session_state.get("pending_selection_revision", 0))

    with st.container(border=True):
        st.markdown("### Select & Speak — Review Replacement")
        st.markdown(f"**Selected text:** `{selection.get('selected_text', '') if selection else ''}`")
        st.caption(f"Whisper recognized: {recognized_text}")
        st.caption("This local backend returns one transcript and does not expose alternative candidates. Edit it below if needed.")
        replacement = st.text_input(
            "Replacement text",
            value=recognized_text,
            key=f"select_speak_replacement_{revision}",
        )
        plan = plan_selected_text_replacement(
            subtitles,
            selection,
            replacement,
            editor_version=st.session_state.editor_version,
        )
        same_selection = _selection_identity(st.session_state.get("select_speak_selection")) == _selection_identity(selection)
        if not same_selection:
            st.warning("The saved selection is no longer active. Select the text again before applying.")
        if plan.status == "proposal":
            if plan.target_line is not None and 1 <= plan.target_line <= len(subtitles):
                target = subtitles[plan.target_line - 1]
                st.caption(
                    f"Subtitle {plan.target_line} · "
                    f"{format_timestamp(target.start)} → {format_timestamp(target.end)}"
                )
            col_original, col_proposed = st.columns(2)
            with col_original:
                st.caption("Original subtitle")
                st.info(plan.original_text or "")
            with col_proposed:
                st.caption("Correction preview")
                st.success(plan.proposed_text or "")
        else:
            st.warning(plan.message)

        apply_col, cancel_col = st.columns(2)
        with apply_col:
            if st.button(
                "Apply Replacement",
                type="primary",
                use_container_width=True,
                key=f"apply_selection_replacement_{revision}",
                disabled=plan.status != "proposal" or not same_selection,
            ):
                _commit_subtitle_change(plan.lines, f"Applied selected-text replacement in subtitle {plan.target_line}.")
                st.rerun()
        with cancel_col:
            if st.button(
                "Cancel Replacement",
                use_container_width=True,
                key=f"cancel_selection_replacement_{revision}",
            ):
                st.session_state.pending_selection_replacement = None
                st.session_state.mic_session_id += 1
                st.session_state.feedback = ("info", "Cancelled the selected-text replacement.")
                st.rerun()


def _render_pending_confirmation(
    model_size: ModelSize,
    voice_lang: str | None,
) -> None:
    """Display recognized voice command, diff preview, Apply/Cancel buttons, and spoken confirmation."""
    plan: CorrectionPlan | None = st.session_state.pending_correction
    if plan is None:
        return

    subtitles: list[SubtitleLine] = st.session_state.subtitles
    mic_sid = st.session_state.mic_session_id

    with st.container(border=True):
        st.markdown("### Correction Preview & Confirmation")
        revision = st.session_state.pending_correction_revision
        command_key = f"pending_command_editor_{revision}"
        edited_command = st.text_area(
            "Recognized command (edit if needed)",
            value=plan.recognized_command,
            key=command_key,
            help="If speech recognition missed a colloquial word, edit the command and update the preview before applying.",
        )
        command_changed = edited_command.strip() != plan.recognized_command.strip()
        if command_changed:
            st.warning("The command has changed. Update the correction preview before applying it.")

        col_update, col_apply, col_cancel = st.columns(3)
        with col_update:
            update_preview_clicked = st.button(
                "Update Correction Preview",
                use_container_width=True,
                disabled=not command_changed,
                key=f"update_pending_preview_{revision}",
            )
        if update_preview_clicked:
            updated_plan = plan_edit_command(
                subtitles,
                edited_command,
                default_line_number=plan.target_line,
            )
            if updated_plan.status == "proposal":
                st.session_state.pending_correction = updated_plan
                st.session_state.pending_correction_revision = (
                    int(st.session_state.get("pending_correction_revision", 0)) + 1
                )
                st.session_state.feedback = ("success", "Correction preview updated. Review it before applying.")
                debug = st.session_state.get("voice_debug", {})
                if debug:
                    target = subtitles[updated_plan.target_line - 1] if updated_plan.target_line else None
                    preview = {
                        "target_line": updated_plan.target_line,
                        "matched_word": updated_plan.matched_word,
                        "original_word": updated_plan.original_word,
                        "replacement_word": updated_plan.replacement_word,
                        "original_text": updated_plan.original_text,
                        "proposed_text": updated_plan.proposed_text,
                    }
                    if target is not None:
                        preview["timestamps"] = (
                            f"{format_timestamp(target.start)} --> {format_timestamp(target.end)}"
                        )
                    _update_voice_debug(
                        recognized_command=updated_plan.recognized_command,
                        parser_status=updated_plan.status,
                        parser_output={
                            "status": updated_plan.status,
                            "message": updated_plan.message,
                            "action": updated_plan.action,
                            "target_line": updated_plan.target_line,
                        },
                        correction_preview=preview,
                        processing_status="preview updated from edited command",
                    )
                st.rerun()
            st.session_state.feedback = (
                "warning" if updated_plan.status == "ambiguous" else "error",
                f"Edited command: \"{edited_command}\" — {updated_plan.message}",
            )

        details: list[str] = []
        if plan.target_line is not None and 1 <= plan.target_line <= len(subtitles):
            target_sub = subtitles[plan.target_line - 1]
            details.append(
                f"Target: **Subtitle {plan.target_line}** "
                f"(`{format_timestamp(target_sub.start)} --> {format_timestamp(target_sub.end)}`)"
            )
        if plan.matched_word is not None:
            details.append(f"Matched subtitle word: {plan.matched_word}")
        if plan.original_word is not None:
            details.append(f"Original word: `{plan.original_word}`")
        if plan.replacement_word is not None:
            details.append(f"Replacement word: `{plan.replacement_word}`")
        if details:
            st.markdown(" • ".join(details))

        if plan.original_text is not None or plan.proposed_text is not None:
            col_orig, col_new = st.columns(2)
            with col_orig:
                st.caption("Original subtitle")
                st.info(plan.original_text or "")
            with col_new:
                st.caption("Proposed corrected subtitle")
                st.success(plan.proposed_text or "")
        else:
            st.info(plan.message)

        st.caption("Original subtitle timestamps will remain unchanged.")

        with col_apply:
            if st.button(
                "Apply Correction",
                type="primary",
                use_container_width=True,
                key="apply_pending_btn",
                disabled=command_changed,
            ):
                _commit_subtitle_change(plan.lines, f"Applied: {plan.message}")
                st.rerun()
        with col_cancel:
            if st.button("Cancel", use_container_width=True, key="cancel_pending_btn"):
                st.session_state.pending_correction = None
                st.session_state.mic_session_id += 1
                st.session_state.feedback = ("info", "Cancelled proposed correction.")
                st.rerun()

        if hasattr(st, "audio_input"):
            confirm_key = f"confirm_mic_{mic_sid}"
            confirm_audio = st.audio_input(
                "Or speak confirmation: 'Apply' / 'சரி' or 'Cancel' / 'வேண்டாம்'",
                key=confirm_key,
            )
            confirm_bytes = _consume_new_audio(confirm_audio, confirm_key)
            if confirm_bytes is not None:
                with st.spinner("Recognizing spoken confirmation..."):
                    try:
                        spoken = transcribe_voice_command_bytes(
                            audio_bytes=confirm_bytes,
                            model_size=model_size,
                            loaded_model=get_cached_model(model_size),
                            language=voice_lang,
                        )
                    except Exception as exc:
                        st.session_state.feedback = ("error", f"Confirmation recognition failed: {exc}")
                        st.rerun()
                        return

                decision = classify_confirmation_command(spoken)
                st.session_state.mic_session_id += 1
                if decision == "confirm":
                    _commit_subtitle_change(plan.lines, f"Applied (spoken confirmation): {plan.message}")
                elif decision == "cancel":
                    st.session_state.pending_correction = None
                    st.session_state.feedback = ("info", f"Cancelled (heard: \"{spoken}\").")
                else:
                    st.session_state.feedback = (
                        "warning",
                        f"Heard \"{spoken}\" — say 'Apply' / 'சரி' to confirm or 'Cancel' / 'வேண்டாம்' to cancel.",
                    )
                st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Tamil Subtitle Editor",
        page_icon="🎙️",
        layout="centered",
    )
    _init_state()

    st.title("Tamil Voice-First Subtitle Editor")
    st.caption(
        "Upload a Tamil audio or video file, transcribe locally with Whisper (`ta`), "
        "correct subtitles using voice or text commands, and download as `.srt`."
    )

    uploaded_file = st.file_uploader(
        "Upload Tamil audio or video",
        type=SUPPORTED_EXTENSIONS,
    )

    col_model, col_btn = st.columns([2, 1], vertical_alignment="bottom")
    with col_model:
        model_size: ModelSize = st.selectbox(
            "Local Whisper model (reused for voice commands)",
            options=list(AVAILABLE_MODELS),
            index=AVAILABLE_MODELS.index("medium"),
        )
    with col_btn:
        transcribe_clicked = st.button(
            "Transcribe Tamil",
            type="primary",
            use_container_width=True,
            disabled=uploaded_file is None,
        )

    if uploaded_file is not None:
        ext = Path(uploaded_file.name).suffix.lower()
        with st.expander("Preview uploaded media", expanded=False):
            if ext in VIDEO_EXTENSIONS:
                st.video(uploaded_file)
            else:
                st.audio(uploaded_file)

    if transcribe_clicked and uploaded_file is not None:
        with st.spinner(f"Transcribing Tamil with local Whisper ({model_size})..."):
            try:
                loaded_model = get_cached_model(model_size)
                lines = transcribe_tamil_bytes(
                    file_bytes=uploaded_file.getvalue(),
                    filename=uploaded_file.name,
                    model_size=model_size,
                    loaded_model=loaded_model,
                )
            except Exception as exc:
                st.error(f"Transcription failed: {exc}")
            else:
                st.session_state.subtitles = lines
                st.session_state.history = []
                st.session_state.redo_stack = []
                st.session_state.pending_correction = None
                _clear_selection_state()
                st.session_state.active_mic_line = None
                st.session_state.editor_version += 1
                st.session_state.source_filename = uploaded_file.name
                if lines:
                    st.session_state.feedback = (
                        "success",
                        f"Transcribed {len(lines)} Tamil subtitle line(s).",
                    )
                else:
                    st.session_state.feedback = (
                        "warning",
                        "No speech segments were detected in this file.",
                    )
                st.rerun()

    subtitles: list[SubtitleLine] = st.session_state.subtitles
    if not subtitles:
        return

    mic_sid = st.session_state.mic_session_id

    st.divider()
    header_col, undo_col, redo_col = st.columns([2.4, 0.8, 0.8], vertical_alignment="center")
    with header_col:
        st.subheader("Voice-Driven Corrections")
    with undo_col:
        if st.button(
            "Undo",
            use_container_width=True,
            disabled=len(st.session_state.history) == 0,
            key="global_undo_btn",
        ):
            _undo_last_edit()
            st.rerun()
    with redo_col:
        if st.button(
            "Redo",
            use_container_width=True,
            disabled=len(st.session_state.redo_stack) == 0,
            key="global_redo_btn",
        ):
            _redo_last_edit()
            st.rerun()

    correction_mode = st.radio(
        "Correction mode",
        options=("Select & Speak", "Advanced commands"),
        horizontal=True,
        key="correction_mode",
    )
    is_select_speak = correction_mode == "Select & Speak"
    voice_lang_label = st.selectbox(
        "Replacement speech language" if is_select_speak else "Voice command language",
        options=list(VOICE_LANG_OPTIONS.keys()),
        index=1,
        help="Tamil (ta) works well for Tamil and Tamil-English mixed speech. Choose Auto or English when appropriate.",
    )
    voice_lang = VOICE_LANG_OPTIONS[voice_lang_label]
    st.checkbox("Debug Mode (temporary)", key="voice_debug_mode")

    if is_select_speak:
        st.info("Select incorrect text → Speak only the replacement → Review it → Apply")
        st.caption("Your selection is saved across microphone reruns. The recognized replacement stays editable until you apply it.")
    else:
        if hasattr(st, "audio_input"):
            global_mic_key = f"global_voice_mic_{mic_sid}"
            global_audio = st.audio_input(
                "Global Voice Command (select any subtitle by number, or say Undo / Redo)",
                key=global_mic_key,
            )
            global_audio_bytes = _consume_new_audio(global_audio, global_mic_key)
            if global_audio_bytes is not None:
                _handle_voice_command_audio(global_audio_bytes, model_size, voice_lang)
        else:
            st.info("Microphone recording requires Streamlit >= 1.40 (`st.audio_input`). Use text commands below.")

        with st.form("voice_command_form", clear_on_submit=True):
            command_text = st.text_input(
                "Or enter a command as text",
                placeholder="e.g., இரண்டாவது subtitle-ல் சூனில் என்ற வார்த்தையை சூழ்நிலை என்று மாற்று",
            )
            apply_clicked = st.form_submit_button(
                "Apply Text Command",
                use_container_width=True,
            )

        with st.expander("Advanced voice & text command examples", expanded=False):
            st.markdown(
                """
**Tamil & Mixed Tamil-English:**
- `இரண்டாவது சப்டைட்டிலில் கூனில் என்ற வார்த்தையை சூழ்நிலை என்று மாற்று.`
- `Subtitle 2ல கூனில் அப்படின்னு இருக்கு இல்லையா, அந்த வார்த்தையை சூழ்நிலைன்னு மாத்துங்க.`
- `ஏழாவது subtitle-ல் தாம் என்பதை தான் என்று மாற்று.`
- `Replace சூனில் with சூழ்நிலை in subtitle number two.`
- `Undo the last correction.` / `Redo`

**Per-subtitle microphone (`🎙️` on any row):**
- `சூனில் என்ற வார்த்தையை சூழ்நிலை என்று மாற்று` (targets that subtitle automatically)
- `Replace தாம் with தான்`
- `change <old> to <new>` / `remove <word>`

**Confirmation (when preview is shown):**
- Click **Apply Correction** / **Cancel**, or speak `Apply` / `சரி` / `Cancel` / `வேண்டாம்`.
                """.strip()
            )

        _render_voice_debug_panel()

        if apply_clicked:
            plan = plan_edit_command(subtitles, command_text)
            if plan.status == "undo":
                _undo_last_edit()
                st.rerun()
            elif plan.status == "redo":
                _redo_last_edit()
                st.rerun()
            elif plan.status == "proposal":
                st.session_state.pending_correction = plan
                st.session_state.pending_correction_revision = (
                    int(st.session_state.get("pending_correction_revision", 0)) + 1
                )
                st.session_state.feedback = None
            elif plan.status == "ambiguous":
                st.session_state.feedback = (
                    "warning",
                    f"Recognized command: \"{plan.recognized_command}\" — {plan.message}",
                )
            else:
                st.session_state.feedback = (
                    "error",
                    f"Recognized command: \"{plan.recognized_command}\" — {plan.message}",
                )

    if st.session_state.get("pending_selection_replacement"):
        _render_selection_replacement_preview()
    if st.session_state.pending_correction is not None:
        _render_pending_confirmation(model_size, voice_lang)

    if st.session_state.feedback is not None:
        level, msg = st.session_state.feedback
        getattr(st, level)(msg)

    st.subheader(f"Editable Subtitles ({len(subtitles)} lines)")
    version = st.session_state.editor_version
    for idx, line in enumerate(subtitles):
        line_num = idx + 1
        start_ts = format_timestamp(line.start)
        end_ts = format_timestamp(line.end)
        col_meta, col_text, col_mic = st.columns([1.4, 3.3, 0.55], vertical_alignment="center")
        with col_meta:
            st.markdown(f"**#{line_num}**")
            st.caption(f"`{start_ts}` → `{end_ts}`")
        with col_text:
            selection = st.session_state.get("select_speak_selection")
            selected_here = (
                selection
                if isinstance(selection, dict)
                and selection.get("line_number") == line_num
                and selection.get("editor_version") == version
                and selection.get("source_text") == line.text
                else None
            )
            component_key = f"selectable_subtitle_{version}_{idx}"
            component_value = selectable_subtitle_editor(
                text=line.text,
                lineNumber=line_num,
                editorVersion=version,
                selectionStart=selected_here.get("start_utf16") if selected_here else None,
                selectionEnd=selected_here.get("end_utf16") if selected_here else None,
                key=component_key,
                default=None,
            )
            _process_selection_component_value(
                line=line,
                line_number=line_num,
                component_key=component_key,
                value=component_value,
            )
            selection = st.session_state.get("select_speak_selection")
            if isinstance(selection, dict) and selection.get("line_number") == line_num:
                st.caption(f"Selected text: {selection.get('selected_text', '')}")
            elif is_select_speak:
                st.caption("Select a word or phrase above.")
        with col_mic:
            is_open = st.session_state.active_mic_line == line_num
            if st.button(
                "🎙️",
                key=f"mic_toggle_{idx}",
                help=(
                    f"Record replacement for selected text in subtitle {line_num}"
                    if is_select_speak
                    else f"Record voice command for subtitle {line_num}"
                ),
                type="primary" if is_open else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_mic_line = None if is_open else line_num
                st.rerun()

        if st.session_state.active_mic_line == line_num and hasattr(st, "audio_input"):
            selection = st.session_state.get("select_speak_selection")
            if is_select_speak:
                if isinstance(selection, dict) and selection.get("line_number") == line_num:
                    row_mic_key = f"select_speak_mic_{idx}_{mic_sid}"
                    row_audio = st.audio_input(
                        f"Speak only the replacement for selected text in Subtitle #{line_num}",
                        key=row_mic_key,
                    )
                    row_bytes = _consume_new_audio(row_audio, row_mic_key)
                    if row_bytes is not None:
                        _handle_select_speak_audio(
                            row_bytes,
                            model_size,
                            voice_lang,
                            default_line_number=line_num,
                        )
                else:
                    st.warning("Select text in this subtitle before recording a replacement.")
            else:
                row_mic_key = f"row_mic_{idx}_{mic_sid}"
                row_audio = st.audio_input(
                    f"Speak correction command for Subtitle #{line_num}",
                    key=row_mic_key,
                )
                row_bytes = _consume_new_audio(row_audio, row_mic_key)
                if row_bytes is not None:
                    _handle_voice_command_audio(
                        row_bytes,
                        model_size,
                        voice_lang,
                        default_line_number=line_num,
                    )

    if is_select_speak:
        _render_voice_debug_panel()

    srt_content = subtitles_to_srt(st.session_state.subtitles)
    stem = Path(st.session_state.source_filename or "subtitles").stem

    st.divider()
    st.download_button(
        label="Download Edited SRT (.srt)",
        data=srt_content.encode("utf-8"),
        file_name=f"{stem}_ta.srt",
        mime="application/x-subrip",
        type="primary",
        use_container_width=True,
    )

    with st.expander("Preview SRT file", expanded=False):
        st.code(srt_content, language="text")


if __name__ == "__main__":
    main()
