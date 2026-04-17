import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from app.chatbot import chat, execute_tool
from app.config import APP_TITLE, UPLOAD_TYPES
from app.services import drive_service


def _ensure_streamlit_runtime() -> None:
    if get_script_run_ctx() is not None:
        return

    script_name = Path(__file__).name
    print(
        "This app must be started with Streamlit, not plain Python.\n\n"
        f"Run this instead:\n  streamlit run {script_name}",
        file=sys.stderr,
    )
    raise SystemExit(1)


def _apply_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=Source+Sans+3:wght@400;600&display=swap');

        :root {
            --bg: #f6efe3;
            --panel: rgba(255, 251, 245, 0.92);
            --panel-strong: rgba(255, 248, 238, 0.98);
            --panel-border: rgba(54, 43, 33, 0.1);
            --text: #241b14;
            --muted: #6b5a4d;
            --accent: #c55f36;
            --accent-dark: #8c3f20;
            --accent-soft: rgba(197, 95, 54, 0.12);
            --sage: #2f5b56;
            --sage-soft: rgba(47, 91, 86, 0.09);
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(197, 95, 54, 0.18), transparent 26%),
                radial-gradient(circle at top right, rgba(47, 91, 86, 0.12), transparent 30%),
                linear-gradient(180deg, #fbf6ee 0%, var(--bg) 100%);
            color: var(--text);
            font-family: 'Source Sans 3', sans-serif;
        }

        h1, h2, h3 {
            font-family: 'Space Grotesk', sans-serif;
            color: var(--text);
            letter-spacing: -0.02em;
        }

        [data-testid='stSidebar'] {
            background: rgba(255, 249, 241, 0.88);
            border-right: 1px solid var(--panel-border);
        }

        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.2rem;
            max-width: 1200px;
        }

        [data-testid='stChatMessage'] {
            background: var(--panel);
            border: 1px solid var(--panel-border);
            border-radius: 22px;
            backdrop-filter: blur(12px);
            box-shadow: 0 18px 40px rgba(36, 27, 20, 0.06);
            padding: 0.2rem 0.25rem;
        }

        .hero-card {
            background: linear-gradient(140deg, rgba(255,255,255,0.86), rgba(255,242,228,0.96));
            border: 1px solid var(--panel-border);
            border-radius: 26px;
            padding: 1.7rem;
            margin-bottom: 1rem;
            box-shadow: 0 24px 60px rgba(36, 27, 20, 0.08);
        }

        .hero-kicker {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            background: var(--sage-soft);
            color: var(--sage);
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }

        .hero-grid {
            display: grid;
            grid-template-columns: 1.45fr 1fr;
            gap: 1rem;
            margin-bottom: 1rem;
        }

        .info-card {
            background: linear-gradient(180deg, rgba(255, 250, 244, 0.96), rgba(255, 244, 231, 0.92));
            border: 1px solid var(--panel-border);
            border-radius: 26px;
            padding: 1.35rem;
            box-shadow: 0 18px 45px rgba(36, 27, 20, 0.06);
        }

        .small-note {
            color: var(--muted);
            font-size: 0.95rem;
        }

        .prompt-chip {
            display: inline-block;
            margin: 0.2rem 0.35rem 0 0;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            background: rgba(47, 91, 86, 0.08);
            color: var(--sage);
            font-size: 0.9rem;
        }

        .file-chip {
            display: inline-block;
            margin: 0.2rem 0.3rem 0 0;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            background: var(--accent-soft);
            color: var(--accent);
            font-size: 0.85rem;
        }

        .stButton > button,
        .stFormSubmitButton > button {
            background: linear-gradient(135deg, var(--accent), var(--accent-dark));
            color: white;
            border: none;
            border-radius: 999px;
            padding: 0.6rem 1rem;
            font-weight: 700;
        }

        .stTextInput input,
        .stTextArea textarea {
            background: rgba(255,255,255,0.7);
        }

        @media (max-width: 900px) {
            .hero-grid {
                grid-template-columns: 1fr;
            }
        }

        a {
            color: #9f4020 !important;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _initialize_state() -> None:
    if "ui_messages" not in st.session_state:
        st.session_state.ui_messages = [
            {
                "role": "assistant",
                "content": "Ask me to find, upload, tag, or delete a Drive file. Add custom upload tags like me, family, or my cat zinzi to make future searches more precise.",
            }
        ]
    if "conversation_history" not in st.session_state:
        st.session_state.conversation_history = []
    if "last_uploaded_signature" not in st.session_state:
        st.session_state.last_uploaded_signature = None


def _normalize_path_input(raw_value: str) -> Path | None:
    candidate = raw_value.strip().strip('"').strip("'")
    if not candidate:
        return None
    path = Path(candidate).expanduser()
    return path if path.exists() and path.is_file() else None


def _parse_custom_tags(raw_tags: str) -> list[str]:
    return [
        tag.strip()
        for tag in re.split(r"[,\n;]+", raw_tags)
        if tag.strip()
    ]


def _create_media_card(file_entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "drive_file_id": file_entry.get("drive_file_id") or file_entry.get("file_id", ""),
        "title": file_entry.get("filename", "Untitled"),
        "description": file_entry.get("description", ""),
        "tags": file_entry.get("tags") or [],
        "drive_link": file_entry.get("drive_link", ""),
        "file_type": file_entry.get("file_type", ""),
        "preview_image_url": file_entry.get("preview_image_url"),
    }


@st.cache_data(show_spinner=False, ttl=600)
def _load_drive_image_bytes(drive_file_id: str) -> bytes | None:
    if not drive_file_id:
        return None
    try:
        return drive_service.download_file_bytes(drive_file_id)
    except Exception:
        return None


def _render_preview_image(item: dict[str, Any]) -> None:
    file_type = str(item.get("file_type", "") or "")
    if not file_type.startswith("image/"):
        return

    drive_file_id = str(item.get("drive_file_id", "") or "")
    image_bytes = _load_drive_image_bytes(drive_file_id)
    if image_bytes:
        st.image(image_bytes, use_container_width=True)
        return

    preview_url = item.get("preview_image_url")
    if preview_url:
        st.image(preview_url, use_container_width=True)


def _is_image_item(item: dict[str, Any]) -> bool:
    return str(item.get("file_type", "") or "").startswith("image/")


def _render_compact_media_item(item: dict[str, Any]) -> None:
    _render_preview_image(item)
    st.caption(item.get("title", "Untitled"))
    drive_link = item.get("drive_link")
    if drive_link:
        st.markdown(f"[Open]({drive_link})")


def _extract_media_from_result(result: dict[str, Any]) -> list[dict[str, Any]]:
    if result.get("status") != "success":
        return []

    if result.get("matches"):
        return [_create_media_card(match) for match in result.get("matches", [])]

    if result.get("files"):
        return [_create_media_card(file_entry) for file_entry in result.get("files", [])]

    if result.get("filename"):
        return [_create_media_card(result)]

    if result.get("deleted_file"):
        return [_create_media_card(result.get("deleted_file", {}))]

    return []


def _append_assistant_message(message: str, media: list[dict[str, Any]] | None = None) -> None:
    st.session_state.ui_messages.append(
        {"role": "assistant", "content": message, "media": media or []}
    )
    st.session_state.conversation_history.append(
        {"role": "assistant", "content": message}
    )


def _extract_recent_tool_results(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    collecting = False

    for message in reversed(history):
        role = message.get("role")

        if role == "assistant" and collecting:
            break

        if role == "tool":
            collecting = True
            raw_content = message.get("content", "")
            try:
                parsed = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
            except json.JSONDecodeError:
                continue

            if isinstance(parsed, dict):
                return [parsed]
            continue

        if collecting:
            break

        if role != "user":
            continue

        parts = message.get("parts", [])
        legacy_results: list[dict[str, Any]] = []
        for part in parts:
            function_response = part.get("functionResponse")
            if not function_response:
                continue
            result = function_response.get("response", {}).get("result")
            if isinstance(result, dict):
                legacy_results.append(result)

        if legacy_results:
            return legacy_results[-1:]

    return []


def _render_media_items(items: list[dict[str, Any]]) -> None:
    if not items:
        return

    if all(_is_image_item(item) for item in items):
        column_count = min(5, max(1, len(items)))
        for start_index in range(0, len(items), column_count):
            row_items = items[start_index:start_index + column_count]
            columns = st.columns(column_count)
            for column, item in zip(columns, row_items):
                with column:
                    _render_compact_media_item(item)
        return

    columns = st.columns(2)
    for index, item in enumerate(items):
        with columns[index % 2]:
            with st.container(border=True):
                _render_preview_image(item)
                st.markdown(f"**{item.get('title', 'Untitled')}**")
                description = item.get("description")
                if description:
                    st.caption(description)
                tags = item.get("tags") or []
                if tags:
                    tag_markup = " ".join(
                        f"<span class='file-chip'>{tag}</span>" for tag in tags
                    )
                    st.markdown(tag_markup, unsafe_allow_html=True)
                drive_link = item.get("drive_link")
                if drive_link:
                    st.markdown(f"[Open in Google Drive]({drive_link})")


def _render_chat_message(message: dict[str, Any]) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        _render_media_items(message.get("media", []))


def _format_upload_result(result: dict[str, Any]) -> str:
    if result.get("status") == "error":
        return f"Upload failed: {result.get('error', 'Unknown error')}"

    drive_link = result.get("drive_link", "")
    tags = result.get("tags", [])
    tag_text = ", ".join(tags) if tags else "No tags"
    link_text = f"[Open in Google Drive]({drive_link})" if drive_link else "Drive link unavailable"
    return (
        f"Uploaded **{result.get('filename', 'file')}** successfully.\n\n"
        f"{result.get('description', '')}\n\n"
        f"Tags on this file: {tag_text}\n\n{link_text}"
    )


def _save_uploaded_file(uploaded_file: Any) -> str:
    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        return temp_file.name


def _handle_chat_uploads(uploaded_files: list[Any], tag_text: str) -> None:
    extra_tags = _parse_custom_tags(tag_text)
    signature = ";".join(
        f"{uploaded_file.name}:{uploaded_file.size}" for uploaded_file in uploaded_files
    ) + f":{'|'.join(extra_tags)}"
    if signature == st.session_state.last_uploaded_signature:
        return

    summary = f"Upload {len(uploaded_files)} file(s): {', '.join(uploaded_file.name for uploaded_file in uploaded_files)}"
    if extra_tags:
        summary += f" with tags: {', '.join(extra_tags)}"

    st.session_state.ui_messages.append({"role": "user", "content": summary})
    st.session_state.conversation_history.append({"role": "user", "content": summary})

    results: list[dict[str, Any]] = []
    with st.spinner("Uploading, tagging, and indexing file..."):
        for uploaded_file in uploaded_files:
            temp_path = _save_uploaded_file(uploaded_file)
            try:
                result = execute_tool(
                    "upload_and_tag_file",
                    {"file_path": temp_path, "extra_tags": extra_tags},
                )
                results.append(result)
            finally:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass

    if len(results) == 1:
        assistant_reply = _format_upload_result(results[0])
    else:
        uploaded_count = sum(1 for result in results if result.get("status") == "success")
        assistant_reply = f"Uploaded {uploaded_count} of {len(results)} file(s)."

    media_items: list[dict[str, Any]] = []
    for result in results:
        media_items.extend(_extract_media_from_result(result))

    _append_assistant_message(assistant_reply, media=media_items)
    st.session_state.last_uploaded_signature = signature
    st.rerun()


def _format_reset_result(result: dict[str, Any]) -> str:
    if result.get("status") == "error":
        return f"Metadata reset failed: {result.get('error', 'Unknown error')}"
    return (
        f"Indexed metadata cleared successfully. Removed {result.get('deleted_rows', 0)} row(s) from Supabase. "
        "Google Drive files were not deleted."
    )


def _render_sidebar() -> None:
    st.sidebar.title("Your Files")
    files_result = execute_tool("list_all_files", {})
    if files_result.get("status") == "error":
        st.sidebar.error(files_result.get("error", "Could not load files."))
    else:
        files = files_result.get("files", [])
        if not files:
            st.sidebar.caption("No indexed files yet.")
        else:
            for item in files:
                link = item.get("drive_link") or ""
                filename = item.get("filename", "Untitled")
                _render_preview_image(item)
                if link:
                    st.sidebar.markdown(f"[{filename}]({link})")
                else:
                    st.sidebar.write(filename)

                description = item.get("description") or "No description available."
                st.sidebar.caption(description)
                tags = item.get("tags") or []
                if tags:
                    tags_markup = " ".join(
                        f"<span class='file-chip'>{tag}</span>" for tag in tags
                    )
                    st.sidebar.markdown(tags_markup, unsafe_allow_html=True)
                st.sidebar.divider()

    with st.sidebar.expander("Maintenance"):
        st.caption("Clears only indexed metadata. Google Drive files stay untouched.")
        if st.button("Clear indexed metadata", type="secondary", use_container_width=True):
            result = execute_tool("reset_indexed_data", {})
            _load_drive_image_bytes.clear()
            st.session_state.last_uploaded_signature = None
            st.session_state.ui_messages.append(
                {"role": "assistant", "content": _format_reset_result(result), "media": []}
            )
            st.rerun()


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    _apply_styles()
    _initialize_state()

    st.markdown(
        """
        <div class='hero-grid'>
            <div class='hero-card'>
                <span class='hero-kicker'>Personal Drive Search</span>
                <h1>Google Drive AI Chatbot</h1>
                <p>Upload images and documents, mix AI-generated tags with your own custom labels, and ask for them later in plain language.</p>
                <span class='prompt-chip'>"show me my cat zinzi photo"</span>
                <span class='prompt-chip'>"find any selfie of me"</span>
                <span class='prompt-chip'>"add tags to my passport scan"</span>
            </div>
            <div class='info-card'>
                <h3>Better Results</h3>
                <p class='small-note'>Use custom tags during upload for names, relationships, events, and places. Example: <strong>me, my cat zinzi, family trip</strong>.</p>
                <p class='small-note'>The assistant runs on Kilo and shows image preview cards directly in the conversation when it finds matching photos.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_sidebar()

    for message in st.session_state.ui_messages:
        _render_chat_message(message)

    prompt_value = st.chat_input(
        "Ask about your Drive or attach files",
        accept_file="multiple",
        file_type=UPLOAD_TYPES,
    )
    if not prompt_value:
        return

    if isinstance(prompt_value, str):
        prompt = prompt_value
        uploaded_files: list[Any] = []
    else:
        prompt = str(getattr(prompt_value, "text", "") or "")
        uploaded_files = list(getattr(prompt_value, "files", []) or [])

    if uploaded_files:
        _handle_chat_uploads(uploaded_files, prompt)
        return

    if not prompt.strip():
        return

    st.session_state.ui_messages.append({"role": "user", "content": prompt})
    st.session_state.conversation_history.append({"role": "user", "content": prompt})

    manual_path = _normalize_path_input(prompt)
    if manual_path is not None:
        with st.spinner("Uploading file from local path..."):
            result = execute_tool("upload_and_tag_file", {"file_path": str(manual_path)})
        assistant_reply = _format_upload_result(result)
        _append_assistant_message(assistant_reply, media=_extract_media_from_result(result))
        st.rerun()

    with st.spinner("Thinking..."):
        assistant_reply, updated_history = chat(
            prompt,
            st.session_state.conversation_history[:-1],
        )

    st.session_state.conversation_history = updated_history
    tool_results = _extract_recent_tool_results(updated_history)
    media_items: list[dict[str, Any]] = []
    for result in tool_results:
        media_items.extend(_extract_media_from_result(result))

    st.session_state.ui_messages.append(
        {"role": "assistant", "content": assistant_reply, "media": media_items}
    )
    st.rerun()
