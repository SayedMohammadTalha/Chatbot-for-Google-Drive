import json
import mimetypes
from pathlib import Path
from typing import Any

from app.retrieval import vector_store
from app.retrieval.embedder import embed_text
from app.services import database, drive_service
from app.services.kilo_client import kilo_chat_completion
from app.tagger import generate_tags_and_description
from app.tools import TOOLS

SYSTEM_PROMPT = (
    "You are a helpful personal assistant that manages the user's Google Drive. "
    "You can upload files (with auto-generated AI tags), search for files using natural language, retrieve files, delete files, and manage tags. "
    "When the user asks for a file, always show the Google Drive link. "
    "When uploading, confirm what tags were generated. "
    "Prefer the search tool over listing everything. Respect the user's requested result count. "
    "If the user asks for images or photos, search specifically for matching images. Be conversational and friendly."
)

MAX_TOOL_ITERATIONS = 5


def _unique_tags(tags: list[str]) -> list[str]:
    deduplicated_tags: list[str] = []
    seen: set[str] = set()
    for tag in tags:
        value = str(tag).strip()
        lowered = value.lower()
        if value and lowered not in seen:
            seen.add(lowered)
            deduplicated_tags.append(value)
    return deduplicated_tags


def _build_drive_preview_url(drive_file_id: str | None, file_type: str | None) -> str | None:
    if not drive_file_id or not file_type or not file_type.startswith("image/"):
        return None
    return f"https://drive.google.com/thumbnail?id={drive_file_id}&sz=w1600"


def _augment_file_entry(file_entry: dict[str, Any]) -> dict[str, Any]:
    normalized_entry = dict(file_entry)
    normalized_entry["preview_image_url"] = _build_drive_preview_url(
        normalized_entry.get("drive_file_id") or normalized_entry.get("file_id"),
        normalized_entry.get("file_type") or normalized_entry.get("mime_type"),
    )
    return normalized_entry


def _normalize_history_message(message: dict[str, Any]) -> list[dict[str, Any]]:
    role = message.get("role", "user")

    if role == "model":
        role = "assistant"

    if role == "tool":
        tool_call_id = message.get("tool_call_id")
        content = message.get("content")
        if tool_call_id and isinstance(content, str):
            tool_message = {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": content,
            }
            if message.get("name"):
                tool_message["name"] = message["name"]
            return [tool_message]
        return []

    if role not in {"assistant", "user"}:
        return []

    if message.get("tool_calls"):
        assistant_message = {
            "role": "assistant",
            "content": message.get("content", "") or "",
            "tool_calls": message.get("tool_calls", []),
        }
        return [assistant_message]

    content = message.get("content")
    if isinstance(content, str):
        return [{"role": role, "content": content}]

    if isinstance(content, list):
        text_parts = [
            item.get("text", "").strip()
            for item in content
            if isinstance(item, dict) and item.get("type") == "text" and item.get("text")
        ]
        if text_parts:
            return [{"role": role, "content": "\n\n".join(text_parts)}]

    if "parts" in message:
        text_parts = [
            part.get("text", "").strip()
            for part in message.get("parts", [])
            if isinstance(part, dict) and part.get("text")
        ]
        if text_parts:
            return [{"role": role, "content": "\n\n".join(text_parts)}]

    return []


def _extract_assistant_text(message: dict[str, Any]) -> str:
    return str(message.get("content", "") or "").strip()


def _coerce_to_int(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return default
    return default


def _coerce_to_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []
    return []


def _normalize_tool_input(tool_name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(tool_input or {})

    if tool_name == "search_and_retrieve_file":
        normalized["query"] = str(normalized.get("query", "")).strip()
        normalized["max_results"] = _coerce_to_int(normalized.get("max_results", 3), 3)
        return normalized

    if tool_name == "upload_and_tag_file":
        normalized["file_path"] = str(normalized.get("file_path", "")).strip()
        normalized["extra_tags"] = _coerce_to_string_list(normalized.get("extra_tags"))
        return normalized

    if tool_name == "delete_file":
        normalized["query"] = str(normalized.get("query", "")).strip()
        return normalized

    if tool_name == "add_tags_to_file":
        normalized["query"] = str(normalized.get("query", "")).strip()
        normalized["new_tags"] = _coerce_to_string_list(normalized.get("new_tags"))
        return normalized

    return normalized


def upload_and_tag_file(file_path: str, extra_tags: list[str] | None = None) -> dict[str, Any]:
    try:
        path = Path(file_path).expanduser()
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")

        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        upload_result = drive_service.upload_file(str(path))
        tagging_result = generate_tags_and_description(str(path), path.name, mime_type)

        merged_tags = _unique_tags((tagging_result.get("tags", []) or []) + (extra_tags or []))
        description = tagging_result.get("description", path.name)
        embedding_input = f"{description} {' '.join(merged_tags)}".strip()
        embedding = embed_text(embedding_input)

        database.insert_file(
            drive_file_id=upload_result["file_id"],
            filename=upload_result["filename"],
            file_type=mime_type,
            description=description,
            tags=merged_tags,
            embedding=embedding,
            drive_link=upload_result["web_view_link"],
        )
        try:
            vector_store.index_file(
                drive_file_id=upload_result["file_id"],
                filename=upload_result["filename"],
                file_type=mime_type,
                description=description,
                tags=merged_tags,
                drive_link=upload_result["web_view_link"],
                local_path=str(path),
            )
        except Exception:
            pass

        return {
            "status": "success",
            "file_id": upload_result["file_id"],
            "drive_file_id": upload_result["file_id"],
            "filename": upload_result["filename"],
            "file_type": mime_type,
            "description": description,
            "tags": merged_tags,
            "drive_link": upload_result["web_view_link"],
            "preview_image_url": _build_drive_preview_url(upload_result["file_id"], mime_type),
        }
    except Exception as exc:
        raise RuntimeError(f"Upload pipeline failed: {exc}") from exc


def search_and_retrieve_file(query: str, max_results: int = 3) -> dict[str, Any]:
    try:
        resolved_max_results = vector_store.infer_requested_count(query, max_results)
        try:
            vector_store.ensure_seeded(database.get_all_files())
            raw_matches = vector_store.search_files(query, match_count=resolved_max_results)
        except Exception:
            query_embedding = embed_text(query)
            raw_matches = database.search_files(query_embedding, match_count=resolved_max_results)

        matches = [_augment_file_entry(match) for match in raw_matches]
        return {
            "status": "success",
            "query": query,
            "matches": matches,
            "count": len(matches),
        }
    except Exception as exc:
        raise RuntimeError(f"Search pipeline failed: {exc}") from exc


def delete_file(query: str) -> dict[str, Any]:
    try:
        search_result = search_and_retrieve_file(query, max_results=1)
        matches = search_result.get("matches", [])
        if not matches:
            return {"status": "not_found", "message": f"No file matched query: {query}"}

        best_match = matches[0]
        drive_file_id = best_match.get("drive_file_id")
        if not drive_file_id:
            raise ValueError("Search result did not include drive_file_id.")

        drive_service.delete_file(drive_file_id)
        database.delete_file_record(drive_file_id)
        try:
            vector_store.delete_file(drive_file_id)
        except Exception:
            pass
        return {
            "status": "success",
            "deleted_file": {
                "drive_file_id": drive_file_id,
                "filename": best_match.get("filename", "Unknown file"),
                "drive_link": best_match.get("drive_link", ""),
            },
        }
    except Exception as exc:
        raise RuntimeError(f"Delete pipeline failed: {exc}") from exc


def list_all_files() -> dict[str, Any]:
    try:
        files = [_augment_file_entry(file_entry) for file_entry in database.get_all_files()]
        return {"status": "success", "files": files, "count": len(files)}
    except Exception as exc:
        raise RuntimeError(f"Failed to list files: {exc}") from exc


def add_tags_to_file(query: str, new_tags: list[str]) -> dict[str, Any]:
    try:
        search_result = search_and_retrieve_file(query, max_results=1)
        matches = search_result.get("matches", [])
        if not matches:
            return {"status": "not_found", "message": f"No file matched query: {query}"}

        best_match = matches[0]
        drive_file_id = best_match.get("drive_file_id")
        if not drive_file_id:
            raise ValueError("Search result did not include drive_file_id.")

        existing_tags = best_match.get("tags") or []
        merged_tags = _unique_tags(existing_tags + new_tags)
        update_result = database.update_tags(drive_file_id, merged_tags)
        try:
            vector_store.update_tags(
                drive_file_id=drive_file_id,
                filename=best_match.get("filename", "Unknown file"),
                file_type=best_match.get("file_type", ""),
                description=best_match.get("description", ""),
                tags=update_result.get("tags", merged_tags),
                drive_link=best_match.get("drive_link", ""),
            )
        except Exception:
            pass
        return {
            "status": "success",
            "drive_file_id": drive_file_id,
            "filename": best_match.get("filename", "Unknown file"),
            "file_type": best_match.get("file_type", ""),
            "tags": update_result.get("tags", merged_tags),
            "drive_link": best_match.get("drive_link", ""),
            "preview_image_url": best_match.get("preview_image_url"),
        }
    except Exception as exc:
        raise RuntimeError(f"Add-tags pipeline failed: {exc}") from exc


def reset_indexed_data() -> dict[str, Any]:
    try:
        database_result = database.clear_all_file_records()
        try:
            vector_store.clear_index()
        except Exception:
            pass
        deleted_rows = len(database_result.get("data", []))
        return {
            "status": "success",
            "deleted_rows": deleted_rows,
            "message": "Indexed metadata was cleared. Google Drive files were not deleted.",
        }
    except Exception as exc:
        raise RuntimeError(f"Reset pipeline failed: {exc}") from exc


def execute_tool(tool_name: str, tool_input: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        tool_input = _normalize_tool_input(tool_name, tool_input or {})
        if tool_name == "upload_and_tag_file":
            return upload_and_tag_file(
                file_path=tool_input["file_path"],
                extra_tags=tool_input.get("extra_tags"),
            )
        if tool_name == "search_and_retrieve_file":
            return search_and_retrieve_file(
                query=tool_input["query"],
                max_results=tool_input.get("max_results", 3),
            )
        if tool_name == "delete_file":
            return delete_file(query=tool_input["query"])
        if tool_name == "list_all_files":
            return list_all_files()
        if tool_name == "add_tags_to_file":
            return add_tags_to_file(
                query=tool_input["query"],
                new_tags=tool_input["new_tags"],
            )
        if tool_name == "reset_indexed_data":
            return reset_indexed_data()
        raise ValueError(f"Unknown tool requested: {tool_name}")
    except Exception as exc:
        return {"status": "error", "error": str(exc), "tool_name": tool_name}


def chat(
    user_message: str,
    conversation_history: list[dict[str, Any]] | None,
) -> tuple[str, list[dict[str, Any]]]:
    try:
        messages: list[dict[str, Any]] = []
        for message in conversation_history or []:
            messages.extend(_normalize_history_message(message))

        messages.append({"role": "user", "content": user_message})

        for _ in range(MAX_TOOL_ITERATIONS):
            assistant_message = kilo_chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    *messages,
                ],
                tools=TOOLS,
                temperature=0.4,
                max_tokens=1200,
            )

            normalized_assistant_message = {
                "role": "assistant",
                "content": assistant_message.get("content", "") or "",
            }
            if assistant_message.get("tool_calls"):
                normalized_assistant_message["tool_calls"] = assistant_message["tool_calls"]
            messages.append(normalized_assistant_message)

            tool_calls = assistant_message.get("tool_calls") or []
            if not tool_calls:
                assistant_reply = _extract_assistant_text(assistant_message)
                if not assistant_reply:
                    assistant_reply = "I could not generate a response."
                return assistant_reply, messages

            for tool_call in tool_calls:
                function = tool_call.get("function", {})
                tool_name = function.get("name")
                raw_arguments = function.get("arguments", "{}")
                tool_args = json.loads(raw_arguments) if raw_arguments else {}
                result = execute_tool(tool_name, tool_args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.get("id", ""),
                        "name": tool_name,
                        "content": json.dumps(result, ensure_ascii=True),
                    }
                )

        fallback_reply = "I could not finish the request because the tool flow exceeded the maximum number of steps."
        return fallback_reply, messages
    except Exception as exc:
        error_message = f"I ran into an error while processing your request: {exc}"
        fallback_history = []
        for message in conversation_history or []:
            fallback_history.extend(_normalize_history_message(message))
        fallback_history.extend(
            [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": error_message},
            ]
        )
        return error_message, fallback_history
