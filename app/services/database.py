from typing import Any

from app.config import get_required_env
from supabase import Client, create_client

_supabase_client: Client | None = None


def _format_supabase_error(exc: Exception) -> str:
    message = str(exc)

    if "PGRST205" in message and "public.files" in message:
        return (
            "The Supabase table public.files does not exist yet. "
            "Create the table and search_files RPC first, then reload the app. "
            "You can use the SQL in supabase_setup.sql in this project."
        )

    if "search_files" in message and ("PGRST202" in message or "Could not find the function" in message):
        return (
            "The Supabase RPC function search_files does not exist yet. "
            "Create it first using the SQL in supabase_setup.sql, then reload the app."
        )

    return message


def _get_supabase_client() -> Client:
    global _supabase_client
    if _supabase_client is not None:
        return _supabase_client

    supabase_url = get_required_env("SUPABASE_URL")
    supabase_key = get_required_env("SUPABASE_KEY")

    _supabase_client = create_client(supabase_url, supabase_key)
    return _supabase_client


def insert_file(
    drive_file_id: str,
    filename: str,
    file_type: str,
    description: str,
    tags: list[str],
    embedding: list[float],
    drive_link: str,
) -> dict[str, Any]:
    try:
        payload = {
            "drive_file_id": drive_file_id,
            "filename": filename,
            "file_type": file_type,
            "description": description,
            "tags": tags,
            "embedding": embedding,
            "drive_link": drive_link,
        }
        response = _get_supabase_client().table("files").insert(payload).execute()
        return response.data[0] if response.data else payload
    except Exception as exc:
        raise RuntimeError(f"Failed to insert file into Supabase: {_format_supabase_error(exc)}") from exc


def search_files(
    query_embedding: list[float],
    match_threshold: float = 0.5,
    match_count: int = 5,
) -> list[dict[str, Any]]:
    try:
        response = (
            _get_supabase_client()
            .rpc(
                "search_files",
                {
                    "query_embedding": query_embedding,
                    "match_threshold": match_threshold,
                    "match_count": match_count,
                },
            )
            .execute()
        )
        return response.data or []
    except Exception as exc:
        raise RuntimeError(f"Failed to search files in Supabase: {_format_supabase_error(exc)}") from exc


def delete_file_record(drive_file_id: str) -> dict[str, Any]:
    try:
        response = (
            _get_supabase_client()
            .table("files")
            .delete()
            .eq("drive_file_id", drive_file_id)
            .execute()
        )
        return {"deleted": True, "data": response.data or []}
    except Exception as exc:
        raise RuntimeError(f"Failed to delete file record from Supabase: {_format_supabase_error(exc)}") from exc


def get_all_files() -> list[dict[str, Any]]:
    try:
        response = (
            _get_supabase_client()
            .table("files")
            .select("id, drive_file_id, filename, file_type, description, tags, drive_link")
            .order("created_at", desc=True)
            .execute()
        )
        return response.data or []
    except Exception as exc:
        raise RuntimeError(f"Failed to fetch files from Supabase: {_format_supabase_error(exc)}") from exc


def update_tags(drive_file_id: str, new_tags: list[str]) -> dict[str, Any]:
    try:
        response = (
            _get_supabase_client()
            .table("files")
            .update({"tags": new_tags})
            .eq("drive_file_id", drive_file_id)
            .execute()
        )
        return response.data[0] if response.data else {"drive_file_id": drive_file_id, "tags": new_tags}
    except Exception as exc:
        raise RuntimeError(f"Failed to update tags in Supabase: {_format_supabase_error(exc)}") from exc


def clear_all_file_records() -> dict[str, Any]:
    try:
        response = _get_supabase_client().table("files").delete().neq("id", 0).execute()
        return {"deleted": True, "data": response.data or []}
    except Exception as exc:
        raise RuntimeError(f"Failed to clear file records from Supabase: {_format_supabase_error(exc)}") from exc
