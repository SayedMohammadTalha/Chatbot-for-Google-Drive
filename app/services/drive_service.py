import json
import os
from io import BytesIO
from pathlib import Path
from typing import Any

from app.config import CREDENTIALS_FILE, TOKEN_FILE
from google.auth.transport.requests import Request
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload
from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/drive"]


def _read_credentials_data() -> dict[str, Any]:
    with open(CREDENTIALS_FILE, "r", encoding="utf-8") as file_handle:
        return json.load(file_handle)


def get_auth_mode() -> str:
    try:
        return str(_read_credentials_data().get("type", "unknown"))
    except Exception:
        return "unknown"


def get_drive_service():
    try:
        credentials_data = _read_credentials_data()

        if credentials_data.get("type") == "service_account":
            creds = service_account.Credentials.from_service_account_file(
                str(CREDENTIALS_FILE), scopes=SCOPES
            )
            return build("drive", "v3", credentials=creds)

        creds = None
        if TOKEN_FILE.exists():
            creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(
                    str(CREDENTIALS_FILE), SCOPES
                )
                creds = flow.run_local_server(port=0)
            with open(TOKEN_FILE, "w", encoding="utf-8") as token_handle:
                token_handle.write(creds.to_json())
        return build("drive", "v3", credentials=creds)
    except Exception as exc:
        raise RuntimeError(f"Failed to initialize Google Drive service: {exc}") from exc


def _resolve_folder_id(folder_id: str | None = None) -> str:
    resolved_folder_id = folder_id or os.getenv("DRIVE_FOLDER_ID")
    if not resolved_folder_id:
        raise ValueError("DRIVE_FOLDER_ID is not set in the environment.")
    return resolved_folder_id


def upload_file(file_path: str, folder_id: str | None = None) -> dict[str, Any]:
    try:
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")

        service = get_drive_service()
        metadata = {"name": path.name, "parents": [_resolve_folder_id(folder_id)]}
        media = MediaFileUpload(str(path), resumable=True)
        uploaded_file = (
            service.files()
            .create(body=metadata, media_body=media, fields="id,name,webViewLink")
            .execute()
        )
        return {
            "file_id": uploaded_file["id"],
            "filename": uploaded_file["name"],
            "web_view_link": uploaded_file.get("webViewLink", ""),
        }
    except HttpError as exc:
        message = str(exc)
        if "storageQuotaExceeded" in message and get_auth_mode() == "service_account":
            raise RuntimeError(
                "Google Drive upload failed because the current credentials.json is a service account. "
                "Service accounts cannot upload into a personal My Drive because they do not have storage quota. "
                "Use one of these options: switch credentials.json to an OAuth client and re-authenticate, "
                "or upload into a Shared Drive folder that the service account can access."
            ) from exc
        raise RuntimeError(f"Failed to upload file to Google Drive: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to upload file to Google Drive: {exc}") from exc


def download_file(file_id: str, destination_path: str) -> dict[str, Any]:
    try:
        service = get_drive_service()
        destination = Path(destination_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        request = service.files().get_media(fileId=file_id)
        with open(destination, "wb") as file_handle:
            downloader = MediaIoBaseDownload(file_handle, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()

        return {"file_id": file_id, "destination_path": str(destination)}
    except Exception as exc:
        raise RuntimeError(f"Failed to download file from Google Drive: {exc}") from exc


def download_file_bytes(file_id: str) -> bytes:
    try:
        service = get_drive_service()
        request = service.files().get_media(fileId=file_id)
        buffer = BytesIO()
        downloader = MediaIoBaseDownload(buffer, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buffer.getvalue()
    except Exception as exc:
        raise RuntimeError(f"Failed to download file bytes from Google Drive: {exc}") from exc


def delete_file(file_id: str) -> dict[str, Any]:
    try:
        service = get_drive_service()
        service.files().delete(fileId=file_id).execute()
        return {"deleted": True, "file_id": file_id}
    except Exception as exc:
        raise RuntimeError(f"Failed to delete file from Google Drive: {exc}") from exc


def list_files(folder_id: str | None = None, max_results: int = 20) -> list[dict[str, Any]]:
    try:
        service = get_drive_service()
        query = f"'{_resolve_folder_id(folder_id)}' in parents and trashed = false"
        response = (
            service.files()
            .list(
                q=query,
                pageSize=max_results,
                fields="files(id,name,mimeType,webViewLink)",
                orderBy="createdTime desc",
            )
            .execute()
        )
        files = response.get("files", [])
        return [
            {
                "file_id": item["id"],
                "filename": item["name"],
                "mime_type": item.get("mimeType", ""),
                "web_view_link": item.get("webViewLink", ""),
            }
            for item in files
        ]
    except Exception as exc:
        raise RuntimeError(f"Failed to list Google Drive files: {exc}") from exc


def get_file_metadata(file_id: str) -> dict[str, Any]:
    try:
        service = get_drive_service()
        file_metadata = (
            service.files()
            .get(fileId=file_id, fields="id,name,mimeType,webViewLink")
            .execute()
        )
        return {
            "file_id": file_metadata["id"],
            "name": file_metadata["name"],
            "mimeType": file_metadata.get("mimeType", ""),
            "webViewLink": file_metadata.get("webViewLink", ""),
        }
    except Exception as exc:
        raise RuntimeError(f"Failed to retrieve Google Drive metadata: {exc}") from exc
