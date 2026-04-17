import base64
import json
import mimetypes
import re
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
from PyPDF2 import PdfReader

from app.services.kilo_client import kilo_chat_completion

SUPPORTED_TEXT_SUFFIXES = {
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".py",
    ".log",
    ".yaml",
    ".yml",
}
MAX_IMAGE_EDGE = 1280
MAX_IMAGE_PAYLOAD_BYTES = 550_000
JPEG_QUALITIES = (82, 72, 62, 52, 42, 32)


def _clean_tags(tags: list[Any]) -> list[str]:
    cleaned_tags: list[str] = []
    seen: set[str] = set()
    for tag in tags:
        value = str(tag).strip()
        lowered = value.lower()
        if value and lowered not in seen:
            seen.add(lowered)
            cleaned_tags.append(value)
    return cleaned_tags[:10]


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            raise ValueError("Model response did not include valid JSON.")
        return json.loads(match.group(0))


def _extract_pdf_text(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    pages: list[str] = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
        if sum(len(chunk) for chunk in pages) >= 2000:
            break
    return "\n".join(pages)[:2000]


def _extract_text_preview(file_path: Path) -> str:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as file_handle:
        return file_handle.read(2000)


def _is_image(mime_type: str, file_path: Path) -> bool:
    detected_mime_type, _ = mimetypes.guess_type(file_path.name)
    return (mime_type or detected_mime_type or "").startswith("image/")


def _is_text_document(mime_type: str, file_path: Path) -> bool:
    return mime_type == "application/pdf" or mime_type.startswith("text/") or file_path.suffix.lower() in SUPPORTED_TEXT_SUFFIXES


def _build_text_prompt(filename: str, extracted_text: str) -> str:
    return (
        "Analyze this document excerpt and return JSON only with the exact shape "
        '{"description": "...", "tags": ["..."]}. '
        "The description must be 1-2 sentences. The tags array must contain 5-10 concise, relevant keywords. "
        f"Filename: {filename}\n\nDocument excerpt:\n{extracted_text}"
    )


def _build_image_data_url(file_path: Path, mime_type: str) -> str:
    resolved_mime_type = mime_type or mimetypes.guess_type(file_path.name)[0] or "image/png"
    image_bytes = file_path.read_bytes()
    if len(image_bytes) <= MAX_IMAGE_PAYLOAD_BYTES:
        encoded_image = base64.b64encode(image_bytes).decode("utf-8")
        return f"data:{resolved_mime_type};base64,{encoded_image}"

    with Image.open(file_path) as image:
        processed_image = ImageOps.exif_transpose(image).convert("RGB")
        if max(processed_image.size) > MAX_IMAGE_EDGE:
            processed_image.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE))

        for quality in JPEG_QUALITIES:
            buffer = BytesIO()
            processed_image.save(buffer, format="JPEG", optimize=True, quality=quality)
            compressed_bytes = buffer.getvalue()
            if len(compressed_bytes) <= MAX_IMAGE_PAYLOAD_BYTES:
                encoded_image = base64.b64encode(compressed_bytes).decode("utf-8")
                return f"data:image/jpeg;base64,{encoded_image}"

        buffer = BytesIO()
        processed_image.thumbnail((768, 768))
        processed_image.save(buffer, format="JPEG", optimize=True, quality=28)
        encoded_image = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{encoded_image}"


def _call_kilo(content: str | list[dict[str, Any]]) -> str:
    assistant_message = kilo_chat_completion(
        messages=[
            {
                "role": "system",
                "content": (
                    "You analyze files and return JSON only. "
                    'Return the exact shape {"description": "...", "tags": ["..."]}. '
                    "The description must be 1-2 sentences. The tags array must contain 5-10 concise, relevant keywords."
                ),
            },
            {
                "role": "user",
                "content": content,
            },
        ],
        temperature=0.2,
        max_tokens=500,
    )
    content_text = str(assistant_message.get("content", "")).strip()
    if not content_text:
        raise ValueError("Kilo tagging response did not include text content.")
    return content_text


def generate_tags_and_description(
    file_path: str,
    filename: str,
    mime_type: str,
) -> dict[str, Any]:
    try:
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")

        if _is_image(mime_type, path):
            try:
                raw_text = _call_kilo(
                    [
                        {
                            "type": "text",
                            "text": (
                                "Analyze this image and return JSON only with the exact shape "
                                '{"description": "...", "tags": ["..."]}. '
                                "The description must be 1-2 sentences. The tags array must contain 5-10 concise, relevant keywords. "
                                f"Filename: {filename}"
                            )
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": _build_image_data_url(path, mime_type)
                            },
                        },
                    ],
                )
                parsed = _extract_json_object(raw_text)
                return {
                    "description": str(parsed.get("description", filename)).strip() or filename,
                    "tags": _clean_tags(parsed.get("tags", [])),
                }
            except Exception as exc:
                if "413" in str(exc) or "FUNCTION_PAYLOAD_TOO_LARGE" in str(exc):
                    return {"description": filename, "tags": []}
                raise

        if _is_text_document(mime_type, path):
            extracted_text = (
                _extract_pdf_text(path)
                if mime_type == "application/pdf" or path.suffix.lower() == ".pdf"
                else _extract_text_preview(path)
            )
            if not extracted_text.strip():
                return {"description": filename, "tags": []}

            raw_text = _call_kilo(_build_text_prompt(filename, extracted_text))
            parsed = _extract_json_object(raw_text)
            return {
                "description": str(parsed.get("description", filename)).strip() or filename,
                "tags": _clean_tags(parsed.get("tags", [])),
            }

        return {"description": filename, "tags": []}
    except Exception as exc:
        raise RuntimeError(f"Failed to generate tags and description: {exc}") from exc
