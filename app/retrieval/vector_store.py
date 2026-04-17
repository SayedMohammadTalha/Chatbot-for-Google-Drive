import json
import re
from pathlib import Path
from typing import Any

from app.config import CHROMA_COLLECTION, CHROMA_DIR, CLIP_MODEL_NAME
from PIL import Image

try:
    import chromadb
except ImportError as exc:
    chromadb = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError as exc:
    SentenceTransformer = Any
    _IMPORT_ERROR = _IMPORT_ERROR or exc

COLLECTION_NAME = CHROMA_COLLECTION

_client: Any = None
_collection: Any = None
_model: SentenceTransformer | None = None

IMAGE_QUERY_TERMS = {
    "image",
    "images",
    "photo",
    "photos",
    "picture",
    "pictures",
    "pic",
    "pics",
    "selfie",
    "portrait",
    "screenshot",
    "wallpaper",
}
NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def _get_client() -> Any:
    global _client
    _ensure_available()
    if _client is None:
        _client = chromadb.PersistentClient(path=str(Path(CHROMA_DIR).resolve()))
    return _client


def _get_collection() -> Any:
    global _collection
    if _collection is None:
        _collection = _get_client().get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def _get_model() -> SentenceTransformer:
    global _model
    _ensure_available()
    if _model is None:
        _model = SentenceTransformer(CLIP_MODEL_NAME)
    return _model


def _ensure_available() -> None:
    if _IMPORT_ERROR is not None or chromadb is None:
        raise RuntimeError(
            "Local vector search dependencies are not installed yet. "
            "Install chromadb and sentence-transformers in the project venv to enable the smarter retrieval pipeline."
        )


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _is_image_type(file_type: str) -> bool:
    return str(file_type or "").startswith("image/")


def _wants_images(query: str) -> bool:
    tokens = set(_tokenize(query))
    return any(term in tokens for term in IMAGE_QUERY_TERMS)


def infer_requested_count(query: str, default: int = 3) -> int:
    lowered = (query or "").lower()
    digit_match = re.search(r"\b(\d{1,2})\b", lowered)
    if digit_match:
        value = int(digit_match.group(1))
        return max(1, min(value, 12))

    tokens = _tokenize(lowered)
    for token in tokens:
        if token in NUMBER_WORDS:
            return NUMBER_WORDS[token]
    return default


def _build_search_text(
    filename: str,
    file_type: str,
    description: str,
    tags: list[str],
) -> str:
    parts = [filename, description, " ".join(tags)]
    if _is_image_type(file_type):
        parts.append("image photo picture")
    else:
        parts.append("document file")
    return " ".join(part for part in parts if part).strip()


def _encode_text(text: str) -> list[float]:
    model = _get_model()
    vector = model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
    return vector.tolist()


def _encode_image(image_path: str) -> list[float]:
    model = _get_model()
    with Image.open(image_path) as image:
        rgb_image = image.convert("RGB")
        vector = model.encode([rgb_image], normalize_embeddings=True, convert_to_numpy=True)[0]
    return vector.tolist()


def _serialize_tags(tags: list[str]) -> str:
    return json.dumps(tags, ensure_ascii=True)


def _deserialize_tags(raw_tags: Any) -> list[str]:
    if isinstance(raw_tags, list):
        return [str(tag).strip() for tag in raw_tags if str(tag).strip()]
    if not isinstance(raw_tags, str) or not raw_tags.strip():
        return []
    try:
        parsed = json.loads(raw_tags)
    except json.JSONDecodeError:
        return [part.strip() for part in raw_tags.split(",") if part.strip()]
    if isinstance(parsed, list):
        return [str(tag).strip() for tag in parsed if str(tag).strip()]
    return []


def _metadata_to_entry(metadata: dict[str, Any], distance: float | None = None) -> dict[str, Any]:
    entry = {
        "drive_file_id": metadata.get("drive_file_id", ""),
        "filename": metadata.get("filename", "Untitled"),
        "file_type": metadata.get("file_type", ""),
        "description": metadata.get("description", ""),
        "tags": _deserialize_tags(metadata.get("tags", "")),
        "drive_link": metadata.get("drive_link", ""),
    }
    if distance is not None:
        entry["distance"] = float(distance)
    return entry


def _rerank_results(query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    query_tokens = set(_tokenize(query))
    wants_images = _wants_images(query)

    ranked: list[tuple[float, dict[str, Any]]] = []
    for candidate in candidates:
        filename = str(candidate.get("filename", ""))
        description = str(candidate.get("description", ""))
        tags = candidate.get("tags") or []
        file_type = str(candidate.get("file_type", ""))
        distance = float(candidate.get("distance", 1.0))

        search_text = _build_search_text(filename, file_type, description, tags).lower()
        text_tokens = set(_tokenize(search_text))
        overlap = len(query_tokens & text_tokens)
        overlap_score = overlap / max(len(query_tokens), 1)
        semantic_score = max(0.0, 1.0 - (distance / 2.0))
        exact_phrase_bonus = 0.2 if query.strip().lower() in search_text else 0.0
        filename_bonus = 0.15 if any(token in filename.lower() for token in query_tokens if len(token) > 2) else 0.0
        image_bonus = 0.2 if wants_images and _is_image_type(file_type) else 0.0
        image_penalty = -0.35 if wants_images and not _is_image_type(file_type) else 0.0
        score = semantic_score + overlap_score + exact_phrase_bonus + filename_bonus + image_bonus + image_penalty
        ranked.append((score, candidate))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [candidate for _, candidate in ranked]


def ensure_seeded(records: list[dict[str, Any]]) -> None:
    collection = _get_collection()
    if collection.count() > 0 or not records:
        return

    ids: list[str] = []
    embeddings: list[list[float]] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for record in records:
        drive_file_id = str(record.get("drive_file_id", "")).strip()
        if not drive_file_id:
            continue
        filename = str(record.get("filename", "")).strip()
        file_type = str(record.get("file_type", "")).strip()
        description = str(record.get("description", "")).strip()
        tags = _deserialize_tags(record.get("tags", []))
        drive_link = str(record.get("drive_link", "")).strip()
        search_text = _build_search_text(filename, file_type, description, tags)

        ids.append(drive_file_id)
        embeddings.append(_encode_text(search_text))
        documents.append(search_text)
        metadatas.append(
            {
                "drive_file_id": drive_file_id,
                "filename": filename,
                "file_type": file_type,
                "description": description,
                "tags": _serialize_tags(tags),
                "drive_link": drive_link,
            }
        )

    if ids:
        collection.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)


def index_file(
    drive_file_id: str,
    filename: str,
    file_type: str,
    description: str,
    tags: list[str],
    drive_link: str,
    local_path: str | None = None,
) -> None:
    search_text = _build_search_text(filename, file_type, description, tags)
    if _is_image_type(file_type) and local_path and Path(local_path).exists():
        embedding = _encode_image(local_path)
    else:
        embedding = _encode_text(search_text)

    _get_collection().upsert(
        ids=[drive_file_id],
        embeddings=[embedding],
        documents=[search_text],
        metadatas=[
            {
                "drive_file_id": drive_file_id,
                "filename": filename,
                "file_type": file_type,
                "description": description,
                "tags": _serialize_tags(tags),
                "drive_link": drive_link,
            }
        ],
    )


def update_tags(
    drive_file_id: str,
    filename: str,
    file_type: str,
    description: str,
    tags: list[str],
    drive_link: str,
) -> None:
    search_text = _build_search_text(filename, file_type, description, tags)
    _get_collection().upsert(
        ids=[drive_file_id],
        embeddings=[_encode_text(search_text)],
        documents=[search_text],
        metadatas=[
            {
                "drive_file_id": drive_file_id,
                "filename": filename,
                "file_type": file_type,
                "description": description,
                "tags": _serialize_tags(tags),
                "drive_link": drive_link,
            }
        ],
    )


def delete_file(drive_file_id: str) -> None:
    _get_collection().delete(ids=[drive_file_id])


def clear_index() -> None:
    global _collection
    client = _get_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    _collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def search_files(query: str, match_count: int = 5) -> list[dict[str, Any]]:
    if _get_collection().count() == 0:
        return []

    wants_images = _wants_images(query)
    candidate_count = max(match_count * 4, 12)
    response = _get_collection().query(
        query_embeddings=[_encode_text(query)],
        n_results=candidate_count,
        include=["metadatas", "distances"],
    )

    metadatas = response.get("metadatas", [[]])[0] or []
    distances = response.get("distances", [[]])[0] or []
    candidates = [
        _metadata_to_entry(metadata, distance)
        for metadata, distance in zip(metadatas, distances)
        if isinstance(metadata, dict)
    ]
    ranked = _rerank_results(query, candidates)

    if wants_images:
        ranked = [candidate for candidate in ranked if _is_image_type(candidate.get("file_type", ""))]

    return ranked[:match_count]
