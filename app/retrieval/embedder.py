import hashlib
import math

EMBEDDING_DIMENSIONS = 1536


def _normalize_vector(values: list[float]) -> list[float]:
    magnitude = math.sqrt(sum(value * value for value in values))
    if magnitude == 0:
        return values
    return [value / magnitude for value in values]


def _resize_embedding(values: list[float], target_size: int = EMBEDDING_DIMENSIONS) -> list[float]:
    if not values:
        return [0.0] * target_size

    if len(values) == target_size:
        return values

    if len(values) > target_size:
        return values[:target_size]

    repeats = (target_size + len(values) - 1) // len(values)
    resized = (values * repeats)[:target_size]
    return resized


def _hash_embedding(text: str) -> list[float]:
    vector = [0.0] * EMBEDDING_DIMENSIONS
    tokens = [token for token in text.lower().split() if token]
    if not tokens:
        return vector

    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % EMBEDDING_DIMENSIONS
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        weight = 1.0 + (digest[5] / 255.0)
        vector[index] += sign * weight

    return _normalize_vector(vector)


def embed_text(text: str) -> list[float]:
    try:
        normalized_text = (text or "").strip() or "No description available"
        embedding = _hash_embedding(normalized_text)

        if len(embedding) != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"Unexpected embedding length: {len(embedding)}. Expected {EMBEDDING_DIMENSIONS} dimensions."
            )
        return embedding
    except Exception as exc:
        raise RuntimeError(f"Failed to generate embedding: {exc}") from exc
