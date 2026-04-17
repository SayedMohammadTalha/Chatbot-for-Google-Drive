from typing import Any

import requests

from app.config import DEFAULT_KILO_MODEL, KILO_CHAT_COMPLETIONS_URL, get_required_env


def get_kilo_api_key() -> str:
    return get_required_env("KILO_API_KEY")


def _raise_for_status_with_details(response: requests.Response, operation: str) -> None:
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        detail = response.text.strip()
        raise RuntimeError(
            f"{operation} failed with status {response.status_code}: {detail}"
        ) from exc


def kilo_chat_completion(
    messages: list[dict[str, Any]],
    model: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.4,
    max_tokens: int = 1024,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model or DEFAULT_KILO_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    response = requests.post(
        KILO_CHAT_COMPLETIONS_URL,
        headers={
            "Authorization": f"Bearer {get_kilo_api_key()}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=90,
    )
    _raise_for_status_with_details(response, "Kilo chat request")
    response_payload = response.json()
    choices = response_payload.get("choices", [])
    if not choices:
        raise ValueError(f"Kilo response did not include any choices: {response_payload}")

    message = choices[0].get("message")
    if not message:
        raise ValueError(f"Kilo response did not include a message: {response_payload}")
    return message
