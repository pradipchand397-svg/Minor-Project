from __future__ import annotations

import logging
import os

import requests

logger = logging.getLogger(__name__)

TRANSLATE_API_URL = "https://translation.googleapis.com/language/translate/v2"

#: Default source/target languages. Nepali's ISO 639-1 code is "ne".
DEFAULT_SOURCE_LANGUAGE = "ne"
DEFAULT_TARGET_LANGUAGE = "en"


class TranslationError(RuntimeError):
    """Raised when translation fails (missing key, network error, API error)."""


def get_api_key(explicit_key: str | None = None) -> str:
    """Resolve the Google Translate API key from an argument or environment variable.

    Args:
        explicit_key: An API key passed directly by the caller. Takes
            priority over the environment variable if provided.

    Returns:
        The resolved API key.

    Raises:
        TranslationError: If no key is available from either source.
    """
    api_key = explicit_key or os.environ.get("GOOGLE_TRANSLATE_API_KEY")
    if not api_key:
        raise TranslationError(
            "No Google Translate API key found. Set the GOOGLE_TRANSLATE_API_KEY "
            "environment variable, or pass api_key explicitly."
        )
    return api_key


def translate_text(
    text: str,
    target_language: str = DEFAULT_TARGET_LANGUAGE,
    source_language: str = DEFAULT_SOURCE_LANGUAGE,
    api_key: str | None = None,
    timeout: float = 10.0,
) -> str:
    """Translate text using the Google Cloud Translation API.

    Args:
        text: The text to translate (e.g. Nepali text from the OCR model).
        target_language: ISO 639-1 code of the language to translate into.
        source_language: ISO 639-1 code of the source language.
        api_key: Explicit API key. Falls back to the
            ``GOOGLE_TRANSLATE_API_KEY`` environment variable if omitted.
        timeout: Request timeout in seconds.

    Returns:
        The translated text.

    Raises:
        TranslationError: If the API key is missing, the request fails
            (network error, timeout), or the API returns an error
            response.
    """
    if not text or not text.strip():
        return ""

    resolved_key = get_api_key(api_key)

    try:
        response = requests.post(
            TRANSLATE_API_URL,
            params={"key": resolved_key},
            json={
                "q": text,
                "source": source_language,
                "target": target_language,
                "format": "text",
            },
            timeout=timeout,
        )
    except requests.exceptions.RequestException as exc:
        raise TranslationError(f"Could not reach Google Translate API: {exc}") from exc

    if response.status_code != 200:
        try:
            error_detail = response.json().get("error", {}).get("message", response.text)
        except ValueError:
            error_detail = response.text
        raise TranslationError(f"Google Translate API error ({response.status_code}): {error_detail}")

    try:
        data = response.json()
        return data["data"]["translations"][0]["translatedText"]
    except (KeyError, IndexError, ValueError) as exc:
        raise TranslationError(f"Unexpected response format from Google Translate API: {exc}") from exc
