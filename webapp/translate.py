from __future__ import annotations

import logging
import os

import requests

logger = logging.getLogger(__name__)

GOOGLE_TRANSLATE_API_URL = "https://translation.googleapis.com/language/translate/v2"
DEFAULT_LIBRETRANSLATE_URL = "https://libretranslate.com/translate"
FALLBACK_LIBRETRANSLATE_URLS = [
    "https://translate.argosopentech.com/translate",
    "https://libretranslate.de/translate",
]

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


def _translate_with_google(
    text: str,
    target_language: str,
    source_language: str,
    api_key: str,
    timeout: float,
) -> str:
    """Translate text using Google Cloud Translation API v2."""
    try:
        response = requests.post(
            GOOGLE_TRANSLATE_API_URL,
            params={"key": api_key},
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


def _translate_with_libretranslate(
    text: str,
    target_language: str,
    source_language: str,
    timeout: float,
) -> str:
    """Translate text using LibreTranslate as a fallback provider."""
    configured_url = os.environ.get("LIBRETRANSLATE_URL")
    urls_to_try = [configured_url] if configured_url else [DEFAULT_LIBRETRANSLATE_URL, *FALLBACK_LIBRETRANSLATE_URLS]
    api_key = os.environ.get("LIBRETRANSLATE_API_KEY")
    errors: list[str] = []

    for url in urls_to_try:
        payload = {
            "q": text,
            "source": source_language,
            "target": target_language,
            "format": "text",
        }
        if api_key:
            payload["api_key"] = api_key

        try:
            response = requests.post(url, json=payload, timeout=timeout)
        except requests.exceptions.RequestException as exc:
            errors.append(f"{url}: network error: {exc}")
            continue

        if response.status_code != 200:
            try:
                error_detail = response.json().get("error", response.text)
            except ValueError:
                error_detail = response.text
            errors.append(f"{url}: API error ({response.status_code}): {error_detail}")
            continue

        try:
            data = response.json()
            translated = data.get("translatedText")
            if not translated:
                raise KeyError("translatedText missing")
            return translated
        except (KeyError, ValueError) as exc:
            errors.append(f"{url}: bad response format: {exc}")

    raise TranslationError("All LibreTranslate endpoints failed: " + " | ".join(errors))


def translate_text(
    text: str,
    target_language: str = DEFAULT_TARGET_LANGUAGE,
    source_language: str = DEFAULT_SOURCE_LANGUAGE,
    api_key: str | None = None,
    timeout: float = 10.0,
) -> str:
    """Translate text using Google first, then LibreTranslate fallback.

    Args:
        text: The text to translate (e.g. Nepali text from the OCR model).
        target_language: ISO 639-1 code of the language to translate into.
        source_language: ISO 639-1 code of the source language.
        api_key: Explicit Google API key. Falls back to the
            ``GOOGLE_TRANSLATE_API_KEY`` environment variable if omitted.
        timeout: Request timeout in seconds.

    Returns:
        The translated text.

    Raises:
        TranslationError: If both translation providers fail.
    """
    if not text or not text.strip():
        return ""

    google_key = api_key or os.environ.get("GOOGLE_TRANSLATE_API_KEY")
    google_error: TranslationError | None = None

    if google_key:
        try:
            return _translate_with_google(
                text=text,
                target_language=target_language,
                source_language=source_language,
                api_key=google_key,
                timeout=timeout,
            )
        except TranslationError as exc:
            google_error = exc
            logger.warning("Google translation failed, trying LibreTranslate fallback: %s", exc)

    try:
        return _translate_with_libretranslate(
            text=text,
            target_language=target_language,
            source_language=source_language,
            timeout=timeout,
        )
    except TranslationError as libre_error:
        if google_error is not None:
            raise TranslationError(
                f"Google failed: {google_error}; LibreTranslate failed: {libre_error}"
            ) from libre_error
        raise TranslationError(
            "No Google Translate API key found and LibreTranslate fallback failed: "
            f"{libre_error}. Set GOOGLE_TRANSLATE_API_KEY for reliable translation."
        ) from libre_error
