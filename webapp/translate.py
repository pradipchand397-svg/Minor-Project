"""
translate.py
============

Thin wrapper around the LibreTranslate API for translating recognized
Nepali text into English (or any other supported target language).

LibreTranslate is open-source and can be used two ways:

1. **A public instance** (e.g. https://libretranslate.com/translate).
   The main hosted instance generally requires an API key you can
   obtain from https://portal.libretranslate.com. Some community
   mirrors (see https://github.com/LibreTranslate/LibreTranslate#mirrors)
   are free and keyless, but availability/uptime varies.
2. **Self-hosted** (recommended for reliability): run it yourself, e.g.
   via Docker:

       docker run -ti -p 5000:5000 libretranslate/libretranslate

   and point this module at ``http://localhost:5000/translate`` -- no
   API key needed for your own instance.

Setup
-----
Set these environment variables before running the app:

    # Windows PowerShell
    setx LIBRETRANSLATE_URL "http://localhost:5000/translate"
    setx LIBRETRANSLATE_API_KEY "your-api-key-here"   # only if your instance requires one

If LIBRETRANSLATE_URL isn't set, this defaults to the public
https://libretranslate.com/translate endpoint, which likely requires an
API key and may rate-limit or reject unauthenticated requests.
"""

from __future__ import annotations

import logging
import os

import requests

logger = logging.getLogger(__name__)

#: Default endpoint if LIBRETRANSLATE_URL is not set. Point this at your
#: own self-hosted instance for reliable, keyless use.
DEFAULT_LIBRETRANSLATE_URL = "https://libretranslate.com/translate"

#: Default source/target languages. Nepali's ISO 639-1 code is "ne".
#: Note: not every LibreTranslate instance/model set includes Nepali --
#: if translation fails with a "language not supported" style error,
#: that's the instance, not this code; try a different mirror or a
#: self-hosted instance with the Nepali language pack installed.
DEFAULT_SOURCE_LANGUAGE = "ne"
DEFAULT_TARGET_LANGUAGE = "en"


class TranslationError(RuntimeError):
    """Raised when translation fails (network error, API error, bad response)."""


def get_endpoint(explicit_url: str | None = None) -> str:
    """Resolve the LibreTranslate endpoint URL from an argument or environment variable.

    Args:
        explicit_url: A URL passed directly by the caller. Takes
            priority over the environment variable if provided.

    Returns:
        The resolved endpoint URL.
    """
    return explicit_url or os.environ.get("LIBRETRANSLATE_URL", DEFAULT_LIBRETRANSLATE_URL)


def get_api_key(explicit_key: str | None = None) -> str | None:
    """Resolve the LibreTranslate API key, if any, from an argument or environment variable.

    Unlike Google's API, many LibreTranslate instances (especially
    self-hosted ones) don't require a key at all, so this returns
    ``None`` rather than raising when one isn't found.

    Args:
        explicit_key: An API key passed directly by the caller. Takes
            priority over the environment variable if provided.

    Returns:
        The resolved API key, or ``None`` if not configured.
    """
    return explicit_key or os.environ.get("LIBRETRANSLATE_API_KEY") or None


def translate_text(
    text: str,
    target_language: str = DEFAULT_TARGET_LANGUAGE,
    source_language: str = DEFAULT_SOURCE_LANGUAGE,
    api_key: str | None = None,
    endpoint_url: str | None = None,
    timeout: float = 10.0,
) -> str:
    """Translate text using the LibreTranslate API.

    Args:
        text: The text to translate (e.g. Nepali text from the OCR model).
        target_language: ISO 639-1 code of the language to translate into.
        source_language: ISO 639-1 code of the source language.
        api_key: Explicit API key. Falls back to the
            ``LIBRETRANSLATE_API_KEY`` environment variable, and to no
            key at all if neither is set (fine for most self-hosted
            instances).
        endpoint_url: Explicit LibreTranslate endpoint. Falls back to
            the ``LIBRETRANSLATE_URL`` environment variable, then to
            the public hosted instance.
        timeout: Request timeout in seconds.

    Returns:
        The translated text.

    Raises:
        TranslationError: If the request fails (network error,
            timeout), the endpoint returns an error, or the response
            format is unexpected.
    """
    if not text or not text.strip():
        return ""

    url = get_endpoint(endpoint_url)
    resolved_key = get_api_key(api_key)

    payload = {
        "q": text,
        "source": source_language,
        "target": target_language,
        "format": "text",
    }
    if resolved_key:
        payload["api_key"] = resolved_key

    try:
        response = requests.post(url, json=payload, timeout=timeout)
    except requests.exceptions.RequestException as exc:
        raise TranslationError(f"Could not reach LibreTranslate endpoint ({url}): {exc}") from exc

    if response.status_code != 200:
        try:
            error_detail = response.json().get("error", response.text)
        except ValueError:
            error_detail = response.text
        raise TranslationError(f"LibreTranslate API error ({response.status_code}): {error_detail}")

    try:
        data = response.json()
        return data["translatedText"]
    except (KeyError, ValueError) as exc:
        raise TranslationError(f"Unexpected response format from LibreTranslate: {exc}") from exc
