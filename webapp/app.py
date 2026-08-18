import json
import logging
import re
import sys
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

# Allow running this file directly (python webapp/app.py) by adding the
# project root to sys.path so `model` and `train` packages are importable.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from train.predict import load_model, predict_image  # noqa: E402
from train.lexicon_correct import Lexicon  # noqa: E402
from webapp.translate import TranslationError, translate_text  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("webapp")

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODELS_DIR = PROJECT_ROOT / "models"
CHARLIST_PATH = PROJECT_ROOT / "essential" / "charlist.txt"
WORDS_PATH = PROJECT_ROOT / "data" / "words.txt"

LEXICON_MAX_DISTANCE = 2

UPLOAD_FOLDER = (
    Path(__file__).resolve().parent / "static" / "uploads"
)

LOG_DIR = (
    Path(__file__).resolve().parent / "static" / "logs"
)

LOG_FILE = LOG_DIR / "predictions.json"

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

MODEL_FILENAME_PATTERN = re.compile(
    r"CRNN_recognition_model_(\d{8})\.pth$"
)

GOOGLE_TRANSLATE_URL = (
    "https://translate.google.com/?sl=auto&tl=en&op=translate"
)

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load environment variables from project-level .env when present.
load_dotenv(PROJECT_ROOT / ".env")


def friendly_translation_error_message(exc: TranslationError) -> str:
    """Convert provider-level translation failures into concise UI messages.

    Args:
        exc: The low-level translation exception.

    Returns:
        A short message suitable for end users.
    """
    message = str(exc)
    if "No Google Translate API key found" in message:
        return (
            "Translation service is not configured yet. "
            "Add GOOGLE_TRANSLATE_API_KEY in your .env file."
        )
    return "Translation service is temporarily unavailable. Please try again later."


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------
def allowed_file(filename: str) -> bool:
    """Check whether a filename has an accepted image extension."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def find_latest_model(models_dir: Path) -> Path:
    if not models_dir.is_dir():
        raise FileNotFoundError(
            f"Models directory not found: {models_dir}. "
            "Train a model first with train/train.py."
        )

    best_path: Path | None = None
    best_date: datetime | None = None

    for path in models_dir.glob("*.pth"):
        match = MODEL_FILENAME_PATTERN.match(path.name)

        if not match:
            continue

        try:
            file_date = datetime.strptime(
                match.group(1),
                "%Y%m%d"
            )
        except ValueError:
            continue

        if best_date is None or file_date > best_date:
            best_date = file_date
            best_path = path

    if best_path is None:
        raise FileNotFoundError(
            f"No trained checkpoint found in {models_dir}. "
            "Train a model first with: python train/train.py"
        )

    logger.info(
        "Selected model checkpoint: %s",
        best_path.name
    )

    return best_path


# ---------------------------------------------------------------------------
# Prediction log helpers
# ---------------------------------------------------------------------------
def load_prediction_log() -> list[dict]:
    """Load prediction history."""
    if not LOG_FILE.is_file():
        return []

    try:
        with LOG_FILE.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    except (json.JSONDecodeError, OSError) as exc:
        logger.warning(
            "Could not read prediction log, starting fresh: %s",
            exc
        )
        return []


def append_prediction_log(entry: dict) -> None:
    """Append one prediction to the history log."""
    log = load_prediction_log()
    log.append(entry)

    try:
        with LOG_FILE.open("w", encoding="utf-8") as handle:
            json.dump(
                log,
                handle,
                ensure_ascii=False,
                indent=2
            )

    except OSError as exc:
        logger.warning(
            "Could not write prediction log: %s",
            exc
        )


# ---------------------------------------------------------------------------
# Google Translate fallback
# ---------------------------------------------------------------------------
def translate_with_google(text: str) -> str:
    """
    Translate text using the Google Translate website through Playwright.

    This is used only when the primary translation API fails.
    """

    if not text or not text.strip():
        return ""

    logger.info(
        "Using Google Translate fallback for: %s",
        text
    )

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)

        try:
            page = browser.new_page()

            page.goto(
                GOOGLE_TRANSLATE_URL,
                wait_until="networkidle",
                timeout=30000,
            )

            # Google Translate's current input textarea.
            input_box = page.locator(
                'textarea[aria-label="Source text"]'
            )

            input_box.wait_for(
                state="visible",
                timeout=10000
            )

            # Enter recognized text.
            input_box.fill(text)

            # Wait for Google Translate to process the text.
            page.wait_for_timeout(5000)

            # Read all visible page text.
            page_text = page.locator("body").inner_text()

            start_marker = "Translation results"
            end_marker = "Send feedback"

            if (
                start_marker not in page_text
                or end_marker not in page_text
            ):
                raise RuntimeError(
                    "Google Translate result could not be found."
                )

            # Extract text between:
            #
            # Translation results
            # <translation>
            # Send feedback
            #
            result = page_text.split(
                start_marker,
                1
            )[1]

            result = result.split(
                end_marker,
                1
            )[0]

            # Remove empty lines.
            lines = [
                line.strip()
                for line in result.splitlines()
                if line.strip()
            ]

            if not lines:
                raise RuntimeError(
                    "Google Translate returned an empty result."
                )

            translation = lines[0]

            logger.info(
                "Google Translate result: %s",
                translation
            )

            return translation

        except PlaywrightTimeoutError as exc:
            logger.exception(
                "Google Translate timed out."
            )
            raise RuntimeError(
                "Google Translate timed out."
            ) from exc

        finally:
            browser.close()


# ---------------------------------------------------------------------------
# Translation wrapper
# ---------------------------------------------------------------------------
def translate_with_fallback(text: str) -> tuple[str | None, str | None]:
    """
    Try the normal translation API first.

    If the API fails, use Google Translate through Playwright.

    Returns:
        (translated_text, error_message)
    """

    if not text or not text.strip():
        return "", None

    # ---------------------------------------------------------------
    # 1. Try your existing translation API
    # ---------------------------------------------------------------
    try:
        logger.info(
            "Trying primary translation API..."
        )

        translated = translate_text(text)

        if translated and translated.strip():
            logger.info(
                "Primary translation API succeeded."
            )

            return translated.strip(), None

        logger.warning(
            "Primary translation API returned an empty result."
        )

    except TranslationError as exc:
        logger.warning(
            "Primary translation API failed: %s",
            exc
        )

    except Exception as exc:
        # Protect the Flask application from an unexpected API error.
        logger.exception(
            "Unexpected error from primary translation API."
        )

    # ---------------------------------------------------------------
    # 2. API failed -> Google Translate fallback
    # ---------------------------------------------------------------
    try:
        logger.info(
            "Falling back to Google Translate..."
        )

        translated = translate_with_google(text)

        if translated and translated.strip():
            logger.info(
                "Google Translate fallback succeeded."
            )

            return translated.strip(), None

        return None, (
            "Both translation methods returned an empty result."
        )

    except Exception as exc:
        logger.exception(
            "Google Translate fallback failed."
        )

        return None, (
            f"Primary API failed and Google Translate "
            f"fallback also failed: {exc}"
        )


# ---------------------------------------------------------------------------
# Load model once at startup
# ---------------------------------------------------------------------------
try:
    _model_path = find_latest_model(MODELS_DIR)

    MODEL, IDX_TO_CHAR = load_model(
        _model_path,
        CHARLIST_PATH,
        DEVICE
    )

    MODEL_LOAD_ERROR = None

    logger.info(
        "Model loaded successfully from %s",
        _model_path
    )

except (FileNotFoundError, ValueError) as exc:
    MODEL, IDX_TO_CHAR = None, None
    MODEL_LOAD_ERROR = str(exc)

    logger.error(
        "Model failed to load at startup: %s",
        exc
    )


# ---------------------------------------------------------------------------
# Load lexicon once at startup
# ---------------------------------------------------------------------------
try:
    with WORDS_PATH.open(
        "r",
        encoding="utf-8"
    ) as _handle:

        _vocabulary = [
            line.strip()
            for line in _handle
            if line.strip()
        ]

    LEXICON = Lexicon(_vocabulary)

    logger.info(
        "Lexicon loaded with %d words from %s",
        len(LEXICON.words),
        WORDS_PATH
    )

except (FileNotFoundError, OSError) as exc:
    LEXICON = None

    logger.warning(
        "Lexicon failed to load (%s) -- predictions will show "
        "raw model output only",
        exc
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    """Render the upload page with prediction history."""

    return render_template(
        "index.html",
        result=None,
        error=MODEL_LOAD_ERROR,
        log=list(
            reversed(
                load_prediction_log()
            )
        )[:20],
    )


@app.route("/predict", methods=["POST"])
def predict_route():
    """
    Handle uploaded image.

    Pipeline:

        image
          ↓
        OCR/model
          ↓
        lexicon correction
          ↓
        primary translation API
          ↓
        Google Translate fallback if API fails
          ↓
        display + log
    """

    log = list(
        reversed(
            load_prediction_log()
        )
    )[:20]

    # ---------------------------------------------------------------
    # Check model
    # ---------------------------------------------------------------
    if MODEL is None:
        return render_template(
            "index.html",
            result=None,
            error=MODEL_LOAD_ERROR,
            log=log
        )

    # ---------------------------------------------------------------
    # Check uploaded file
    # ---------------------------------------------------------------
    if (
        "image" not in request.files
        or request.files["image"].filename == ""
    ):
        return render_template(
            "index.html",
            result=None,
            error="No file selected.",
            log=log
        )

    file = request.files["image"]

    # ---------------------------------------------------------------
    # Check extension
    # ---------------------------------------------------------------
    if not allowed_file(file.filename):
        return render_template(
            "index.html",
            result=None,
            error=(
                "Unsupported file type. Allowed: "
                f"{', '.join(sorted(ALLOWED_EXTENSIONS))}"
            ),
            log=log,
        )

    # ---------------------------------------------------------------
    # Save uploaded image
    # ---------------------------------------------------------------
    safe_name = (
        f"{uuid.uuid4().hex[:8]}_"
        f"{secure_filename(file.filename)}"
    )

    saved_path = UPLOAD_FOLDER / safe_name

    file.save(saved_path)

    # ---------------------------------------------------------------
    # OCR / image recognition
    # ---------------------------------------------------------------
    try:
        raw_text = predict_image(
            MODEL,
            IDX_TO_CHAR,
            saved_path,
            DEVICE
        )

    except Exception as exc:
        logger.exception(
            "Recognition failed for %s",
            saved_path
        )

        return render_template(
            "index.html",
            result=None,
            error=f"Recognition failed: {exc}",
            log=log
        )

    # ---------------------------------------------------------------
    # Lexicon correction
    # ---------------------------------------------------------------
    if LEXICON is not None:
        recognized_text, _distance = LEXICON.correct(
            raw_text,
            max_distance=LEXICON_MAX_DISTANCE
        )
    else:
        recognized_text = raw_text

    logger.info(
        "Recognized text: %s",
        recognized_text
    )

    # ---------------------------------------------------------------
    # Translation
    #
    # First:
    #     Existing API
    #
    # If API fails:
    #     Google Translate via Playwright
    # ---------------------------------------------------------------
    translated_text, translation_error = (
        translate_with_fallback(recognized_text)
    )

    # ---------------------------------------------------------------
    # Result object sent to template
    # ---------------------------------------------------------------
    result = {
        "image_url": f"static/uploads/{safe_name}",
        "recognized_text": recognized_text,
        "translated_text": translated_text,
        "translation_error": translation_error,
    }

    # ---------------------------------------------------------------
    # Save prediction history
    # ---------------------------------------------------------------
    append_prediction_log({
        "image": safe_name,
        "recognized_text": recognized_text,
        "translated_text": translated_text,
        "timestamp": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
    })

    # ---------------------------------------------------------------
    # Render result
    # ---------------------------------------------------------------
    return render_template(
        "index.html",
        result=result,
        error=None,
        log=list(
            reversed(
                load_prediction_log()
            )
        )[:20]
    )


# ---------------------------------------------------------------------------
# Run Flask
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(
        debug=True,
        host="0.0.0.0",
        port=5000
    )
