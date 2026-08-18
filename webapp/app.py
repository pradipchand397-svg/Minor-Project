import json
import logging
import os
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
from dotenv import load_dotenv  # noqa: E402

from train.predict import load_model, predict_image  # noqa: E402
from train.lexicon_correct import Lexicon  # noqa: E402
from webapp.translate import TranslationError, translate_text  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("webapp")

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODELS_DIR = PROJECT_ROOT / "models"
CHARLIST_PATH = PROJECT_ROOT / "essential" / "charlist.txt"
WORDS_PATH = PROJECT_ROOT / "data" / "words.txt"
LEXICON_MAX_DISTANCE = 2
UPLOAD_FOLDER = Path(__file__).resolve().parent / "static" / "uploads"
LOG_DIR = Path(__file__).resolve().parent / "static" / "logs"
LOG_FILE = LOG_DIR / "predictions.json"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MODEL_FILENAME_PATTERN = re.compile(r"CRNN_recognition_model_(\d{8})\.pth$")

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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


def allowed_file(filename: str) -> bool:
    """Check whether a filename has an accepted image extension.

    Args:
        filename: The uploaded file's original name.

    Returns:
        True if the extension is one of ``ALLOWED_EXTENSIONS``.
    """
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def find_latest_model(models_dir: Path) -> Path:
    if not models_dir.is_dir():
        raise FileNotFoundError(
            f"Models directory not found: {models_dir}. Train a model first with train/train.py."
        )

    best_path: Path | None = None
    best_date: datetime | None = None
    for path in models_dir.glob("*.pth"):
        match = MODEL_FILENAME_PATTERN.match(path.name)
        if not match:
            continue
        try:
            file_date = datetime.strptime(match.group(1), "%Y%m%d")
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

    logger.info("Selected model checkpoint: %s", best_path.name)
    return best_path


def load_prediction_log() -> list[dict]:
    """Load the prediction history log, returning an empty list if absent/invalid.

    Returns:
        List of log entry dicts, most recent last.
    """
    if not LOG_FILE.is_file():
        return []
    try:
        with LOG_FILE.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not read prediction log, starting fresh: %s", exc)
        return []


def append_prediction_log(entry: dict) -> None:
    """Append one entry to the prediction history log.

    Args:
        entry: Dict describing the prediction (image path, recognized
            text, translation, timestamp).
    """
    log = load_prediction_log()
    log.append(entry)
    try:
        with LOG_FILE.open("w", encoding="utf-8") as handle:
            json.dump(log, handle, ensure_ascii=False, indent=2)
    except OSError as exc:
        logger.warning("Could not write prediction log: %s", exc)


# ---------------------------------------------------------------------------
# Load the model once at startup, not per-request.
# ---------------------------------------------------------------------------
try:
    _model_path = find_latest_model(MODELS_DIR)
    MODEL, IDX_TO_CHAR = load_model(_model_path, CHARLIST_PATH, DEVICE)
    MODEL_LOAD_ERROR = None
    logger.info("Model loaded successfully from %s", _model_path)
except (FileNotFoundError, ValueError) as exc:
    MODEL, IDX_TO_CHAR = None, None
    MODEL_LOAD_ERROR = str(exc)
    logger.error("Model failed to load at startup: %s", exc)

# ---------------------------------------------------------------------------
# Load the lexicon (known vocabulary) once at startup too. If this fails,
# the app still works -- predictions just skip the correction step and
# fall back to the raw model output, rather than the whole app crashing
# over a missing/broken words.txt.
# ---------------------------------------------------------------------------
try:
    with WORDS_PATH.open("r", encoding="utf-8") as _handle:
        _vocabulary = [line.strip() for line in _handle if line.strip()]
    LEXICON = Lexicon(_vocabulary)
    logger.info("Lexicon loaded with %d words from %s", len(LEXICON.words), WORDS_PATH)
except (FileNotFoundError, OSError) as exc:
    LEXICON = None
    logger.warning("Lexicon failed to load (%s) -- predictions will show raw model output only", exc)


@app.route("/")
def index():
    """Render the upload page with prediction history."""
    return render_template(
        "index.html",
        result=None,
        error=MODEL_LOAD_ERROR,
        log=list(reversed(load_prediction_log()))[:20],
    )


@app.route("/predict", methods=["POST"])
def predict_route():
    """Handle an uploaded image: recognize text, translate it, log the result."""
    log = list(reversed(load_prediction_log()))[:20]

    if MODEL is None:
        return render_template("index.html", result=None, error=MODEL_LOAD_ERROR, log=log)

    if "image" not in request.files or request.files["image"].filename == "":
        return render_template("index.html", result=None, error="No file selected.", log=log)

    file = request.files["image"]
    if not allowed_file(file.filename):
        return render_template(
            "index.html", result=None,
            error=f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
            log=log,
        )

    # Prefix with a UUID to avoid collisions between uploads with the same name.
    safe_name = f"{uuid.uuid4().hex[:8]}_{secure_filename(file.filename)}"
    saved_path = UPLOAD_FOLDER / safe_name
    file.save(saved_path)

    try:
        raw_text = predict_image(MODEL, IDX_TO_CHAR, saved_path, DEVICE)
    except Exception as exc:  # noqa: BLE001 - surface a friendly error, don't crash the app
        logger.exception("Recognition failed for %s", saved_path)
        return render_template("index.html", result=None, error=f"Recognition failed: {exc}", log=log)

    # Snap the raw prediction to the nearest known vocabulary word when
    # close enough (see train/lexicon_correct.py). Falls back to the raw
    # prediction unchanged if the lexicon didn't load or found no close
    # enough match -- either way `recognized_text` is always set.
    if LEXICON is not None:
        recognized_text, _distance = LEXICON.correct(raw_text, max_distance=LEXICON_MAX_DISTANCE)
    else:
        recognized_text = raw_text

    translation_error = None
    translated_text = None
    try:
        translated_text = translate_text(recognized_text)
    except TranslationError as exc:
        translation_error = friendly_translation_error_message(exc)
        logger.warning("Translation failed: %s", exc)

    result = {
        "image_url": f"static/uploads/{safe_name}",
        "recognized_text": recognized_text,
        "translated_text": translated_text,
        "translation_error": translation_error,
    }

    append_prediction_log({
        "image": safe_name,
        "recognized_text": recognized_text,
        "translated_text": translated_text,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })

    return render_template("index.html", result=result, error=None, log=list(reversed(load_prediction_log()))[:20])


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
