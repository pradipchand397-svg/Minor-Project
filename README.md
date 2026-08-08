# CRNN-Based Nepali Signboard Text Recognition

A synthetic-data pipeline, CRNN model (transfer-learned from a Hindi text-recognition
model), and Flask web app for recognizing Nepali text from signboard images, with
English translation via LibreTranslate.

---

## Overview

This project has three stages:

1. **Synthetic dataset generation** (`dataset/`) — renders ~5,000 real Nepali
   signboard phrases onto procedurally generated backgrounds, with realistic
   augmentation (noise, blur, geometric distortion, lighting).
2. **Model training** (`train/`) — fine-tunes a CRNN (CNN + BLSTM + CTC) model,
   starting from a pretrained Hindi text-recognition checkpoint, on the generated
   dataset.
3. **Web application** (`webapp/`) — a Flask app that lets a user upload a
   signboard photo, runs it through the trained model, and translates the
   recognized Nepali text into English.

A lexicon-based post-processing step further corrects predictions by snapping
them to the nearest word in the known 5,000-word vocabulary when close enough —
no retraining required.

---

## Project structure

```
your_project/
├── data/
│   ├── words.txt                     # 5,000 real Nepali signboard phrases
│   ├── Fonts/                        # Devanagari .ttf/.otf fonts
│   ├── generated/                    # Synthetic images + labels.csv
│   └── split/                        # train/ val/ test/ splits
│
├── dataset/                          # Synthetic dataset generation
│   ├── generate_dataset.py           # Main CLI entry point
│   ├── font_manager.py
│   ├── text_renderer.py
│   ├── background_generator.py
│   ├── signboard_generator.py
│   ├── image_augmentation.py
│   └── dataset_utils.py
│
├── model/
│   └── crnn.py                       # CRNN architecture + resize_and_pad
│
├── essential/
│   └── charlist.txt                  # Character set (Devanagari + space + period)
│
├── pretrained/
│   └── Text_recognition_model.pth    # Original Hindi base model (reference only)
│
├── models/                           # Your fine-tuned checkpoints
│
├── train/
│   ├── dataset_loader.py
│   ├── train.py                      # Fine-tuning script
│   ├── evaluate.py                   # Test-set accuracy / CER
│   ├── analyze_mismatches.py         # Error-pattern diagnostics
│   ├── lexicon_correct.py            # Closed-vocabulary post-processing
│   └── predict.py                    # Single-image / folder inference
│
├── webapp/
│   ├── app.py                        # Flask app
│   ├── translate.py                  # LibreTranslate wrapper
│   ├── templates/index.html
│   └── static/
│
├── check_charlist.py                 # Verify word-list character coverage
├── split_dataset.py                  # train/val/test split (by word, not image)
├── clean_labels.py                   # Remove labels.csv rows with missing images
└── check_dataset_quality.py          # Flag blank/low-contrast/blurry images
```

---

## Architecture

**CRNN** (Convolutional Recurrent Neural Network): 5 conv layers → BLSTM (2 layers,
bidirectional) → dropout → linear classifier, trained with **CTC loss** so it can
predict variable-length text without character-level segmentation.

- Input: grayscale image, fixed height **36px** (architecturally required — the
  final conv layer's 9-tall kernel depends on it), width **192px** (increased
  from an original 128px to give longer signboard phrases more effective
  resolution per character).
- Output: 115 classes = 112 base Devanagari characters + space + period + 1 CTC
  blank label.
- Started from a pretrained Hindi-text CRNN checkpoint (113 classes) and
  fine-tuned on Nepali; when the character set changed (space/period added), the
  CNN + BLSTM weights were preserved and only the final classification layer was
  reinitialized (verified with `strict=True`/partial-load fallback in
  `train.py`).

---

## Dataset

- **5,000 unique Nepali signboard phrases** (`data/words.txt`), 99.3% multi-word
  (e.g. district/name + business type: "बुटवल क्याफे", "गंगा अस्पताल").
- **10–15 synthetic image variations per word**, each combining:
  - A randomly chosen font, size, alignment, and padding
  - A procedurally generated background (wood, metal, concrete, cloth, painted
    board, gradient, etc. — no external images used)
  - Contrast-guaranteed text color (computed relative to the actual background
    brightness)
  - A randomized combination of realistic augmentations (noise, blur, rotation,
    perspective, lighting, JPEG compression, dust/scratches, etc.), capped per
    category so effects that compound destructively (e.g. multiple blur types,
    or multiple geometric transforms) never stack together.
- Split **by word**, not by image, into train/val/test — so test-set words are
  never seen by the model in any form during training.

---

## Bugs found and fixed during development

Each of these was found by generating real output and inspecting it — not
theoretical — and each fix was independently verified before moving on.

| # | Problem | Root cause | Fix |
|---|---|---|---|
| 1 | Some generated images were blank / unreadable | Text color chosen fully independently of background color — ~17.5% of images had near-zero contrast | Text color is now computed to guarantee a minimum contrast against the actual generated background |
| 2 | Long words got cropped during training | `resize_and_pad` scaled purely by height, overflowing past the fixed width and silently cropping both edges for any word with aspect ratio > 3.56 | Rewrote to scale by whichever dimension is more constraining, then pad — text is never cropped, only ever letterboxed |
| 3 | Some images unreadably blurry / text cut off at edges | Augmentation pipeline sampled up to 4 effects from a flat pool of 24 with no limit on how many "blur" or "geometric" effects could stack together (~4.5% and ~6.6% of images respectively) | Capped each augmentation category (blur, geometric, morphological) to at most one effect per image; also increased the safety margin around text so a single transform can't crop it |
| 4 | Multi-word phrases silently lost their spaces | Space/period characters weren't in the charlist; a `.strip()` call would also silently delete an intentionally added edge character | Added space and period to the charlist (placed safely mid-string, immune to trimming); training's pretrained-weight loader falls back to partial load (reusing CNN+BLSTM, reinitializing only the final layer) when charlist size changes |
| 5 | Stale `labels.csv` rows after manually deleting bad images | No sync step between deleted image files and the CSV | `clean_labels.py` removes rows whose image no longer exists, with automatic backup |

---

## Results

All numbers are **word accuracy (exact match)** and **CER (character error
rate)** on the held-out test set (5,937 samples, words never seen during
training).

| Stage | Word Accuracy | CER |
|---|---|---|
| Initial pipeline (pre-fix: blank images, cropped long words, stacked destructive augmentations) | 59.70% | 18.69% |
| After core bug fixes (contrast, cropping, augmentation stacking, charlist expansion, dataset cleanup) | 73.52% | 8.40% |
| After widening model input resolution (128px → 192px) | 76.82% | 7.26% |
| **After lexicon post-processing correction** (no retraining — snaps predictions to the nearest known vocabulary word within edit-distance 2) | **84.98%** | — |

**Lexicon correction detail:** of 5,937 test predictions, 484 were fixed by
snapping to the nearest vocabulary word, and 0 correct predictions were broken
by the correction — a purely additive gain, since exact matches and
far-off predictions are both left untouched.

### Error pattern (before lexicon correction)

From `analyze_mismatches.py` on the 73.52%-accuracy checkpoint:

- 34.4% of errors were off by exactly 1 character, 20.2% off by 2 — the
  majority of failures were near-misses, not wildly wrong predictions.
- Errors concentrated on longer words (70.0% on 7+ character phrases) —
  consistent with more characters competing for the same fixed image width.
- Most common confusions involved visually similar Devanagari
  vowel-sign/consonant pairs (e.g. े↔ो, and various consonants confused with
  the ा vowel mark) — a known hard case in Devanagari OCR generally, and the
  primary motivation for the lexicon-correction step, since these near-misses
  are exactly what edit-distance correction fixes.

---

## Running the pipeline end to end

```bash
# 1. Generate the synthetic dataset (~1-1.5 hours for the full 5,000-word list)
python dataset/generate_dataset.py --words data/words.txt --fonts data/Fonts --output data/generated --samples-per-word 12

# 2. Remove any manually deleted images from labels.csv
python clean_labels.py --labels data/generated/labels.csv --images data/generated/images

# 3. Split into train/val/test (by word)
python split_dataset.py --labels data/generated/labels.csv --images data/generated/images --output data/split

# 4. Fine-tune from the pretrained checkpoint
python train/train.py --pretrained pretrained/Text_recognition_model.pth --save-path models/ --epochs 25 --patience 5

# 5. Evaluate
python train/evaluate.py --checkpoint models/<your_checkpoint>.pth

# 6. Diagnose remaining errors
python train/analyze_mismatches.py --mismatches data/split/test/mismatches.csv

# 7. Apply lexicon correction (no retraining)
python train/lexicon_correct.py --checkpoint models/<your_checkpoint>.pth --words data/words.txt --test-labels data/split/test/labels.csv --test-images data/split/test/images

# 8. Test on individual images
python train/predict.py --checkpoint models/<your_checkpoint>.pth --image path/to/photo.jpg
```

---

## Running the web app

```bash
pip install flask requests
setx LIBRETRANSLATE_URL "http://localhost:5000/translate"   # or a public instance
cd webapp
python app.py
```

Open `http://localhost:5000`. The app automatically selects the most recently
dated checkpoint in `models/`; if none exists, it shows a clear message asking
you to train one first rather than silently falling back to the incompatible
original pretrained model.

Translation uses [LibreTranslate](https://libretranslate.com) (open-source,
self-hostable). If translation fails (missing endpoint, network issue, language
not supported by the instance), the app still shows the recognized Nepali text —
translation failure never blocks recognition.

---

## Requirements

```
torch
torchvision
pillow
numpy
albumentations
flask
requests
```

---

## Possible future improvements

- Wire lexicon correction directly into the webapp (`webapp/app.py`) so live
  predictions benefit, not just offline evaluation.
- Variable-width batching during training, so short words aren't padded to the
  same width as long ones.
- Expand `data/Fonts/` with more Devanagari font variety.
- Increase `--samples-per-word` for more visual variation per word.
