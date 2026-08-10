# CRNN-Based Nepali Signboard Text Recognition

**A Minor Project**

A synthetic-data pipeline, deep learning model, and web application for
recognizing Nepali text from signboard images and translating it into English.

---

## 1. Introduction

Devanagari-script OCR is a well-studied problem for Hindi, but Nepali — despite
sharing the same base script — has far fewer trained models and datasets
available. This project builds an end-to-end system for recognizing Nepali text
specifically from **signboards** (shop names, institution names, place names),
using a CRNN (Convolutional Recurrent Neural Network) trained on a synthetically
generated dataset, and made accessible through a simple web application with
English translation.

### 1.1 Objectives

- Generate a realistic synthetic dataset of Nepali signboard images, since no
  public labeled dataset of this kind was available.
- Train a CRNN text recognition model using transfer learning from an existing
  Hindi text recognition model, adapting it to Nepali.
- Evaluate the model and iteratively improve it based on error analysis.
- Build a web interface where a user can upload a signboard photo and receive
  both the recognized Nepali text and its English translation.

### 1.2 Project Scope

This system recognizes Nepali text from a **defined vocabulary of ~5,000 common
signboard phrases** — business names, place names, and institution types (e.g.
"बुटवल क्याफे", "गंगा अस्पताल") — rather than performing general, open-vocabulary
Nepali OCR. Signboards using words outside this vocabulary are outside the
current scope; this tradeoff and the reasoning behind it are discussed in
**Section 7 (Limitations)**.

---

## 2. System Architecture

### 2.1 Model

A **CRNN (Convolutional Recurrent Neural Network)** trained with **CTC
(Connectionist Temporal Classification) loss**, which allows the model to
predict variable-length text without needing character-level segmentation of
the input image.

- **CNN component:** 5 convolutional layers with batch normalization, extracting
  visual features from the input image.
- **RNN component:** 2-layer bidirectional LSTM, modeling the sequence of
  characters.
- **Output layer:** a linear layer producing character probabilities at each
  time step, decoded with a greedy CTC decoder.
- **Input:** grayscale image, fixed height of 36px (an architectural
  requirement of the final convolutional layer) and width of 192px.
- **Output classes:** 115 total — 112 Devanagari characters, space, period, and
  1 CTC blank label.

### 2.2 Transfer Learning

Rather than training from scratch, the model was initialized from a **publicly
available Hindi text recognition CRNN checkpoint**. Since Hindi and Nepali share
the Devanagari script, most of the pretrained convolutional and recurrent
layers transferred directly. When the character set was later extended (adding
space and period for multi-word signboard phrases), only the final
classification layer needed to be reinitialized — the feature-extraction layers
were preserved.

---

## 3. Dataset

No public dataset of Nepali signboard images exists, so one was generated
synthetically.

### 3.1 Word List

- **5,000 unique Nepali signboard phrases**, collected to reflect realistic
  signage patterns (99.3% are multi-word combinations such as district/name +
  business type).

### 3.2 Synthetic Image Generation

For each word, 10–15 image variations were generated, each combining:

- A randomly selected Devanagari font, size, alignment, and padding.
- A **procedurally generated background** (wood, metal, concrete, cloth banner,
  painted board, gradient, etc.) — no external images were used, so there are
  no licensing concerns.
- **Contrast-aware text color**, computed relative to the specific background's
  brightness, to guarantee the text is visible.
- A randomized combination of realistic augmentations: noise, blur, rotation,
  perspective distortion, lighting variation, JPEG compression artifacts, and
  surface damage (dust, scratches). Augmentations were capped per category
  (e.g. at most one blur-type effect, at most one geometric transform per
  image) to avoid degrading images beyond readability.

### 3.3 Dataset Split

The dataset was split into **train / validation / test** sets **by word**, not
by individual image — ensuring that all image variations of a given word stay
in the same split, so the test set genuinely evaluates the model on words it
never encountered during training.

---

## 4. Methodology

### 4.1 Training

The model was fine-tuned using the Adam optimizer with CTC loss, early stopping
based on validation loss, and image augmentation applied both at generation
time and (more lightly) during training itself.

### 4.2 Development Process: Issues Identified and Resolved

Several real issues were discovered during development by inspecting generated
data and model output directly, rather than being anticipated in advance. Each
was diagnosed, fixed, and verified before continuing:

| Issue | Cause | Resolution |
|---|---|---|
| Some generated images were blank or unreadable | Text color was chosen independently of the background color, occasionally producing near-zero contrast (measured in ~17.5% of images) | Text color is now computed to guarantee a minimum contrast against the actual background |
| Long words were cropped in training images | The image resizing step scaled purely by height, causing width overflow and silent cropping for any word wider than a fixed aspect ratio | Rewrote the resize step to scale by whichever dimension is more constraining, so text is always fully visible |
| Some images were unreadably blurry or had text cut off at the edges | The augmentation pipeline could randomly stack multiple blur effects or multiple geometric transforms on the same image, compounding into unreadable results | Capped each augmentation category to at most one effect per image |
| Multi-word phrases lost their spaces | The space and period characters were missing from the model's character set | Added both characters to the character set, with the pretrained model's final layer reinitialized to match |
| Stale dataset entries after manually removing bad images | No step existed to keep the label file in sync with manually deleted images | Added a cleanup script that removes label entries whose image no longer exists |

### 4.3 Evaluation

The model was evaluated on the held-out test set (5,937 images) using two
metrics:

- **Word accuracy** — the percentage of predictions that exactly match the
  ground truth.
- **Character Error Rate (CER)** — the average edit distance between predicted
  and actual text, normalized by text length; more forgiving than word
  accuracy, since it credits predictions that are close but not exact.

### 4.4 Lexicon-Based Post-Processing

Since every image in this dataset belongs to a known, closed vocabulary of
5,000 words, a post-processing step was added: after the model produces a
prediction, it is compared against the known vocabulary, and snapped to the
nearest word **only if it is within an edit distance of 2**. This required no
retraining and directly targeted the most common error pattern observed during
evaluation (predictions that were only 1–2 characters away from the correct
word).

---

## 5. Results

All results are measured on the held-out test set (5,937 samples).

| Stage | Word Accuracy | CER |
|---|---|---|
| Initial pipeline (before fixes described in 4.2) | 59.70% | 18.69% |
| After resolving dataset generation issues | 73.52% | 8.40% |
| After increasing model input resolution (128px → 192px) | 76.82% | 7.26% |
| **After lexicon-based post-processing** | **84.98%** | — |

**Lexicon correction detail:** of 5,937 test predictions, 484 were corrected to
the right answer, and 0 previously-correct predictions were changed incorrectly
— the correction step only ever helps, never hurts, on in-vocabulary text.

### 5.1 Error Analysis

Analysis of the remaining mismatches (before lexicon correction) showed:

- 34.4% of errors were off by exactly one character, and 20.2% by exactly two
  — the majority of failures were near-misses rather than wildly incorrect
  predictions, which is what motivated the lexicon correction step.
- Errors were concentrated on longer words (70% of mismatches were on words 7
  characters or longer), consistent with more characters competing for
  representation within a fixed image width.
- The most frequent confusions involved visually similar Devanagari vowel
  signs and consonants (e.g. े and ो, or ा confused with various consonants) —
  a recognized difficulty in Devanagari OCR generally, since these are small,
  similar-looking strokes.

---

## 6. Web Application

A Flask-based web interface was built so the model could be used interactively
rather than only through the command line.

- The user uploads a signboard image.
- The most recently trained model checkpoint is automatically loaded and used
  for recognition.
- The recognized Nepali text is translated into English using the
  **LibreTranslate API** (open-source, self-hostable).
- If translation fails (e.g. network issue, no endpoint configured), the
  recognized Nepali text is still shown — translation failure does not block
  the core recognition feature.
- Recent predictions are logged and displayed for reference.

---

## 7. Limitations

Testing with a real photographed signboard (rather than a synthetically
generated test image) surfaced two limitations, discussed here rather than
treated as bugs, since they reflect the defined scope of the project:

**7.1 Closed vocabulary.** The model was trained on exactly 5,000 words. It
cannot correctly recognize a word it has never seen during training, since it
was not exposed to the character/conjunct combinations that make up unfamiliar
words. This is by design, not an oversight — the project's scope, as stated in
Section 1.2, is signboard recognition within a defined, realistic vocabulary,
not general-purpose open-vocabulary Nepali OCR.

**7.2 Synthetic-to-real gap.** The entire training dataset is synthetically
generated. Real photographs contain visual characteristics — genuine material
wear, uneven natural lighting, camera lens effects — that synthetic generation
approximates but does not fully replicate. This is a well-documented challenge
in computer vision generally (known as the "sim-to-real gap"), not specific to
this implementation.

**7.3 Lexicon correction assumes in-vocabulary input.** The post-processing
correction step (Section 4.4) is only reliable when the true answer is known to
be within the 5,000-word vocabulary. Applied to a genuinely out-of-vocabulary
word, it may confidently "correct" a prediction to an unrelated known word
rather than leaving it as an honest, if imperfect, guess.

---

## 8. Future Work

- Fine-tune on a small set of real signboard photographs (in addition to the
  synthetic dataset) to reduce the synthetic-to-real gap.
- Expand the training vocabulary with a larger, more diverse Nepali word list
  to move toward broader, less closed-vocabulary-dependent recognition.
- Integrate the lexicon correction step directly into the web application.
- Expand the font set used during dataset generation for additional visual
  diversity.

---

## 9. Project Structure

```
project_root/
├── data/
│   ├── words.txt                     # 5,000-word training vocabulary
│   ├── Fonts/                        # Devanagari fonts used for rendering
│   ├── generated/                    # Synthetic images and labels
│   └── split/                        # train / val / test splits
│
├── dataset/                          # Synthetic dataset generation modules
├── model/                            # CRNN architecture definition
├── essential/charlist.txt            # Character set used by the model
├── pretrained/                       # Original Hindi base checkpoint
├── models/                           # Fine-tuned Nepali checkpoints
│
├── train/
│   ├── train.py                      # Fine-tuning script
│   ├── evaluate.py                   # Test-set accuracy / CER
│   ├── analyze_mismatches.py         # Error pattern analysis
│   ├── lexicon_correct.py            # Closed-vocabulary correction
│   └── predict.py                    # Single-image inference
│
├── webapp/                           # Flask web application
│
├── check_charlist.py
├── split_dataset.py
├── clean_labels.py
└── check_dataset_quality.py
```

---

## 10. How to Run

```bash
# Generate the synthetic dataset
python dataset/generate_dataset.py --words data/words.txt --fonts data/Fonts --output data/generated --samples-per-word 12

# Clean and split the dataset
python clean_labels.py --labels data/generated/labels.csv --images data/generated/images
python split_dataset.py --labels data/generated/labels.csv --images data/generated/images --output data/split

# Train
python train/train.py --pretrained pretrained/Text_recognition_model.pth --save-path models/ --epochs 25 --patience 5

# Evaluate
python train/evaluate.py --checkpoint models/<checkpoint>.pth
python train/analyze_mismatches.py --mismatches data/split/test/mismatches.csv
python train/lexicon_correct.py --checkpoint models/<checkpoint>.pth --words data/words.txt --test-labels data/split/test/labels.csv --test-images data/split/test/images

# Run the web application
cd webapp
python app.py
```

---

## 11. Requirements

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

## 12. Conclusion

This project demonstrates an end-to-end pipeline for a low-resource-language
OCR task: generating a synthetic dataset in the absence of a public one,
applying transfer learning from a related-language model, iteratively
diagnosing and fixing real data-quality and training issues, and improving
results through both model changes and post-processing. The final system
achieves **84.98% word accuracy** on its defined vocabulary, with clearly
documented limitations and a concrete path for future extension to a broader,
more general-purpose system.

---

## 13. References

- Base CRNN architecture and pretrained Hindi model adapted from an existing
  open-source Hindi text recognition project.
- [LibreTranslate](https://libretranslate.com) — open-source translation API.