# IIT Madras — Kaggle ML Competition Notebooks

This repository contains two Kaggle competition submissions developed as part of the IIT Madras Data Science and Applications programme. Both notebooks are fully self-contained pipelines — from data loading through model training to submission generation.

---

## Notebooks

### 1. `Multilingual_Speech_Recognition.ipynb`

**Task:** Transcribe audio clips spanning English and multiple Indian languages (Hindi, Tamil, Telugu, Kannada, Malayalam, Bengali, Gujarati, Marathi, Punjabi, Urdu, Odia, Assamese, Nepali) into text.

**Approach: Fine-tuned Whisper (Small)**

We fine-tune OpenAI's `whisper-small` model on the competition's multilingual training set using HuggingFace Transformers' `Seq2SeqTrainer`.

**Pipeline overview:**

| Step | What we do |
|------|-----------|
| EDA | Detect script/language of each label using Unicode ranges (Devanagari, Tamil, Telugu, etc.) |
| Data | Custom `SpeechDataset` — loads `.wav` at 16kHz, extracts log-mel spectrograms via `WhisperProcessor` |
| Collation | `DataCollatorSpeechSeq2SeqWithPadding` — pads audio features and label tokens; masks padding with `-100` for loss |
| Training | `Seq2SeqTrainer` — 8 epochs, batch size 4 + grad accumulation ×8 (effective 32), fp16, early stopping on WER |
| Inference | Per-file language detection via Whisper's first predicted token → route to English (lowercased) or force native Indic script |
| Metric | Word Error Rate (WER) — baseline to beat: **0.31691** |

**Key design decisions:**
- Gradient checkpointing enabled to fit on dual T4 (Kaggle GPU)
- `CosineAnnealingLR` warmup and early stopping (patience=3) to prevent overfitting
- Language-aware routing at inference — English output is uniformly lowercased; Indic languages use script-specific generation
- No accent classifier — language identity comes directly from Whisper's decoder token

**Dependencies:** `transformers`, `datasets`, `evaluate`, `jiwer`, `librosa`, `soundfile`, `accelerate`

---

### 2. `Image_Reconstruction_Under_Corruption.ipynb`

**Task:** Given corrupted 32×32 RGB images, reconstruct the clean original. Evaluated on pixel-level MSE (lower is better).

**Approach: Deep Residual U-Net**

We build a U-Net architecture from scratch using PyTorch and train it end-to-end on paired (corrupted → clean) image samples.

**Pipeline overview:**

| Step | What we do |
|------|-----------|
| Data | Custom `ImagePairDataset` — loads corrupt/clean image pairs; `TestDataset` for inference |
| Architecture | U-Net with 3 encoder stages, bottleneck, 3 decoder stages, and skip connections |
| Loss | Combined: `0.7 × MSE + 0.3 × L1` — balances large-error penalisation with robustness |
| Optimiser | AdamW (`lr=1e-3`, `weight_decay=1e-4`) + `CosineAnnealingLR` over 30 epochs |
| Training | 30 epochs, batch size 128, gradient clipping (`max_norm=1.0`), best model saved by val MSE |
| Inference | Load best weights → predict clean pixels → denormalise to 0–255 → flatten 32×32×3 = 3072 values per image |
| Submission | Reindex predictions to match sample submission column/row order before saving |

**U-Net architecture:**

```
Input (B, 3, 32, 32)
  → Enc1 (64)  → Enc2 (128)  → Enc3 (256)  → Bottleneck (512)
                                              ↓
  ← Dec3 (256) ← Dec2 (128) ← Dec1 (64)  [skip connections from encoders]
  → Output (3, 32, 32) with clamp(0, 1)
```

**Key design decisions:**
- Skip connections preserve spatial detail lost during downsampling (the core U-Net idea)
- 95/5 train/val split with fixed `random_state=42` for reproducibility
- Validation MSE is computed in the 0–255 range for interpretability
- `pin_memory=True` and `num_workers=2` for fast GPU data loading

**Dependencies:** `torch`, `torchvision`, `Pillow`, `numpy`, `pandas`, `scikit-learn`, `tqdm`

---

## Suggested Repository Name

```
iitm-kaggle-ml-competitions
```

This name is descriptive, searchable, and scales cleanly as you add more competition notebooks from the programme. You could organise it as:

```
iitm-kaggle-ml-competitions/
├── README.md
├── Multilingual_Speech_Recognition.ipynb
└── Image_Reconstruction_Under_Corruption.ipynb
```

---

## Results

| Competition | Metric | Notes |
|-------------|--------|-------|
| Multilingual Speech Recognition | WER (target < 0.31691) | Fine-tuned `whisper-small` with Indic language routing |
| Image Reconstruction Under Corruption | MSE (pixel scale) | Best model checkpoint saved per epoch |

---

## Author

**Sahil** — B.S. Data Science and Applications, IIT Madras  
`23f3001764@ds.study.iitm.ac.in`
