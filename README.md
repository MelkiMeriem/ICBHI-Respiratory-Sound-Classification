# Respiratory Sound Classification — ICBHI 2017



## Overview

This project tackles automatic classification of respiratory sounds using the **ICBHI 2017** benchmark dataset. The goal is to assist in diagnosing pulmonary diseases such as asthma, chronic bronchitis, and pneumonia by classifying respiratory cycles into four categories:

| Class | Description |
|-------|-------------|
| **Normal** | No anomaly detected |
| **Crackle** | Short, discontinuous popping sounds |
| **Wheeze** | Continuous, high-pitched tonal sounds |
| **Both** | Presence of both crackle and wheeze |

---

## Dataset — ICBHI 2017

- **126 patients**
- **6,898 annotated respiratory cycles**
- **Key challenges:**
  - Strong class imbalance (Normal >> Both)
  - Real-world noise and equipment variability
  - Overlapping respiratory sounds

---

## Approaches

Two complementary deep learning pipelines were explored.

---

### Approach 1 — PANNs CNN6 + BiGRU + Attention

#### Goal
A non-transformer alternative that combines CNN-based feature extraction with sequential modeling and attention, inspired by PANNs (Pretrained Audio Neural Networks).

#### Architecture

| Block | Role |
|-------|------|
| CNN6 (PANNs-style) | Extracts time-frequency patterns from log-mel spectrograms |
| BiGRU | Models temporal dynamics of the respiratory cycle |
| Attention Pooling | Weights the most informative time frames |
| 4-class Head | Classifies into normal / crackle / wheeze / both |
| Binary Head | Normal vs. abnormal decision for the ICBHI score |

#### Preprocessing
- Audio segmented into respiratory cycles using ICBHI annotations
- Resampled to **16 kHz**, normalized, padded to **8 seconds** using **cyclic padding** (avoids silent zero-padding)
- Converted to **64-band log-mel spectrograms**

#### Class Imbalance Handling
`WeightedRandomSampler` with soft weighting (inverse class frequency raised to power 0.5).

#### Loss Function
- **Focal Loss** (γ = 1.5) for 4-class classification
- **Binary Cross-Entropy** (weight = 0.3) for the normal/abnormal head

#### Training Config

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Scheduler | CosineAnnealingLR |
| Epochs | 20 |
| Batch size | 16 |
| Best threshold | 0.575 |

#### Results (Official Test Set)

| Metric | Value |
|--------|-------|
| Accuracy | 0.4891 |
| Sensitivity | 0.5157 |
| Specificity | 0.6238 |
| **ICBHI Score** | **0.5698** |

#### Critical Analysis
The model achieves reasonable specificity (recognizes normal cycles well) but struggles with sensitivity — particularly for crackles, which are often misclassified as normal. Without pre-trained PANNs weights (e.g., trained on AudioSet), the CNN6 encoder generalizes less effectively than transfer-learning-based approaches.

---

### Approach 2 — EfficientNet-B0 on Log-Mel Spectrograms

#### Goal
Build a robust and stable CNN baseline using transfer learning on 2D spectral representations.

#### Why EfficientNet?
- Log-mel spectrograms are 2D (time × frequency) — naturally suited for image CNNs
- Pre-trained on ImageNet → faster convergence, better generalization on small datasets
- Lightweight (B0) → reduced overfitting risk on ICBHI's limited data
- Robust to local variation in noisy clinical signals

#### Preprocessing Pipeline
```
Audio (.wav)
  → Cycle segmentation (ICBHI annotations)
  → Cyclic padding (8 seconds fixed duration)
  → Log-mel spectrogram (128 mel bands)
  → Normalization
  → Augmentation
  → EfficientNet-B0
  → 4-class classification
```

---

#### Version 1 — Baseline

| Component | Detail |
|-----------|--------|
| Backbone | EfficientNet-B0 (ImageNet pre-trained) |
| Dropout | 0.3 |
| Optimizer | AdamW (lr=1e-4, wd=1e-4) |
| Loss | Focal Loss (γ=2.0) + class weights |
| Epochs | 50 |
| Batch size | 32 |
| Augmentation | SpecAugment + Gain + Gaussian noise |

**Class Weights (inverse frequency, normalized to sum = 4):**

| Class | Count | Weight |
|-------|-------|--------|
| Normal | 2057 | 0.321 |
| Crackle | 1210 | 0.545 |
| Wheeze | 501 | 1.317 |
| Both | 363 | 1.817 |

**Results V1:**

| Metric | Value |
|--------|-------|
| ICBHI Score | 0.6347 |
| Sensitivity | 0.5709 |
| Specificity | 0.6985 |
| Threshold | 0.340 |

---

#### Version 2 — Improvements

New techniques applied to improve the ICBHI score:

- **Mixup Augmentation (α=0.4):** Blends two random samples — `x_mix = λ·x₁ + (1-λ)·x₂` — forcing smoother decision boundaries and better generalization on noisy data.
- **Warmup LR + Cosine Decay:** Linear warmup over 5 epochs (0 → 1e-4), then cosine decay. Prevents instability at the start of training.
- **Early Stopping (patience=10):** Halts training if the tuned ICBHI score doesn't improve for 10 epochs. V2 stopped at epoch 28 instead of 80.
- **Label Smoothing (ε=0.1):** Assigns 0.1/3 probability to non-target classes, improving probability calibration and threshold tuning effectiveness.

**Comparison V1 vs V2:**

| Metric | V1 (Baseline) | V2 (Improved) |
|--------|--------------|---------------|
| ICBHI Score | 0.6347 | **0.6450** |
| Sensitivity | 0.5709 | **0.6440** |
| Specificity | 0.6985 | 0.6460 |
| Threshold | 0.34 | 0.47 |
| Epochs run | 50 | 28 |

**Key observations from confusion matrix (V2):**
- Normal class: 73% (argmax) → 65% (tuned)
- Crackle recall: 44% → 50% after threshold tuning
- Wheeze recall: 38% → 43% after threshold tuning
- **Both class remains hardest** (27% recall) due to severe underrepresentation

---

## Summary Comparison

| Approach | ICBHI Score | Sensitivity | Specificity |
|----------|-------------|-------------|-------------|
| PANNs CNN6 + BiGRU + Attention | 0.5698 | 0.5157 | 0.6238 |
| EfficientNet-B0 V1 | 0.6347 | 0.5709 | 0.6985 |
| **EfficientNet-B0 V2** | **0.6450** | **0.6440** | 0.6460 |

EfficientNet-B0 with transfer learning outperforms the PANNs-inspired approach, primarily because it benefits from pre-trained ImageNet weights. The PANNs approach used a randomly initialized CNN6 encoder, limiting its generalization capacity.

---



## Key Concepts

| Term | Definition |
|------|-----------|
| **ICBHI Score** | Mean of sensitivity and specificity: `(Se + Sp) / 2` |
| **Sensitivity** | True positive rate for abnormal cycles |
| **Specificity** | True positive rate for normal cycles |
| **Threshold Tuning** | Choosing the best decision threshold on the validation set to balance Se and Sp |
| **Cyclic Padding** | Repeating the audio signal to reach a fixed length (avoids silent zero-padding) |
| **Focal Loss** | Loss function that down-weights easy examples to focus learning on hard ones |
| **Log-Mel Spectrogram** | 2D time-frequency representation scaled to the Mel perceptual scale |
