# Respiratory Sound Classification — ICBHI 2017

Automatic classification of respiratory sounds using deep learning, evaluated on the **ICBHI 2017** benchmark dataset. The goal is to assist in diagnosing pulmonary diseases (asthma, COPD, pneumonia) by classifying respiratory cycles into four categories.

| Class | Description |
|-------|-------------|
| Normal | No anomaly detected |
| Crackle | Short, discontinuous popping sounds |
| Wheeze | Continuous, high-pitched tonal sounds |
| Both | Presence of both crackle and wheeze |

---

## Repository Structure

```
├── panns_crnn_approach.ipynb        # Approach 1 — PANNs CNN6 + BiGRU + Attention
├── efficientnet_b0_v1.ipynb         # Approach 2 — EfficientNet-B0 baseline
├── efficientnet_b0_v2.ipynb         # Approach 2 — EfficientNet-B0 improved
└── ast_transformer_approach.ipynb   # Approach 3 — Audio Spectrogram Transformer (AST)
```

---

## Dataset — ICBHI 2017

- **126 patients**, **6,898 annotated respiratory cycles**
- **Key challenges:** strong class imbalance (Normal >> Both), real-world noise, overlapping sounds

---

## Approaches

Three deep learning pipelines were explored and systematically compared.

---

### Approach 1 — PANNs CNN6 + BiGRU + Attention

**Notebook:** `panns_crnn_approach.ipynb`

A non-transformer pipeline combining CNN-based feature extraction with sequential modeling and attention, inspired by PANNs (Pretrained Audio Neural Networks).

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
- Resampled to **16 kHz**, normalized, padded to **8 seconds** using **cyclic padding**
- Converted to **64-band log-mel spectrograms**

#### Training Config

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Scheduler | CosineAnnealingLR |
| Loss | Focal Loss (γ=1.5) + BCE auxiliary |
| Sampler | WeightedRandomSampler (soft, power=0.5) |
| Epochs | 20 |
| Batch size | 16 |

#### Results

| Metric | Value |
|--------|-------|
| Accuracy | 0.4891 |
| Sensitivity | 0.5157 |
| Specificity | 0.6238 |
| **ICBHI Score** | **0.5698** |

#### Analysis
Reasonable specificity but poor sensitivity, especially on crackles (often misclassified as normal). Without pre-trained PANNs weights (e.g., from AudioSet), the randomly initialized CNN6 encoder generalizes poorly on the limited ICBHI data.

---

### Approach 2 — EfficientNet-B0 on Log-Mel Spectrograms

**Notebooks:** `efficientnet_b0_v1.ipynb` (baseline), `efficientnet_b0_v2.ipynb` (improved)

CNN-based transfer learning treating spectrograms as images.

#### Why EfficientNet-B0?
- Log-mel spectrograms are 2D (time × frequency) — naturally suited for image CNNs
- ImageNet pre-training enables faster convergence and better generalization on small datasets
- Lightweight architecture reduces overfitting risk on ICBHI's limited data

#### Preprocessing Pipeline
```
Audio (.wav)
  → Cycle segmentation (ICBHI annotations)
  → Cyclic padding (8 seconds)
  → Log-mel spectrogram (128 mel bands)
  → Normalization + Augmentation
  → EfficientNet-B0
  → 4-class classification
```

#### Version 1 — Baseline

| Component | Detail |
|-----------|--------|
| Backbone | EfficientNet-B0 (ImageNet pre-trained) |
| Loss | Focal Loss (γ=2.0) + class weights |
| Optimizer | AdamW (lr=1e-4, wd=1e-4) |
| Augmentation | SpecAugment + Gain + Gaussian noise |
| Epochs | 50 |

| Metric | Value |
|--------|-------|
| **ICBHI Score** | **0.6347** |
| Sensitivity | 0.5709 |
| Specificity | 0.6985 |

#### Version 2 — Improvements

Techniques added over V1:
- **Mixup augmentation (α=0.4):** blends two random samples to smooth decision boundaries
- **Warmup LR + Cosine Decay:** linear warmup over 5 epochs → cosine decay
- **Early Stopping (patience=10):** halted at epoch 28 instead of 80
- **Label Smoothing (ε=0.1):** improves probability calibration for threshold tuning

| Metric | V1 | V2 |
|--------|----|----|
| **ICBHI Score** | 0.6347 | **0.6450** |
| Sensitivity | 0.5709 | **0.6440** |
| Specificity | **0.6985** | 0.6460 |
| Epochs run | 50 | 28 |

---

### Approach 3 — Audio Spectrogram Transformer (AST)

**Notebook:** `ast_transformer_approach.ipynb`

Fine-tuning a transformer pre-trained on AudioSet for respiratory sound classification, using the [ICBHI-AST-SAM](https://github.com/Atakanisik/ICBHI-AST-SAM) repository as the starting point.

#### Why AST?
The Audio Spectrogram Transformer (AST) treats the spectrogram as a sequence of patches and applies self-attention across all time-frequency positions — a fundamentally different inductive bias compared to CNNs. Pre-training on AudioSet (2M audio clips) provides strong audio representations before fine-tuning on the small ICBHI dataset.

#### Architecture

| Component | Detail |
|-----------|--------|
| Backbone | AST (`MIT/ast-finetuned-audioset-10-10-0.4593`) |
| Feature extraction | `ASTFeatureExtractor` on 8s cyclic-padded waveforms at 16 kHz |
| Classifier head | Linear layer on mean-pooled hidden states |
| Fine-tuning | End-to-end from epoch 1 |

#### Experiments

Four training recipes were explored incrementally:

| Experiment | Key Change | ICBHI Score | Se | Sp |
|------------|-----------|-------------|-----|-----|
| Reproduced baseline | AdamW + CrossEntropy + CosineAnnealingLR | 0.6751 | 0.68 | 0.67 |
| EMA + bias calibration | EMA (decay=0.999) + normal-class bias tuning | 0.6716 | 0.72 | 0.63 |
| Focal Loss + EMA | Focal Loss (γ=2) + soft sampler (power=0.4) + EMA | 0.6763 | 0.65 | 0.70 |
| **SpecAugment + EMA** | Time/frequency masking on features + EMA + bias | **0.6835** | **0.68** | **0.68** |

Paper baseline reference: **0.6810** (Se=0.68, Sp=0.68)

#### Best Configuration

| Parameter | Value |
|-----------|-------|
| Augmentation | SpecAugment (time + frequency masking on precomputed features) |
| Optimizer | AdamW |
| Scheduler | CosineAnnealingLR |
| Loss | CrossEntropy (label smoothing=0.08) |
| Sampler | WeightedRandomSampler (soft, power=0.4) |
| EMA decay | 0.999 |
| Evaluation | Bias-calibrated argmax |

#### Analysis
SpecAugment + EMA slightly surpasses the published paper baseline (+0.0025 ICBHI score). The main challenge is that heavy class rebalancing (sampler power=1.0) improves sensitivity at the cost of specificity; a softer power (0.4) provides a better Se/Sp balance. The AST's AudioSet pre-training gives it a decisive advantage over the randomly initialized CNN6 encoder in Approach 1.

---

## Summary Comparison

| Approach | ICBHI Score | Sensitivity | Specificity |
|----------|-------------|-------------|-------------|
| PANNs CNN6 + BiGRU + Attention | 0.5698 | 0.5157 | 0.6238 |
| EfficientNet-B0 V1 | 0.6347 | 0.5709 | 0.6985 |
| EfficientNet-B0 V2 | 0.6450 | 0.6440 | 0.6460 |
| AST (Reproduced Baseline) | 0.6751 | 0.6800 | 0.6700 |
| **AST + SpecAugment + EMA** | **0.6835** | **0.6800** | **0.6800** |

**Key takeaways:**
- Transfer learning from large-scale audio data (AudioSet) consistently outperforms task-specific architectures trained from scratch
- The AST transformer achieves the best overall balance between sensitivity and specificity
- EfficientNet-B0 offers a strong CNN baseline with faster training and simpler deployment

---

## Tech Stack

`Python` · `PyTorch` · `HuggingFace Transformers` · `librosa` · `scikit-learn` · `Kaggle GPU`

---

## Key Concepts

| Term | Definition |
|------|-----------|
| **ICBHI Score** | Mean of sensitivity and specificity: `(Se + Sp) / 2` |
| **Sensitivity** | True positive rate for abnormal cycles |
| **Specificity** | True positive rate for normal cycles |
| **Cyclic Padding** | Repeating the audio signal cyclically to reach a fixed length |
| **Focal Loss** | Loss that down-weights easy examples to focus training on hard ones |
| **Log-Mel Spectrogram** | 2D time-frequency representation scaled to the Mel perceptual scale |
| **AST** | Audio Spectrogram Transformer — treats spectrograms as patch sequences for self-attention |
| **EMA** | Exponential Moving Average of model weights — stabilizes evaluation metrics |
| **SpecAugment** | Data augmentation masking random time and frequency bands |
