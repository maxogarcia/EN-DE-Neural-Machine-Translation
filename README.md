# English → German Neural Machine Translation

Fine-tuning `Helsinki-NLP/opus-mt-en-de` on WMT24 News Commentary for English → German translation.

**Authors:** Aaron Yalong, Max Garcia  
**Course:** CMPE 252 — Artificial Intelligence and Data Engineering, San José State University  
**Term:** Spring 2026

---

## Results

| Split | BLEU Score |
|---|---|
| Validation | **32.41** |
| Test (held-out) | **32.22** |

Training ran for ~207 minutes on a Google Colab **NVIDIA A100-SXM4-40GB** GPU.

---

## Training Curves

![Training Curves](figures/training_curves.png)

Loss decreases smoothly across all 6 epochs with no divergence. BLEU improvement is rapid in epochs 1–3 as pretrained weights adapt to the news domain, then plateaus — typical behavior when fine-tuning from a strong multilingual prior.

---

## Attention Visualization

![Attention Visualization](figures/attention_visualization.png)

Decoder cross-attention heatmap (Layer 6, Head 1) for a held-out test sentence. The near-diagonal pattern confirms the model has learned monotone word-level alignment. Red outlines mark the strongest attention peak per target token. Compound German tokens (*aufge* + *taucht* → "appeared") correctly share attention mass over the same source token.

---

## Overview

This project implements a Neural Machine Translation (NMT) system by fine-tuning a pretrained
[MarianMT](https://huggingface.co/Helsinki-NLP/opus-mt-en-de) encoder-decoder Transformer on
the **WMT24 News Commentary v18.1** parallel corpus (437K EN-DE sentence pairs).

**Architecture:** MarianMT uses multi-head self-attention in the encoder and masked self-attention
plus **encoder-decoder cross-attention** in the decoder — allowing the decoder to dynamically attend
over all encoder hidden states at each generation step. This directly addresses the information
bottleneck of vanilla seq2seq RNNs, which must compress the entire source sentence into a single
fixed-size vector.

---

## Dataset

| | |
|---|---|
| **Corpus** | WMT24 News Commentary v18.1 |
| **Source** | https://www2.statmt.org/wmt24/mtdata/ |
| **Language pair** | English → German |
| **Training pairs** | 431,793 (after quality filtering) |
| **Validation pairs** | 2,000 |
| **Test pairs** | 2,000 |

Quality filtering removes empty pairs, sentences longer than 80 words, and pairs with
implausible DE/EN length ratios (outside [0.5, 2.0]).

---

## Model

| | |
|---|---|
| **Checkpoint** | `Helsinki-NLP/opus-mt-en-de` |
| **Architecture** | MarianMT (encoder-decoder Transformer) |
| **Parameters** | 133,905,920 |
| **Encoder layers** | 6 |
| **Decoder layers** | 6 |
| **Tokenizer** | SentencePiece BPE (58,101 vocab) |

---

## Key Hyperparameters

| Hyperparameter | Value |
|---|---|
| Learning rate | 3e-5 |
| LR schedule | Cosine with 500 warmup steps |
| Effective batch size | 64 (16 per device × grad accum 4) |
| Max sequence length | 256 tokens |
| Epochs | 6 (early stopping, patience=3) |
| Label smoothing | 0.1 |
| Beam width | 8 |
| Length penalty | 0.6 |
| no_repeat_ngram_size | 3 |
| Mixed precision | fp16 |

---

## Sample Translations

```
EN  : Diplomacy has gained momentum among bitter foes; cracks have appeared among close friends.
REF : Zwischen erbitterten Feinden erblüht die Diplomatie, zwischen engen Freunden entstehen Risse.
HYP : Die Diplomatie hat unter bitteren Feinden an Dynamik gewonnen; unter engen Freunden sind Risse aufgetaucht.

EN  : Keynes' solution was an international clearing union (ICU) to which all major economies would subscribe.
REF : Keynes' Lösung war eine internationale Clearing-Union (ICU), an der sich alle bedeutenden Volkswirtschaften beteiligen sollten.
HYP : Keynes Lösung war eine internationale Clearingunion (ICU), der sich alle großen Volkswirtschaften anschließen würden.
```

---

## Repository Structure

```
├── NLP_Project2_EN_DE_NMT.ipynb   # Main notebook — full pipeline
├── README.md                       # This file
└── figures/
    ├── training_curves.png         # Loss & BLEU across 6 training epochs
    └── attention_visualization.png # Decoder cross-attention heatmap
```

---

## How to Run

### Google Colab (recommended)

1. Open `NLP_Project2_EN_DE_NMT.ipynb` in Google Colab
2. Switch to **T4 GPU** (or A100): Runtime → Change runtime type
3. Run all cells — dataset downloads automatically (~50MB)

### Local

```bash
pip install datasets transformers sacrebleu sentencepiece evaluate accelerate
jupyter notebook NLP_Project2_EN_DE_NMT.ipynb
```

> **Note:** Training on CPU will be very slow (~10+ hours). GPU strongly recommended.

---

## Dependencies

```
torch>=2.0
transformers>=4.40
datasets>=2.18
evaluate>=0.4
sacrebleu>=2.3
sentencepiece>=0.1.99
accelerate>=0.27
numpy, pandas, matplotlib
```

---

## References

- Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Junczys-Dowmunt et al. (2018). [Marian: Fast Neural Machine Translation in C++](https://arxiv.org/abs/1804.00247)
- Helsinki-NLP. [opus-mt-en-de on HuggingFace](https://huggingface.co/Helsinki-NLP/opus-mt-en-de)
- WMT24 General MT Track. [https://www2.statmt.org/wmt24/mtdata/](https://www2.statmt.org/wmt24/mtdata/)
- HuggingFace. [Translation fine-tuning tutorial](https://github.com/huggingface/notebooks/blob/main/examples/translation.ipynb)
- Post (2018). [A Call for Clarity in Reporting BLEU Scores](https://arxiv.org/abs/1804.08771) — SacreBLEU
