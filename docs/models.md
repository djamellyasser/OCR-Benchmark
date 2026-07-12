# Benchmarked Models

Five OCR engines are evaluated by the benchmark suite. Three docTR-based
models share the same detection architecture (DBNet) but differ in their
recognition backbone; PP-OCRv4 and TrOCR are entirely separate stacks.

---

## 1. PP-OCRv4

| Field | Value |
|---|---|
| **Provider** | PaddleOCR / Baidu |
| **Detection** | Differentiable Binarization (DBNet) — PP-OCRv4 variant |
| **Recognition** | PP-OCRv4 CRNN + attention |
| **Runtime** | `rapidocr_onnxruntime` (100 % ONNX) |
| **Source** | `monkt/paddleocr-onnx` on HF Hub |
| **Multilingual** | Yes — separate detection/recognition models per language downloaded on demand |

**Strengths**
- Fully ONNX — no PyTorch dependence, fastest to install and run
- Excellent English + Arabic support (dedicated Arabic model)
- Low inference time (12–18 s on a 4-page A4 document CPU)
- Mature ecosystem with good defaults

**Limitations**
- Most conservative detector — consistently finds the fewest text regions
  of all five engines (e.g. 86 vs 370+ on `iatf.pdf`)
- Combined pipeline is a black box; hard to swap detection or recognition
  individually
- Detection is not as fine-grained as docTR's DBNet; tends to merge
  nearby words into one box

---

## 2. TrOCR + DBNet

| Field | Value |
|---|---|
| **Provider** | Microsoft (TrOCR) + docTR (DBNet) |
| **Detection** | DBNet (`db_resnet34`) via docTR |
| **Recognition** | TrOCR (`microsoft/trocr-base-printed`) via HuggingFace `transformers` |
| **Runtime** | PyTorch + `optimum[onnxruntime]` (ONNX export) |
| **Source** | `microsoft/trocr-base-printed` on HF Hub |

**Strengths**
- TrOCR is a Transformer-based recogniser trained on printed text —
  strong at deciphering challenging fonts, small print, and degraded
  documents
- DBNet detection provides precise per-word bounding boxes
- Uses ONNX Runtime for inference after initial export (once cached)

**Limitations**
- **Extremely slow** — ~1 s per detected crop. A 4-page document with
  ~400 words takes ~400 s (6–7 min). This is the biggest runtime
  bottleneck in the suite
- Requires PyTorch for model export and the docTR detection pipeline
- Detection is per-crop; no batching, so GPU utilisation is poor
- The `trocr-base-printed` model was not part of the original TrOCR
  training setup (the `encoder.pooler` weights are randomly
  initialised)

---

## 3. PARSeq + DBNet

| Field | Value |
|---|---|
| **Provider** | docTR / Mindee |
| **Detection** | DBNet (`db_resnet50`) |
| **Recognition** | PARSeq — Permutation-Aware Sequence Prediction |
| **Runtime** | PyTorch |
| **Source** | `python-doctr` package (pretrained weights) |

**Strengths**
- State-of-the-art recognition accuracy among the docTR models
- Context-aware: uses permutation language modelling to resolve
  ambiguous characters
- Detection uses the largest backbone (`db_resnet50`) — best at
  finding fine-grained text regions

**Limitations**
- Slowest docTR model (23–70 s on CPU) — the PARSeq recogniser is
  more computationally expensive than CRNN
- PyTorch required
- Moderate over-detection on form-like layouts (borders, lines,
  noise detected as text)

---

## 4. DBNet + CRNN

| Field | Value |
|---|---|
| **Provider** | docTR / Mindee |
| **Detection** | DBNet (`db_resnet34`) |
| **Recognition** | CRNN (`crnn_vgg16_bn`) — Convolutional Recurrent Neural Network |
| **Runtime** | PyTorch |
| **Source** | `python-doctr` package (pretrained weights) |

**Strengths**
- Classic two-stage pipeline; widely studied and well-understood
- Good balance of speed and accuracy (~13 s on CPU for 4 pages)
- Robust detection with `db_resnet34`
- Most lines detected of all engines on `iatf.pdf` (371)

**Limitations**
- CRNN recognition is less accurate than PARSeq or TrOCR on
  challenging text (no language model, purely visual)
- VGG-16 backbone is relatively large compared to MobileNet
- Over-detection on form-like layouts (same as all docTR DBNet
  variants)

---

## 5. MobileNetV3 + CRNN

| Field | Value |
|---|---|
| **Provider** | docTR / Mindee |
| **Detection** | DBNet (`db_mobilenet_v3_large`) |
| **Recognition** | CRNN (`crnn_mobilenet_v3_large`) |
| **Runtime** | PyTorch |
| **Source** | `python-doctr` package (pretrained weights) |

**Strengths**
- **Fastest docTR model** (6–15 s on CPU) — MobileNet backbones are
  lightweight by design
- Good accuracy for a lightweight model; comparable to DBNet+CRNN
  on clean documents
- Lowest compute footprint among the PyTorch engines
- Best choice for CPU-only deployment where docTR accuracy is
  needed but latency matters

**Limitations**
- CRNN recognition (same as DBNet+CRNN) — less accurate than PARSeq
- Lightweight detector misses some small / low-contrast text regions
- Still requires PyTorch (unlike PP-OCRv4)
- Over-detection similar to other docTR models

---

## Quick comparison

| Model | Detection | Recognition | Lines (iatf) | CPU time | GPU | ONNX-only |
|---|---|---|---|---|---|---|
| PP-OCRv4 | DBNet-v4 | CRNN+Attn | 86 | 12–18 s | optional | **Yes** |
| TrOCR | DBNet-34 | Transformer | 372 | ~406 s | yes | export only |
| PARSeq | DBNet-50 | PARSeq | 289 | 23–70 s | yes | No |
| DBNet+CRNN | DBNet-34 | CRNN-VGG16 | 371 | ~13 s | yes | No |
| MobileNetV3 | DBNet-MNV3 | CRNN-MNV3 | 376 | 6–15 s | yes | No |

Picking a model depends on the trade-off you need: PP-OCRv4 is
lightest and dependency-free but misses text; docTR models find more
text but need PyTorch; TrOCR is the most accurate recogniser but is
prohibitively slow on CPU.

---

## Confidence score

Every result line in the output JSON and CSV carries a
`confidence_score` between 0 and 1, but **the computation differs
per engine**. The scores are **not directly comparable** across
models — only within rows of the same engine.

### How each engine computes it

| Engine | Aggregation | Source | Meaning |
|---|---|---|---|
| PP-OCRv4 | `mean` | RapidOCR CTC decoder | Mean per-character max-softmax of the recognised string |
| TrOCR | `mean` | docTR DBNet detector | **Detection** probability‑map activation inside the bounding box — NOT a recognition score |
| PARSeq | `mean` | docTR PARSeq post‑processor | Mean per‑token max‑softmax up to EOS (clipped to [0,1]) |
| DBNet+CRNN | `min` | docTR CRNN CTC post‑processor | Worst‑character per‑timestep max‑softmax (most conservative) |
| MobileNetV3 | `min` | docTR CRNN CTC post‑processor | Same as DBNet+CRNN |

**PP-OCRv4** (`rapidocr_onnxruntime`):
The CTC decoder computes the max softmax probability at each
non‑blank, non‑duplicate timestep, then averages them:

```
confidence = mean( max_softmax(t) for t in selected_timesteps )
```

**TrOCR**:
The docTR DBNet detector returns a probability map where each pixel
estimates the likelihood of being inside a text region. The
confidence is the mean of that map over the detected bounding box:

```
confidence = mean( probability_map[x1:x2, y1:y2] )
```

This is a **detection** score — it says "how likely this region
contains text", not "how well the text was read". TrOCR itself does
not expose a recognition confidence.

**PARSeq**:
The autoregressive decoder outputs a softmax distribution at each
token position. The confidence is the mean of the max probabilities
across positions up to the end‑of‑sequence token:

```
confidence = mean( max_softmax(pos) for pos in [0..EOS) )
```

**DBNet+CRNN** (and **MobileNetV3**):
The CTC decoder outputs a softmax at each timestep. The confidence
is the **minimum** of the per‑timestep max probabilities:

```
confidence = min( max_softmax(t) for t in all_timesteps )
```

Using `min` means the whole word is penalised by its least confident
character — a single ambiguous character drags the score down.
This is stricter than the mean used by PP-OCRv4 and PARSeq.

### Important caveats

1. **TrOCR confidence is not a recognition score.** It reflects
   *detection* quality only. A high TrOCR confidence means the
   detector was sure a text region exists; it says nothing about
   whether the recognised text is accurate.

2. **Mean vs. min changes scale.** PP-OCRv4 and PARSeq use `mean`,
   which is pulled up by high‑confidence characters. DBNet+CRNN and
   MobileNetV3 use `min`, which bottoms out on the weakest
   character. For identical recognition quality, the CRNN engines
   will *always* report lower confidence than PARSeq or PP-OCRv4.

3. **Different vocabularies.** Each model's softmax distribution is
   over a different character set (PP-OCRv4: ~6 000 Chinese + Latin
   chars; docTR: ~100 Latin + digits; TrOCR: ~50 000 subword
   tokens). Confidence magnitude is influenced by vocabulary size —
   larger vocabularies tend to produce lower per‑class probabilities.

4. **No ground truth.** These are purely *model‑internal* signals,
   not accuracy metrics. A high confidence does not guarantee
   correct text, and a low confidence does not guarantee an error.
