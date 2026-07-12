# OCR-Benchmark

Multi-model ONNX OCR benchmarking suite that sequentially evaluates 5 pre-trained OCR engines on PDF documents and produces structured per-model JSON outputs + comparison CSV reports.

## Architecture

```
ocr-doker/
├── app.py                    # Streamlit dashboard UI
├── main.py                   # CLI entry point
├── requirements.txt
├── outputs/                  # Per-file results (gitignored)
├── benchmark_results/        # CLI output directory (gitignored)
│
├── src/
│   ├── core/
│   │   ├── benchmark.py      # Multi-model orchestrator with progress callback
│   │   ├── config.py         # OCRConfig, LanguagePreset, HF downloader
│   │   ├── engine.py         # Legacy single-engine + dual-model benchmark
│   │   └── ocr_engine.py     # Abstract base + 5 engine implementations
│   │
│   ├── parsers/
│   │   └── pdf_parser.py     # PyMuPDF in-memory rasterizer
│   │
│   └── utils/
│
├── notebooks/
│   └── vlm_ocr_comparison.ipynb  # VLM vs OCR-only (Mistral, Gemma)
│       ├── comparator.py     # JSON diff (SequenceMatcher, bbox distance)
│       ├── exceptions.py     # Custom exception hierarchy
│       ├── formatter.py      # JSON/text output + multi-model report
│       ├── json_helper.py    # Multi-model CSV writer
│       └── models.py         # OCRResultLine, PageResult, DocumentResult, etc.
```

## Models

| # | Model | Lines (iatf.pdf) | Time | Engine |
|---|-------|------------------|------|--------|
| 1 | **PP-OCRv4** | 86 | 12–18 s | `rapidocr_onnxruntime` (fully ONNX) |
| 2 | **TrOCR** | 372 | 406 s | DBNet detection + `transformers` TrOCR via `optimum[onnxruntime]` |
| 3 | **PARSeq** | 289 | 23–70 s | `python-doctr` (DBNet + PARSeq) |
| 4 | **DBNet+CRNN** | 371 | 13 s | `python-doctr` (DBNet + CRNN) |
| 5 | **MobileNetV3** | 376 | 6–15 s | `python-doctr` (lightweight) |

> *Times are CPU-only on an Intel i7-10850H. Lines vary because each model detects text regions differently — PP-OCRv4 is the most conservative; docTR models over-detect on form-like layouts. TrOCR previously produced 4 lines (garbage); the DBNet detection backbone was added in v2 to give meaningful per-word output — at the cost of ~1 s per word.*

### Engine lifecycle (strict)

Each model follows: `create_engine → _build() → [predict_page() per page] → close()`
Models are fully destroyed (memory freed) before the next one starts.

## Usage

### CLI (single or multi-model)

```bash
# 5-model benchmark
python main.py doc.pdf --benchmark5

# Single model
python main.py doc.pdf --output-json result.json

# Select specific models
python main.py doc.pdf --benchmark5 --models "PP-OCRv4" "MobileNetV3"

# Compare two JSON outputs
python main.py --compare ref.json cand.json

# Help
python main.py --help
```

### VLM comparison notebook

```bash
pip install jupyter matplotlib accelerate bitsandbytes sentencepiece
jupyter notebook notebooks/vlm_ocr_comparison.ipynb
```

Compares **MobileNetV3** (OCR-only) with **LLaVA-NeXT-Mistral-7B** and
**Gemma-3-4B** on the same PDFs.  Same JSON/CSV output format; adds
confidence histograms, Jaccard text-overlap, and timing comparisons.
Requires ~4 GB VRAM for 4-bit quantised inference (falls back to CPU).
See `docs/models.md` § *Confidence score* for caveats on cross-model
comparability.

### Streamlit dashboard

```bash
pip install streamlit
python3 -m streamlit.web.cli run app.py
```

Upload multiple PDFs, configure settings in the sidebar, then click **Start Benchmarking**. Each file is processed sequentially (5 models per file). Download per-file CSV reports or ZIP bundles of all JSONs.

### Output structure

```
outputs/<pdf_name>/
├── PP-OCRv4.json
├── TrOCR.json
├── PARSeq.json
├── DBNet_CRNN.json
├── MobileNetV3.json
└── <pdf_name>_comparison_report.csv
```

JSON schema (per model):
```json
{
  "model_name": "PP-OCRv4",
  "file_name": "doc.pdf",
  "elapsed_seconds": 12.345,
  "extracted_data": [
    {
      "page_number": 1,
      "text": "...",
      "bounding_box": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]],
      "confidence_score": 0.9876
    }
  ]
}
```

CSV columns: `File_Name, Page_Number, [Model]_Text ×5, [Model]_Confidence ×5, Similarity_To_Baseline_Ratio, [Model]_Time_s ×5`

## Installation

```bash
git clone https://github.com/djamellyasser/OCR-Benchmark.git
cd OCR-Benchmark
pip install -r requirements.txt
```

### Optional dependencies

```bash
# TrOCR engine (recognition + DBNet detection)
pip install torch transformers "optimum[onnxruntime]" python-doctr

# docTR engines (PARSeq, DBNet+CRNN, MobileNetV3)
pip install python-doctr
```

## Requirements

- Python ≥ 3.10
- ONNX Runtime ≥ 1.27
- PyMuPDF ≥ 1.23 (in-memory PDF rasterization)
- rapidocr_onnxruntime ≥ 1.3 (PP-OCRv4)

See `requirements.txt` for full list.

## Key fixes applied

- **TrOCR import**: `ORTModelForVision2Seq` lives in `optimum.onnxruntime`, not `optimum.onnx`
- **TrOCR export**: removed invalid `from_transformers=` kwarg; use `export=True` only
- **TrOCR detection backbone**: TrOCR is recognition-only; was returning 1 garbled string per page. Added docTR DBNet detection (`db_resnet34`) to find text regions first, then recognise each crop. 93× line improvement on iatf.pdf (4 → 372).
- **docTR parameter**: fixed `rec_arch=` → `reco_arch=` (was silently falling back to default CRNN for all three docTR engines)
- **Graceful missing torch**: all `close()` methods wrap `import torch` in try/except so missing PyTorch doesn't crash the pipeline
