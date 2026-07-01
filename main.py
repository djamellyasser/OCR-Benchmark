#!/usr/bin/env python3
"""LightweightPdfOCR — Multi-Model PDF OCR Benchmarking Suite.

A modular, ONNX Runtime-based OCR benchmarking system that sequentially
evaluates 5 pre-trained models and produces a comprehensive comparison.

Models
------
  1. PP-OCRv4     — rapidocr_onnxruntime (DBNet + CRNN, fully ONNX)
  2. TrOCR        — HuggingFace transformers + optimum ONNX export
  3. PARSeq       — docTR (PyTorch, no PaddlePaddle)
  4. DBNet+CRNN   — docTR (standard)
  5. MobileNetV3  — docTR (lightweight CPU-optimised)

Usage
-----
    # Sequential 5-model benchmark
    python main.py /path/to/doc.pdf --benchmark5 --output-dir ./results

    # Single-model OCR (legacy)
    python main.py doc.pdf --lang en --output-json result.json

    # Compare two JSON files
    python main.py --compare ref.json cand.json

    # Full help
    python main.py --help
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List

from src.core.benchmark import DEFAULT_MODELS, MultiModelBenchmark
from src.core.config import OCRConfig
from src.core.engine import OCREngine, BenchmarkRunner, BenchmarkDocumentResult
from src.core.ocr_engine import ENGINE_REGISTRY
from src.parsers.pdf_parser import PDFParser
from src.utils.exceptions import OCRError
from src.utils.formatter import OCRFormatter
from src.utils.comparator import OCRComparator
from src.utils.json_helper import MultiModelCSVWriter
from src.utils.models import DocumentResult, PageResult

# ======================================================================
# Single-model pipeline  (legacy)
# ======================================================================

class OCRPipeline:
    """Legacy single-model pipeline (kept for backward compatibility)."""

    def __init__(self, config: OCRConfig) -> None:
        self._config = config
        self._engine = OCREngine(config)
        self._parser = PDFParser(dpi=config.pdf_dpi)

    def run(self, pdf_path: str | Path) -> DocumentResult:
        pdf_path = str(pdf_path)
        t_start = time.perf_counter()
        pages: List[PageResult] = []
        total_lines = 0

        for img_bgr, width, height in self._parser.stream_pages(pdf_path):
            page_num = len(pages) + 1
            t_page = time.perf_counter()
            lines = self._engine.predict(img_bgr)
            elapsed = time.perf_counter() - t_page
            pages.append(
                PageResult(
                    page_number=page_num,
                    lines=lines,
                    elapsed_sec=round(elapsed, 3),
                    page_width=width,
                    page_height=height,
                )
            )
            total_lines += len(lines)

        total_elapsed = round(time.perf_counter() - t_start, 3)
        return DocumentResult(
            pdf_path=pdf_path,
            total_pages=len(pages),
            total_lines=total_lines,
            total_elapsed_sec=total_elapsed,
            pages=pages,
        )


# ======================================================================
# CLI
# ======================================================================

def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Lightweight PDF OCR — multi-model benchmarking suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "pdf", type=str, nargs="?", default=None,
        help="Path to the PDF file.",
    )

    # ----- Shared options -----
    parser.add_argument(
        "--lang", "-l", type=str, default="en",
        help="Language preset (default: en).",
    )
    parser.add_argument(
        "--cuda", action="store_true",
        help="Attempt to use CUDAExecutionProvider.",
    )
    parser.add_argument(
        "--dpi", type=int, default=300,
        help="PDF rasterisation DPI (default: 300).",
    )
    parser.add_argument(
        "--threads", type=int, default=-1,
        help="ONNX Runtime intra-op threads.",
    )

    # ----- Single-model output -----
    parser.add_argument(
        "--output-json", type=str, default=None,
        help="Path to write structured JSON output.",
    )
    parser.add_argument(
        "--output-text", type=str, default=None,
        help="Path to write extracted plain text.",
    )

    # ----- 5-model benchmark mode -----
    parser.add_argument(
        "--benchmark5", action="store_true",
        help="Run sequential 5-model benchmark.",
    )
    parser.add_argument(
        "--models", type=str, nargs="+",
        default=None,
        help="Models to evaluate (default: all 5). "
             f"Choices: {list(ENGINE_REGISTRY)}",
    )
    parser.add_argument(
        "--output-dir", type=str, default="./benchmark_results",
        help="Directory for per-model JSONs and CSV (default: ./benchmark_results).",
    )

    # ----- Compare mode -----
    parser.add_argument(
        "--compare", type=str, nargs=2,
        metavar=("REF_JSON", "CAND_JSON"), default=None,
        help="Compare two OCR JSON files.",
    )

    # ----- Behaviour -----
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress stdout report.",
    )

    return parser


# ------------------------------------------------------------------
# Mode handlers
# ------------------------------------------------------------------

def _run_ocr(args: argparse.Namespace) -> int:
    config = OCRConfig(
        model_name="PP-OCRv4",
        lang=args.lang,
        use_cuda=args.cuda,
        pdf_dpi=args.dpi,
        intra_op_num_threads=args.threads,
        print_verbose=False,
    )
    pipeline = OCRPipeline(config)

    print(
        f"[INFO] Processing {args.pdf!r}  lang={args.lang}  dpi={args.dpi}",
        file=sys.stderr,
    )

    try:
        result = pipeline.run(args.pdf)
    except OCRError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if not args.quiet:
        OCRFormatter.print_report(result)

    if args.output_json is not None:
        file_name = Path(args.pdf).name
        OCRFormatter.write_benchmark_json(
            result, config.model_name, file_name, args.output_json,
        )
        print(f"[INFO] JSON → {args.output_json}", file=sys.stderr)

    if args.output_text is not None:
        OCRFormatter.write_text(result, args.output_text)
        print(f"[INFO] Text → {args.output_text}", file=sys.stderr)

    print(
        f"[INFO] Done. {result.total_pages} pages, "
        f"{result.total_lines} lines, {result.total_elapsed_sec:.2f}s",
        file=sys.stderr,
    )
    return 0


def _run_benchmark5(args: argparse.Namespace) -> int:
    model_names = args.models or DEFAULT_MODELS
    outdir = args.output_dir

    print(
        f"[INFO] 5-Model Benchmark: {args.pdf!r}  models={model_names}",
        file=sys.stderr,
    )
    print(f"[INFO] Output dir: {outdir}", file=sys.stderr)

    runner = MultiModelBenchmark(
        model_names=model_names,
        lang=args.lang,
        use_cuda=args.cuda,
        dpi=args.dpi,
        threads=args.threads,
    )

    try:
        bench_result = runner.run(args.pdf)
    except OCRError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    # ---- Terminal report ----
    if not args.quiet:
        OCRFormatter.print_multi_benchmark(bench_result)

    # ---- Write per-model JSONs ----
    json_paths = OCRFormatter.write_all_benchmark_jsons(bench_result, outdir)
    for mname, path in json_paths.items():
        print(f"[INFO] JSON → {path}  ({bench_result.results[mname].total_lines} lines)",
              file=sys.stderr)

    # ---- Generate multi-model CSV ----
    csv_path = str(Path(outdir) / "multi_model_comparison.csv")
    MultiModelCSVWriter.from_file_map(json_paths, csv_path)

    print(
        f"\n[INFO] Benchmark complete. "
        f"Models run: {len(bench_result.evaluation_order)}  "
        f"Output: {outdir}",
        file=sys.stderr,
    )
    return 0


def _run_compare(args: argparse.Namespace) -> int:
    ref_path, cand_path = args.compare
    try:
        with open(ref_path, "r", encoding="utf-8") as f:
            ref_dict = json.load(f)
        with open(cand_path, "r", encoding="utf-8") as f:
            cand_dict = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"[ERROR] Failed to read JSON files: {exc}", file=sys.stderr)
        return 1

    comparator = OCRComparator()
    try:
        diff = comparator.compare(
            ref_dict, cand_dict,
            ref_label=ref_path,
            cand_label=cand_path,
        )
    except Exception as exc:
        print(f"[ERROR] Comparison failed: {exc}", file=sys.stderr)
        return 1

    print(comparator.summary_text(diff))
    return 0


# ======================================================================
# Entry point
# ======================================================================

def main() -> int:
    parser = _build_argument_parser()
    args = parser.parse_args()

    if args.compare is not None:
        return _run_compare(args)

    if args.benchmark5:
        if args.pdf is None:
            parser.print_help()
            return 1
        return _run_benchmark5(args)

    if args.pdf is None:
        parser.print_help()
        return 1

    return _run_ocr(args)


if __name__ == "__main__":
    sys.exit(main())
