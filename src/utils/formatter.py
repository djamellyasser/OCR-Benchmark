"""Output formatting and serialisation for OCR results.

Provides JSON export (single and multi-model), plain-text extraction,
and pretty-printing for :class:`~src.utils.models.DocumentResult` and
:class:`~src.utils.models.MultiModelBenchResult`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils.models import DocumentResult, MultiModelBenchResult


class OCRFormatter:
    """Stateless formatter for converting OCR results into output formats."""

    # ------------------------------------------------------------------
    # Pretty-print
    # ------------------------------------------------------------------

    @staticmethod
    def print_report(result: DocumentResult) -> None:
        """Print a human-readable OCR report to stdout."""
        print("=" * 72)
        print(f"  PDF: {result.pdf_path}")
        print(f"  Pages: {result.total_pages}  |  "
              f"Lines: {result.total_lines}  |  "
              f"Time: {result.total_elapsed_sec:.2f}s")
        print("=" * 72)

        for page in result.pages:
            print(f"\n--- Page {page.page_number} "
                  f"({page.elapsed_sec:.3f}s, {len(page.lines)} lines) ---")
            for idx, line in enumerate(page.lines, start=1):
                bbox_str = " ".join(
                    f"({int(x)},{int(y)})" for x, y in line.bbox
                )
                print(
                    f"  [{idx:3d}] "
                    f"conf={line.confidence:.3f}  "
                    f"bbox=[{bbox_str}]"
                )
                print(f"         {line.text}")

        print("\n" + "=" * 72)
        print(f"  SUMMARY: {result.total_pages} pages, "
              f"{result.total_lines} lines, "
              f"{result.total_elapsed_sec:.2f}s total")
        print("=" * 72)

    @staticmethod
    def print_multi_benchmark(result: MultiModelBenchResult) -> None:
        """Print a side-by-side multi-model benchmark report."""
        sep = "=" * 72
        print(sep)
        print(f"  MULTI-MODEL BENCHMARK: {result.file_name}")
        print(sep)
        for mname in result.evaluation_order:
            r = result.results[mname]
            print(f"  {mname:20s}  {r.total_lines:4d} lines  "
                  f"  {r.total_elapsed_sec:8.3f}s")
        print(sep)

        num_pages = max(
            len(result.results[m].pages) for m in result.evaluation_order
        ) if result.evaluation_order else 0

        for pn in range(1, num_pages + 1):
            print(f"\n  --- Page {pn} ---")
            header = "  " + "  |  ".join(
                f"{m:>20s}" for m in result.evaluation_order
            )
            print(header)
            sep_line = "  " + "-" * (22 * len(result.evaluation_order) + 3)
            print(sep_line)

            max_lines = 0
            page_times = {}
            for mname in result.evaluation_order:
                r = result.results[mname]
                pg = r.pages[pn - 1] if pn <= len(r.pages) else None
                if pg is not None:
                    max_lines = max(max_lines, len(pg.lines))
                    page_times[mname] = pg.elapsed_sec

            for li in range(max_lines):
                parts = []
                for mname in result.evaluation_order:
                    r = result.results[mname]
                    pg = r.pages[pn - 1] if pn <= len(r.pages) else None
                    if pg and li < len(pg.lines):
                        t = pg.lines[li].text[:36]
                        c = pg.lines[li].confidence
                        parts.append(f"{t:>20s} {c:.3f}")
                    else:
                        parts.append(f"{'':>20s} --- ")
                print("  " + "  |  ".join(parts))

            time_parts = []
            for mname in result.evaluation_order:
                t = page_times.get(mname, 0)
                time_parts.append(f"{t:.3f}s".rjust(20))
            print("  " + "  |  ".join(time_parts))

        print(sep)
        for mname in result.evaluation_order:
            r = result.results[mname]
            print(f"  {mname:20s}: {r.total_lines:4d} lines  "
                  f"({r.total_elapsed_sec:.3f}s)")
        print(sep)

    # ------------------------------------------------------------------
    # Single-model benchmark JSON  (model_name + file_name + extracted_data)
    # ------------------------------------------------------------------

    @staticmethod
    def to_benchmark_json(
        doc_result: DocumentResult,
        model_name: str,
        file_name: str,
        indent: int = 2,
    ) -> str:
        """Produce the standard benchmark JSON schema.

        Output structure::

            {
                "model_name": "...",
                "file_name": "...",
                "elapsed_seconds": 12.34,
                "extracted_data": [
                    {"page_number": 1, "text": "...",
                     "bounding_box": [[x1,y1],...], "confidence_score": 0.99},
                    ...
                ]
            }
        """
        extracted: List[Dict[str, Any]] = []
        for page in doc_result.pages:
            for line in page.lines:
                extracted.append(
                    {
                        "page_number": page.page_number,
                        "text": line.text,
                        "bounding_box": [
                            [float(x), float(y)] for x, y in line.bbox
                        ],
                        "confidence_score": round(line.confidence, 4),
                    }
                )

        payload = {
            "model_name": model_name,
            "file_name": file_name,
            "elapsed_seconds": round(doc_result.total_elapsed_sec, 3),
            "extracted_data": extracted,
        }
        return json.dumps(payload, ensure_ascii=False, indent=indent)

    @staticmethod
    def write_benchmark_json(
        doc_result: DocumentResult,
        model_name: str,
        file_name: str,
        path: str,
        indent: int = 2,
    ) -> None:
        """Write a single-model benchmark JSON to disk."""
        with open(path, "w", encoding="utf-8") as f:
            f.write(
                OCRFormatter.to_benchmark_json(
                    doc_result, model_name, file_name, indent=indent
                )
            )

    # ------------------------------------------------------------------
    # Multi-model: write all 5 JSONs + a combined report
    # ------------------------------------------------------------------

    @staticmethod
    def write_all_benchmark_jsons(
        bench_result: MultiModelBenchResult,
        output_dir: str,
        indent: int = 2,
    ) -> Dict[str, str]:
        """Write one JSON per model to *output_dir*.

        Args:
            bench_result: Multi-model benchmark result.
            output_dir: Directory to write JSON files into.
            indent: JSON indentation.

        Returns:
            Dict mapping model name → file path written.
        """
        outdir = Path(output_dir)
        outdir.mkdir(parents=True, exist_ok=True)
        file_name = Path(bench_result.pdf_path).name
        paths: Dict[str, str] = {}

        for mname in bench_result.evaluation_order:
            sm_result = bench_result.results[mname]

            # Build a DocumentResult from the SingleModelBenchResult
            doc_result = DocumentResult(
                pdf_path=bench_result.pdf_path,
                total_pages=len(sm_result.pages),
                total_lines=sm_result.total_lines,
                total_elapsed_sec=sm_result.total_elapsed_sec,
                pages=list(sm_result.pages),
            )

            safe_name = mname.replace("+", "_").replace(" ", "_")
            json_path = str(outdir / f"{safe_name}.json")
            OCRFormatter.write_benchmark_json(
                doc_result, mname, file_name, json_path, indent=indent,
            )
            paths[mname] = json_path

        return paths

    # ------------------------------------------------------------------
    # Plain-text
    # ------------------------------------------------------------------

    @staticmethod
    def to_text(result: DocumentResult) -> str:
        lines: List[str] = []
        for page in result.pages:
            lines.append(f"--- Page {page.page_number} ---")
            for text_line in page.lines:
                lines.append(text_line.text)
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def write_text(result: DocumentResult, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(OCRFormatter.to_text(result))
