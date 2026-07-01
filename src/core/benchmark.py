"""Multi-model benchmark orchestrator.

Extracted from ``main.py`` so the same logic can be shared by the CLI
and the Streamlit dashboard.  Adds an optional ``progress_callback``
for real-time UI updates.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.core.ocr_engine import BaseOCREngine, create_engine
from src.parsers.pdf_parser import PDFParser
from src.utils.models import (
    MultiModelBenchResult,
    PageResult,
    SingleModelBenchResult,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MODELS = ["PP-OCRv4", "TrOCR", "PARSeq", "DBNet+CRNN", "MobileNetV3"]

# ---------------------------------------------------------------------------
# Progress callback type
# ---------------------------------------------------------------------------

ProgressCallback = Callable[
    [
        str,    # stage: 'loading' | 'model_start' | 'page_done' | 'model_done' | 'error'
        str,    # model_name
        int,    # current (page index or model index)
        int,    # total
        str,    # message
    ],
    None,
]

# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class MultiModelBenchmark:
    """Orchestrates sequential evaluation of N OCR models on one PDF.

    Strict lifecycle per model::

        engine = create_engine(name, config)
        try:
            for page in pages:
                engine.predict_page(page)
        finally:
            engine.close()          # free GPU / ONNX memory
    """

    def __init__(
        self,
        model_names: Optional[List[str]] = None,
        lang: str = "en",
        use_cuda: bool = False,
        dpi: int = 300,
        threads: int = -1,
    ) -> None:
        self._model_names = model_names or DEFAULT_MODELS
        self._lang = lang
        self._use_cuda = use_cuda
        self._dpi = dpi
        self._threads = threads

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        pdf_path: str,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> MultiModelBenchResult:
        """Run all models sequentially on the PDF.

        Each model is fully initialised, processes every page, then
        is closed before the next model starts.

        Args:
            pdf_path: Path to the PDF file.
            progress_callback: Optional function to call for real-time
                progress updates.  Signature::

                    cb(stage, model_name, current, total, message)

        Returns:
            :class:`MultiModelBenchResult` with per-model results.
        """
        pdf_path = str(pdf_path)
        file_name = Path(pdf_path).name

        # Rasterise once — cache page images in memory
        self._emit(
            progress_callback,
            "loading",
            "",
            0,
            0,
            f"Loading PDF pages ({self._dpi} DPI) ...",
        )
        parser = PDFParser(dpi=self._dpi)
        page_images: List = list(parser.stream_pages(pdf_path))
        self._emit(
            progress_callback,
            "loading",
            "",
            0,
            len(page_images),
            f"{len(page_images)} pages loaded.",
        )

        bench_result = MultiModelBenchResult(
            pdf_path=pdf_path,
            file_name=file_name,
        )

        num_models = len(self._model_names)

        for model_idx, model_name in enumerate(self._model_names):
            self._emit(
                progress_callback,
                "model_start",
                model_name,
                model_idx,
                num_models,
                f"[{model_name}] Initialising ...",
            )

            config: Dict[str, Any] = {
                "model_name": model_name,
                "lang": self._lang,
                "use_cuda": self._use_cuda,
                "intra_op_num_threads": self._threads,
                "text_score": 0.5,
                "print_verbose": False,
            }

            engine: BaseOCREngine = create_engine(model_name, config)

            pages: List[PageResult] = []
            total_lines = 0
            t_model_start = time.perf_counter()
            model_error = None

            try:
                for page_idx, (img_bgr, width, height) in enumerate(
                    page_images, start=1
                ):
                    t_page = time.perf_counter()
                    lines = engine.predict_page(img_bgr)
                    elapsed = time.perf_counter() - t_page

                    pages.append(
                        PageResult(
                            page_number=page_idx,
                            lines=lines,
                            elapsed_sec=round(elapsed, 3),
                            page_width=width,
                            page_height=height,
                        )
                    )
                    total_lines += len(lines)

                    self._emit(
                        progress_callback,
                        "page_done",
                        model_name,
                        page_idx,
                        len(page_images),
                        f"[{model_name}] Page {page_idx}: "
                        f"{len(lines)} lines in {elapsed:.3f}s",
                    )

            except Exception as exc:
                model_error = exc
                self._emit(
                    progress_callback,
                    "error",
                    model_name,
                    0,
                    0,
                    f"[{model_name}] ERROR: {exc} -- skipping.",
                )
            finally:
                engine.close()

            total_elapsed = time.perf_counter() - t_model_start

            if model_error is None and pages:
                bench_result.add(
                    model_name,
                    SingleModelBenchResult(
                        model_name=model_name,
                        pages=pages,
                        total_lines=total_lines,
                        total_elapsed_sec=round(total_elapsed, 3),
                    ),
                )
            else:
                bench_result.add(
                    model_name,
                    SingleModelBenchResult(
                        model_name=model_name,
                        pages=[],
                        total_lines=0,
                        total_elapsed_sec=round(total_elapsed, 3),
                    ),
                )

            self._emit(
                progress_callback,
                "model_done",
                model_name,
                model_idx + 1,
                num_models,
                f"[{model_name}] Done. {total_lines} lines "
                f"in {total_elapsed:.3f}s  |  Engine closed.",
            )

        return bench_result

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    @staticmethod
    def _emit(
        cb: Optional[ProgressCallback],
        stage: str,
        model_name: str,
        current: int,
        total: int,
        message: str,
    ) -> None:
        print(message, file=sys.stderr)
        if cb is not None:
            cb(stage, model_name, current, total, message)
