"""OCR engine module wrapping RapidOCR (ONNX Runtime).

Provides a thin, clean abstraction over ``rapidocr_onnxruntime.RapidOCR``
with automatic hardware detection, multilingual model downloading, and
unified error handling.

Also provides :class:`BenchmarkRunner` for dual-model side-by-side
inference with timing instrumentation.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rapidocr_onnxruntime import RapidOCR

from src.core.config import OCRConfig
from src.utils.exceptions import OCREngineError, ModelDownloadError
from src.utils.models import OCRResultLine


@dataclass
class BenchmarkPageResult:
    """Timed results from both models for a single page.

    Attributes:
        page_number: 1-based page index.
        lines_a: Lines detected by Model A.
        lines_b: Lines detected by Model B.
        elapsed_a: Wall-clock seconds for Model A on this page.
        elapsed_b: Wall-clock seconds for Model B on this page.
    """

    page_number: int
    lines_a: List[OCRResultLine]
    lines_b: List[OCRResultLine]
    elapsed_a: float = 0.0
    elapsed_b: float = 0.0


@dataclass
class BenchmarkDocumentResult:
    """Complete dual-model benchmark results for a PDF.

    Attributes:
        pdf_path: Source PDF path.
        model_a_name: Human-readable label for Model A.
        model_b_name: Human-readable label for Model B.
        total_pages: Number of pages processed.
        total_lines_a: Total lines from Model A.
        total_lines_b: Total lines from Model B.
        total_elapsed_a: Total wall-clock time for Model A.
        total_elapsed_b: Total wall-clock time for Model B.
        pages: Per-page benchmark results.
    """

    pdf_path: str
    model_a_name: str
    model_b_name: str
    total_pages: int
    total_lines_a: int
    total_lines_b: int
    total_elapsed_a: float
    total_elapsed_b: float
    pages: List[BenchmarkPageResult]


class OCREngine:
    """High-level OCR engine with model lifecycle management.

    Args:
        config: An :class:`~src.core.config.OCRConfig` instance holding
            all tunable parameters.

    Raises:
        OCREngineError: If the underlying RapidOCR engine cannot be
            initialised.
    """

    def __init__(self, config: OCRConfig) -> None:
        """Initialise the engine: resolve models, configure providers,
        and instantiate RapidOCR."""
        self._config = config
        self._engine = self._build_engine(config)

    # ------------------------------------------------------------------
    # Engine construction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_engine(config: OCRConfig) -> RapidOCR:
        """Instantiate and return a configured RapidOCR engine."""
        kwargs: Dict[str, Any] = {
            "intra_op_num_threads": config.intra_op_num_threads,
            "inter_op_num_threads": config.inter_op_num_threads,
            "text_score": config.text_score,
            "print_verbose": config.print_verbose,
        }

        # Resolve custom model paths or language presets
        det_path = config.det_model_path
        rec_path = config.rec_model_path
        keys_path = config.rec_keys_path

        if det_path is None or rec_path is None or keys_path is None:
            preset = config.preset_for(config.lang)

            if det_path is None and preset.det is not None:
                det_path = str(
                    OCREngine._resolve_model(config, preset.det)
                )

            if rec_path is None and preset.rec is not None:
                rec_path = str(
                    OCREngine._resolve_model(config, preset.rec)
                )

            if keys_path is None and preset.keys is not None:
                keys_path = str(
                    OCREngine._resolve_model(config, preset.keys)
                )

        if det_path is not None:
            kwargs["det_model_path"] = det_path
        if rec_path is not None:
            kwargs["rec_model_path"] = rec_path
        if keys_path is not None:
            kwargs["rec_keys_path"] = keys_path

        # CUDA provider flags
        if config.use_cuda:
            kwargs["det_use_cuda"] = True
            kwargs["cls_use_cuda"] = True
            kwargs["rec_use_cuda"] = True
            OCREngine._warn_if_cuda_unavailable()

        try:
            return RapidOCR(**kwargs)
        except Exception as exc:
            raise OCREngineError(
                f"Failed to initialise RapidOCR: {exc}"
            ) from exc

    @staticmethod
    def _warn_if_cuda_unavailable() -> None:
        """Print a warning when CUDA is requested but absent."""
        import onnxruntime as _ort
        if "CUDAExecutionProvider" not in _ort.get_available_providers():
            print(
                "[WARNING] CUDAExecutionProvider requested but not "
                "available. Falling back to CPU.",
                file=sys.stderr,
            )

    @staticmethod
    def _resolve_model(config: OCRConfig, relative_path: str) -> Path:
        """Download (if needed) and return a local path for *relative_path*
        from the HuggingFace model repository.

        Args:
            config: Active configuration (provides ``HF_REPO`` and
                ``resolved_model_dir``).
            relative_path: File path relative to the repo root.

        Returns:
            Local file path.

        Raises:
            ModelDownloadError: If the download fails.
        """
        local_path = config.resolved_model_dir / relative_path
        if local_path.exists():
            return local_path

        print(
            f"[INFO] Downloading {relative_path} from HF Hub ...",
            file=sys.stderr,
        )
        local_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=config.HF_REPO,
                filename=relative_path,
                local_dir=str(config.resolved_model_dir),
                local_dir_use_symlinks=False,
            )
            return Path(downloaded)
        except ImportError as exc:
            raise ModelDownloadError(
                "The 'huggingface_hub' package is required to download "
                "multilingual models. Install it with:\n"
                "    pip install huggingface_hub"
            ) from exc
        except Exception as exc:
            raise ModelDownloadError(
                f"Failed to download {relative_path} from "
                f"{config.HF_REPO}: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, image_bgr: np.ndarray) -> List[OCRResultLine]:
        """Run detection + classification + recognition on a single image.

        Args:
            image_bgr: Image as a ``(H, W, 3)`` numpy array in BGR byte
                order (OpenCV convention).

        Returns:
            An ordered list of :class:`~src.utils.models.OCRResultLine`
            instances.  Returns an empty list if no text is detected.

        Raises:
            OCREngineError: If the ONNX Runtime session fails during
                inference.
        """
        try:
            raw_result, _elapsed = self._engine(image_bgr)
        except Exception as exc:
            raise OCREngineError(f"OCR inference failed: {exc}") from exc

        lines: List[OCRResultLine] = []
        if raw_result is not None:
            for item in raw_result:
                # item format: [bbox, text, confidence]
                lines.append(
                    OCRResultLine(
                        text=str(item[1]),
                        confidence=float(item[2]),
                        bbox=item[0],
                    )
                )
        return lines


# ---------------------------------------------------------------------------
# Dual-model benchmark runner
# ---------------------------------------------------------------------------

class BenchmarkRunner:
    """Runs two :class:`OCREngine` instances side-by-side on the same
    page images and collects timed results for structured comparison.

    Typical usage::

        runner = BenchmarkRunner(config_a, config_b)
        doc_result = runner.run_on_pdf("/path/to/doc.pdf",
                                       pdf_dpi=300)
    """

    def __init__(self, config_a: OCRConfig, config_b: OCRConfig) -> None:
        """Initialise both engines from their respective configs.

        Args:
            config_a: Configuration for Model A.
            config_b: Configuration for Model B.
        """
        self.model_a_name = config_a.model_name
        self.model_b_name = config_b.model_name
        self._engine_a = OCREngine(config_a)
        self._engine_b = OCREngine(config_b)

    def predict_both(
        self, image_bgr: np.ndarray
    ) -> Tuple[List[OCRResultLine], float, List[OCRResultLine], float]:
        """Run both models sequentially on the same image.

        Args:
            image_bgr: BGR numpy array of the page image.

        Returns:
            ``(lines_a, elapsed_a, lines_b, elapsed_b)``.
        """
        t0 = time.perf_counter()
        lines_a = self._engine_a.predict(image_bgr)
        elapsed_a = time.perf_counter() - t0

        t0 = time.perf_counter()
        lines_b = self._engine_b.predict(image_bgr)
        elapsed_b = time.perf_counter() - t0

        return lines_a, elapsed_a, lines_b, elapsed_b

    def run_on_pdf(
        self,
        pdf_path: str,
        pdf_dpi: int = 300,
    ) -> BenchmarkDocumentResult:
        """Run the full benchmark across all pages of a PDF.

        Args:
            pdf_path: Path to the PDF file.
            pdf_dpi: Rasterisation DPI.

        Returns:
            A :class:`BenchmarkDocumentResult` with per-page timing.
        """
        from src.parsers.pdf_parser import PDFParser

        parser = PDFParser(dpi=pdf_dpi)
        pages: List[BenchmarkPageResult] = []
        total_lines_a = 0
        total_lines_b = 0
        total_elapsed_a = 0.0
        total_elapsed_b = 0.0

        for img_bgr, _width, _height in parser.stream_pages(pdf_path):
            page_num = len(pages) + 1
            lines_a, elapsed_a, lines_b, elapsed_b = self.predict_both(img_bgr)

            pages.append(
                BenchmarkPageResult(
                    page_number=page_num,
                    lines_a=lines_a,
                    lines_b=lines_b,
                    elapsed_a=round(elapsed_a, 3),
                    elapsed_b=round(elapsed_b, 3),
                )
            )
            total_lines_a += len(lines_a)
            total_lines_b += len(lines_b)
            total_elapsed_a += elapsed_a
            total_elapsed_b += elapsed_b

        return BenchmarkDocumentResult(
            pdf_path=pdf_path,
            model_a_name=self.model_a_name,
            model_b_name=self.model_b_name,
            total_pages=len(pages),
            total_lines_a=total_lines_a,
            total_lines_b=total_lines_b,
            total_elapsed_a=round(total_elapsed_a, 3),
            total_elapsed_b=round(total_elapsed_b, 3),
            pages=pages,
        )
