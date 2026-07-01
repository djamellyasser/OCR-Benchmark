"""Data models for the OCR pipeline.

Defines structured dataclasses for single-document OCR results,
per-model benchmark results, and multi-model (5-way) comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Tuple


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OCRResultLine:
    """A single recognised text line with spatial metadata.

    Attributes:
        text: The transcribed text string.
        confidence: Recognition confidence score in [0.0, 1.0].
        bbox: Four corner points ``[(x1,y1), (x2,y2), (x3,y3), (x4,y4)]``.
    """

    text: str
    confidence: float
    bbox: List[Tuple[float, float]]


@dataclass(frozen=True)
class PageResult:
    """OCR results for a single page.

    Attributes:
        page_number: 1-based page index.
        lines: Ordered list of recognised text lines.
        elapsed_sec: Wall-clock time to process this page.
        page_width: Page width in pixels.
        page_height: Page height in pixels.
    """

    page_number: int
    lines: List[OCRResultLine]
    elapsed_sec: float = 0.0
    page_width: int = 0
    page_height: int = 0


@dataclass(frozen=True)
class DocumentResult:
    """Complete OCR results for an entire PDF document.

    Attributes:
        pdf_path: Path to the source PDF file.
        total_pages: Number of pages processed.
        total_lines: Total number of text lines across all pages.
        total_elapsed_sec: Cumulative processing time.
        pages: Per-page results.
    """

    pdf_path: str
    total_pages: int
    total_lines: int
    total_elapsed_sec: float
    pages: List[PageResult]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Multi-model benchmark
# ---------------------------------------------------------------------------

@dataclass
class SingleModelBenchResult:
    """Timed results from one model on one PDF.

    Attributes:
        model_name: Human-readable model identifier.
        pages: Per-page results.
        total_lines: Total lines across all pages.
        total_elapsed_sec: Cumulative inference time.
    """

    model_name: str
    pages: List[PageResult]
    total_lines: int = 0
    total_elapsed_sec: float = 0.0


@dataclass
class MultiModelBenchResult:
    """Container for all 5 model results on the same PDF.

    Attributes:
        pdf_path: Source PDF path.
        file_name: PDF filename only.
        results: One :class:`SingleModelBenchResult` per model, in
            evaluation order.
    """

    pdf_path: str
    file_name: str
    results: Dict[str, SingleModelBenchResult] = field(default_factory=dict)
    evaluation_order: List[str] = field(default_factory=list)

    def add(self, model_name: str, result: SingleModelBenchResult) -> None:
        """Register a model's result."""
        self.results[model_name] = result
        self.evaluation_order.append(model_name)

    def model_names(self) -> List[str]:
        return self.evaluation_order
