"""JSON comparison and diff analysis for OCR outputs.

Provides the :class:`OCRComparator` class which takes two JSON documents
(a "reference" / ground-truth and a "candidate" / model output) and
produces a structured diff containing:

- Per-page and per-line text similarity (via ``difflib.SequenceMatcher``).
- Bounding-box coordinate differences (Euclidean distance).
- Confidence-score deltas.
- Lines present in one document but missing in the other.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from math import sqrt
from typing import Any, Dict, List, Optional, Tuple

from src.utils.exceptions import ComparisonError


@dataclass
class LineDiff:
    """Diff summary for a single pair of corresponding text lines.

    Attributes:
        line_index: 0-based line index within the page.
        ref_text: Text from the reference (ground-truth) document.
        cand_text: Text from the candidate document.
        text_similarity: ``difflib.SequenceMatcher`` ratio in [0, 1].
        ref_confidence: Confidence score from reference (None if absent).
        cand_confidence: Confidence score from candidate (None if absent).
        confidence_delta: ``cand_confidence - ref_confidence`` (None if
            either is missing).
        bbox_euclidean: Mean Euclidean distance between corresponding
            bounding-box corners (None if either bbox is missing).
        status: ``"match"``, ``"modified"``, ``"missing_in_ref"``,
            or ``"missing_in_cand"``.
    """

    line_index: int
    ref_text: Optional[str]
    cand_text: Optional[str]
    text_similarity: float
    ref_confidence: Optional[float]
    cand_confidence: Optional[float]
    confidence_delta: Optional[float]
    bbox_euclidean: Optional[float]
    status: str  # match | modified | missing_in_ref | missing_in_cand


@dataclass
class PageDiff:
    """Diff summary for a single page.

    Attributes:
        page_number: 1-based page index.
        line_diffs: Per-line comparison results.
        page_text_similarity: Overall text similarity for the page
            (average of line-level SequenceMatcher ratios).
    """

    page_number: int
    line_diffs: List[LineDiff]
    page_text_similarity: float


@dataclass
class DocumentDiff:
    """Complete diff between two OCR JSON documents.

    Attributes:
        ref_path: Path or label for the reference document.
        cand_path: Path or label for the candidate document.
        total_pages: Number of pages compared.
        total_lines_ref: Total lines in reference.
        total_lines_cand: Total lines in candidate.
        global_text_similarity: Weighted average of all per-line
            similarity scores.
        pages: Per-page diffs.
        ref_only_lines: Lines present only in the reference.
        cand_only_lines: Lines present only in the candidate.
    """

    ref_path: str
    cand_path: str
    total_pages: int
    total_lines_ref: int
    total_lines_cand: int
    global_text_similarity: float
    pages: List[PageDiff]
    ref_only_lines: int = 0
    cand_only_lines: int = 0


class OCRComparator:
    """Compares two OCR JSON outputs and produces a structured diff.

    Usage::

        comparator = OCRComparator()
        diff = comparator.compare(ref_dict, cand_dict,
                                  ref_label="ground_truth.json",
                                  cand_label="model_output.json")
        print(comparator.summary_text(diff))
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compare(
        self,
        ref: Dict[str, Any],
        cand: Dict[str, Any],
        ref_label: str = "reference",
        cand_label: str = "candidate",
    ) -> DocumentDiff:
        """Compare two OCR result dictionaries.

        Args:
            ref: Reference (ground-truth) document dict.
            cand: Candidate (model) document dict.
            ref_label: Human-readable label for *ref*.
            cand_label: Human-readable label for *cand*.

        Returns:
            A :class:`DocumentDiff` with per-page and global metrics.

        Raises:
            ComparisonError: If the input dicts are malformed.
        """
        self._validate(ref, cand)

        ref_pages: List[Dict[str, Any]] = ref.get("pages", [])
        cand_pages: List[Dict[str, Any]] = cand.get("pages", [])

        total_lines_ref = sum(len(p.get("lines", [])) for p in ref_pages)
        total_lines_cand = sum(len(p.get("lines", [])) for p in cand_pages)

        max_pages = max(len(ref_pages), len(cand_pages))
        page_diffs: List[PageDiff] = []
        total_similarity = 0.0
        total_lines_compared = 0

        ref_only_count = 0
        cand_only_count = 0

        for page_idx in range(max_pages):
            ref_page = ref_pages[page_idx] if page_idx < len(ref_pages) else None
            cand_page = cand_pages[page_idx] if page_idx < len(cand_pages) else None
            page_num = page_idx + 1

            page_diff = self._compare_pages(ref_page, cand_page, page_num)
            page_diffs.append(page_diff)

            for ld in page_diff.line_diffs:
                if ld.text_similarity >= 0.0:
                    total_similarity += ld.text_similarity
                    total_lines_compared += 1
                if ld.status == "missing_in_cand":
                    ref_only_count += 1
                elif ld.status == "missing_in_ref":
                    cand_only_count += 1

        global_similarity = (
            total_similarity / total_lines_compared
            if total_lines_compared > 0
            else 1.0
        )

        return DocumentDiff(
            ref_path=ref_label,
            cand_path=cand_label,
            total_pages=max_pages,
            total_lines_ref=total_lines_ref,
            total_lines_cand=total_lines_cand,
            global_text_similarity=round(global_similarity, 4),
            pages=page_diffs,
            ref_only_lines=ref_only_count,
            cand_only_lines=cand_only_count,
        )

    @staticmethod
    def summary_text(diff: DocumentDiff) -> str:
        """Return a human-readable summary of the comparison.

        Args:
            diff: The computed document diff.

        Returns:
            A formatted string with global stats and per-page breakdown.
        """
        lines: List[str] = []
        sep = "=" * 72

        lines.append(sep)
        lines.append("  OCR COMPARISON REPORT")
        lines.append(sep)
        lines.append(f"  Reference : {diff.ref_path}")
        lines.append(f"  Candidate : {diff.cand_path}")
        lines.append(f"  Pages     : {diff.total_pages}")
        lines.append(f"  Lines (ref)  : {diff.total_lines_ref}")
        lines.append(f"  Lines (cand) : {diff.total_lines_cand}")
        lines.append(f"  Text similarity : {diff.global_text_similarity:.4f}")
        lines.append(
            f"  Lines only in ref  : {diff.ref_only_lines}"
        )
        lines.append(
            f"  Lines only in cand : {diff.cand_only_lines}"
        )
        lines.append(sep)

        for page in diff.pages:
            lines.append(
                f"\n  Page {page.page_number}  "
                f"|  text sim: {page.page_text_similarity:.4f}"
            )
            lines.append("  " + "-" * 68)

            for ld in page.line_diffs:
                _status_flag = {
                    "match": "  ",
                    "modified": "~ ",
                    "missing_in_ref": "+ ",
                    "missing_in_cand": "- ",
                }.get(ld.status, "? ")

                sim_str = f"{ld.text_similarity:.3f}" if ld.text_similarity >= 0 else " N/A"
                lines.append(
                    f"    {_status_flag}[{ld.line_index:3d}] "
                    f"sim={sim_str}"
                )
                if ld.ref_text is not None:
                    lines.append(f"          ref : {ld.ref_text[:80]}")
                if ld.cand_text is not None:
                    lines.append(f"          cand: {ld.cand_text[:80]}")
                if ld.confidence_delta is not None:
                    lines.append(
                        f"          conf delta: {ld.confidence_delta:+.4f}"
                    )
                if ld.bbox_euclidean is not None:
                    lines.append(
                        f"          bbox dist : {ld.bbox_euclidean:.2f} px"
                    )

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate(ref: Dict[str, Any], cand: Dict[str, Any]) -> None:
        """Check that both inputs have the expected top-level keys."""
        for name, doc in [("reference", ref), ("candidate", cand)]:
            if not isinstance(doc, dict):
                raise ComparisonError(
                    f"{name} must be a dict, got {type(doc)}"
                )
            if "pages" not in doc:
                raise ComparisonError(
                    f"{name} dict is missing required key 'pages'"
                )

    def _compare_pages(
        self,
        ref_page: Optional[Dict[str, Any]],
        cand_page: Optional[Dict[str, Any]],
        page_num: int,
    ) -> PageDiff:
        """Compare two pages (or one page with None)."""
        ref_lines = (
            ref_page.get("lines", [])
            if ref_page is not None
            else []
        )
        cand_lines = (
            cand_page.get("lines", [])
            if cand_page is not None
            else []
        )

        max_lines = max(len(ref_lines), len(cand_lines))
        line_diffs: List[LineDiff] = []
        similarity_sum = 0.0
        compared_count = 0

        for line_idx in range(max_lines):
            ref_line = ref_lines[line_idx] if line_idx < len(ref_lines) else None
            cand_line = cand_lines[line_idx] if line_idx < len(cand_lines) else None

            ld = self._compare_lines(ref_line, cand_line, line_idx)
            line_diffs.append(ld)

            if ld.text_similarity >= 0.0:
                similarity_sum += ld.text_similarity
                compared_count += 1

        page_similarity = (
            similarity_sum / compared_count if compared_count > 0 else 1.0
        )

        return PageDiff(
            page_number=page_num,
            line_diffs=line_diffs,
            page_text_similarity=round(page_similarity, 4),
        )

    def _compare_lines(
        self,
        ref_line: Optional[Dict[str, Any]],
        cand_line: Optional[Dict[str, Any]],
        line_idx: int,
    ) -> LineDiff:
        """Compare a single pair of lines (one may be None)."""
        ref_text = None
        cand_text = None
        ref_confidence = None
        cand_confidence = None
        text_sim = 0.0
        bbox_dist: Optional[float] = None
        status = "match"

        # Extract reference data
        if ref_line is not None:
            ref_text = str(ref_line.get("text", ""))
            ref_confidence = ref_line.get("confidence")

        # Extract candidate data
        if cand_line is not None:
            cand_text = str(cand_line.get("text", ""))
            cand_confidence = cand_line.get("confidence")

        # Determine status
        if ref_line is None and cand_line is not None:
            status = "missing_in_ref"
        elif ref_line is not None and cand_line is None:
            status = "missing_in_cand"
        elif ref_text is not None and cand_text is not None:
            text_sim = SequenceMatcher(None, ref_text, cand_text).ratio()
            if text_sim < 1.0:
                status = "modified"

        # Bounding-box distance (only when both exist)
        if ref_line is not None and cand_line is not None:
            ref_bbox = ref_line.get("bbox")
            cand_bbox = cand_line.get("bbox")
            if ref_bbox is not None and cand_bbox is not None:
                bbox_dist = self._bbox_distance(ref_bbox, cand_bbox)

        # Confidence delta
        confidence_delta: Optional[float] = None
        if ref_confidence is not None and cand_confidence is not None:
            confidence_delta = cand_confidence - ref_confidence

        return LineDiff(
            line_index=line_idx,
            ref_text=ref_text,
            cand_text=cand_text,
            text_similarity=round(text_sim, 4),
            ref_confidence=ref_confidence,
            cand_confidence=cand_confidence,
            confidence_delta=(
                round(confidence_delta, 4) if confidence_delta is not None else None
            ),
            bbox_euclidean=(
                round(bbox_dist, 2) if bbox_dist is not None else None
            ),
            status=status,
        )

    @staticmethod
    def _bbox_distance(
        bbox_a: List[List[float]], bbox_b: List[List[float]]
    ) -> float:
        """Mean Euclidean distance between corresponding corners of two
        bounding boxes.

        Each bbox is a list of 4 ``[x, y]`` corner points.
        """
        if len(bbox_a) != len(bbox_b):
            return float("inf")

        total_dist = 0.0
        for (x1, y1), (x2, y2) in zip(bbox_a, bbox_b):
            total_dist += sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
        return total_dist / len(bbox_a)
