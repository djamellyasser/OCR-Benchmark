"""PDF parsing and page rasterisation module.

Uses PyMuPDF (``fitz``) to open PDFs entirely in memory and yield
page images as numpy arrays — no intermediate files on disk.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Generator, Tuple

import numpy as np

from src.utils.exceptions import PDFParsingError


class PDFParser:
    """Lightweight parser that streams PDF pages into memory as numpy arrays.

    Args:
        dpi: Resolution at which to rasterise each page.
            Higher values yield sharper images but slower throughput.
            The default ``300`` is a good balance for OCR.

    Raises:
        PDFParsingError: If the file cannot be opened, is encrypted,
            or contains zero pages.
    """

    def __init__(self, dpi: int = 300) -> None:
        """Initialise the parser with the target rasterisation DPI."""
        if dpi < 72:
            raise PDFParsingError(f"DPI must be >= 72, got {dpi}.")
        self._dpi = dpi
        self._zoom = dpi / 72.0  # PyMuPDF uses 72 DPI as baseline

    def stream_pages(
        self, pdf_path: str | Path,
    ) -> Generator[Tuple[np.ndarray, int, int], None, None]:
        """Yield ``(image_array, width_px, height_px)`` for each page.

        Pages are rasterised on-the-fly and yielded as BGR numpy arrays
        (the format expected by RapidOCR).  The generator is fully lazy —
        only one page image exists in memory at a time.

        Args:
            pdf_path: Path to the PDF file.

        Yields:
            Tuple of (BGR image array, page width in px, page height in px).

        Raises:
            PDFParsingError: On any PDF read or parse failure.
        """
        pdf_path = Path(pdf_path)

        if not pdf_path.is_file():
            raise PDFParsingError(f"PDF file not found: {pdf_path}")

        import fitz  # PyMuPDF — lazy import to keep startup fast

        try:
            doc = fitz.open(str(pdf_path))
        except Exception as exc:
            raise PDFParsingError(
                f"Failed to open PDF: {pdf_path}. {exc}"
            ) from exc

        if doc.is_encrypted:
            doc.close()
            raise PDFParsingError(
                f"Cannot process encrypted PDF: {pdf_path}"
            )

        if doc.page_count == 0:
            doc.close()
            raise PDFParsingError(f"PDF has zero pages: {pdf_path}")

        try:
            for page_num in range(doc.page_count):
                page = doc.load_page(page_num)

                # Rasterise page to a pixmap at the configured zoom level
                matrix = fitz.Matrix(self._zoom, self._zoom)
                pix = page.get_pixmap(matrix=matrix)

                # Convert pixmap → numpy array (RGB) → BGR
                img_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, pix.n
                )

                # Handle different output formats (RGB vs RGBA)
                if pix.n == 4:
                    # RGBA → drop alpha channel
                    img_rgb = img_rgb[:, :, :3]

                # RGB → BGR (RapidOCR expects OpenCV-style BGR)
                img_bgr = img_rgb[:, :, ::-1]

                yield img_bgr, pix.width, pix.height

        except Exception as exc:
            raise PDFParsingError(
                f"Error while processing page {page_num + 1} of "
                f"{pdf_path}: {exc}"
            ) from exc
        finally:
            doc.close()
