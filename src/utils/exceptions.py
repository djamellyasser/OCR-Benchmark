"""Custom exceptions for the OCR pipeline.

All pipeline-specific exceptions inherit from a common base so that
callers can catch ``OCRError`` to handle any known failure mode.
"""

from __future__ import annotations


class OCRError(Exception):
    """Base exception for all pipeline errors."""


class OCREngineError(OCRError):
    """Raised when the RapidOCR engine fails to initialise or infer."""


class PDFParsingError(OCRError):
    """Raised when a PDF cannot be opened, parsed, or converted to images."""


class ModelDownloadError(OCRError):
    """Raised when a multilingual model cannot be downloaded from HuggingFace."""


class InvalidLanguageError(OCRError, ValueError):
    """Raised when an unsupported language code is provided."""


class ComparisonError(OCRError):
    """Raised when a JSON comparison operation fails due to malformed input."""
