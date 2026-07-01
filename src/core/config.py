"""Configuration constants and language presets for the OCR engine.

Centralises all tunable parameters — model paths, ONNX Runtime options,
language definitions — in one place so the rest of the codebase stays
clean and configuration-driven.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional


def _hf_download(repo_id: str, relative_path: str) -> Path:
    """Download a file from HuggingFace Hub (cached locally).

    Args:
        repo_id: HF repository identifier.
        relative_path: Path within the repo.

    Returns:
        Local file path.
    """
    from src.utils.exceptions import ModelDownloadError

    cache_dir = Path.home() / ".cache" / "rapidocr" / "models"
    local_path = cache_dir / relative_path
    if local_path.exists():
        return local_path

    print(
        f"[INFO] Downloading {relative_path} from HF Hub …",
    )
    local_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import hf_hub_download as _d
        downloaded = _d(
            repo_id=repo_id,
            filename=relative_path,
            local_dir=str(cache_dir),
            local_dir_use_symlinks=False,
        )
        return Path(downloaded)
    except ImportError as exc:
        raise ModelDownloadError(
            "Install huggingface_hub: pip install huggingface_hub"
        ) from exc
    except Exception as exc:
        raise ModelDownloadError(
            f"Failed to download {relative_path} from {repo_id}: {exc}"
        ) from exc


@dataclass(frozen=True)
class LanguagePreset:
    """Paths (relative to a HuggingFace repo root) for a given language.

    Attributes:
        det: Path to the detection ONNX model.
        rec: Path to the recognition ONNX model.
        keys: Path to the character dictionary (keys) file.
    """

    det: Optional[str] = None
    rec: Optional[str] = None
    keys: Optional[str] = None


@dataclass(frozen=True)
class OCRConfig:
    """Global configuration for the OCR pipeline.

    Most fields map directly to constructor arguments of
    :class:`~src.core.engine.OCREngine`.
    """

    # ----- Model identity (for benchmarking) -----
    model_name: str = "PP-OCRv4"

    # ----- Language -----
    lang: str = "en"

    # ----- Hardware -----
    use_cuda: bool = False

    # ----- PDF rasterisation -----
    pdf_dpi: int = 300

    # ----- ONNX Runtime threading -----
    intra_op_num_threads: int = -1
    inter_op_num_threads: int = -1

    # ----- Recognition threshold -----
    text_score: float = 0.5

    # ----- Verbosity -----
    print_verbose: bool = False

    # ----- Model directory (for downloaded multilingual models) -----
    model_dir: Optional[str] = None

    # ----- Explicit model path overrides -----
    det_model_path: Optional[str] = None
    rec_model_path: Optional[str] = None
    rec_keys_path: Optional[str] = None

    # ----- Language presets (HF repo: ``monkt/paddleocr-onnx``) -----
    HF_REPO: str = "monkt/paddleocr-onnx"

    LANG_PRESETS: Dict[str, LanguagePreset] = field(default_factory=lambda: {
        "en": LanguagePreset(),
        "ar": LanguagePreset(
            det="detection/v3/det.onnx",
            rec="languages/arabic/rec.onnx",
            keys="languages/arabic/dict.txt",
        ),
    })

    @property
    def resolved_model_dir(self) -> Path:
        """Return the model cache directory, creating it if needed."""
        if self.model_dir is not None:
            path = Path(self.model_dir)
        else:
            path = Path.home() / ".cache" / "rapidocr" / "models"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def preset_for(self, lang: str) -> LanguagePreset:
        """Return the language preset for *lang*.

        Raises:
            InvalidLanguageError: if *lang* is not in ``LANG_PRESETS``.
        """
        preset = self.LANG_PRESETS.get(lang)
        if preset is None:
            from src.utils.exceptions import InvalidLanguageError
            raise InvalidLanguageError(
                f"Unsupported language {lang!r}. "
                f"Available: {list(self.LANG_PRESETS)}"
            )
        return preset
