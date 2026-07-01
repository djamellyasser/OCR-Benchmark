"""Multi-model OCR engine factory.

Provides a common abstract base for all OCR engines and five concrete
implementations that can be swapped transparently:

    1. PPOCRv4Engine       — rapidocr_onnxruntime (ONNX)
    2. TrOCREngine         — transformers + optimum ONNX export
    3. PARSeqEngine        — docTR PARSeq (PyTorch → ONNX compatible)
    4. DBNetCRNNEngine     — docTR DBNet + CRNN (PyTorch)
    5. MobileNetV3OCREngine — docTR lightweight mobile variant (PyTorch)

Each engine follows a strict lifecycle::

    engine = SomeEngine(config)
    try:
        lines = engine.predict_page(image_bgr)
    finally:
        engine.close()                # release GPU memory / ONNX sessions
"""

from __future__ import annotations

import abc
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.utils.exceptions import OCREngineError, ModelDownloadError
from src.utils.models import OCRResultLine


# ======================================================================
# Abstract base
# ======================================================================

class BaseOCREngine(abc.ABC):
    """Abstract OCR engine that every model implementation must subclass.

    Lifecycle::

        engine = ConcreteEngine(config_dict)
        try:
            for page in pages:
                lines = engine.predict_page(page_image)
        finally:
            engine.close()
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Store config; subclasses call ``self._build()``."""
        self._config = config
        self._model_name: str = config.get("model_name", "unknown")
        self._lang: str = config.get("lang", "en")
        self._built = False

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def _build(self) -> None:
        """Load model weights / ONNX session. Called once by ``__init__``."""

    @abc.abstractmethod
    def _run_inference(self, image_bgr: np.ndarray) -> List[OCRResultLine]:
        """Run detection → recognition on a single BGR image.

        Returns:
            An ordered list of OCR result lines.
        """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def model_name(self) -> str:
        return self._model_name

    def predict_page(self, image_bgr: np.ndarray) -> List[OCRResultLine]:
        """Predict text on one page image.

        Args:
            image_bgr: (H, W, 3) numpy array in BGR order.

        Returns:
            List of :class:`OCRResultLine`.
        """
        if not self._built:
            self._build()
            self._built = True
        return self._run_inference(image_bgr)

    def close(self) -> None:
        """Release resources (ONNX sessions, GPU memory, …)."""
        self._built = False

    def __enter__(self) -> BaseOCREngine:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


# ======================================================================
# 1. PP-OCRv4  (rapidocr_onnxruntime)
# ======================================================================

class PPOCRv4Engine(BaseOCREngine):
    """PP-OCRv4 via ``rapidocr_onnxruntime`` — fully ONNX, zero PyTorch."""

    def _build(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        kwargs: Dict[str, Any] = {
            "intra_op_num_threads": self._config.get("intra_op_num_threads", -1),
            "inter_op_num_threads": self._config.get("inter_op_num_threads", -1),
            "text_score": self._config.get("text_score", 0.5),
            "print_verbose": self._config.get("print_verbose", False),
        }

        # Resolve model paths
        det = self._config.get("det_model_path")
        rec = self._config.get("rec_model_path")
        keys = self._config.get("rec_keys_path")

        if det is None or rec is None or keys is None:
            preset = self._resolve_preset(self._lang)
            if det is None and preset.get("det"):
                det = str(self._resolve_hf_model(preset["det"]))
            if rec is None and preset.get("rec"):
                rec = str(self._resolve_hf_model(preset["rec"]))
            if keys is None and preset.get("keys"):
                keys = str(self._resolve_hf_model(preset["keys"]))

        if det:
            kwargs["det_model_path"] = det
        if rec:
            kwargs["rec_model_path"] = rec
        if keys:
            kwargs["rec_keys_path"] = keys

        use_cuda = self._config.get("use_cuda", False)
        if use_cuda:
            kwargs["det_use_cuda"] = True
            kwargs["cls_use_cuda"] = True
            kwargs["rec_use_cuda"] = True
            self._warn_if_cuda_unavailable()

        try:
            self._engine = RapidOCR(**kwargs)
        except Exception as exc:
            raise OCREngineError(
                f"Failed to init PP-OCRv4: {exc}"
            ) from exc

    def _run_inference(self, image_bgr: np.ndarray) -> List[OCRResultLine]:
        try:
            raw_result, _ = self._engine(image_bgr)
        except Exception as exc:
            raise OCREngineError(f"PP-OCRv4 inference failed: {exc}") from exc

        lines: List[OCRResultLine] = []
        if raw_result is not None:
            for item in raw_result:
                lines.append(
                    OCRResultLine(
                        text=str(item[1]),
                        confidence=float(item[2]),
                        bbox=item[0],
                    )
                )
        return lines

    def close(self) -> None:
        self._engine = None  # type: ignore[assignment]
        super().close()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _warn_if_cuda_unavailable() -> None:
        import onnxruntime as _ort
        if "CUDAExecutionProvider" not in _ort.get_available_providers():
            print("[WARNING] CUDA requested but not available. CPU fallback.",
                  file=sys.stderr)

    @staticmethod
    def _resolve_preset(lang: str) -> Dict[str, Optional[str]]:
        presets = {
            "en": {"det": None, "rec": None, "keys": None},
            "ar": {
                "det": "detection/v3/det.onnx",
                "rec": "languages/arabic/rec.onnx",
                "keys": "languages/arabic/dict.txt",
            },
        }
        return presets.get(lang, presets["en"])

    @staticmethod
    def _resolve_hf_model(relative_path: str) -> Path:
        from src.core.config import _hf_download
        return _hf_download("monkt/paddleocr-onnx", relative_path)


# ======================================================================
# 2. TrOCR  (transformers → ONNX via optimum)
# ======================================================================

_TrOCR_PROCESSOR: Any = None
_TrOCR_MODEL: Any = None


class TrOCREngine(BaseOCREngine):
    """TrOCR recognition with docTR DBNet text detection.

    Detection finds text regions via docTR's DBNet, then each cropped
    region is passed to TrOCR (ONNX-exported via ``optimum``) for
    recognition.  This avoids the "single blob for the whole page"
    problem that pure TrOCR would produce.

    Detection arch can be overridden via ``config["det_arch"]``
    (default: ``db_resnet34``).
    """

    _MODEL_ID = "microsoft/trocr-base-printed"
    _DET_ARCH = "db_resnet34"

    def _build(self) -> None:
        try:
            import torch
        except ImportError:
            raise OCREngineError("TrOCR requires PyTorch: pip install torch")

        try:
            from optimum.onnxruntime import ORTModelForVision2Seq
            from transformers import TrOCRProcessor
        except ImportError:
            raise OCREngineError(
                "TrOCR ONNX requires optimum[onnxruntime]: "
                "pip install optimum[onnxruntime]"
            )

        global _TrOCR_PROCESSOR, _TrOCR_MODEL

        if _TrOCR_PROCESSOR is None:
            print(f"[INFO] Loading TrOCR processor ({self._MODEL_ID}) …",
                  file=sys.stderr)
            _TrOCR_PROCESSOR = TrOCRProcessor.from_pretrained(self._MODEL_ID)

        if _TrOCR_MODEL is None:
            print(f"[INFO] Loading TrOCR model ({self._MODEL_ID}) …",
                  file=sys.stderr)
            export_path = Path.home() / ".cache" / "rapidocr" / "trocr_onnx"
            export_path.mkdir(parents=True, exist_ok=True)

            if (export_path / "model.onnx").exists():
                _TrOCR_MODEL = ORTModelForVision2Seq.from_pretrained(
                    str(export_path)
                )
            else:
                _TrOCR_MODEL = ORTModelForVision2Seq.from_pretrained(
                    self._MODEL_ID,
                    export=True,
                )
                _TrOCR_MODEL.save_pretrained(str(export_path))
                import torch
                torch.cuda.empty_cache()

        # Load docTR DBNet detection
        det_arch = self._config.get("det_arch", self._DET_ARCH)
        print(f"[INFO] Loading TrOCR detector ({det_arch}) …",
              file=sys.stderr)
        try:
            from doctr.models import detection_predictor
            self._detector = detection_predictor(det_arch, pretrained=True)
        except Exception as exc:
            raise OCREngineError(
                f"Failed to load TrOCR detector ({det_arch}): {exc}"
            ) from exc

    def _run_inference(self, image_bgr: np.ndarray) -> List[OCRResultLine]:
        import torch

        global _TrOCR_PROCESSOR, _TrOCR_MODEL
        if _TrOCR_PROCESSOR is None or _TrOCR_MODEL is None:
            raise OCREngineError("TrOCR not initialised. Call _build() first.")

        h, w = image_bgr.shape[:2]

        # ---- 1. Detect text regions via docTR DBNet ----
        img_rgb = image_bgr[:, :, ::-1].copy()
        det_result = self._detector([img_rgb])[0]
        boxes = det_result["words"]  # (N, 5) – [xmin, ymin, xmax, ymax, conf]

        if len(boxes) == 0:
            return []

        # ---- 2. Recognise each crop with TrOCR ----
        from PIL import Image

        lines: List[OCRResultLine] = []
        for box in boxes:
            xmin_n, ymin_n, xmax_n, ymax_n, det_conf = box

            # Normalised → pixel
            x1 = int(xmin_n * w)
            y1 = int(ymin_n * h)
            x2 = int(xmax_n * w)
            y2 = int(ymax_n * h)

            # Expand crop slightly (5 % padding) for context
            pad_x = max(1, int((x2 - x1) * 0.05))
            pad_y = max(1, int((y2 - y1) * 0.05))
            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(w, x2 + pad_x)
            y2 = min(h, y2 + pad_y)

            crop = img_rgb[y1:y2, x1:x2]
            if crop.shape[0] < 5 or crop.shape[1] < 5:
                continue

            pil_crop = Image.fromarray(crop)
            pixel_values = _TrOCR_PROCESSOR(
                images=pil_crop, return_tensors="pt"
            ).pixel_values
            generated_ids = _TrOCR_MODEL.generate(pixel_values)
            text = _TrOCR_PROCESSOR.batch_decode(
                generated_ids, skip_special_tokens=True
            )[0].strip()

            bbox = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            lines.append(
                OCRResultLine(
                    text=text,
                    confidence=float(det_conf),
                    bbox=bbox,
                )
            )

        return lines

    def close(self) -> None:
        global _TrOCR_MODEL
        if _TrOCR_MODEL is not None:
            try:
                del _TrOCR_MODEL
            except Exception:
                pass
            _TrOCR_MODEL = None
        self._detector = None  # type: ignore[assignment]
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
        super().close()


# ======================================================================
# 3. PARSeq  (docTR)
# ======================================================================

class PARSeqEngine(BaseOCREngine):
    """PARSeq recogniser from ``python-doctr`` with DBNet detection.

    Uses PyTorch under the hood but avoids PaddlePaddle completely,
    so no NumPy version conflict exists.
    """

    def _build(self) -> None:
        try:
            from doctr.models import ocr_predictor
            from doctr.models import detection, recognition
        except ImportError as exc:
            raise OCREngineError(
                "PARSeq requires python-doctr: pip install python-doctr"
            ) from exc

        print("[INFO] Building PARSeq engine (DBNet + PARSeq) …",
              file=sys.stderr)
        det_arch = self._config.get("det_arch", "db_resnet50")
        rec_arch = self._config.get("rec_arch", "parseq")

        try:
            self._predictor = ocr_predictor(
                det_arch=det_arch,
                reco_arch=rec_arch,
                pretrained=True,
            )
        except Exception as exc:
            raise OCREngineError(
                f"Failed to load PARSeq model: {exc}"
            ) from exc

    def _run_inference(self, image_bgr: np.ndarray) -> List[OCRResultLine]:
        import torch

        # doctr expects RGB
        img_rgb = image_bgr[:, :, ::-1].copy()

        try:
            result = self._predictor([img_rgb])
        except Exception as exc:
            raise OCREngineError(f"PARSeq inference failed: {exc}") from exc

        lines: List[OCRResultLine] = []
        for page in result.pages:
            for block in page.blocks:
                for line in block.lines:
                    for word in line.words:
                        # word.geometry → ((xmin, ymin), (xmax, ymax))
                        (x1, y1), (x2, y2) = word.geometry
                        bbox = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                        lines.append(
                            OCRResultLine(
                                text=word.value,
                                confidence=float(word.confidence) if word.confidence else 0.0,
                                bbox=bbox,
                            )
                        )
        return lines

    def close(self) -> None:
        self._predictor = None  # type: ignore[assignment]
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
        super().close()


# ======================================================================
# 4. DBNet + CRNN  (docTR)
# ======================================================================

class DBNetCRNNEngine(BaseOCREngine):
    """Standard DBNet (detection) + CRNN (recognition) via docTR.

    This is the classic two-stage OCR pipeline: Differentiable
    Binarization for text detection + CRNN for text recognition.
    """

    def _build(self) -> None:
        try:
            from doctr.models import ocr_predictor
        except ImportError as exc:
            raise OCREngineError(
                "DBNet+CRNN requires python-doctr: pip install python-doctr"
            ) from exc

        det_arch = self._config.get("det_arch", "db_resnet34")
        rec_arch = self._config.get("rec_arch", "crnn_vgg16_bn")

        print(f"[INFO] Building DBNet+CRNN engine ({det_arch} + {rec_arch}) …",
              file=sys.stderr)

        try:
            self._predictor = ocr_predictor(
                det_arch=det_arch,
                reco_arch=rec_arch,
                pretrained=True,
            )
        except Exception as exc:
            raise OCREngineError(
                f"Failed to load DBNet+CRNN model: {exc}"
            ) from exc

    def _run_inference(self, image_bgr: np.ndarray) -> List[OCRResultLine]:
        img_rgb = image_bgr[:, :, ::-1].copy()

        try:
            result = self._predictor([img_rgb])
        except Exception as exc:
            raise OCREngineError(
                f"DBNet+CRNN inference failed: {exc}"
            ) from exc

        lines: List[OCRResultLine] = []
        for page in result.pages:
            for block in page.blocks:
                for line in block.lines:
                    for word in line.words:
                        (x1, y1), (x2, y2) = word.geometry
                        bbox = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                        lines.append(
                            OCRResultLine(
                                text=word.value,
                                confidence=float(word.confidence) if word.confidence else 0.0,
                                bbox=bbox,
                            )
                        )
        return lines

    def close(self) -> None:
        self._predictor = None
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
        super().close()


# ======================================================================
# 5. MobileNetV3-OCR  (docTR — lightweight)
# ======================================================================

class MobileNetV3OCREngine(BaseOCREngine):
    """Lightweight CPU-optimised OCR using MobileNetV3 backbones.

    Detection:  ``db_mobilenet_v3_large``
    Rec:        ``crnn_mobilenet_v3_large``
    """

    def _build(self) -> None:
        try:
            from doctr.models import ocr_predictor
        except ImportError as exc:
            raise OCREngineError(
                "MobileNetV3-OCR requires python-doctr: pip install python-doctr"
            ) from exc

        det_arch = self._config.get("det_arch", "db_mobilenet_v3_large")
        rec_arch = self._config.get("rec_arch", "crnn_mobilenet_v3_large")

        print(
            f"[INFO] Building MobileNetV3-OCR engine "
            f"({det_arch} + {rec_arch}) …",
            file=sys.stderr,
        )

        try:
            self._predictor = ocr_predictor(
                det_arch=det_arch,
                reco_arch=rec_arch,
                pretrained=True,
            )
        except Exception as exc:
            raise OCREngineError(
                f"Failed to load MobileNetV3-OCR model: {exc}"
            ) from exc

    def _run_inference(self, image_bgr: np.ndarray) -> List[OCRResultLine]:
        img_rgb = image_bgr[:, :, ::-1].copy()

        try:
            result = self._predictor([img_rgb])
        except Exception as exc:
            raise OCREngineError(
                f"MobileNetV3-OCR inference failed: {exc}"
            ) from exc

        lines: List[OCRResultLine] = []
        for page in result.pages:
            for block in page.blocks:
                for line in block.lines:
                    for word in line.words:
                        (x1, y1), (x2, y2) = word.geometry
                        bbox = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                        lines.append(
                            OCRResultLine(
                                text=word.value,
                                confidence=float(word.confidence) if word.confidence else 0.0,
                                bbox=bbox,
                            )
                        )
        return lines

    def close(self) -> None:
        self._predictor = None
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
        super().close()


# ======================================================================
# Engine registry
# ======================================================================

ENGINE_REGISTRY: Dict[str, type] = {
    "PP-OCRv4": PPOCRv4Engine,
    "TrOCR": TrOCREngine,
    "PARSeq": PARSeqEngine,
    "DBNet+CRNN": DBNetCRNNEngine,
    "MobileNetV3": MobileNetV3OCREngine,
}


def create_engine(model_name: str, config: Dict[str, Any]) -> BaseOCREngine:
    """Factory: return an engine instance for *model_name*.

    Args:
        model_name: One of the keys in ``ENGINE_REGISTRY``.
        config: Dict with keys like ``model_name``, ``lang``, ``use_cuda``,
            ``det_model_path``, ``rec_model_path``, etc.

    Returns:
        An initialised (but not yet built) engine.

    Raises:
        OCREngineError: If *model_name* is unknown.
    """
    cls = ENGINE_REGISTRY.get(model_name)
    if cls is None:
        raise OCREngineError(
            f"Unknown model {model_name!r}. "
            f"Available: {list(ENGINE_REGISTRY)}"
        )
    return cls(config)
