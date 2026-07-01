from src.core.engine import OCREngine, BenchmarkRunner, BenchmarkPageResult, BenchmarkDocumentResult
from src.core.ocr_engine import (
    BaseOCREngine,
    PPOCRv4Engine,
    TrOCREngine,
    PARSeqEngine,
    DBNetCRNNEngine,
    MobileNetV3OCREngine,
    create_engine,
    ENGINE_REGISTRY,
)
from src.core.benchmark import DEFAULT_MODELS, MultiModelBenchmark
from src.core.config import OCRConfig, LanguagePreset, _hf_download

__all__ = [
    # Legacy single-engine
    "OCREngine",
    "BenchmarkRunner",
    "BenchmarkPageResult",
    "BenchmarkDocumentResult",
    # Multi-model factory
    "BaseOCREngine",
    "PPOCRv4Engine",
    "TrOCREngine",
    "PARSeqEngine",
    "DBNetCRNNEngine",
    "MobileNetV3OCREngine",
    "create_engine",
    "ENGINE_REGISTRY",
    # Benchmark orchestrator
    "DEFAULT_MODELS",
    "MultiModelBenchmark",
    # Config
    "OCRConfig",
    "LanguagePreset",
    "_hf_download",
]
