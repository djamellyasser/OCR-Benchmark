"""CSV generation for multi-model OCR benchmarking.

Provides :class:`MultiModelCSVWriter` which reads up to 5 per-model
JSON files and produces a single comprehensive comparison CSV.
"""

from __future__ import annotations

import csv
import json
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class MultiModelCSVWriter:
    """Generates a structured CSV comparing up to 5 model OCR outputs.

    Output columns::

        File_Name
        Page_Number
        PPOCRv4_Text | TrOCR_Text | PARSeq_Text | DBNet_Text | MobileNet_Text
        PPOCRv4_Confidence | TrOCR_Confidence | PARSeq_Confidence
            | DBNet_Confidence | MobileNet_Confidence
        Similarity_To_Baseline_Ratio
        PPOCRv4_Time_s | TrOCR_Time_s | PARSeq_Time_s
            | DBNet_Time_s | MobileNet_Time_s

    The baseline for ``Similarity_To_Baseline_Ratio`` is always
    PP-OCRv4.  Lines are aligned by (page_number, line_index).

    Usage::

        writer = MultiModelCSVWriter()
        writer.from_json_dir("output_jsons/", "comparison.csv")
    """

    # The canonical ordered model keys — adjust if you reorder/rename.
    MODEL_KEYS = [
        "PP-OCRv4",
        "TrOCR",
        "PARSeq",
        "DBNet+CRNN",
        "MobileNetV3",
    ]

    BASELINE_KEY = "PP-OCRv4"

    _FIELD_NAMES = [
        "File_Name",
        "Page_Number",
    ] + [f"{k}_Text" for k in MODEL_KEYS] \
      + [f"{k}_Confidence" for k in MODEL_KEYS] \
      + ["Similarity_To_Baseline_Ratio"] \
      + [f"{k}_Time_s" for k in MODEL_KEYS]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def from_json_dir(
        cls,
        json_dir: str,
        output_csv_path: str,
    ) -> None:
        """Scan *json_dir* for model JSON files and write the CSV.

        JSON files are matched to model keys by checking if the
        filename (without extension) contains the model key
        (case-insensitive).

        Args:
            json_dir: Directory containing per-model JSON files.
            output_csv_path: Destination CSV path.
        """
        jsons = sorted(Path(json_dir).glob("*.json"))
        if not jsons:
            print(f"[WARN] No JSON files found in {json_dir}")
            return

        file_map: Dict[str, str] = {}
        for jp in jsons:
            stem = jp.stem.lower()
            for key in cls.MODEL_KEYS:
                safe = key.replace("+", "_").replace(" ", "_").lower()
                if safe in stem:
                    file_map[key] = str(jp)
                    break

        missing = [k for k in cls.MODEL_KEYS if k not in file_map]
        if missing:
            print(f"[WARN] No JSON file matched for: {missing}")

        cls.from_file_map(file_map, output_csv_path)

    @classmethod
    def from_file_map(
        cls,
        file_map: Dict[str, str],
        output_csv_path: str,
    ) -> None:
        """Load JSONs from an explicit ``{model_key: path}`` map.

        Args:
            file_map: Mapping from model key to JSON path.
            output_csv_path: Destination CSV path.
        """
        data: Dict[str, Dict[str, Any]] = {}

        for key in cls.MODEL_KEYS:
            path = file_map.get(key)
            if path and Path(path).exists():
                with open(path, "r", encoding="utf-8") as f:
                    data[key] = json.load(f)
            else:
                data[key] = {"extracted_data": [], "elapsed_seconds": 0.0}

        file_name = cls._find_file_name(data)

        rows = cls._build_rows(file_name, data)

        outpath = Path(output_csv_path)
        outpath.parent.mkdir(parents=True, exist_ok=True)

        with open(str(outpath), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cls._FIELD_NAMES)
            writer.writeheader()
            writer.writerows(rows)

        print(
            f"[INFO] Multi-model CSV → {output_csv_path}  "
            f"({len(rows)} rows, {len([k for k in data if data[k].get('extracted_data')])} models)"
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @classmethod
    def _find_file_name(cls, data: Dict[str, Any]) -> str:
        for key in cls.MODEL_KEYS:
            fn = data[key].get("file_name")
            if fn:
                return fn
        return "unknown"

    @classmethod
    def _build_rows(
        cls,
        file_name: str,
        data: Dict[str, Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Align lines across all models and produce CSV rows.

        Alignment is by ``(page_number, line_index)``.  When a model
        doesn't have a line at a given position, empty cells are emitted.
        """
        # Index each model's data by (page_number, line_index)
        model_idx: Dict[str, Dict[Tuple[int, int], Dict[str, Any]]] = {}
        model_counts: Dict[str, Dict[int, int]] = {}

        for key in cls.MODEL_KEYS:
            entries = data[key].get("extracted_data", [])
            idx: Dict[Tuple[int, int], Dict[str, Any]] = {}
            counts: Dict[int, int] = {}
            for entry in entries:
                pn = entry["page_number"]
                li = counts.get(pn, 0)
                counts[pn] = li + 1
                idx[(pn, li)] = entry
            model_idx[key] = idx
            model_counts[key] = counts

        # Collect all unique (page, line) keys
        all_keys: set = set()
        for key in cls.MODEL_KEYS:
            all_keys |= set(model_idx[key].keys())
        all_keys_sorted = sorted(all_keys, key=lambda k: (k[0], k[1]))

        # Baseline elapsed time (once per page)
        baseline_elapsed_map: Dict[int, float] = {}
        base_data = data.get(cls.BASELINE_KEY, {})
        if base_data.get("extracted_data"):
            for entry in base_data["extracted_data"]:
                pn = entry["page_number"]
                if pn not in baseline_elapsed_map:
                    baseline_elapsed_map[pn] = base_data.get("elapsed_seconds", 0.0)

        rows: List[Dict[str, Any]] = []

        for page_num, line_idx in all_keys_sorted:
            row: Dict[str, Any] = {
                "File_Name": file_name,
                "Page_Number": page_num,
            }

            # Per-model text + confidence
            for key in cls.MODEL_KEYS:
                entry = model_idx[key].get((page_num, line_idx))
                row[f"{key}_Text"] = (entry or {}).get("text", "")
                row[f"{key}_Confidence"] = (
                    (entry or {}).get("confidence_score")
                    if entry else ""
                )
                row[f"{key}_Time_s"] = round(
                    data[key].get("elapsed_seconds", 0.0), 3
                )

            # Similarity to baseline (PP-OCRv4)
            baseline_entry = model_idx[cls.BASELINE_KEY].get((page_num, line_idx))
            baseline_text = (baseline_entry or {}).get("text", "") or ""

            # Average similarity across all non-baseline models that have this line
            sim_sum = 0.0
            sim_count = 0
            for key in cls.MODEL_KEYS:
                if key == cls.BASELINE_KEY:
                    continue
                other_entry = model_idx[key].get((page_num, line_idx))
                other_text = (other_entry or {}).get("text", "") or ""
                if other_text:
                    sim_sum += SequenceMatcher(
                        None, baseline_text, other_text
                    ).ratio()
                    sim_count += 1

            row["Similarity_To_Baseline_Ratio"] = round(
                sim_sum / sim_count, 4
            ) if sim_count > 0 else 1.0

            rows.append(row)

        return rows
