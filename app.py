#!/usr/bin/env python3
"""Streamlit dashboard for multi-model ONNX OCR benchmarking.

Usage:
    streamlit run app.py
"""

from __future__ import annotations

import io
import os
import time
import zipfile
from pathlib import Path

import streamlit as st

from src.core.benchmark import DEFAULT_MODELS, MultiModelBenchmark
from src.utils.formatter import OCRFormatter
from src.utils.json_helper import MultiModelCSVWriter

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="OCR Benchmarking Dashboard",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Sidebar: hardware info + settings
# ---------------------------------------------------------------------------

st.sidebar.title("OCR Benchmark")
st.sidebar.markdown("---")


def _hardware_status() -> str:
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" in providers:
            return "GPU (CUDA)"
        return "CPU"
    except Exception:
        return "unknown"


hw_status = _hardware_status()
hw_icon = "" if hw_status == "GPU (CUDA)" else ""
st.sidebar.metric("Hardware Backend", f"{hw_icon} {hw_status}")

st.sidebar.markdown("---")
st.sidebar.subheader("Settings")

lang = st.sidebar.selectbox("Language", ["en", "ar"], index=0)
dpi = st.sidebar.slider("Raster DPI", 150, 600, 300, step=50)
use_cuda = st.sidebar.checkbox("CUDA (if available)", value=False)
threads = st.sidebar.number_input(
    "ONNX Threads", min_value=-1, max_value=32, value=-1,
    help="-1 = auto",
)
model_options = st.sidebar.multiselect(
    "Models",
    DEFAULT_MODELS,
    default=DEFAULT_MODELS,
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Upload PDFs, configure settings, then click "
    "**Start Benchmarking**.  Each file runs all 5 models "
    "sequentially.  Download per-file CSVs or ZIP bundles "
    "from the results section."
)

# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------

st.title("Multi-Model OCR Benchmarking")
st.markdown(
    "Upload one or more PDFs to benchmark across "
    f"**{len(model_options)}** OCR engines."
)

# File uploader
uploaded_files = st.file_uploader(
    "Choose PDF files",
    type="pdf",
    accept_multiple_files=True,
    label_visibility="collapsed",
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "results" not in st.session_state:
    st.session_state.results: dict = {}

# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

if uploaded_files and st.button(
    "Start Benchmarking", type="primary", use_container_width=True
):
    st.session_state.results = {}
    outputs_root = Path("outputs")
    outputs_root.mkdir(exist_ok=True)

    num_files = len(uploaded_files)

    for file_idx, uploaded_file in enumerate(uploaded_files):
        pdf_name = Path(uploaded_file.name).stem
        safe_name = pdf_name.replace(" ", "_").replace("(", "").replace(")", "")
        out_dir = outputs_root / safe_name
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save uploaded file to disk
        tmp_pdf = out_dir / uploaded_file.name
        tmp_pdf.write_bytes(uploaded_file.getvalue())

        file_label = f"**{uploaded_file.name}**  ({file_idx + 1}/{num_files})"

        # ── Status container ──────────────────────────────────────────
        with st.status(file_label, expanded=True, state="running") as status:
            log_placeholder = st.empty()
            col_prog, col_model = st.columns([3, 1])
            with col_prog:
                page_progress = st.progress(0, text="Pages")
            with col_model:
                model_progress = st.progress(0, text="Models")

            # ── Log collector ─────────────────────────────────────────
            logs: list[str] = []

            def _log(msg: str) -> None:
                logs.append(msg)
                log_placeholder.code("\n".join(logs[-30:]), language="")

            _log(f"Rasterising PDF at {dpi} DPI ...")

            # ── Run benchmark ─────────────────────────────────────────
            runner = MultiModelBenchmark(
                model_names=model_options,
                lang=lang,
                use_cuda=use_cuda,
                dpi=dpi,
                threads=threads,
            )

            def _progress_cb(
                stage: str,
                model_name: str,
                current: int,
                total: int,
                message: str,
            ) -> None:
                _log(message)
                if stage == "model_start":
                    model_progress.progress(0, text=model_name)
                elif stage == "model_done" or stage == "error":
                    model_progress.progress(1.0, text=model_name)
                if stage == "page_done" and total > 0:
                    page_progress.progress(current / total)
                time.sleep(0.005)  # yield to Streamlit event loop

            try:
                bench_result = runner.run(
                    str(tmp_pdf), progress_callback=_progress_cb
                )
            except Exception as exc:
                _log(f"FATAL: {exc}")
                status.update(
                    label=f"Failed: {uploaded_file.name}",
                    state="error",
                )
                continue

            # ── Write outputs ─────────────────────────────────────────
            _log("Writing JSON outputs ...")
            json_paths = OCRFormatter.write_all_benchmark_jsons(
                bench_result, str(out_dir)
            )

            csv_filename = f"{safe_name}_comparison_report.csv"
            csv_path = str(out_dir / csv_filename)
            MultiModelCSVWriter.from_file_map(json_paths, csv_path)

            _log(
                f"Done — {bench_result.total_lines() if hasattr(bench_result, 'total_lines') else ''} "
                f"lines across {len(bench_result.evaluation_order)} models"
            )

            status.update(label=f"Complete: {uploaded_file.name}", state="complete")

        # ── Store for download buttons ────────────────────────────────
        st.session_state.results[safe_name] = {
            "display_name": uploaded_file.name,
            "bench_result": bench_result,
            "json_paths": json_paths,
            "csv_path": csv_path,
            "out_dir": str(out_dir),
        }

        page_progress.progress(1.0, text="Done")

    st.success(f"All {num_files} file(s) processed successfully!")
    st.rerun()

# ---------------------------------------------------------------------------
# Download section
# ---------------------------------------------------------------------------

if st.session_state.results:
    st.divider()
    st.subheader("Download Results")

    for safe_name, data in st.session_state.results.items():
        display_name = data["display_name"]
        bench_result = data["bench_result"]
        json_paths = data["json_paths"]
        csv_path = data["csv_path"]

        # Summary metrics
        total_lines_all = sum(
            r.total_lines for r in bench_result.results.values()
        )
        total_time_all = sum(
            r.total_elapsed_sec for r in bench_result.results.values()
        )

        with st.expander(f"  {display_name}", expanded=True):
            # ── Metric cards ──────────────────────────────────────────
            mc = st.columns(len(bench_result.evaluation_order) + 1)
            mc[0].metric("Total (all models)", f"{total_lines_all} lines")
            for i, mname in enumerate(bench_result.evaluation_order):
                r = bench_result.results[mname]
                mc[i + 1].metric(
                    mname,
                    f"{r.total_lines} lines",
                    delta=f"{r.total_elapsed_sec:.1f}s",
                )

            # ── Download buttons ──────────────────────────────────────
            dc = st.columns(2)

            # CSV
            with open(csv_path, "r", encoding="utf-8") as fh:
                csv_content = fh.read()
            dc[0].download_button(
                label=f"  CSV Report",
                data=csv_content,
                file_name=f"{safe_name}_comparison_report.csv",
                mime="text/csv",
                use_container_width=True,
            )

            # ZIP bundle
            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for mname, jpath in json_paths.items():
                    arcname = f"{safe_name}_{Path(jpath).name}"
                    zf.write(jpath, arcname=arcname)
            zip_buf.seek(0)
            dc[1].download_button(
                label=f"  JSON Bundle (.zip)",
                data=zip_buf,
                file_name=f"{safe_name}_jsons.zip",
                mime="application/zip",
                use_container_width=True,
            )

            # Per-model quick peek
            st.caption("Per-model summary")
            for mname in bench_result.evaluation_order:
                r = bench_result.results[mname]
                st.text(
                    f"  {mname:20s}  {r.total_lines:4d} lines  "
                    f"  {r.total_elapsed_sec:8.3f}s"
                )
