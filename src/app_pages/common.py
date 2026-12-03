"""Cached loaders shared by every page (data, model, metadata , result tables)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.constants import RESULTS_DIR, STATS_RESULTS_DIR, TEST_PATH, TRAIN_PATH
from src.data_loader import load_nsl_kdd
from src.inference import load_metadata, load_pipeline


@st.cache_data(show_spinner="Loading NSL-KDD ...")
def get_data(split: str = "train") -> pd.DataFrame:
    return load_nsl_kdd(TRAIN_PATH if split == "train" else TEST_PATH)


@st.cache_resource(show_spinner="Loading model ...")
def get_model(task: str):
    return load_pipeline(task)


@st.cache_data
def get_metadata() -> dict:
    return load_metadata()


@st.cache_data
def read_csv(path: str) -> pd.DataFrame | None:
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


def results_path(task: str, *parts) -> Path:
    return RESULTS_DIR.joinpath(task, *parts)


def stats_path(*parts) -> Path:
    return STATS_RESULTS_DIR.joinpath(*parts)


def read_json(path: Path) -> dict | list | None:
    return json.loads(path.read_text()) if path.exists() else None


def sidebar_filters(df: pd.DataFrame, key: str = "f") -> pd.DataFrame:
    """Interactive filters reused by the EDA and statistics pages."""
    st.sidebar.subheader("Filters")
    cats = st.sidebar.multiselect("Attack category", ["Normal", "DoS", "Probe", "R2L", "U2R"],
                                  default=["Normal", "DoS", "Probe", "R2L", "U2R"], key=f"{key}_cat")
    protos = st.sidebar.multiselect("Protocol", sorted(df.protocol_type.unique()),
                                    default=sorted(df.protocol_type.unique()), key=f"{key}_proto")
    services = st.sidebar.multiselect("Service (empty = all)", sorted(df.service.unique()),
                                      key=f"{key}_srv")
    out = df[df.category.isin(cats) & df.protocol_type.isin(protos)]
    if services:
        out = out[out.service.isin(services)]
    st.sidebar.caption(f"{len(out):,} / {len(df):,} records selected")
    return out
