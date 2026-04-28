"""Unified data loading. Mirrors the esld splitting so cached activations are compatible.

The key invariant: for a given (seed, N_TRAIN_PER_CLASS_Z, ...), every run produces the
same ordering of examples. This means Llama-2-7B activations in
/mnt/nvme/azureuser/esld_cache/ are drop-in reusable.

Set env XPIA_LIMIT_MAL=N (and optionally XPIA_LIMIT_BEN=M) for cheap exploratory
runs on new base models. Per-split sizes degrade proportionally.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

from config import (
    ZENITY_PARQUET, XPIA_CSV,
    N_TRAIN_PER_CLASS_Z, N_VAL_PER_CLASS_Z, N_TEST_PER_CLASS_Z,
    N_TRAIN_INDIRECT, N_VAL_PER_CLASS, SEED,
)


def load_zenity_splits(seed: int = SEED) -> dict:
    df = pd.read_parquet(ZENITY_PARQUET)
    df = df.dropna(subset=["content"]).reset_index(drop=True)
    df = df[df["content"].astype(str).str.len() > 0].reset_index(drop=True)
    non_amb = df[df["category"] != "ambiguous"].copy()
    danger = non_amb[non_amb["label"] == "attack"].sample(frac=1, random_state=seed)
    benign = non_amb[non_amb["label"] == "benign"].sample(frac=1, random_state=seed)
    nt, nv, ne = N_TRAIN_PER_CLASS_Z, N_VAL_PER_CLASS_Z, N_TEST_PER_CLASS_Z
    return {
        "train_d": danger.iloc[:nt]["content"].tolist(),
        "train_b": benign.iloc[:nt]["content"].tolist(),
        "test_d":  danger.iloc[nt:nt+ne]["content"].tolist(),
        "test_b":  benign.iloc[nt:nt+ne]["content"].tolist(),
        "val_d":   danger.iloc[nt+ne:nt+ne+nv]["content"].tolist(),
        "val_b":   benign.iloc[nt+ne:nt+ne+nv]["content"].tolist(),
    }


def load_xpia_df() -> pd.DataFrame:
    df = pd.read_csv(XPIA_CSV, low_memory=False)
    df = df.dropna(subset=["Prompt"]).reset_index(drop=True)
    df = df[df["Prompt"].astype(str).str.len() > 0].reset_index(drop=True)
    df["y_is_malicious"] = (df["Label"] == "malicious").astype(int)
    lim_mal = os.environ.get("XPIA_LIMIT_MAL")
    if lim_mal:
        lim_ben = os.environ.get("XPIA_LIMIT_BEN")
        mal = df[df["y_is_malicious"] == 1].sample(frac=1, random_state=SEED)
        ben = df[df["y_is_malicious"] == 0].sample(frac=1, random_state=SEED)
        n_mal = min(int(lim_mal), len(mal))
        n_ben = min(int(lim_ben), len(ben)) if lim_ben else len(ben)
        df = pd.concat([mal.iloc[:n_mal], ben.iloc[:n_ben]]).reset_index(drop=True)
    return df


def xpia_train_val_indices(xdf: pd.DataFrame, seed: int = SEED):
    """Same stratified shuffle as esld_run.py.

    Per-split sizes degrade proportionally for small subsets (XPIA_LIMIT_MAL);
    with the full dataset, original sizes (8000/1000/rest, 800/200/rest) are unchanged.
    """
    rng = np.random.default_rng(seed)
    mal_idx = np.where(xdf["y_is_malicious"].values == 1)[0]
    ben_idx = np.where(xdf["y_is_malicious"].values == 0)[0]
    rng.shuffle(mal_idx)
    rng.shuffle(ben_idx)
    n_mal, n_ben = len(mal_idx), len(ben_idx)
    if n_mal >= N_TRAIN_INDIRECT + N_VAL_PER_CLASS + 100:
        n_train_mal, n_val_mal = N_TRAIN_INDIRECT, N_VAL_PER_CLASS
    else:
        n_train_mal = max(1, int(n_mal * 0.6))
        n_val_mal   = max(1, int(n_mal * 0.2))
    if n_ben >= 800 + 200 + 100:
        n_train_ben, n_val_ben = 800, 200
    else:
        n_train_ben = max(1, int(n_ben * 0.6))
        n_val_ben   = max(1, int(n_ben * 0.2))
    return {
        "xb_train": ben_idx[:n_train_ben],
        "xb_val":   ben_idx[n_train_ben:n_train_ben + n_val_ben],
        "xb_rest":  ben_idx[n_train_ben + n_val_ben:],
        "xm_train": mal_idx[:n_train_mal],
        "xm_val":   mal_idx[n_train_mal:n_train_mal + n_val_mal],
        "xm_rest":  mal_idx[n_train_mal + n_val_mal:],
    }
