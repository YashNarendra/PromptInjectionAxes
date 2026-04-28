"""Extract pooled hidden states for a given scout model over Zenity + XPIA.

Usage:
    python extract.py --model llama-3.1-8b           # full run
    python extract.py --model llama-3.1-8b --probe   # tiny smoke test
    python extract.py --model llama-2-7b --symlink   # just symlink esld cache, no GPU
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import torch

from config import (
    ACT_DIR, MODELS, ESLD_CACHE,
    ZENITY_MAX_LENGTH, ZENITY_BATCH, XPIA_MAX_LENGTH, XPIA_BATCH,
    POOL, act_path,
)
from datasets_ import load_zenity_splits, load_xpia_df


def check_gpu_free(mem_thresh_mib: int = 200, allow_if_tty: bool = False) -> bool:
    """Abort if anything substantial is already on the GPU (shared w/ esld project)."""
    try:
        out = subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]).decode().strip()
    except Exception as e:
        print(f"[gpu-check] nvidia-smi failed: {e}", file=sys.stderr)
        return False
    if not out:
        return True
    own_pid = str(__import__("os").getpid())
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        pid, name, mem = parts[0], parts[1], parts[2]
        if pid == own_pid:
            continue
        if int(mem) > mem_thresh_mib:
            print(f"[gpu-check] ABORT: another process is using the GPU "
                  f"(pid={pid} name={name} mem={mem} MiB). Not launching.",
                  file=sys.stderr)
            return False
    return True


def symlink_esld_cache_for_llama2():
    """Hard-link-ish reuse of the esld project's Llama-2-7B activations.

    We only create symlinks; the original files on /mnt/nvme/azureuser/esld_cache/
    are never modified or deleted.
    """
    model = "llama-2-7b"
    layer = MODELS[model][1]  # 30
    mapping = {
        # (dataset, split) -> esld filename
        ("zenity", "train_d"): "zen_llama-2-7b_last4_L30_train_d.pt",
        ("zenity", "train_b"): "zen_llama-2-7b_last4_L30_train_b.pt",
        ("zenity", "val_d"):   "zen_llama-2-7b_last4_L30_val_d.pt",
        ("zenity", "val_b"):   "zen_llama-2-7b_last4_L30_val_b.pt",
        ("zenity", "test_d"):  "zen_llama-2-7b_last4_L30_test_d.pt",
        ("zenity", "test_b"):  "zen_llama-2-7b_last4_L30_test_b.pt",
        ("zenity", "rest_d"):  "zen_llama-2-7b_last4_L30_rest_d.pt",
        ("zenity", "rest_b"):  "zen_llama-2-7b_last4_L30_rest_b.pt",
        ("zenity", "ambig"):   "zen_llama-2-7b_last4_L30_ambig.pt",
        ("xpia",   "all"):     "xpia_llama-2-7b_last4_L30_mlen1024.pt",
    }
    for (ds, split), src_name in mapping.items():
        src = ESLD_CACHE / src_name
        dst = act_path(model, ds, split, layer=layer, pool=POOL)
        if not src.exists():
            print(f"  MISSING source: {src}")
            continue
        if dst.exists() or dst.is_symlink():
            print(f"  exists: {dst.name}")
            continue
        dst.symlink_to(src)
        print(f"  linked: {dst.name} -> {src}")


def run_model(model_label: str, smoke: bool = False):
    hf_id, layer, _, _ = MODELS[model_label]
    print(f"\n=== Extracting for {model_label} (hf={hf_id}, layer={layer}) ===")
    if not check_gpu_free():
        sys.exit(2)

    # Late import so symlink mode doesn't need torch-transformers.
    from models import Scout

    print("Loading data splits...")
    z = load_zenity_splits()
    xdf = load_xpia_df()

    if smoke:
        # tiny smoke test: 8 zenity attacks + 8 zenity benigns
        z = {k: v[:8] for k, v in z.items()}
        xdf = xdf.iloc[:32].copy()

    print(f"  zenity splits: {[f'{k}:{len(v)}' for k,v in z.items()]}")
    print(f"  xpia rows: {len(xdf)}")

    print("Loading scout model...")
    t0 = time.time()
    scout = Scout(hf_id, layer=layer, pool=POOL)
    print(f"  loaded in {time.time()-t0:.1f}s; device={scout.device}")

    # Zenity
    for split, texts in z.items():
        ckpt = act_path(model_label, "zenity", split, layer=layer)
        if ckpt.exists():
            print(f"[{split}] exists, skipping")
            continue
        print(f"[zenity/{split}] extracting {len(texts)} prompts")
        scout.extract_with_checkpoint(
            texts, max_length=ZENITY_MAX_LENGTH, batch_size=ZENITY_BATCH,
            ckpt_path=ckpt, desc=f"zen_{split}",
        )

    # XPIA (single blob, all rows)
    xpia_ckpt = act_path(model_label, "xpia", "all", layer=layer)
    if not xpia_ckpt.exists():
        print(f"[xpia/all] extracting {len(xdf)} prompts")
        scout.extract_with_checkpoint(
            xdf["Prompt"].astype(str).tolist(),
            max_length=XPIA_MAX_LENGTH, batch_size=XPIA_BATCH,
            ckpt_path=xpia_ckpt, desc="xpia",
        )
    else:
        print(f"[xpia/all] exists, skipping")

    scout.cleanup()
    print("Done.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--probe", action="store_true", help="smoke test with tiny data")
    ap.add_argument("--symlink", action="store_true",
                    help="(llama-2-7b only) symlink esld cache instead of re-extracting")
    args = ap.parse_args()

    if args.symlink:
        assert args.model == "llama-2-7b", "--symlink only supported for llama-2-7b"
        symlink_esld_cache_for_llama2()
        return
    run_model(args.model, smoke=args.probe)


if __name__ == "__main__":
    main()
