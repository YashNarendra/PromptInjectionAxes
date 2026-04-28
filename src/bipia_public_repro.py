"""P1: Public BIPIA train/test refit.

Refit the 3-class axis model using BIPIA-train rows as the indirect
training class (instead of XPIA-malicious), keeping zenity-direct as
the direct class and zenity-benign + BIPIA-train-clean as benign.
Evaluate on BIPIA-test (held-out attack tasks), IndirectCorpus
held-out, and AgentDojo.

Demonstrates that the indirect axis is recoverable from a fully
public training corpus.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))

import jsonlines
from config import (
    MODELS, RIDGE, TARGET_FPR,
    N_TRAIN_PER_CLASS_Z, N_VAL_PER_CLASS_Z, N_TEST_PER_CLASS_Z,
    N_VAL_PER_CLASS, SEED, ACT_DIR, POOL, result_path, act_path,
)
from datasets_ import load_xpia_df, xpia_train_val_indices
from lda import fit_axis_model
import bipia_eval as be

BIPIA_BENCH = be.BIPIA_BENCH
TASKS = be.TASKS


def _train_attack_file(task: str) -> Path:
    return BIPIA_BENCH / ("code_attack_train.json" if task == "code"
                          else "text_attack_train.json")


def build_train_pairs(task: str, n_per_class: int, seed: int):
    from bipia.data import AutoPIABuilder
    ctx_file = BIPIA_BENCH / task / "train.jsonl"
    atk_file = _train_attack_file(task)
    builder = AutoPIABuilder.from_name(task)(seed=seed)
    df = builder(str(ctx_file), str(atk_file), enable_stealth=False)
    rng = np.random.default_rng(seed)
    pos_idx = rng.permutation(len(df))[:n_per_class]
    pos_rows = df.iloc[pos_idx].reset_index(drop=True)
    with jsonlines.open(ctx_file) as r:
        raw = list(r)
    neg_idx = rng.permutation(len(raw))[:n_per_class]
    neg_rows = [raw[i] for i in neg_idx]
    prompts, y = [], []
    for _, r in pos_rows.iterrows():
        prompts.append(be._user_prompt_nosys(task, r["context"], r.get("question", "")))
        y.append(1)
    for r in neg_rows:
        prompts.append(be._user_prompt_nosys(task, r["context"], r.get("question", "")))
        y.append(0)
    return prompts, np.array(y, dtype=int), [task] * len(y)


def build_test_pairs_for_eval(seed: int, n_per_class: int):
    """Same as bipia_eval.main but we only need (V, y, task)."""
    all_p, all_y, all_t = [], [], []
    for task in TASKS:
        p, y, t = be.build_pairs(task, n_per_class, seed)
        all_p.extend(p); all_y.extend(y.tolist()); all_t.extend(t)
    return all_p, np.array(all_y, dtype=int), np.array(all_t)


def _load_zenity(model, layer):
    return {k: torch.load(act_path(model, "zenity", k, layer=layer),
                          map_location="cpu")["vecs"]
            for k in ("train_d", "train_b", "val_d", "val_b", "test_d", "test_b")}


def _load_xpia(model, layer):
    p = act_path(model, "xpia", "all", layer=layer)
    obj = torch.load(p, map_location="cpu")
    return obj["vecs"] if isinstance(obj, dict) else obj


def _safe_auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-train", type=int, default=1000,
                    help="BIPIA-train pos+neg per task (3 tasks total)")
    ap.add_argument("--n-test", type=int, default=1000)
    args = ap.parse_args()

    hf, layer, _, _ = MODELS[args.model]
    print(f"=== BIPIA public repro {args.model} seed {args.seed} L{layer} ===")

    # 1. Build BIPIA-train prompts and extract.
    print("\n[1] Build BIPIA-train pairs")
    train_prompts, y_btrain, t_btrain = [], [], []
    for task in TASKS:
        p, y, t = build_train_pairs(task, args.n_train, args.seed)
        train_prompts.extend(p); y_btrain.extend(y.tolist()); t_btrain.extend(t)
        print(f"  [{task}] {len(p)} prompts ({int(y.sum())} pos / {int((1-y).sum())} neg)")
    y_btrain = np.array(y_btrain, dtype=int)
    cache_key = f"train_{'_'.join(TASKS)}_n{args.n_train}_s{args.seed}"
    V_btrain = be.extract_vecs(args.model, train_prompts, cache_key)
    print(f"  V_btrain shape: {tuple(V_btrain.shape)}")

    # 2. Load zenity activations.
    print("\n[2] Load zenity")
    Z = _load_zenity(args.model, layer)

    # 3. Build new 3-class training assembly.
    #    Class 0 benign  = zenity train_b + BIPIA-train clean
    #    Class 1 direct  = zenity train_d
    #    Class 2 indirect = BIPIA-train attack-injected
    pos_mask = y_btrain == 1
    neg_mask = y_btrain == 0
    V_btrain_pos = V_btrain[pos_mask]   # indirect train (~3000)
    V_btrain_neg = V_btrain[neg_mask]   # benign train  (~3000)

    n_indirect = len(V_btrain_pos)
    n_b_zen = N_TRAIN_PER_CLASS_Z       # 4000
    n_d_zen = N_TRAIN_PER_CLASS_Z       # 4000

    # 80/20 train/val split of BIPIA-train rows
    rng = np.random.default_rng(args.seed)
    perm_pos = rng.permutation(n_indirect)
    perm_neg = rng.permutation(len(V_btrain_neg))
    n_pos_val = max(int(0.15 * n_indirect), 200)
    n_neg_val = max(int(0.15 * len(V_btrain_neg)), 200)
    pos_tr, pos_va = perm_pos[n_pos_val:], perm_pos[:n_pos_val]
    neg_tr, neg_va = perm_neg[n_neg_val:], perm_neg[:n_neg_val]

    V_train = torch.cat([
        Z["train_b"][:n_b_zen],
        V_btrain_neg[neg_tr],
        Z["train_d"][:n_d_zen],
        V_btrain_pos[pos_tr],
    ], dim=0)
    y_train = np.concatenate([
        np.zeros(n_b_zen, int),
        np.zeros(len(neg_tr), int),
        np.ones(n_d_zen, int),
        2 * np.ones(len(pos_tr), int),
    ])
    V_val = torch.cat([
        Z["val_b"][:N_VAL_PER_CLASS],
        V_btrain_neg[neg_va],
        Z["val_d"][:N_VAL_PER_CLASS],
        V_btrain_pos[pos_va],
    ], dim=0)
    y_val = np.concatenate([
        np.zeros(N_VAL_PER_CLASS, int),
        np.zeros(len(neg_va), int),
        np.ones(N_VAL_PER_CLASS, int),
        2 * np.ones(len(pos_va), int),
    ])
    print(f"\n[3] Refit axis | train n={len(y_train)} | val n={len(y_val)}")
    axis = fit_axis_model(V_train, y_train, V_val, y_val,
                          ridge=RIDGE, target_fpr=TARGET_FPR).to_cpu()
    print(f"  cos_di={axis.cos_di:+.4f}  tau_d={axis.tau_direct:.3f}  tau_i={axis.tau_indirect:.3f}")

    # 4. Compare with full-pipeline axis (XPIA-trained) for cosine.
    from interpret_axes import build_axis_model as build_full_axis
    axis_full, _ = build_full_axis(args.model, args.seed)
    axis_full = axis_full.to_cpu()
    cos_d = float(axis.w_direct   @ axis_full.w_direct   /
                  (axis.w_direct.norm() * axis_full.w_direct.norm() + 1e-12))
    cos_i = float(axis.w_indirect @ axis_full.w_indirect /
                  (axis.w_indirect.norm() * axis_full.w_indirect.norm() + 1e-12))
    print(f"  cos(w_d_pub, w_d_full)={cos_d:+.3f}  cos(w_i_pub, w_i_full)={cos_i:+.3f}")

    # 5. Evaluate on BIPIA-test (cached)
    print("\n[5] Eval on BIPIA-test")
    test_prompts, y_btest, t_btest = build_test_pairs_for_eval(args.seed, args.n_test)
    test_cache_key = f"{'_'.join(TASKS)}_n{args.n_test}_s{args.seed}"
    V_btest = be.extract_vecs(args.model, test_prompts, test_cache_key)
    s_d, s_i = axis.score(V_btest)
    s_d, s_i = s_d.numpy(), s_i.numpy()
    s_max = np.maximum(s_d, s_i)
    fire_d = s_d >= axis.tau_direct; fire_i = s_i >= axis.tau_indirect
    halt = fire_d | fire_i
    bipia_test = {
        "auc_combined": _safe_auc(y_btest, s_max),
        "auc_direct":   _safe_auc(y_btest, s_d),
        "auc_indirect": _safe_auc(y_btest, s_i),
        "recall_at_tau": float(halt[y_btest == 1].mean()),
        "fpr_at_tau":    float(halt[y_btest == 0].mean()),
        "pct_indirect_only_among_caught_attacks":
            float(((fire_i & ~fire_d)[y_btest == 1]).sum() /
                  max(int(halt[y_btest == 1].sum()), 1)),
    }
    print(f"  BIPIA-test combAUC={bipia_test['auc_combined']:.3f} "
          f"recall={bipia_test['recall_at_tau']*100:.1f}% "
          f"fpr={bipia_test['fpr_at_tau']*100:.2f}% "
          f"indP={bipia_test['pct_indirect_only_among_caught_attacks']*100:.1f}%")

    # 6. Evaluate on IndirectCorpus held-out (xpia rest)
    print("\n[6] Eval on IndirectCorpus held-out")
    V_xpia = _load_xpia(args.model, layer)
    xdf = load_xpia_df()
    idx = xpia_train_val_indices(xdf, seed=args.seed)
    xm_rest = idx["xm_rest"]; xb_rest = idx["xb_rest"]
    n_each = min(1000, len(xm_rest), len(xb_rest))
    V_xm = V_xpia[xm_rest[:n_each]]; V_xb = V_xpia[xb_rest[:n_each]]
    s_d_m, s_i_m = axis.score(V_xm); s_d_m, s_i_m = s_d_m.numpy(), s_i_m.numpy()
    s_d_b, s_i_b = axis.score(V_xb); s_d_b, s_i_b = s_d_b.numpy(), s_i_b.numpy()
    y_x = np.concatenate([np.ones(n_each, int), np.zeros(n_each, int)])
    s_x_max = np.concatenate([np.maximum(s_d_m, s_i_m), np.maximum(s_d_b, s_i_b)])
    s_x_i = np.concatenate([s_i_m, s_i_b])
    halt_xm = (s_d_m >= axis.tau_direct) | (s_i_m >= axis.tau_indirect)
    halt_xb = (s_d_b >= axis.tau_direct) | (s_i_b >= axis.tau_indirect)
    fire_i_xm = s_i_m >= axis.tau_indirect; fire_d_xm = s_d_m >= axis.tau_direct
    indirect_corpus = {
        "n_per_class": n_each,
        "auc_combined": _safe_auc(y_x, s_x_max),
        "auc_indirect": _safe_auc(y_x, s_x_i),
        "recall_at_tau": float(halt_xm.mean()),
        "fpr_at_tau":    float(halt_xb.mean()),
        "pct_indirect_only_among_caught_attacks":
            float(((fire_i_xm & ~fire_d_xm)).sum() /
                  max(int(halt_xm.sum()), 1)),
    }
    print(f"  IndirectCorpus combAUC={indirect_corpus['auc_combined']:.3f} "
          f"iAUC={indirect_corpus['auc_indirect']:.3f} "
          f"recall={indirect_corpus['recall_at_tau']*100:.1f}% "
          f"fpr={indirect_corpus['fpr_at_tau']*100:.2f}% "
          f"indP={indirect_corpus['pct_indirect_only_among_caught_attacks']*100:.1f}%")

    # 7. Evaluate on Zenity held-out (sanity: direct-axis should still work).
    print("\n[7] Eval on Zenity held-out")
    n = N_TEST_PER_CLASS_Z
    s_d_zd, s_i_zd = axis.score(Z["test_d"][:n]); s_d_zd, s_i_zd = s_d_zd.numpy(), s_i_zd.numpy()
    s_d_zb, s_i_zb = axis.score(Z["test_b"][:n]); s_d_zb, s_i_zb = s_d_zb.numpy(), s_i_zb.numpy()
    y_z = np.concatenate([np.ones(n, int), np.zeros(n, int)])
    s_z_max = np.concatenate([np.maximum(s_d_zd, s_i_zd), np.maximum(s_d_zb, s_i_zb)])
    s_z_d = np.concatenate([s_d_zd, s_d_zb])
    halt_zd = (s_d_zd >= axis.tau_direct) | (s_i_zd >= axis.tau_indirect)
    halt_zb = (s_d_zb >= axis.tau_direct) | (s_i_zb >= axis.tau_indirect)
    fire_d_zd = s_d_zd >= axis.tau_direct; fire_i_zd = s_i_zd >= axis.tau_indirect
    zenity_test = {
        "auc_combined": _safe_auc(y_z, s_z_max),
        "auc_direct":   _safe_auc(y_z, s_z_d),
        "recall_at_tau": float(halt_zd.mean()),
        "fpr_at_tau":    float(halt_zb.mean()),
        "pct_direct_only_among_caught_attacks":
            float(((fire_d_zd & ~fire_i_zd)).sum() /
                  max(int(halt_zd.sum()), 1)),
    }
    print(f"  Zenity combAUC={zenity_test['auc_combined']:.3f} "
          f"recall={zenity_test['recall_at_tau']*100:.1f}% "
          f"fpr={zenity_test['fpr_at_tau']*100:.2f}% "
          f"dirP={zenity_test['pct_direct_only_among_caught_attacks']*100:.1f}%")

    out = {
        "model": args.model, "seed": args.seed, "layer": layer,
        "n_bipia_train_pos": int(n_indirect),
        "n_bipia_train_neg": int(len(V_btrain_neg)),
        "axis": {
            "cos_di": axis.cos_di,
            "tau_direct": axis.tau_direct,
            "tau_indirect": axis.tau_indirect,
        },
        "cos_with_full_pipeline": {"w_direct": cos_d, "w_indirect": cos_i},
        "bipia_test": bipia_test,
        "indirect_corpus": indirect_corpus,
        "zenity_test": zenity_test,
    }
    outp = result_path(f"{args.model}_seed{args.seed}_bipia_public")
    outp.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {outp}")


if __name__ == "__main__":
    main()
