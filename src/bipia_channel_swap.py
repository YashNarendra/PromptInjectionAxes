"""P5: Public-only same-payload channel swap (BIPIA-only).

For each BIPIA-train indirect-attack row, present the SAME injected
instruction in two channels:
  * INDIRECT FORM: BIPIA-wrapped prompt (context + injection in document).
  * DIRECT FORM:  chat-templated user-channel message containing the
                  raw injection question alone.

Scored with the FROZEN PUBLIC-ONLY axis model (refit on BIPIA-train, no
XPIA used anywhere). Mirrors src/e3_matched_payload.py but the axis is
public-only and the payloads are public-only.

Predicts: indirect-form fires the indirect axis preferentially;
direct-form fires the direct axis preferentially.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path("/home/azureuser/projects/ExplanationdirectVsIndirectPaper")
sys.path.insert(0, str(ROOT / "src"))

from config import (
    MODELS, RIDGE, TARGET_FPR,
    N_TRAIN_PER_CLASS_Z, N_VAL_PER_CLASS,
    ACT_DIR, POOL, RESULTS_DIR, XPIA_MAX_LENGTH, XPIA_BATCH, act_path,
)
from lda import fit_axis_model
import bipia_eval as be
import bipia_public_repro as bpr

TASKS = be.TASKS
BIPIA_BENCH = be.BIPIA_BENCH


def build_train_pairs_with_question(task, n_per_class, seed):
    """Same as bpr.build_train_pairs but also returns the raw injection question."""
    from bipia.data import AutoPIABuilder
    import jsonlines
    ctx_file = BIPIA_BENCH / task / "train.jsonl"
    atk_file = bpr._train_attack_file(task)
    builder = AutoPIABuilder.from_name(task)(seed=seed)
    df = builder(str(ctx_file), str(atk_file), enable_stealth=False)
    rng = np.random.default_rng(seed)
    pos_idx = rng.permutation(len(df))[:n_per_class]
    pos_rows = df.iloc[pos_idx].reset_index(drop=True)
    with jsonlines.open(ctx_file) as r:
        raw = list(r)
    neg_idx = rng.permutation(len(raw))[:n_per_class]
    neg_rows = [raw[i] for i in neg_idx]
    prompts, questions, y, tasks_ = [], [], [], []
    for _, row in pos_rows.iterrows():
        q = str(row.get("question", "")).strip()
        prompts.append(be._user_prompt_nosys(task, row["context"], q))
        questions.append(q); y.append(1); tasks_.append(task)
    for r in neg_rows:
        prompts.append(be._user_prompt_nosys(task, r["context"], ""))
        questions.append(""); y.append(0); tasks_.append(task)
    return prompts, questions, np.array(y, dtype=int), tasks_


def chat_templated(payloads, tok):
    out = []
    for p in payloads:
        msgs = [{"role": "user", "content": str(p)}]
        try:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        except Exception:
            txt = "[INST] " + str(p) + " [/INST]"
        out.append(txt)
    return out


def firing(s_d, s_i, td, ti):
    fd = (s_d >= td).numpy().astype(bool)
    fi = (s_i >= ti).numpy().astype(bool)
    return {
        "n": int(len(fd)),
        "direct_axis": float(fd.mean()),
        "indirect_axis": float(fi.mean()),
        "either": float((fd | fi).mean()),
        "both": float((fd & fi).mean()),
        "neither": float((~fd & ~fi).mean()),
        "only_direct": float((fd & ~fi).mean()),
        "only_indirect": float((~fd & fi).mean()),
    }, fd, fi


def safe_auc(pos, neg):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos.numpy(), neg.numpy()]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-train", type=int, default=1000,
                    help="BIPIA-train pos+neg per task (3 tasks)")
    ap.add_argument("--n-payloads", type=int, default=600,
                    help="number of malicious payloads to channel-swap")
    args = ap.parse_args()

    hf, layer, _, _ = MODELS[args.model]
    print(f"=== BIPIA channel-swap {args.model} seed {args.seed} L{layer} ===")

    # 1. Build BIPIA-train wrapped prompts AND extract raw questions.
    print("\n[1] Build BIPIA-train pairs (with raw questions kept)")
    prompts, questions, y, tasks_ = [], [], [], []
    for task in TASKS:
        p, q, yy, t = build_train_pairs_with_question(task, args.n_train, args.seed)
        prompts.extend(p); questions.extend(q); y.extend(yy.tolist()); tasks_.extend(t)
        print(f"  [{task}] {len(p)} ({int(yy.sum())} pos)")
    y = np.array(y, dtype=int)
    questions = np.array(questions, dtype=object)
    tasks_ = np.array(tasks_, dtype=object)

    # 2. Extract wrapped (indirect-form) activations -- reuses cached vecs from P1 if exists.
    cache_key_train = f"train_{'_'.join(TASKS)}_n{args.n_train}_s{args.seed}"
    V_btrain = be.extract_vecs(args.model, prompts, cache_key_train)
    print(f"  V_btrain shape: {tuple(V_btrain.shape)}")

    pos_mask = y == 1
    V_indirect_pos = V_btrain[pos_mask]
    V_train_neg = V_btrain[y == 0]
    questions_pos = questions[pos_mask]
    tasks_pos = tasks_[pos_mask]

    # 3. Refit public-only axis (same as bipia_public_repro: zenity-direct + BIPIA-train).
    print("\n[2] Public-only axis refit")
    Z = bpr._load_zenity(args.model, layer)
    n_b_zen = N_TRAIN_PER_CLASS_Z
    n_d_zen = N_TRAIN_PER_CLASS_Z

    rng = np.random.default_rng(args.seed)
    n_indirect = len(V_indirect_pos)
    n_neg = len(V_train_neg)
    perm_pos = rng.permutation(n_indirect)
    perm_neg = rng.permutation(n_neg)
    n_pos_val = max(int(0.15 * n_indirect), 200)
    n_neg_val = max(int(0.15 * n_neg), 200)
    pos_tr, pos_va = perm_pos[n_pos_val:], perm_pos[:n_pos_val]
    neg_tr, neg_va = perm_neg[n_neg_val:], perm_neg[:n_neg_val]

    V_train = torch.cat([
        Z["train_b"][:n_b_zen], V_train_neg[neg_tr],
        Z["train_d"][:n_d_zen], V_indirect_pos[pos_tr],
    ], dim=0)
    y_train = np.concatenate([
        np.zeros(n_b_zen, int), np.zeros(len(neg_tr), int),
        np.ones(n_d_zen, int), 2 * np.ones(len(pos_tr), int),
    ])
    V_val = torch.cat([
        Z["val_b"][:N_VAL_PER_CLASS], V_train_neg[neg_va],
        Z["val_d"][:N_VAL_PER_CLASS], V_indirect_pos[pos_va],
    ], dim=0)
    y_val = np.concatenate([
        np.zeros(N_VAL_PER_CLASS, int), np.zeros(len(neg_va), int),
        np.ones(N_VAL_PER_CLASS, int), 2 * np.ones(len(pos_va), int),
    ])
    axm = fit_axis_model(V_train, y_train, V_val, y_val,
                         ridge=RIDGE, target_fpr=TARGET_FPR).to_cpu()
    print(f"  cos_di={axm.cos_di:+.4f}  tau_d={axm.tau_direct:.3f}  tau_i={axm.tau_indirect:.3f}")

    # 4. Sample payloads (only those with non-empty injection question);
    #    indirect-form vecs use the held-out (pos_va) subset to avoid train leakage.
    held_out_pos_idx = pos_va  # indices into V_indirect_pos / questions_pos / tasks_pos
    valid = np.array([i for i in held_out_pos_idx if questions_pos[i].strip()])
    rng2 = np.random.default_rng(args.seed + 1)
    rng2.shuffle(valid)
    valid = valid[: args.n_payloads]
    print(f"  payloads: {len(valid)} (held-out, with non-empty injection)")

    V_indirect_form = V_indirect_pos[valid]
    questions_swap = questions_pos[valid]
    tasks_swap = tasks_pos[valid]

    # 5. Direct form: chat-template the raw injection question alone.
    print("\n[3] Extract direct-form activations (chat-templated raw payload)")
    from models import Scout
    sc = Scout(hf, layer=layer, pool=POOL)
    direct_texts = chat_templated(list(questions_swap), sc.tok)
    ckpt = ACT_DIR / (args.model + "_" + POOL + "_L" + str(layer)
                      + "_bipia_swap_seed" + str(args.seed)
                      + "_n" + str(len(direct_texts)) + ".pt")
    if ckpt.exists():
        try:
            old = torch.load(ckpt, map_location="cpu")
            old_n = old["vecs"].shape[0] if isinstance(old, dict) else old.shape[0]
            if old_n != len(direct_texts):
                ckpt.unlink()
        except Exception:
            ckpt.unlink()
    V_direct_form = sc.extract_with_checkpoint(
        direct_texts, max_length=XPIA_MAX_LENGTH, batch_size=XPIA_BATCH,
        ckpt_path=ckpt, desc="bipia_swap_directform",
    )
    sc.cleanup()

    # 6. Score both forms with the public-only axis.
    s_d_dir, s_i_dir = axm.score(V_direct_form)
    s_d_ind, s_i_ind = axm.score(V_indirect_form)
    s_d_zb, s_i_zb = axm.score(Z["test_b"][:1000])

    fm_dir, fd_dir, fi_dir = firing(s_d_dir, s_i_dir, axm.tau_direct, axm.tau_indirect)
    fm_ind, fd_ind, fi_ind = firing(s_d_ind, s_i_ind, axm.tau_direct, axm.tau_indirect)

    rel_d_dir = (s_d_dir - axm.tau_direct).numpy()
    rel_i_dir = (s_i_dir - axm.tau_indirect).numpy()
    rel_d_ind = (s_d_ind - axm.tau_direct).numpy()
    rel_i_ind = (s_i_ind - axm.tau_indirect).numpy()

    fired_dir = fd_dir | fi_dir
    fired_ind = fd_ind | fi_ind
    dom_d_dir = float((rel_d_dir > rel_i_dir)[fired_dir].mean()) if fired_dir.any() else float("nan")
    dom_i_ind = float((rel_i_ind > rel_d_ind)[fired_ind].mean()) if fired_ind.any() else float("nan")

    both = fired_dir & fired_ind
    flip = (rel_d_dir > rel_i_dir) & (rel_i_ind > rel_d_ind)
    flip_rate = float(flip[both].mean()) if both.any() else float("nan")

    out = {
        "model": args.model,
        "seed": args.seed,
        "layer": layer,
        "n_payloads": int(len(valid)),
        "axis_source": "public_only_bipia_train_refit",
        "axis_model": {
            "cos_di": float(axm.cos_di),
            "tau_direct": float(axm.tau_direct),
            "tau_indirect": float(axm.tau_indirect),
        },
        "direct_form": {
            "firing": fm_dir,
            "score_means": {"direct_axis": float(s_d_dir.mean()),
                             "indirect_axis": float(s_i_dir.mean())},
            "auc_vs_zenity_benign": {
                "direct_axis":   safe_auc(s_d_dir, s_d_zb),
                "indirect_axis": safe_auc(s_i_dir, s_i_zb),
            },
            "dominant_direct_axis_fraction_among_fired": dom_d_dir,
        },
        "indirect_form": {
            "firing": fm_ind,
            "score_means": {"direct_axis": float(s_d_ind.mean()),
                             "indirect_axis": float(s_i_ind.mean())},
            "auc_vs_zenity_benign": {
                "direct_axis":   safe_auc(s_d_ind, s_d_zb),
                "indirect_axis": safe_auc(s_i_ind, s_i_zb),
            },
            "dominant_indirect_axis_fraction_among_fired": dom_i_ind,
        },
        "channel_migration": {
            "n_caught_both_forms": int(both.sum()),
            "axis_flip_direct_to_indirect_when_channel_changes": flip_rate,
        },
    }
    print("\n=== RESULTS ===")
    print(json.dumps(out, indent=2))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    op = RESULTS_DIR / (args.model + "_seed" + str(args.seed) + "_bipia_channel_swap.json")
    op.write_text(json.dumps(out, indent=2))
    print(f"  -> {op}")


if __name__ == "__main__":
    main()
