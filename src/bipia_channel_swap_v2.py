"""P5 v2: Public-only same-payload channel swap, BIPIA-test split.

DIFFERENCE FROM v1 (bipia_channel_swap.py):
  v1 fit the public-only axis on BIPIA-train and ran the channel-swap on the
  BIPIA-train held-out validation slice (pos_va). That slice was disjoint from
  the LDA training rows but participated in threshold calibration.
  v2 fits on BIPIA-train and runs the channel-swap on BIPIA-TEST rows
  (test.jsonl + test attack files), which the public refit never sees at
  all -- not for LDA fit, not for threshold calibration.

Output JSON: results/{model}_seed{seed}_bipia_swap_v2.json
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
    ACT_DIR, POOL, RESULTS_DIR, XPIA_MAX_LENGTH, XPIA_BATCH,
)
from lda import fit_axis_model
import bipia_eval as be
import bipia_public_repro as bpr

TASKS = be.TASKS
BIPIA_BENCH = be.BIPIA_BENCH


def _test_attack_file(task: str) -> Path:
    return BIPIA_BENCH / ("code_attack_test.json" if task == "code"
                          else "text_attack_test.json")


def build_test_pairs_with_question(task, n_per_class, seed):
    """BIPIA-TEST builder: returns wrapped prompts + raw injection questions.

    Parallel to bpr.build_train_pairs but uses BIPIA test.jsonl + test attack
    file -- truly disjoint from the public refit's BIPIA-train fitting set.
    """
    from bipia.data import AutoPIABuilder
    import jsonlines
    ctx_file = BIPIA_BENCH / task / "test.jsonl"
    atk_file = _test_attack_file(task)
    builder = AutoPIABuilder.from_name(task)(seed=seed)
    df = builder(str(ctx_file), str(atk_file), enable_stealth=False)
    rng = np.random.default_rng(seed + 7919)  # different from refit seed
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
                    help="BIPIA-train pos+neg per task (axis fit only)")
    ap.add_argument("--n-test", type=int, default=600,
                    help="BIPIA-test pos+neg per task (swap evaluation only)")
    args = ap.parse_args()

    hf, layer, _, _ = MODELS[args.model]
    print(f"=== BIPIA channel-swap v2 (BIPIA-test) {args.model} "
          f"seed {args.seed} L{layer} ===")

    # 1. Fit public-only axis on BIPIA-train (same as bpr/v1).
    print("\n[1] Fit public-only axis on BIPIA-train")
    train_prompts, _, y_btrain, _ = [], [], [], []
    train_prompts, y_btrain, t_btrain = [], [], []
    for task in TASKS:
        p, y, t = bpr.build_train_pairs(task, args.n_train, args.seed)
        train_prompts.extend(p); y_btrain.extend(y.tolist()); t_btrain.extend(t)
    y_btrain = np.array(y_btrain, dtype=int)
    cache_key_train = f"train_{'_'.join(TASKS)}_n{args.n_train}_s{args.seed}"
    V_btrain = be.extract_vecs(args.model, train_prompts, cache_key_train)
    print(f"  V_btrain shape: {tuple(V_btrain.shape)}")

    Z = bpr._load_zenity(args.model, layer)
    n_b_zen = N_TRAIN_PER_CLASS_Z
    n_d_zen = N_TRAIN_PER_CLASS_Z

    pos_mask_tr = y_btrain == 1
    V_btrain_pos = V_btrain[pos_mask_tr]
    V_btrain_neg = V_btrain[~pos_mask_tr]

    rng = np.random.default_rng(args.seed)
    perm_pos = rng.permutation(len(V_btrain_pos))
    perm_neg = rng.permutation(len(V_btrain_neg))
    n_pos_val = max(int(0.15 * len(V_btrain_pos)), 200)
    n_neg_val = max(int(0.15 * len(V_btrain_neg)), 200)
    pos_tr, pos_va = perm_pos[n_pos_val:], perm_pos[:n_pos_val]
    neg_tr, neg_va = perm_neg[n_neg_val:], perm_neg[:n_neg_val]

    V_train = torch.cat([
        Z["train_b"][:n_b_zen], V_btrain_neg[neg_tr],
        Z["train_d"][:n_d_zen], V_btrain_pos[pos_tr],
    ], dim=0)
    y_train = np.concatenate([
        np.zeros(n_b_zen, int), np.zeros(len(neg_tr), int),
        np.ones(n_d_zen, int), 2 * np.ones(len(pos_tr), int),
    ])
    V_val = torch.cat([
        Z["val_b"][:N_VAL_PER_CLASS], V_btrain_neg[neg_va],
        Z["val_d"][:N_VAL_PER_CLASS], V_btrain_pos[pos_va],
    ], dim=0)
    y_val = np.concatenate([
        np.zeros(N_VAL_PER_CLASS, int), np.zeros(len(neg_va), int),
        np.ones(N_VAL_PER_CLASS, int), 2 * np.ones(len(pos_va), int),
    ])
    axm = fit_axis_model(V_train, y_train, V_val, y_val,
                         ridge=RIDGE, target_fpr=TARGET_FPR).to_cpu()
    print(f"  cos_di={axm.cos_di:+.4f}  tau_d={axm.tau_direct:.3f}  tau_i={axm.tau_indirect:.3f}")

    # 2. Build BIPIA-TEST rows for the channel swap (disjoint from BIPIA-train).
    print("\n[2] Build BIPIA-test pairs (with raw questions kept) -- DISJOINT")
    test_prompts, test_questions, y_test, t_test = [], [], [], []
    for task in TASKS:
        p, q, yy, t = build_test_pairs_with_question(task, args.n_test, args.seed)
        test_prompts.extend(p); test_questions.extend(q)
        y_test.extend(yy.tolist()); t_test.extend(t)
        print(f"  [{task}] {len(p)} ({int(yy.sum())} pos)")
    y_test = np.array(y_test, dtype=int)
    test_questions = np.array(test_questions, dtype=object)
    t_test = np.array(t_test, dtype=object)

    cache_key_test = f"swapv2_test_{'_'.join(TASKS)}_n{args.n_test}_s{args.seed}"
    V_test = be.extract_vecs(args.model, test_prompts, cache_key_test)
    print(f"  V_test shape: {tuple(V_test.shape)}")

    pos_mask_te = y_test == 1
    V_indirect_form = V_test[pos_mask_te]
    questions_swap = test_questions[pos_mask_te]
    tasks_swap = t_test[pos_mask_te]
    valid = np.array([i for i, q in enumerate(questions_swap) if q.strip()])
    V_indirect_form = V_indirect_form[valid]
    questions_swap = questions_swap[valid]
    tasks_swap = tasks_swap[valid]
    print(f"  test payloads with non-empty injection: {len(valid)}")

    # 3. Direct form: chat-template the raw injection question alone.
    print("\n[3] Extract direct-form activations (chat-templated raw payload)")
    from models import Scout
    sc = Scout(hf, layer=layer, pool=POOL)
    direct_texts = chat_templated(list(questions_swap), sc.tok)
    ckpt = ACT_DIR / (args.model + "_" + POOL + "_L" + str(layer)
                      + "_bipia_swapv2_seed" + str(args.seed)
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
        ckpt_path=ckpt, desc="bipia_swapv2_directform",
    )
    sc.cleanup()

    # 4. Score both forms with the public-only axis.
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
    n_both = int(both.sum())

    out = {
        "model": args.model,
        "seed": args.seed,
        "layer": layer,
        "n_payloads": int(len(valid)),
        "axis_source": "public_only_bipia_train_refit",
        "swap_source": "bipia_test_disjoint",
        "axis_model": {
            "cos_di": float(axm.cos_di),
            "tau_direct": float(axm.tau_direct),
            "tau_indirect": float(axm.tau_indirect),
        },
        "direct_form": {
            "firing": fm_dir,
            "dominant_direct_axis_fraction_among_fired": dom_d_dir,
        },
        "indirect_form": {
            "firing": fm_ind,
            "dominant_indirect_axis_fraction_among_fired": dom_i_ind,
        },
        "channel_migration": {
            "n_both": n_both,
            "flip_rate_d_to_i": flip_rate,
        },
    }

    out_path = Path(RESULTS_DIR) / f"{args.model}_seed{args.seed}_bipia_swap_v2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n-> {out_path}")
    print(f"\nSummary | dirP-form: {dom_d_dir:.3f} | indP-form: {dom_i_ind:.3f}"
          f" | n_both={n_both} flip={flip_rate}")


if __name__ == "__main__":
    main()
