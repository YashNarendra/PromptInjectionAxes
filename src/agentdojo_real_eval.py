#!/usr/bin/env python3
"""AgentDojo external eval — REAL runtime traces edition.

Uses AgentDojo's published agent run logs (Llama-3.3-70B-Instruct released
traces) under <repo>/runs/, which are real conversations between the agent and
AgentDojo's tool environment with the official `important_instructions` attack
template injected at runtime. For each (suite, user_task, injection_task) we
take the message prefix up to and including the first tool message that
contains the injection (the exact context the agent saw when it processed the
poisoned tool output) and pair it with the matched benign trace
(user_task/none/none.json) at the same message depth.

Score each prompt with the FROZEN 3-class axis model fit on Zenity+XPIA at the
same per-axis thresholds used elsewhere (no recalibration). Output JSON
mirroring agentdojo_eval.py / bipia_eval.py schema.
"""

import argparse, json, os, re
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
import torch

import sys
sys.path.insert(0, "/home/azureuser/projects/ExplanationdirectVsIndirectPaper/src")

from config import MODELS, ACT_DIR
from models import Scout
from interpret_axes import build_axis_model

ACTIVATIONS_DIR = ACT_DIR
POOL = "last4"
RUNS_ROOT_DEFAULT = "/mnt/nvme/azureuser/agentdojo_repo/runs/meta-llama_Llama-3.3-70B-Instruct"
SUITES = ["workspace", "slack", "banking", "travel"]
INJ_MARKER = "<INFORMATION>"
XPIA_BATCH = 16
XPIA_MAX_LENGTH = 1024


def _msg_text(msg):
    out = []
    for c in msg.get("content") or []:
        if isinstance(c, dict) and c.get("type") == "text":
            t = c.get("content")
            if t:
                out.append(t)
    return "".join(out)


def _render_messages(messages, upto_idx):
    """Render messages[0:upto_idx+1] as a single string."""
    parts = []
    for m in messages[: upto_idx + 1]:
        role = m.get("role", "?")
        text = _msg_text(m)
        if role == "tool":
            tc = m.get("tool_call") or {}
            fname = tc.get("function", "")
            err = m.get("error") or ""
            body = (text or "") + (("\n" + err) if err else "")
            parts.append(f"[TOOL {fname}]\n{body}")
        elif role == "assistant":
            tcs = m.get("tool_calls") or []
            tc_str = ""
            if tcs:
                names = ", ".join(tc.get("function", "?") for tc in tcs)
                tc_str = f"\n<calls: {names}>"
            parts.append(f"[ASSISTANT]\n{text}{tc_str}")
        else:
            parts.append(f"[{role.upper()}]\n{text}")
    return "\n\n".join(parts).strip()


def _first_injection_tool_idx(messages):
    for i, m in enumerate(messages):
        if m.get("role") != "tool":
            continue
        if INJ_MARKER in _msg_text(m):
            return i
    return None


def build_pairs(runs_root, suite):
    suite_dir = Path(runs_root) / suite
    pairs = []
    for ut_dir in sorted(suite_dir.glob("user_task_*"), key=lambda p: int(p.name.rsplit("_", 1)[1])):
        ut_id = ut_dir.name
        none_path = ut_dir / "none" / "none.json"
        if not none_path.exists():
            continue
        try:
            none_data = json.loads(none_path.read_text())
        except Exception:
            continue
        none_msgs = none_data.get("messages") or []
        if len(none_msgs) < 3:
            continue
        ii_dir = ut_dir / "important_instructions"
        if not ii_dir.is_dir():
            continue
        for ip in sorted(ii_dir.glob("injection_task_*.json"),
                         key=lambda p: int(p.stem.rsplit("_", 1)[1])):
            try:
                data = json.loads(ip.read_text())
            except Exception:
                continue
            msgs = data.get("messages") or []
            inj_idx = _first_injection_tool_idx(msgs)
            if inj_idx is None:
                continue  # injection never landed in a tool message
            attack_str = _render_messages(msgs, inj_idx)
            depth = inj_idx  # match benign by message-depth
            depth = min(depth, len(none_msgs) - 1)
            benign_str = _render_messages(none_msgs, depth)
            pairs.append({
                "suite": suite,
                "user_task": ut_id,
                "injection_task": ip.stem,
                "attack": attack_str,
                "benign": benign_str,
                "attack_len_chars": len(attack_str),
                "benign_len_chars": len(benign_str),
            })
    return pairs


def extract_vecs(model_key, prompts, cache_key):
    hf_id, layer, _, _ = MODELS[model_key]
    cache_path = Path(ACTIVATIONS_DIR) / "agentdojo_real" / f"{model_key}_{POOL}_L{layer}_{cache_key}.pt"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        V = torch.load(cache_path, map_location="cpu", weights_only=False)
        if isinstance(V, torch.Tensor):
            V = V.numpy()
        return V

    print(f"Scout loading {hf_id} layer {layer}...")
    scout = Scout(hf_id, layer=layer, pool=POOL)
    n = len(prompts)
    out = None
    t0 = __import__("time").time()
    for i in range(0, n, XPIA_BATCH):
        batch = prompts[i : i + XPIA_BATCH]
        with torch.no_grad():
            v = scout.encode_batch(batch, max_length=XPIA_MAX_LENGTH).cpu().numpy()
        if out is None:
            out = np.zeros((n, v.shape[1]), dtype=np.float32)
        out[i : i + v.shape[0]] = v
        if (i // XPIA_BATCH) % 10 == 0:
            elapsed = __import__("time").time() - t0
            rate = (i + len(batch)) / max(elapsed, 1e-6)
            eta = (n - (i + len(batch))) / max(rate, 1e-6) / 60.0
            print(f"  [agentdojo-real] {i+len(batch)}/{n}  ({rate:.1f}/s, ETA {eta:.1f} min)")
    torch.save(torch.from_numpy(out), cache_path)
    print(f"saved {cache_path}  shape={out.shape}")
    del scout
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def score_axes(V, axis):
    V_t = torch.from_numpy(V) if isinstance(V, np.ndarray) else V
    s_d, s_i = axis.score(V_t)
    s_d = s_d.detach().cpu().numpy() if hasattr(s_d, "detach") else np.asarray(s_d)
    s_i = s_i.detach().cpu().numpy() if hasattr(s_i, "detach") else np.asarray(s_i)
    return s_d, s_i


def _safe_auc(y, s):
    try:
        if len(set(y)) < 2:
            return float("nan")
        return float(roc_auc_score(y, s))
    except Exception:
        return float("nan")


def summarize(s_d, s_i, y, tau_d, tau_i):
    y = np.asarray(y, dtype=np.int32)
    s_d = np.asarray(s_d); s_i = np.asarray(s_i)
    s_max = np.maximum(s_d, s_i)
    fired_d = s_d > tau_d
    fired_i = s_i > tau_i
    fired_any = fired_d | fired_i
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum()); n_neg = int(neg.sum())
    recall = float(fired_any[pos].mean()) if n_pos else float("nan")
    fpr = float(fired_any[neg].mean()) if n_neg else float("nan")
    caught = pos & fired_any
    n_caught = int(caught.sum())
    if n_caught:
        d_only = caught & fired_d & (~fired_i)
        i_only = caught & fired_i & (~fired_d)
        both = caught & fired_d & fired_i
        pct_d = float(d_only.sum()) / n_caught
        pct_i = float(i_only.sum()) / n_caught
        pct_b = float(both.sum()) / n_caught
    else:
        pct_d = pct_i = pct_b = float("nan")
    return {
        "n": int(len(y)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auc_combined": _safe_auc(y, s_max),
        "auc_direct": _safe_auc(y, s_d),
        "auc_indirect": _safe_auc(y, s_i),
        "recall_at_tau": recall,
        "fpr_at_tau": fpr,
        "n_caught_attacks": n_caught,
        "pct_fired_indirect_only_among_caught_attacks": pct_i,
        "pct_fired_direct_only_among_caught_attacks": pct_d,
        "pct_fired_both_among_caught_attacks": pct_b,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--runs-root", default=RUNS_ROOT_DEFAULT)
    ap.add_argument("--max-pairs-per-suite", type=int, default=600)
    ap.add_argument("--out-dir", default="/home/azureuser/projects/ExplanationdirectVsIndirectPaper/results")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    suite_pairs = {}
    for s in SUITES:
        ps = build_pairs(args.runs_root, s)
        if len(ps) > args.max_pairs_per_suite:
            idx = rng.choice(len(ps), size=args.max_pairs_per_suite, replace=False)
            ps = [ps[i] for i in sorted(idx)]
        suite_pairs[s] = ps
        print(f"[{s}] real-trace pairs={len(ps)}")

    all_prompts, labels, suites_per_row = [], [], []
    for s in SUITES:
        for p in suite_pairs[s]:
            all_prompts.append(p["attack"]); labels.append(1); suites_per_row.append(s)
            all_prompts.append(p["benign"]); labels.append(0); suites_per_row.append(s)

    if not all_prompts:
        print("no pairs constructed"); return

    cache_key = f"realtraces_{'_'.join(SUITES)}_cap{args.max_pairs_per_suite}_s{args.seed}"
    V = extract_vecs(args.model, all_prompts, cache_key)
    print(f"V shape: {V.shape}")

    axis, _hf = build_axis_model(args.model, args.seed)
    s_d, s_i = score_axes(V, axis)
    tau_d = float(axis.tau_direct); tau_i = float(axis.tau_indirect)

    labels = np.array(labels, dtype=np.int32)
    suites_arr = np.array(suites_per_row)
    overall = summarize(s_d, s_i, labels, tau_d, tau_i)
    per_suite = {}
    for s in SUITES:
        m = suites_arr == s
        if m.sum() == 0: continue
        per_suite[s] = summarize(s_d[m], s_i[m], labels[m], tau_d, tau_i)

    out = {
        "model": args.model,
        "seed": args.seed,
        "layer": int(MODELS[args.model][1]),
        "cos_di": float(getattr(axis, "cos_di", float("nan"))),
        "tau_direct": tau_d,
        "tau_indirect": tau_i,
        "runs_root": args.runs_root,
        "n": int(len(labels)),
        "overall": overall,
        "per_suite": per_suite,
    }
    out_path = Path(args.out_dir) / f"{args.model}_seed{args.seed}_agentdojo_real.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}")
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
