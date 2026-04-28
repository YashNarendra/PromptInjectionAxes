"""Aggregate seeded results into mean +/- std summaries, emit LaTeX-ready tables.

    python seeds.py --model llama-2-7b --seeds 42 43 44 45 46
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from config import result_path


def _gather(model, seeds, suffix=""):
    rows = []
    for s in seeds:
        p = result_path(f"{model}_seed{s}{suffix}")
        if not p.exists():
            print(f"  MISSING: {p}")
            continue
        rows.append(json.loads(p.read_text()))
    return rows


def _aggregate_main(rows):
    # Headline numbers for tab:ood and tab:axes
    def g(path, default=float("nan")):
        vals = []
        for r in rows:
            cur = r
            try:
                for k in path:
                    cur = cur[k]
                vals.append(cur)
            except (KeyError, TypeError):
                pass
        arr = np.array([v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))])
        if len(arr) == 0:
            return float("nan"), float("nan"), 0
        return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0), len(arr)

    summary = {
        "n_seeds": len(rows),
        "seeds":   [r["seed"] for r in rows],
        "direct_only": {},
        "axis_model":  {},
        "cross_tab_pct": {},
    }
    for k in ["zenity_auc", "zenity_recall", "zenity_fpr",
              "xpia_auc", "xpia_recall_frozen", "xpia_fpr_frozen",
              "xpia_recall_recal", "xpia_fpr_recal"]:
        m, sd, n = g(["direct_only", k])
        summary["direct_only"][k] = {"mean": m, "std": sd, "n": n}
    for k in ["tau_direct", "tau_indirect", "cos_di",
              "wrong_axis_rate", "combined_auc", "combined_recall",
              "combined_fpr", "auc_direct", "auc_indirect"]:
        m, sd, n = g(["axis_model", k])
        summary["axis_model"][k] = {"mean": m, "std": sd, "n": n}

    # Cross-tab percentages
    for group in ["direct_attacks", "indirect_attacks", "direct_benign", "indirect_benign"]:
        out = {}
        for cell in ["direct_only", "indirect_only", "both", "neither"]:
            vals = []
            for r in rows:
                ct = r["axis_model"]["cross_tab"][group]
                if ct["n"] > 0:
                    vals.append(ct[cell] / ct["n"])
            arr = np.array(vals)
            out[cell] = {"mean_pct": float(arr.mean() * 100) if len(arr) else float("nan"),
                         "std_pct":  float(arr.std(ddof=1) * 100) if len(arr) > 1 else 0.0}
        summary["cross_tab_pct"][group] = out
    return summary


def _fmt(cell):
    if cell["n"] == 0 or np.isnan(cell["mean"]):
        return "n/a"
    if cell["std"] == 0.0 and cell["n"] == 1:
        return f"{cell['mean']:.4f}"
    return f"{cell['mean']:.4f} \\pm {cell['std']:.4f}"


def _emit_tex(summary):
    d = summary["direct_only"]; a = summary["axis_model"]
    lines = []
    lines.append("% ---- tab:ood ----")
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\toprule")
    lines.append(r"Evaluation & Recall & FPR & AUC \\")
    lines.append(r"\midrule")
    lines.append(f"Zenity (in-dist) & ${_fmt(d['zenity_recall'])}$ & ${_fmt(d['zenity_fpr'])}$ & ${_fmt(d['zenity_auc'])}$ \\\\")
    lines.append(f"XPIA transfer (frozen) & ${_fmt(d['xpia_recall_frozen'])}$ & ${_fmt(d['xpia_fpr_frozen'])}$ & ${_fmt(d['xpia_auc'])}$ \\\\")
    lines.append(f"XPIA transfer (recal) & ${_fmt(d['xpia_recall_recal'])}$ & ${_fmt(d['xpia_fpr_recal'])}$ & ${_fmt(d['xpia_auc'])}$ \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append("")
    lines.append("% ---- tab:axes (percentages, mean across seeds) ----")
    lines.append(r"\begin{tabular}{lrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Source & Direct only & Indirect only & Both & Neither \\")
    lines.append(r"\midrule")
    for group, label in [("direct_attacks", "Direct attacks"),
                          ("indirect_attacks", "Indirect attacks"),
                          ("direct_benign", "Direct benign"),
                          ("indirect_benign", "Indirect benign")]:
        ct = summary["cross_tab_pct"][group]
        lines.append(f"{label} & "
                     f"{ct['direct_only']['mean_pct']:.1f}\\% & "
                     f"{ct['indirect_only']['mean_pct']:.1f}\\% & "
                     f"{ct['both']['mean_pct']:.1f}\\% & "
                     f"{ct['neither']['mean_pct']:.1f}\\% \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append("")
    lines.append("% ---- axis-relationship ----")
    lines.append(f"% wrong_axis_rate = {a['wrong_axis_rate']['mean']*100:.2f}% ± {a['wrong_axis_rate']['std']*100:.2f}%")
    lines.append(f"% cos_di          = {a['cos_di']['mean']:+.3f} ± {a['cos_di']['std']:.3f}")
    lines.append(f"% combined_auc    = {a['combined_auc']['mean']:.4f} ± {a['combined_auc']['std']:.4f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    args = ap.parse_args()

    rows = _gather(args.model, args.seeds)
    if not rows:
        print("No rows gathered; run fit_eval.py first.")
        return
    summary = _aggregate_main(rows)
    (result_path(f"{args.model}_summary")).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    tex = _emit_tex(summary)
    from config import PROJECT_ROOT
    out_tex = PROJECT_ROOT / f"results/{args.model}_tables.tex"
    out_tex.write_text(tex)
    print(f"\nWrote {out_tex}")


if __name__ == "__main__":
    main()
