import json, glob
print("=== W2 class-balance (cos_di, indirect AUC) ===")
print(f"{'model':<14} {'seed':<5} {'mode':<10} {'cos_di':<7} {'dir-AUC':<8} {'ind-AUC':<8} {'dirP%':<7} {'indP%':<7}")
for p in sorted(glob.glob("results/*classbalance*.json")):
    j = json.load(open(p))
    for m in ("baseline", "balanced"):
        r = j[m]
        di = r["routing"]["direct"]
        ii = r["routing"]["indirect"]
        dirP = di["purity_correct_axis"] * 100
        indP = ii["purity_correct_axis"] * 100 if ii.get("caught") else float("nan")
        print(f"{j['model']:<14} {j['seed']:<5} {m:<10} {r['cos_di']:<7.3f} {r['direct_axis_auc_on_zenity']:<8.3f} {r['indirect_axis_auc_on_xpia']:<8.3f} {dirP:<7.1f} {indP:<7.1f}")

print("\n=== W1 llama-2-7b-base (5 seeds) ===")
print(f"{'seed':<5} {'cos_di':<7} {'dir-AUC':<8} {'ind-AUC':<8} {'wrong-axis%':<11}")
for p in sorted(glob.glob("results/llama-2-7b-base_seed*.json")):
    j = json.load(open(p))
    a = j["axis_model"]
    print(f"{j['seed']:<5} {a['cos_di']:<7.3f} {a['auc_direct']:<8.3f} {a['auc_indirect']:<8.3f} {a['wrong_axis_rate']*100:<11.2f}")
