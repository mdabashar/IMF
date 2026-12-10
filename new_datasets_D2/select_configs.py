"""Choose (lr, H) per dataset and model from the tuning runs, using validation results only.

  python select_configs.py runs/tune     -> runs/tune/selected.json      (then: python make_tasks.py final   --sel runs/tune/selected.json)
  python select_configs.py runs/b_tune   -> runs/b_tune/selected.json    (then: python make_tasks.py b_final --sel runs/b_tune/selected.json)

Rule (as in the paper): highest validation Macro F1; ties broken by validation accuracy, then by the smaller learning rate.
"edge" marks a choice at the smallest or largest learning rate of the grid (reported, not extended).
Our selections are in configs/; compare yours with them.
"""
import glob, json, os, re, sys

TD = sys.argv[1].rstrip("/")
sel = {}
for ds in sorted(d for d in os.listdir(TD) if os.path.isdir(f"{TD}/{d}")):
    sel[ds] = {}
    for m in sorted(os.listdir(f"{TD}/{ds}")):
        cands = []
        for d in glob.glob(f"{TD}/{ds}/{m}/lr*_H*"):
            f = f"{d}/metrics.json"
            if not os.path.exists(f):
                continue
            j = json.load(open(f)); assert j.get("eval") == "val" or j.get("split") == "val", f
            lr, h = re.search(r"lr([0-9.e-]+)_H(\d+)$", d).groups()
            cands.append((j["val"]["mf1"], j["val"]["acc"], -float(lr), float(lr), int(h)))
        if len(cands) != 24:
            print(f"WARNING {ds} {m}: {len(cands)} of 24 configurations finished")
        b = max(cands); lrs = sorted({c[3] for c in cands})
        edge = "lr-min" if b[3] == lrs[0] else "lr-max" if b[3] == lrs[-1] else ""
        sel[ds][m] = {"lr": b[3], "H": b[4], "val_mf1": b[0], "edge": edge, "n_configs": len(cands)}
        print(f"{ds:8s} {m:7s} lr={b[3]:g} H={b[4]} val M-F1={b[0]:.2f} {edge}")
json.dump(sel, open(f"{TD}/selected.json", "w"), indent=2)
print("wrote", f"{TD}/selected.json")
