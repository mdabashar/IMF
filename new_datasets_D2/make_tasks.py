"""Write the run commands for the five additional benchmarks (one command per line) to tasks_<mode>.txt.

  python make_tasks.py tune     every model x lr (8) x H (3), model seed 0, scored on VAL only      -> runs/tune/<DS>/<model>/lr*_H*
  python make_tasks.py final    configs/selected_baselines_imf.json (lr, H), seeds 0-9, TEST         -> runs/final/<DS>/<model>/seed*
  python make_tasks.py b_tune   IMF variants B1-B3 (d2_run_b.py), same grid as tune                  -> runs/b_tune/<DS>/<variant>/lr*_H*
  python make_tasks.py b_final  configs/selected_imf_b.json, seeds 0-9, TEST                          -> runs/b_final/<DS>/<variant>/seed*
  Optional: --sel <json> for final/b_final to use your own selection (from select_configs.py) instead of ours.

All runs use early stopping on validation Macro F1 (--select best_val), 100 epochs, 2 threads: the protocol of the paper's
five-benchmark table (main text) and of the B1-B3 supplement table. Models: imf, poe, concat, gate, late, uni<k> (one per modality).
Run them with run_tasks.sh (sequential) or your own scheduler; each line is a complete command run from this directory.
"""
import json, sys

DS = ["MOSI", "MOSEI", "URFUNNY", "AVMNIST", "MMIMDb"]
NMOD = {"MOSI": 3, "MOSEI": 3, "URFUNNY": 3, "AVMNIST": 2, "MMIMDb": 2}
LRS, HS, SEEDS = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1], [32, 64, 128], range(10)
COMMON = "--epochs=100 --select=best_val --threads=2"

mode = sys.argv[1]
sel_file = sys.argv[sys.argv.index("--sel") + 1] if "--sel" in sys.argv else \
    {"final": "configs/selected_baselines_imf.json", "b_final": "configs/selected_imf_b.json"}.get(mode)
runner = "code/d2_run_b.py" if mode.startswith("b_") else "code/d2_run.py"
out = []
for ds in DS:
    models = ["imf_b1", "imf_b2", "imf_b3"] if mode.startswith("b_") else \
        ["imf", "poe", "concat", "gate", "late"] + [f"uni{k}" for k in range(NMOD[ds])]
    sel = json.load(open(sel_file))[ds] if sel_file else None
    for m in models:
        if mode in ("tune", "b_tune"):
            for lr in LRS:
                for h in HS:
                    out.append(f"python -u {runner} --ds={ds} --model={m} --lr={lr:g} --H={h} --seed=0 --eval=val {COMMON} "
                               f"--out_dir=runs/{mode}/{ds}/{m}/lr{lr:g}_H{h}")
        elif mode in ("final", "b_final"):
            c = sel[m]
            for s in SEEDS:
                out.append(f"python -u {runner} --ds={ds} --model={m} --lr={c['lr']:g} --H={c['H']} --seed={s} --eval=test {COMMON} "
                           f"--out_dir=runs/{mode}/{ds}/{m}/seed{s}")
        else:
            sys.exit(f"unknown mode {mode}")
fn = f"tasks_{mode}.txt"
open(fn, "w").write("\n".join(out) + "\n")
print(fn, len(out), "commands")
