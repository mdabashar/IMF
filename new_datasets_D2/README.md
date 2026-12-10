# Five additional benchmarks (revision of PR-D-26-06903)

This directory holds the code and data scripts for the five benchmarks added in the revision: CMU-MOSI, CMU-MOSEI, UR-FUNNY,
AV-MNIST and MM-IMDb. It covers IMF, the simple baselines (product of experts, concatenation, gating, late fusion and one
unimodal model per modality), and the IMF variants B1–B3 from the supplement. Data files are not included; download them with
the script.

## 1. Environment

Python 3.12. The versions we used are listed in `requirements.txt` (CPU only, 2 threads per run).

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## 2. Download and build the data

```bash
bash download_data.sh                 # all five; or e.g.  bash download_data.sh MOSI AVMNIST
for d in MOSI MOSEI URFUNNY AVMNIST MMIMDb; do python -I data/prepare_d2.py build $d; done
```

- `download_data.sh` puts each raw file in `data/<DS>/raw/` and checks its SHA-256 against the file we used.
- `prepare_d2.py build` writes `data/<DS>/d2.npz` (one fixed-length feature vector per modality, labels, standard
  train/val/test split) and `data/<DS>/d2_info.json`.
- To check a build, compare `d2_info.json` with `reference/d2_info_<DS>.json`: sizes, dimensions, class counts and raw-file
  SHA-256 should all match. Only `raw_file` (a path) and `script_sha256` can differ.
- The pickles are read with a restricted unpickler, so they cannot run code.
- Memory: building MOSEI and MM-IMDb needs about 64–96 GB RAM. Training needs at most about 3 GB per run.

| Dataset | Modalities (dims) | Train / val / test | Task |
|---|---|---|---|
| CMU-MOSI | text 300, audio 5, vision 20 | 1284 / 229 / 686 | binary sentiment (label ≥ 0) |
| CMU-MOSEI | text 300, audio 74, vision 35 | 16265 / 1869 / 4643 | binary sentiment (label ≥ 0) |
| UR-FUNNY | text 300, audio 81, vision 371 | 8074 / 1034 / 1058 | binary humour |
| AV-MNIST | image 717, audio 784 | 55000 / 5000 / 10000 | 10 digits |
| MM-IMDb | text 300, image 4096 | 15552 / 2608 / 7799 | 23 genres, multilabel |

Feature construction:
- **Sequence features** (MOSI, MOSEI, UR-FUNNY): averaged over the non-padding time steps.
- **AV-MNIST image**: the 67 pixel columns that are constant on the training split are dropped. With z-scoring based on
  training statistics they would otherwise blow up on test.
- **AV-MNIST audio**: average-pooled 4×4.

## 3. Run

`--select best_val` means every model uses early stopping on validation Macro F1.

```bash
# a) Reproduce the paper's tables with our selected (lr, H): 380 runs (baselines + IMF) and 150 runs (B1-B3)
python make_tasks.py final   && bash run_tasks.sh tasks_final.txt
python make_tasks.py b_final && bash run_tasks.sh tasks_b_final.txt

# b) Or redo the tuning first (validation only): 912 + 360 runs, then select and run the finals
python make_tasks.py tune   && bash run_tasks.sh tasks_tune.txt
python select_configs.py runs/tune
python make_tasks.py final --sel runs/tune/selected.json && bash run_tasks.sh tasks_final.txt
python make_tasks.py b_tune && bash run_tasks.sh tasks_b_tune.txt
python select_configs.py runs/b_tune
python make_tasks.py b_final --sel runs/b_tune/selected.json && bash run_tasks.sh tasks_b_final.txt
```

- Each line of a task file is one complete command, so the lines can be split across cluster jobs:
  `bash run_tasks.sh tasks_final.txt 1 50`.
- Runs that have already finished (their `metrics.json` exists) are skipped.

Cost per epoch on 2 CPU threads, H = 128: IMF and PoE take about 1 s on MOSI, 5–7 s on UR-FUNNY and MOSEI, 13 s on MM-IMDb and
28 s on AV-MNIST. The other models take ≤ 2 s. Some AV-MNIST and MM-IMDb runs of B2/B3 took more than 1 h, so allow up to 8 h
per run.

## 4. Outputs and how the paper reports them

Each run writes `metrics.json`, `config.json`, `train.log` and the test predictions.

| Field | What it holds |
|---|---|
| `test` | single forward pass |
| `test_mc` | IMF only: prediction from the mean probability over T = 5 stochastic passes |
| `val` | validation metrics (single pass) |
| `best_epoch` | early-stopping epoch |

Metrics are in percent: `acc`, `wf1`, `mf1` (Macro F1, the main metric), `nll`, `ece`. For MM-IMDb, `acc` is exact-match
accuracy and the file also has `micro_f1` and `samples_f1`.

- **The paper reports `test_mc` for IMF and B1–B3, and `test` for every other model.**
- Tuning selects on single-pass `val` Macro F1 for all models.
- Results are mean ± SD over seeds 0–9, compared with paired t-tests by seed and Holm correction.

`configs/selected_baselines_imf.json` and `configs/selected_imf_b.json` hold our validation-selected (lr, H). These were
selected at lr = 0.1, the top of the grid; we kept them and report them:
- MM-IMDb: concat, gate, IMF, late and all three B variants;
- MOSEI: PoE;
- MOSI: uni2 and B2.

## 5. Files

```
download_data.sh        raw downloads + SHA-256 checks
data/prepare_d2.py      raw files -> data/<DS>/d2.npz
code/d2_run.py          IMF, poe, concat, gate, late, uni<k> (one run = one model, one dataset, one seed)
code/d2_run_b.py        same plus IMF variants imf_b1 (cross-modal gate), imf_b2 (per-modality heads + unimodal losses), imf_b3 (both)
code/rev_io.py, code/optimizer.py   helpers (optimizer.py = proposed/MuSTARD/optimizer.py, the original MetaSGD)
make_tasks.py, run_tasks.sh, select_configs.py   task lists, sequential runner, validation-only selection
configs/                our selected hyperparameters
reference/              our d2_info.json per dataset, for checking your builds
```

These are copies of the revision scripts. The only edits are two path lines in each runner: the data directory, which you can
set with `D2_DATA=/path/to/data`, and the import path. We checked that the copied scripts reproduce our MOSI runs exactly (see
the commit message).
