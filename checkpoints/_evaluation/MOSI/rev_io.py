"""[rev] Shared output helpers for the *_rev.py revision scripts (PR-D-26-06903 major revision).

Writes, into out_dir:
  config.json        all arguments, resolved hyperparameters, git commit, file hashes, versions, host, PBS job id
  metrics.json       test Acc / W-F1 / M-F1 (percent); val = null (option (a): no validation split, last epoch)
  history.json       per-epoch test metrics exactly as the historical script printed them (shuffled loader)
  test_probs.npy     softmax of ONE stochastic forward pass (the historical test-time behaviour), unshuffled order
  test_probs_mc.npy  mean softmax over n_mc stochastic passes (for calibration, E5)
  test_labels.npy    labels in the same order
  test_mu.npy        (n, M, d) clamped per-modality auxiliary means  (input to softplus(mu + s*eps))
  test_var.npy       (n, M, d) squared clamped per-modality auxiliary scales s^2
  test_density.npz   every DEL call: mean_k, scale_k, shift_k (additive main-network input; absent = 0)
"""
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROFILE = os.environ.get("REV_PROFILE") == "1"  # [rev-E4] cost profiling (rev_profile.py); off by default
if PROFILE:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import rev_profile
    rev_profile.install()


def profile_inference(out_dir, predict, dataset):
    """[rev-E4] no-op unless REV_PROFILE=1; call after all outputs are written. predict(xs) = test-time prediction."""
    if PROFILE:
        return rev_profile.inference(out_dir, predict, dataset)


def _sha(path):
    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()
    except OSError:
        return None


def env_info():
    try:
        commit = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", REPO, "status", "--porcelain"], text=True).strip() != ""
    except Exception:
        commit, dirty = None, None
    import sklearn, scipy, pandas
    return {
        "git_commit": commit, "git_dirty": dirty,
        "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "numpy": np.__version__, "sklearn": sklearn.__version__, "scipy": scipy.__version__,
        "pandas": pandas.__version__, "host": socket.gethostname(), "platform": platform.platform(),
        "pbs_jobid": os.environ.get("PBS_JOBID"), "pbs_array_index": os.environ.get("PBS_ARRAY_INDEX"),
        "torch_threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def metrics(y, pred):
    return {"acc": 100.0 * accuracy_score(y, pred),
            "wf1": 100.0 * f1_score(y, pred, average="weighted"),
            "mf1": 100.0 * f1_score(y, pred, average="macro")}


def write_config(out_dir, args, resolved, files):
    os.makedirs(out_dir, exist_ok=True)
    cfg = {"argv": sys.argv, "args": vars(args), "resolved": resolved,
           "files_sha256": {f: _sha(f) for f in files}, "env": env_info()}
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=2, default=str)


@torch.no_grad()
def final_eval(out_dir, model, fwd, dataset, batch_size, n_mc, n_mod, hist, extra=None):
    """fwd(model, *mods) -> logits. Runs after training on the final (last-epoch) model."""
    from torch.utils.data import DataLoader
    os.makedirs(out_dir, exist_ok=True)  # [rev] the dev/ sub-directory of the Phase-2 scripts
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    probs, probs_mc, labels, caps = [], [], [], []
    for batch in loader:
        *mods, y = batch
        model.capture, model.captured = True, []
        p1 = torch.softmax(fwd(model, *mods), 1).cpu()
        caps.append(model.captured)
        model.capture, model.captured = False, []
        pm = p1.clone()
        for _ in range(n_mc - 1):
            pm += torch.softmax(fwd(model, *mods), 1).cpu()
        probs.append(p1); probs_mc.append(pm / n_mc); labels.append(y.view(-1).cpu())
    probs = torch.cat(probs).numpy(); probs_mc = torch.cat(probs_mc).numpy()
    labels = torch.cat(labels).numpy().astype(np.int64)
    np.save(os.path.join(out_dir, "test_probs.npy"), probs)
    np.save(os.path.join(out_dir, "test_probs_mc.npy"), probs_mc)
    np.save(os.path.join(out_dir, "test_labels.npy"), labels)
    n_calls = len(caps[0])
    dens = {}
    if n_calls == 0:  # [rev-E3] variant without stochastic DELs: no density files
        n_mod = 0
    for k in range(n_calls):
        dens[f"mean_{k}"] = torch.cat([c[k][0] for c in caps]).numpy()
        dens[f"scale_{k}"] = torch.cat([c[k][1] for c in caps]).numpy()
        if caps[0][k][2] is not None:
            dens[f"shift_{k}"] = torch.cat([c[k][2] for c in caps]).numpy()
    if n_calls:
        np.savez_compressed(os.path.join(out_dir, "test_density.npz"), **dens)
    if n_mod:  # [rev-E3] n_mod = 0: the first DEL calls are not per-modality densities (variants d, e, h, i)
        np.save(os.path.join(out_dir, "test_mu.npy"), np.stack([dens[f"mean_{k}"] for k in range(n_mod)], 1))
        np.save(os.path.join(out_dir, "test_var.npy"), np.stack([dens[f"scale_{k}"] ** 2 for k in range(n_mod)], 1))
    m = {"selection": "none (option a): fixed epoch budget, final-epoch model",
         "val": None,
         "test_single_pass": metrics(labels, probs.argmax(1)),
         "test_mc_mean": metrics(labels, probs_mc.argmax(1)),
         "test_hist_last_epoch": hist[-1] if hist else None,
         "n_mc": n_mc, "n_test": int(len(labels))}
    if extra:
        m.update(extra)
    json.dump(m, open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)
    json.dump(hist, open(os.path.join(out_dir, "history.json"), "w"))
    if os.path.basename(os.path.normpath(out_dir)) != "dev":  # [rev-E4] profile once per run (test call), after all outputs
        profile_inference(out_dir, lambda xs: fwd(model, *xs), dataset)
    return m
