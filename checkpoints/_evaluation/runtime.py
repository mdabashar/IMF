"""Run the bundled IMF definitions with a saved checkpoint and the prepared data."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np


def evaluate(run):
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--vit-cache", type=Path)
    p.add_argument("--output", type=Path, default=Path("evaluation.npz"))
    a = p.parse_args()
    if a.output.exists():
        p.error("Choose a new output path")
    cfg = json.loads((run / "parameters.json").read_text())
    task = cfg["dataset"]
    source_dir = next(parent / "_evaluation" / task for parent in run.parents
                      if (parent / "_evaluation" / task).is_dir())
    sys.path.insert(0, str(source_dir))
    entry = source_dir / "model_entry.py"
    source = entry.read_text()
    options = {k: v for k, v in cfg["args"].items() if v is not None}
    checkpoint = torch.load(run / cfg["checkpoint"], map_location="cpu", weights_only=True)
    models = checkpoint["models"]
    torch.cuda.is_available = lambda: False
    os.environ.pop("IMF_MACRO_PATIENCE", None)
    data = str(a.data_dir.resolve())
    if cfg["d2"]:
        os.environ["D2_DATA"] = data
        with TemporaryDirectory() as tmp:
            options["out_dir"] = tmp
            ns = execute(entry, source.split("\nrng = np.random.default_rng(args.seed)")[0], options, {})
        for name, state in models.items():
            ns[name].load_state_dict(state)
        ids = ns["te"]
        _, probs = ns["predict"](ids, ns["args"].T)
        labels = ns["y"][ids]
        pred = (probs >= .5).astype(int) if labels.ndim == 2 else probs.argmax(1)
    else:
        if task.startswith("CrisisMMD"):
            if a.vit_cache is None:
                p.error("--vit-cache is required for CrisisMMD")
            os.environ[f"IMF_CRISIS{task[-1]}_DATA"] = data
            options["vit-cache"] = str(a.vit_cache.resolve())
            source = source.replace("if any(image_cache.key(path) not in image_cache.features for path in paths):", "if False:")
        else:
            options["data-dir"] = data
        if task == "MuSTARD":
            source = source.replace("for i in np.arange(5):", f"for i in ({cfg['fold']},):")
        if task.startswith("CrisisMMD"):
            start = source.index("def test(")
            before, block = source[:start], source[start:]
            block = re.sub(r"(?m)^( +output = model\(images, text, .+)$",
                           r"\1\n            if not isVal:\n                predict_score.append(output.cpu().numpy())",
                           block, count=1)
            block = block.replace("np.empty((0,))", "np.concatenate(predict_score)")
            source = before + block

        class Capture:
            def __init__(self, output_dir):
                Path(output_dir).mkdir(parents=True, exist_ok=True)

            def record(self, run, epoch, split, labels, predictions, logits, scores, models):
                self.result = (labels, predictions, logits)

        recorder = re.compile(r"(?m)^    recorder = Recorder\([^\n]+")
        training = re.compile(r"(?m)^        (?:acc, wf1, mf1 = )?train\(learning_rate,\s*learning_rate_b\)")
        if len(recorder.findall(source)) != 1 or len(training.findall(source)) != 1:
            raise ValueError("Cannot identify the archived model entry")
        source = recorder.sub("    recorder = Capture(args.output_dir)", source)
        source = training.sub("""        for name, state in saved_models.items():
            globals()[name].load_state_dict(state)
        ordered = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        test(ordered, len(test_dataset), saved_epoch, isVal=False)
        raise EvaluationDone""", source)

        class EvaluationDone(Exception):
            pass

        with TemporaryDirectory() as tmp:
            options["output-dir"] = str(Path(tmp) / "run")
            ns = {"Capture": Capture, "saved_models": models, "saved_epoch": checkpoint["epoch"],
                  "EvaluationDone": EvaluationDone}
            execute(entry, source, options, ns, EvaluationDone)
        labels, pred, raw = ns["recorder"].result
        ids = np.arange(len(labels))
        probs = probability(raw, task)
    confidence = np.where(pred == 1, probs, 1 - probs) if pred.ndim == 2 else probs[np.arange(len(pred)), pred]
    np.savez_compressed(a.output, row_index=ids, ground_truth=labels, prediction=pred,
                        probabilities=probs, confidence=confidence)
    from sklearn.metrics import f1_score
    print(f"Test Macro F1: {100*f1_score(labels, pred, average='macro', zero_division=0):.3f}%")


def probability(raw, task):
    if task == "CrisisMMD1":
        p = raw.reshape(-1)
        return np.column_stack((1 - p, p))
    weights = np.exp(raw.astype(float) - raw.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def execute(entry, source, options, namespace, stop=()):
    sys.argv = [str(entry)]
    for key, value in options.items():
        if type(value) is bool:
            if value:
                sys.argv.append("--" + key)
        else:
            sys.argv.extend(("--" + key, str(value)))
    namespace.update(__name__="__main__", __file__=str(entry))
    try:
        exec(compile(source, str(entry), "exec"), namespace)
    except stop:
        pass
    return namespace
