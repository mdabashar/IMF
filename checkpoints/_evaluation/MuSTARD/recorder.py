"""Persist epoch metrics and the closest per-run test checkpoint."""
import json
from pathlib import Path
import numpy as np
import torch

class Recorder:
    def __init__(self, directory, target):
        self.path = Path(directory)
        self.path.mkdir(parents=True, exist_ok=False)
        self.target = np.asarray(target, dtype=float)
        self.best = {}

    def record(self, run, epoch, split, labels, predictions, logits, scores, models):
        row = {'run': int(run), 'epoch': int(epoch), 'split': split,
               'accuracy_percent': float(scores[0]), 'weighted_f1': float(scores[1]),
               'macro_f1': float(scores[2]), 'samples': int(len(labels))}
        with (self.path / 'metrics.jsonl').open('a') as handle:
            handle.write(json.dumps(row) + '\n')
        if split != 'test':
            return
        latest = self.path / f'run_{int(run):02d}_last'
        np.savez_compressed(str(latest) + '.npz', labels=labels, predictions=predictions, logits=logits)
        torch.save({'run': int(run), 'epoch': int(epoch), 'metrics': row, 'models': {key: obj.state_dict() for key, obj in models.items()}}, str(latest) + '.pt')
        values = np.asarray([scores[0], scores[1] * 100, scores[2] * 100])
        distance = float(np.max(np.abs(values - self.target)))
        if distance >= self.best.get(int(run), float('inf')):
            return
        self.best[int(run)] = distance
        prefix = self.path / f'run_{int(run):02d}_closest'
        np.savez_compressed(str(prefix) + '.npz', labels=labels, predictions=predictions, logits=logits)
        torch.save({'run': int(run), 'epoch': int(epoch), 'metrics': row,
                    'target_distance': distance,
                    'models': {key: obj.state_dict() for key, obj in models.items()}}, str(prefix) + '.pt')
