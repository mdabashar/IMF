# Evaluate an IMF checkpoint

Install PyTorch, NumPy, scikit-learn and pandas. CrisisMMD additionally uses
Transformers and Datasets. Keep the bundled model definitions and the seed or
fold directories in the same checkpoints tree. Get the original prepared data
from the dataset distribution accompanying this repository.

Run a seed's evaluate.py with --data-dir pointing to its prepared dataset.
For D2, pass the common data directory containing <dataset>/d2.npz.
For CrisisMMD, also pass --vit-cache pointing to the matching cached ViT NPZ.

    python checkpoints/AVMNIST/c1018/seed0/evaluate.py --data-dir /your/d2/data
    python checkpoints/CrisisMMD2/c1101/seed48/evaluate.py --data-dir /your/task2 --vit-cache /your/task2_cache.npz

The evaluator loads the checkpoint named in parameters.json, runs CPU
inference and writes evaluation.npz. Stochastic evaluation can produce
different predictions from the archived evaluation.

Each predictions.csv contains the saved prediction, ground truth and
confidence associated with that checkpoint. CrisisMMD uses fresh inference
from the original checkpoint. D2 uses the retrained checkpoint and its
matching test_mc output. MM-IMDb stores multilabel decisions and per-label
confidence as JSON arrays. For legacy datasets, row_index refers to the
position in the saved evaluation array. For D2 it is the prepared-data index.
