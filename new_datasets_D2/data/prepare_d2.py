"""[rev-D2] Build datasets/D2/<DS>/d2.npz (X0..X{N-1}, y, train, val, test) from the downloaded files in <DS>/raw/.

  python -I prepare_d2.py inspect <DS>   print the structure of the raw files (no conversion)
  python -I prepare_d2.py build   <DS>   write <DS>/d2.npz and <DS>/d2_info.json (sizes, dims, class counts, SHA-256 of the raw file)

The downloaded pickles are untrusted: they are read with a restricted unpickler that only resolves numpy array/dtype
reconstruction and plain containers (any other global aborts the load).

Sources and features (fixed-length vectors per modality; the same features for every model):
  MOSI, MOSEI, URFUNNY  MultiBench processed affect pickles (mosi_data.pkl, mosei_senti_data.pkl, humor.pkl): splits
                        train/valid/test as provided; per modality (text, audio, vision) the mean over the non-padding (not all-zero) time steps
                        (NaN/inf set to 0). MOSI/MOSEI: binary sentiment, label >= 0 -> 1 (non-negative), < 0 -> 0
                        (MultiBench / MMSA Acc-2 "non-negative" convention). URFUNNY: binary humour label.
  AVMNIST               MultiBench avmnist.tar.gz: image (28x28) flattened (columns constant on the train split dropped), audio spectrogram (112x112) average-pooled 4x4
                        to 28x28 and flattened; split as MultiBench get_dataloader: the last 5,000 training examples are val.
  MMIMDb                MultiBench / Arevalo et al. multimodal_imdb.hdf5: text = 'features' (300-d averaged word2vec),
                        image = 'vgg_features' (4096-d VGG-16), labels = 'genres' (23 genres, multilabel 0/1); standard split
                        train [0, 15552), dev [15552, 18160), test [18160, 25959) (MultiBench get_dataloader). y is (n, 23).
"""
import hashlib, io, json, os, pickle, sys
import numpy as np

D2 = os.path.dirname(os.path.abspath(__file__))
ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
           ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
           ("collections", "OrderedDict"), ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"), ("builtins", "set"),
           ("_codecs", "encode")}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")
        return super().find_class(module, name)


def safe_load(path):
    with open(path, "rb") as f:
        return SafeUnpickler(f, encoding="latin1").load()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def describe(o, pre="", depth=0):
    if isinstance(o, dict):
        for k, v in list(o.items())[:12]:
            print(f"{pre}{k!r}:", type(v).__name__, getattr(v, "shape", ""), getattr(v, "dtype", ""))
            if depth < 2:
                describe(v, pre + "  ", depth + 1)
    elif isinstance(o, (list, tuple)) and depth < 2:
        print(f"{pre}len={len(o)}")
        for v in o[:3]:
            print(pre + " -", type(v).__name__, getattr(v, "shape", ""), getattr(v, "dtype", ""))


AFFECT = {"MOSI": "mosi_data.pkl", "MOSEI": "mosei_senti_data.pkl", "URFUNNY": "humor.pkl"}


def build_affect(ds):
    raw = os.path.join(D2, ds, "raw", AFFECT[ds]); d = safe_load(raw)
    mods = ["text", "audio", "vision"]
    Xs, ys, idx, off = [[] for _ in mods], [], {}, 0
    for sp, key in (("train", "train"), ("val", "valid"), ("test", "test")):
        s = d[key]
        n = len(s["labels"])
        for i, m in enumerate(mods):
            a = np.asarray(s[m], np.float32)
            a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
            if a.ndim == 3:                      # mean over the non-padding steps (all-zero steps are padding); 0 if none
                keep = (np.abs(a).sum(2, keepdims=True) > 0).astype(np.float32)
                a = (a * keep).sum(1) / np.maximum(keep.sum(1), 1.0)
            Xs[i].append(a.reshape(n, -1))
        lab = np.asarray(s["labels"], np.float32).reshape(n, -1)[:, 0]
        ys.append((lab >= 0).astype(np.int64) if ds in ("MOSI", "MOSEI") else lab.astype(np.int64))
        idx[sp] = np.arange(off, off + n); off += n
    return [np.concatenate(x) for x in Xs], np.concatenate(ys), idx, raw, mods


def build_avmnist():
    root = next(os.path.join(dp) for dp, dn, fn in os.walk(os.path.join(D2, "AVMNIST", "raw")) if "image" in dn and "audio" in dn)
    img_tr, img_te = np.load(f"{root}/image/train_data.npy"), np.load(f"{root}/image/test_data.npy")
    aud_tr, aud_te = np.load(f"{root}/audio/train_data.npy"), np.load(f"{root}/audio/test_data.npy")
    y_tr, y_te = np.load(f"{root}/train_labels.npy"), np.load(f"{root}/test_labels.npy")
    pool = lambda a: a.reshape(len(a), 28, 4, 28, 4).mean((2, 4)).reshape(len(a), -1)
    img = np.concatenate([img_tr.reshape(len(img_tr), -1), img_te.reshape(len(img_te), -1)]).astype(np.float32)
    aud = np.concatenate([pool(aud_tr.reshape(len(aud_tr), 112, 112)), pool(aud_te.reshape(len(aud_te), 112, 112))]).astype(np.float32)
    y = np.concatenate([y_tr, y_te]).astype(np.int64); ntr = len(y_tr)
    idx = {"train": np.arange(0, ntr - 5000), "val": np.arange(ntr - 5000, ntr), "test": np.arange(ntr, len(y))}
    keep = img[idx["train"]].std(0) > 1e-6          # drop image columns constant on the training split (no training signal; with
    img = img[:, keep]                              # train-statistics z-scoring they explode on test: max |z| ~1.3e4, d2_checks/const_cols.py)
    return [img, aud], y, idx, f"{root}/train_labels.npy", ["image", "audio"]


def build_mmimdb():
    import h5py
    raw = os.path.join(D2, "MMIMDb", "raw", "multimodal_imdb.hdf5")
    with h5py.File(raw, "r") as h:
        txt, img, y = (np.asarray(h[k][:], np.float32) for k in ("features", "vgg_features", "genres"))
    assert txt.shape == (25959, 300) and img.shape == (25959, 4096) and y.shape == (25959, 23), (txt.shape, img.shape, y.shape)
    idx = {"train": np.arange(0, 15552), "val": np.arange(15552, 18160), "test": np.arange(18160, 25959)}
    return [txt, img], y.astype(np.int64), idx, raw, ["text", "image"]


if __name__ == "__main__":
    mode, ds = sys.argv[1], sys.argv[2]
    if mode == "inspect":
        for dp, dn, fn in os.walk(os.path.join(D2, ds, "raw")):
            for f in sorted(fn):
                p = os.path.join(dp, f); print("==", p, os.path.getsize(p))
                if f.endswith(".pkl") and "raw" not in f:
                    describe(safe_load(p))
                elif f.endswith(".hdf5"):
                    import h5py
                    with h5py.File(p, "r") as h:
                        h.visititems(lambda k, v: print("  ", k, getattr(v, "shape", ""), getattr(v, "dtype", "")))
                elif f.endswith(".npy"):
                    a = np.load(p, mmap_mode="r"); print("  ", a.shape, a.dtype)
        sys.exit()
    X, y, idx, raw, mods = {"AVMNIST": build_avmnist, "MMIMDb": build_mmimdb}.get(ds, lambda: build_affect(ds))()
    out = os.path.join(D2, ds, "d2.npz")
    np.savez_compressed(out, **{f"X{i}": x for i, x in enumerate(X)}, y=y, **idx)
    info = {"dataset": ds, "modalities": mods, "dims": [int(x.shape[1]) for x in X], "n": {k: int(len(v)) for k, v in idx.items()},
            "classes": {k: (y[v].sum(0) if y.ndim == 2 else np.bincount(y[v])).tolist() for k, v in idx.items()}, "raw_file": raw, "raw_sha256": sha256(raw),
            "script_sha256": sha256(os.path.abspath(__file__))}
    json.dump(info, open(os.path.join(D2, ds, "d2_info.json"), "w"), indent=2); print(json.dumps(info, indent=1))
