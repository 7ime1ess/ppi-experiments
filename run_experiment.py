"""Reproduce a small CPU experiment using datasets bundled with scikit-learn."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
for key in ("JOBLIB_TEMP_FOLDER", "XDG_CACHE_HOME"):
    os.environ[key] = str(ROOT / ".cache")

import argparse
import csv
import hashlib
import json
import platform
import time
import warnings
import numpy as np
import scipy
import sklearn
from sklearn.datasets import load_diabetes, load_breast_cancer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from inference import intervals, summarize

DATASET_ORDER = ("diabetes", "breast_cancer")


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def load_population(dataset, seed_split, train_fraction):
    """Fit on training rows only; expose the held-out empirical population."""
    dataset_no = DATASET_ORDER.index(dataset)
    if dataset == "diabetes":
        bunch = load_diabetes(scaled=False)
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.))
    else:
        bunch = load_breast_cancer()
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000, random_state=seed_split))
    X, y = bunch.data.astype(float), bunch.target.astype(float)
    ids = np.random.default_rng(seed_split+dataset_no).permutation(len(y))
    ntrain = int(len(y)*train_fraction)
    if ntrain < 2 or len(y)-ntrain < 2:
        raise ValueError("Training and held-out sets must each have at least two rows")
    train, pool = ids[:ntrain], ids[ntrain:]
    model.fit(X[train], y[train])
    predictions = model.predict(X[pool]) if dataset == "diabetes" else model.predict_proba(X[pool])[:, 1]
    labels = y[pool]
    meta = {
        "dataset": dataset, "n_total": len(y), "n_train": len(train), "n_pool": len(pool),
        "target": float(labels.mean()),
        "label_definition": "disease progression one year after baseline" if dataset == "diabetes" else "1=benign, 0=malignant",
    }
    return labels, predictions, train, pool, meta


def draw_indices(pool_size, n, N, replicates, seed):
    """Preserve the original integer-then-uniform RNG sequence exactly."""
    rng = np.random.default_rng(seed)
    labeled = rng.integers(pool_size, size=(replicates, n))
    uniforms = rng.random((replicates, N))
    q = np.ones(pool_size)
    q /= q.sum()
    cdf = np.cumsum(q)
    cdf[-1] = 1.
    unlabeled = np.searchsorted(cdf, uniforms)
    return labeled, unlabeled


def validate_config(cfg):
    if not cfg["datasets"] or any(d not in DATASET_ORDER for d in cfg["datasets"]):
        raise ValueError("Unknown or empty dataset selection")
    if len(set(cfg["datasets"])) != len(cfg["datasets"]):
        raise ValueError("Duplicate datasets")
    if not cfg["n_labeled"] or any(type(n) is not int or n < 2 for n in cfg["n_labeled"]):
        raise ValueError("Labeled sample sizes must be integers >= 2")
    if len(set(cfg["n_labeled"])) != len(cfg["n_labeled"]):
        raise ValueError("Duplicate sample sizes")
    if type(cfg["replicates"]) is not int or cfg["replicates"] < 2:
        raise ValueError("At least two replicates are required")
    if type(cfg["unlabeled_multiplier"]) is not int or cfg["unlabeled_multiplier"] < 1:
        raise ValueError("Unlabeled multiplier must be a positive integer")
    if not 0 < cfg["alpha"] < 1 or not 0 < cfg["train_fraction"] < 1:
        raise ValueError("Require 0 < alpha, train_fraction < 1")
    if any(type(cfg[k]) is not int or cfg[k] < 0 for k in ("seed_split", "seed_draws")):
        raise ValueError("Seeds must be nonnegative integers")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs"/"default.json")
    parser.add_argument("--out", type=Path, default=ROOT/"outputs"/"default")
    parser.add_argument("--replicates", type=int, help="Override repetitions, e.g. 20 for a smoke test")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.replicates is not None:
        cfg["replicates"] = args.replicates
    validate_config(cfg)
    out = args.out.resolve()
    if ROOT not in out.parents:
        raise ValueError("Choose a new output directory inside this repository")
    out.mkdir(parents=True, exist_ok=False)
    start, cpu_start = time.perf_counter(), time.process_time()
    write_json(out/"config.json", cfg)
    write_json(out/"status.json", {"status": "running"})
    rows, populations = [], []
    try:
        with warnings.catch_warnings(record=True) as warning_log:
            warnings.simplefilter("always")
            for dataset in cfg["datasets"]:
                y, f, train, pool, meta = load_population(dataset, cfg["seed_split"], cfg["train_fraction"])
                populations.append(meta)
                np.savez_compressed(out/f"{dataset}_population.npz", labels=y, predictions=f, train_indices=train, pool_indices=pool)
                for n in cfg["n_labeled"]:
                    if time.perf_counter()-start > 600:
                        raise TimeoutError("600-second run limit reached; partial output retained")
                    N = n*cfg["unlabeled_multiplier"]
                    seed = cfg["seed_draws"]+DATASET_ORDER.index(dataset)*10000+n
                    il, iu = draw_indices(len(pool), n, N, cfg["replicates"], seed)
                    estimates = intervals(y[il], f[il], f[iu], cfg["alpha"])
                    for method, arr in estimates.items():
                        if not np.isfinite(arr).all():
                            raise ValueError(f"Nonfinite results: {dataset}, n={n}, {method}")
                        rows.append({"dataset": dataset, "n": n, "N": N, "replicates": cfg["replicates"],
                                     "method": method, "draw_seed": seed,
                                     **summarize(arr, meta["target"], estimates["classical_t"])})
                    np.savez_compressed(out/f"{dataset}_n{n}_raw.npz", labeled_indices=il, unlabeled_indices=iu, **estimates)
                    write_json(out/"summary.json", rows)
                    print(f"Completed {dataset}: n={n}, N={N}, repeats={cfg['replicates']}", flush=True)
            messages = [str(item.message) for item in warning_log]
        write_json(out/"population.json", populations)
        with (out/"summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        environment = {"python": platform.python_version(), "numpy": np.__version__,
                       "scipy": scipy.__version__, "scikit_learn": sklearn.__version__}
        write_json(out/"environment.json", environment)
        write_json(out/"status.json", {"status": "completed", "cells": len(rows),
                   "elapsed_seconds": time.perf_counter()-start, "process_cpu_seconds": time.process_time()-cpu_start,
                   "warnings": messages, "source_sha256": {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                   for name in ("inference.py", "run_experiment.py")}})
    except BaseException as exc:
        # Keep absolute local paths out of machine-readable output metadata.
        write_json(out/"status.json", {"status": "failed", "error_type": type(exc).__name__,
                   "partial_cells": len(rows), "elapsed_seconds": time.perf_counter()-start})
        raise


if __name__ == "__main__":
    main()
