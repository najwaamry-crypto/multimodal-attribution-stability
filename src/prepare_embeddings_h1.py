from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/embeddings_v1"
DEST = ROOT / "data/processed"

INPUT = SOURCE / "embeddings_adni_822_v1.npz"
INDEX = SOURCE / "embeddings_index_v1.csv"
OUTPUT = DEST / "embeddings_h1_normalized_v1.npz"
STATS = DEST / "normalization_h1_v1.json"

MODALITIES = {
    "mri": 128,
    "pet": 128,
    "clinical": 32,
}

EXPECTED_SPLITS = {
    "train": 576,
    "val": 82,
    "test": 164,
}

LABEL_MAP = {
    "CN": 0,
    "MCI": 1,
    "Dementia": 2,
}

EPS = 1e-6

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    if OUTPUT.exists() or STATS.exists():
        raise FileExistsError(
            "Version v1 already exists. "
            "Do not overwrite reproducibility artifacts."
        )

    index = pd.read_csv(INDEX)
    required = {"RID", "split", "diagnosis"}

    assert required.issubset(index.columns)
    assert len(index) == 822
    assert index["RID"].notna().all()
    assert index["RID"].is_unique
    assert index["split"].value_counts().to_dict() == EXPECTED_SPLITS
    assert index["diagnosis"].isin(LABEL_MAP).all()

    train_mask = index["split"].eq("train").to_numpy()
    assert int(train_mask.sum()) == 576

    normalized = {}
    stats = {}

    with np.load(INPUT, allow_pickle=False) as data:
        assert set(data.files) == set(MODALITIES)

        for name, dim in MODALITIES.items():
            x = np.asarray(data[name], dtype=np.float64)

            assert x.shape == (822, dim)
            assert np.isfinite(x).all()

            train = x[train_mask]

            mean = train.mean(axis=0)
            std = train.std(axis=0, ddof=0)

            safe_std = np.maximum(std, EPS)

            z = (x - mean) / safe_std
            assert np.isfinite(z).all()

            normalized[name] = z.astype(np.float32)

            stats[name] = {
                "mean": mean.tolist(),
                "std": std.tolist(),
                "near_zero_std_features": int(
                    (std < EPS).sum()
                ),
            }

            train_z = z[train_mask]

            print(f"\n=== {name.upper()} ===")
            print("Shape:", z.shape)
            print(
                "Train mean max abs:",
                round(float(abs(train_z.mean(axis=0)).max()), 8)
            )
            print(
                "Near-zero std dimensions:",
                stats[name]["near_zero_std_features"]
            )
            print("Finite:", bool(np.isfinite(z).all()))

    DEST.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT,
        **normalized
    )

    metadata = {
        "version": "H1-normalization-v1",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "method": "per-feature train-only z-score",
        "epsilon": EPS,
        "train_patients": 576,
        "validation_patients": 82,
        "test_patients": 164,
        "source_sha256": sha256(INPUT),
        "index_sha256": sha256(INDEX),
        "output_sha256": sha256(OUTPUT),
        "label_map": LABEL_MAP,
        "modalities": stats,
    }

    with open(STATS, "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n=== H1 PREPROCESSING COMPLETE ===")
    print("Output:", OUTPUT)
    print("Statistics:", STATS)
    print("Original embeddings: unchanged")
    print("Test set: not used for fitting")

if __name__ == "__main__":
    main()
