import copy
import hashlib
import itertools
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/embeddings_h1_normalized_v1.npz"
INDEX = ROOT / "data/embeddings_v1/embeddings_index_v1.csv"
OUT = ROOT / "results/h2_transformer_validation_v1"

SEEDS = (7, 19, 123, 2026)
MODALITIES = ("mri", "pet", "clinical")
DIMS = {"mri": 128, "pet": 128, "clinical": 32}
LABELS = {"CN": 0, "MCI": 1, "Dementia": 2}
ORDERS = list(itertools.permutations(MODALITIES))
REFERENCE = MODALITIES

EPOCHS = 50
BATCH_SIZE = 16
LR = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 10

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TransformerFusion(nn.Module):
    def __init__(self, positional):
        super().__init__()
        d = 128
        self.projections = nn.ModuleDict({
            m: nn.Linear(DIMS[m], d) for m in MODALITIES
        })
        if positional:
            self.positional = nn.Parameter(torch.randn(1, 3, d) * 0.02)
        else:
            self.register_parameter("positional", None)

        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=4,
            dim_feedforward=256,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.classifier = nn.Linear(d, 3)

    def forward(self, x, order=REFERENCE):
        tokens = torch.stack([
            self.projections[m](x[m]) for m in order
        ], dim=1)
        if self.positional is not None:
            tokens = tokens + self.positional
        return self.classifier(self.encoder(tokens).mean(dim=1))


def probabilities(model, x, order=REFERENCE):
    model.eval()
    with torch.no_grad():
        return model(x, order).softmax(dim=-1).cpu().numpy()


def metrics(y, p):
    pred = p.argmax(axis=1)
    return {
        "macro_auc": float(roc_auc_score(
            y, p, labels=[0, 1, 2],
            multi_class="ovr", average="macro"
        )),
        "macro_f1": float(f1_score(
            y, pred, average="macro", zero_division=0
        )),
        "accuracy": float(accuracy_score(y, pred)),
    }


def main():
    assert SOURCE.is_file() and INDEX.is_file()
    assert not OUT.exists(), (
        "Output already exists. Refusing to overwrite results."
    )

    index = pd.read_csv(INDEX)
    assert len(index) == 822
    assert index["RID"].is_unique
    assert set(index["split"]) == {"train", "val", "test"}
    assert set(index["diagnosis"]) == set(LABELS)

    train_idx = np.where(index["split"].to_numpy() == "train")[0]
    val_idx = np.where(index["split"].to_numpy() == "val")[0]
    assert len(train_idx) == 576 and len(val_idx) == 82

    with np.load(SOURCE, allow_pickle=False) as arrays:
        selected = {}
        for m in MODALITIES:
            assert arrays[m].shape == (822, DIMS[m])
            selected[m] = {
                "train": arrays[m][train_idx].copy(),
                "val": arrays[m][val_idx].copy(),
            }

    for m in MODALITIES:
        assert np.isfinite(selected[m]["train"]).all()
        assert np.isfinite(selected[m]["val"]).all()

    y_all = index["diagnosis"].map(LABELS).to_numpy(dtype=np.int64)
    y_train = y_all[train_idx]
    y_val = y_all[val_idx]
    assert set(y_train) == set(y_val) == {0, 1, 2}

    # Only train and validation embeddings are moved to device.
    train_tensors = [
        torch.tensor(selected[m]["train"], dtype=torch.float32)
        for m in MODALITIES
    ]
    train_tensors.append(torch.tensor(y_train, dtype=torch.long))
    train_dataset = TensorDataset(*train_tensors)

    val_x = {
        m: torch.tensor(
            selected[m]["val"], dtype=torch.float32, device=DEVICE
        )
        for m in MODALITIES
    }

    OUT.mkdir(parents=True)
    manifest = {
        "study": "H2.2 Transformer baseline development",
        "status": "development_validation_only",
        "source_sha256": sha256(SOURCE),
        "index_sha256": sha256(INDEX),
        "script_sha256": sha256(Path(__file__)),
        "train_n": 576,
        "validation_n": 82,
        "test_evaluated": False,
        "seeds": list(SEEDS),
        "reference_order": list(REFERENCE),
        "num_permutations_validation": 6,
        "optimizer": "AdamW",
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "patience": PATIENCE,
        "selection": "reference_order_validation_macro_auc",
        "architecture": {
            "d_model": 128,
            "nhead": 4,
            "layers": 1,
            "feedforward": 256,
            "dropout": 0.0,
            "pooling": "mean",
            "positional_initialization": "normal_std_0.02",
        },
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    records, histories, order_records = [], [], []

    for name, positional in [
        ("T01_positional", True),
        ("T02_no_position", False),
    ]:
        for seed in SEEDS:
            seed_all(seed)
            model = TransformerFusion(positional).to(DEVICE)
            n_params = sum(p.numel() for p in model.parameters())

            optimizer = torch.optim.AdamW(
                model.parameters(), lr=LR,
                weight_decay=WEIGHT_DECAY
            )
            criterion = nn.CrossEntropyLoss()

            generator = torch.Generator().manual_seed(seed)
            loader = DataLoader(
                train_dataset, batch_size=BATCH_SIZE,
                shuffle=True, generator=generator, num_workers=0
            )

            best_auc = -float("inf")
            best_epoch = 0
            best_state = None
            stale = 0

            for epoch in range(1, EPOCHS + 1):
                model.train()
                loss_sum = 0.0

                for batch in loader:
                    *features, labels = batch
                    x = {
                        m: features[j].to(DEVICE)
                        for j, m in enumerate(MODALITIES)
                    }
                    labels = labels.to(DEVICE)

                    optimizer.zero_grad(set_to_none=True)
                    logits = model(x, REFERENCE)
                    loss = criterion(logits, labels)
                    loss.backward()
                    optimizer.step()
                    loss_sum += loss.item() * len(labels)

                p = probabilities(model, val_x, REFERENCE)
                score = metrics(y_val, p)

                histories.append({
                    "model": name, "seed": seed, "epoch": epoch,
                    "train_loss": loss_sum / len(train_idx),
                    **score,
                })

                if score["macro_auc"] > best_auc + 1e-10:
                    best_auc = score["macro_auc"]
                    best_epoch = epoch
                    best_state = copy.deepcopy(model.state_dict())
                    stale = 0
                else:
                    stale += 1

                if stale >= PATIENCE:
                    break

            assert best_state is not None
            model.load_state_dict(best_state)
            model.eval()

            checkpoint_path = OUT / f"{name}_seed{seed}.pt"
            torch.save({
                "model_state_dict": best_state,
                "architecture": name,
                "seed": seed,
                "best_epoch": best_epoch,
                "best_validation_macro_auc": best_auc,
                "n_parameters": n_params,
            }, checkpoint_path)

            ref_p = probabilities(model, val_x, REFERENCE)
            ref_metrics = metrics(y_val, ref_p)
            tvs = []

            for order in ORDERS:
                p = probabilities(model, val_x, order)
                tv = 0.5 * np.abs(p - ref_p).sum(axis=1)
                tvs.append(tv)
                for j, value in enumerate(tv):
                    order_records.append({
                        "model": name,
                        "seed": seed,
                        "RID": int(index.iloc[val_idx[j]]["RID"]),
                        "order": "->".join(order),
                        "true_class": int(y_val[j]),
                        "probability_TV": float(value),
                        "p_CN": float(p[j, 0]),
                        "p_MCI": float(p[j, 1]),
                        "p_Dementia": float(p[j, 2]),
                    })

            assert len(tvs) == 6
            mean_tv = float(np.mean(np.stack(tvs[1:], axis=0)))

            records.append({
                "model": name, "seed": seed,
                "n_parameters": n_params,
                "best_epoch": best_epoch,
                **ref_metrics,
                "mean_TV_nonreference": mean_tv,
            })

            pd.DataFrame(records).to_csv(
                OUT / "validation_summary.csv", index=False
            )
            pd.DataFrame(histories).to_csv(
                OUT / "training_history.csv", index=False
            )
            pd.DataFrame(order_records).to_csv(
                OUT / "validation_per_order.csv", index=False
            )
            print(
                f"{name} seed={seed} "
                f"epoch={best_epoch} "
                f"AUC={ref_metrics['macro_auc']:.4f} "
                f"TV={mean_tv:.8f}",
                flush=True,
            )

    assert len(records) == 8
    assert len(order_records) == 8 * 82 * 6
    print("\nH2.2f PASSED — VALIDATION ONLY")
    print("Output:", OUT)


if __name__ == "__main__":
    main()
