import json
import random
from pathlib import Path
from itertools import permutations

import numpy as np
import pandas as pd
import torch
from torch import nn
from mamba_ssm import Mamba2
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

ROOT = Path(__file__).resolve().parents[2]
cfg = json.loads((ROOT / "configs/pilot_h1_v1.json").read_text())

cfg["seed"] = 2026
seed = cfg["seed"]
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda", "GPU required for this pilot"

ORDER = ("mri", "pet", "clinical")
OUT = ROOT / "results/multiseed/h1_e02_random_order_seed2026"

if OUT.exists():
    raise FileExistsError(f"Experiment already exists: {OUT}")

OUT.mkdir(parents=True)

# DATA
index = pd.read_csv(ROOT / cfg["data"]["index"])
label_map = {"CN": 0, "MCI": 1, "Dementia": 2}

assert len(index) == 822
assert index["RID"].is_unique
assert index["diagnosis"].isin(label_map).all()

with np.load(ROOT / cfg["data"]["embeddings"], allow_pickle=False) as z:
    data = {
        k: torch.tensor(z[k].copy(), dtype=torch.float32, device=device)
        for k in ORDER
    }

labels = torch.tensor(
    index["diagnosis"].map(label_map).to_numpy(),
    dtype=torch.long,
    device=device
)

train_ids = np.flatnonzero(index["split"].eq("train").to_numpy())
val_ids = np.flatnonzero(index["split"].eq("val").to_numpy())

assert len(train_ids) == 576
assert len(val_ids) == 82

# MODEL
class MultimodalMamba(nn.Module):
    def __init__(self, config):
        super().__init__()
        m = config["model"]
        d = m["d_model"]

        self.projections = nn.ModuleDict({
            name: nn.Linear(dim, d)
            for name, dim in config["data"]["input_dims"].items()
        })

        self.mamba = Mamba2(
            d_model=d,
            d_state=m["d_state"],
            d_conv=m["d_conv"],
            expand=m["expand"],
            headdim=m["headdim"],
            use_mem_eff_path=False
        )

        self.classifier = nn.Linear(d, 3)

    def forward(self, x, order):
        tokens = torch.stack(
            [self.projections[name](x[name]) for name in order],
            dim=1
        )
        hidden = self.mamba(tokens)
        return self.classifier(hidden.mean(dim=1))


model = MultimodalMamba(cfg).to(device)

opt = torch.optim.AdamW(
    model.parameters(),
    lr=cfg["training"]["learning_rate"],
    weight_decay=cfg["training"]["weight_decay"]
)

loss_fn = nn.CrossEntropyLoss()

def forward_ids(ids, order):
    x = {k: v[ids] for k, v in data.items()}
    return model(x, order)

@torch.no_grad()
def evaluate(ids, order):
    model.eval()

    logits = []
    batch_size = cfg["training"]["batch_size"]

    for start in range(0, len(ids), batch_size):
        batch = ids[start:start + batch_size]
        logits.append(forward_ids(batch, order))

    logits = torch.cat(logits)
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    y = labels[ids].cpu().numpy()
    pred = probs.argmax(axis=1)

    auc = roc_auc_score(
        y, probs,
        labels=[0, 1, 2],
        multi_class="ovr",
        average="macro"
    )

    return {
        "macro_auc": float(auc),
        "macro_f1": float(f1_score(y, pred, average="macro",
                                   zero_division=0)),
        "accuracy": float(accuracy_score(y, pred))
    }

best_auc = -float("inf")
best_epoch = 0
bad_epochs = 0
history = []

print("=== H1 E02 RANDOM ORDER ===", flush=True)
print("GPU:", torch.cuda.get_device_name(0), flush=True)
print("Train:", len(train_ids), "Val:", len(val_ids), flush=True)

for epoch in range(1, cfg["training"]["epochs"] + 1):
    model.train()

    shuffled = np.random.permutation(train_ids)
    losses = []
    batch_size = cfg["training"]["batch_size"]

    for start in range(0, len(shuffled), batch_size):
        ids = shuffled[start:start + batch_size]

        opt.zero_grad(set_to_none=True)
        logits = forward_ids(ids, tuple(random.sample(ORDER, 3)))
        loss = loss_fn(logits, labels[ids])
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))

    metrics = evaluate(val_ids, ORDER)
    six_aucs = [
        evaluate(val_ids, order)["macro_auc"]
        for order in permutations(ORDER)
    ]
    selection_auc = metrics["macro_auc"]
    train_loss = float(np.mean(losses))

    row = {
        "epoch": epoch,
        "train_loss": train_loss,
        "selection_reference_macro_auc": selection_auc,
        **metrics
    }
    history.append(row)

    print(
        f"Epoch {epoch:02d} | "
        f"Loss={train_loss:.4f} | "
        f"Val AUC={metrics['macro_auc']:.4f} | "
        f"F1={metrics['macro_f1']:.4f}",
        flush=True
    )

    if selection_auc > best_auc + 1e-6:
        best_auc = selection_auc
        best_epoch = epoch
        bad_epochs = 0

        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "seed": seed,
            "training_order": list(ORDER),
            "validation_reference_macro_auc": best_auc,
            "config": cfg
        }, OUT / "best_model.pt")
    else:
        bad_epochs += 1

    if bad_epochs >= cfg["training"]["patience"]:
        print("Early stopping", flush=True)
        break

pd.DataFrame(history).to_csv(
    OUT / "training_history.csv", index=False
)

# Load selected model, using the trusted checkpoint just created
checkpoint = torch.load(
    OUT / "best_model.pt",
    map_location=device,
    weights_only=True
)
model.load_state_dict(checkpoint["model_state_dict"])

# Exploratory evaluation: VALIDATION ONLY
results = []

for order in permutations(ORDER):
    m = evaluate(val_ids, order)
    results.append({
        "order": "->".join(order),
        **m
    })

pd.DataFrame(results).to_csv(
    OUT / "validation_permutations.csv",
    index=False
)

print("\n=== BEST MODEL ===", flush=True)
print("Epoch:", best_epoch, flush=True)
print("Reference-order validation macro-AUC:", round(best_auc, 6), flush=True)

print("\n=== VALIDATION PERMUTATIONS ===", flush=True)
print(pd.DataFrame(results).to_string(index=False), flush=True)

print("\nH1 E01 COMPLETE — TEST SET UNTOUCHED", flush=True)
