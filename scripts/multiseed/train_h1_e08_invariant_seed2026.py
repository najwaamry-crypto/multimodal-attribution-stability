import json
import random
from pathlib import Path
from itertools import permutations

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

ROOT = Path(__file__).resolve().parents[2]
CFG = json.loads(
    (ROOT / "configs/pilot_h1_v1.json").read_text()
)

MODS = ("mri", "pet", "clinical")
OUT = ROOT / "results/multiseed/h1_e08_invariant_seed2026"

if OUT.exists():
    raise FileExistsError("E08 results already exist")

CFG["seed"] = 2026
seed = CFG["seed"]
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = False

device = torch.device("cuda")
assert torch.cuda.is_available()

index = pd.read_csv(ROOT / CFG["data"]["index"])
assert len(index) == 822
assert index["RID"].is_unique

train_ids = np.flatnonzero(
    index["split"].eq("train").to_numpy()
)
val_ids = np.flatnonzero(
    index["split"].eq("val").to_numpy()
)

assert len(train_ids) == 576
assert len(val_ids) == 82

with np.load(
    ROOT / CFG["data"]["embeddings"],
    allow_pickle=False
) as archive:
    data = {
        m: torch.tensor(
            archive[m].copy(),
            dtype=torch.float32,
            device=device
        )
        for m in MODS
    }

label_map = {"CN": 0, "MCI": 1, "Dementia": 2}
labels = torch.tensor(
    index["diagnosis"].map(label_map).to_numpy(),
    dtype=torch.long,
    device=device
)

class InvariantFusion(nn.Module):
    def __init__(self):
        super().__init__()
        d = CFG["model"]["d_model"]

        self.projections = nn.ModuleDict({
            m: nn.Sequential(
                nn.Linear(
                    CFG["data"]["input_dims"][m], d
                ),
                nn.ReLU()
            )
            for m in MODS
        })

        self.classifier = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(),
            nn.Linear(d, 3)
        )

    def forward(self, x, order):
        tokens = torch.stack(
            [self.projections[m](x[m]) for m in order],
            dim=1
        )
        return self.classifier(tokens.mean(dim=1))

model = InvariantFusion().to(device)

def forward_ids(ids, order):
    x = {m: data[m][ids] for m in MODS}
    return model(x, order)

# Exact-order-invariance check before training.
model.eval()
with torch.no_grad():
    sample_ids = train_ids[:8]
    base = forward_ids(sample_ids, MODS)
    errors = [
        (forward_ids(sample_ids, p) - base)
        .abs().max().item()
        for p in permutations(MODS)
    ]

assert max(errors) < 1e-5
print("Invariant architecture check: PASSED", flush=True)

opt = torch.optim.AdamW(
    model.parameters(),
    lr=CFG["training"]["learning_rate"],
    weight_decay=CFG["training"]["weight_decay"]
)
loss_fn = nn.CrossEntropyLoss()

@torch.no_grad()
def evaluate(ids, order):
    model.eval()
    logits = []

    bs = CFG["training"]["batch_size"]

    for start in range(0, len(ids), bs):
        batch = ids[start:start + bs]
        logits.append(forward_ids(batch, order))

    probs = torch.softmax(
        torch.cat(logits), dim=1
    ).cpu().numpy()

    y = labels[ids].cpu().numpy()
    pred = probs.argmax(axis=1)

    return {
        "macro_auc": float(roc_auc_score(
            y, probs,
            multi_class="ovr",
            average="macro",
            labels=[0, 1, 2]
        )),
        "macro_f1": float(f1_score(
            y, pred, average="macro",
            zero_division=0
        )),
        "accuracy": float(accuracy_score(y, pred))
    }

OUT.mkdir(parents=True)
best_auc = -1.0
best_epoch = 0
bad_epochs = 0
history = []

print("\n=== E08 INVARIANT BASELINE ===", flush=True)
print("Train:", len(train_ids), "Val:", len(val_ids), flush=True)
print(
    "Parameters:",
    sum(p.numel() for p in model.parameters()),
    flush=True
)

for epoch in range(1, CFG["training"]["epochs"] + 1):
    model.train()
    shuffled = np.random.permutation(train_ids)
    losses = []

    bs = CFG["training"]["batch_size"]

    for start in range(0, len(shuffled), bs):
        ids = shuffled[start:start + bs]

        opt.zero_grad(set_to_none=True)
        logits = forward_ids(ids, MODS)
        loss = loss_fn(logits, labels[ids])
        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        opt.step()
        losses.append(loss.item())

    metrics = evaluate(val_ids, MODS)

    history.append({
        "epoch": epoch,
        "train_loss": float(np.mean(losses)),
        **metrics
    })

    print(
        f"Epoch {epoch:02d} | "
        f"Loss={np.mean(losses):.4f} | "
        f"Val AUC={metrics['macro_auc']:.4f} | "
        f"F1={metrics['macro_f1']:.4f}",
        flush=True
    )

    if metrics["macro_auc"] > best_auc + 1e-6:
        best_auc = metrics["macro_auc"]
        best_epoch = epoch
        bad_epochs = 0

        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "seed": seed,
            "config": CFG,
            "validation_macro_auc": best_auc
        }, OUT / "best_model.pt")
    else:
        bad_epochs += 1

    if bad_epochs >= CFG["training"]["patience"]:
        print("Early stopping", flush=True)
        break

pd.DataFrame(history).to_csv(
    OUT / "training_history.csv",
    index=False
)

checkpoint = torch.load(
    OUT / "best_model.pt",
    map_location=device,
    weights_only=True
)
model.load_state_dict(checkpoint["model_state_dict"])

rows = []
for order in permutations(MODS):
    rows.append({
        "order": "->".join(order),
        **evaluate(val_ids, order)
    })

results = pd.DataFrame(rows)
results.to_csv(
    OUT / "validation_permutations.csv",
    index=False
)

# Verify post-training invariance on all validation patients.
model.eval()
with torch.no_grad():
    reference = forward_ids(val_ids, MODS)
    max_difference = max(
        (forward_ids(val_ids, order) - reference)
        .abs().max().item()
        for order in permutations(MODS)
    )

assert max_difference < 1e-5

print("\n=== E08 BEST MODEL ===")
print("Epoch:", best_epoch)
print("Validation macro-AUC:", round(best_auc, 6))
print("Max logit difference:", max_difference)

print("\n=== E08 VALIDATION PERMUTATIONS ===")
print(results.to_string(index=False))

print("\nE08 COMPLETE — TEST SET UNTOUCHED")
