"""Small CPU example using the original attribution and deletion functions."""
import importlib.util
import itertools
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def linear_logits(x, order):
    score = sum(x[m].sum(dim=1) for m in order)
    return torch.stack((score, -score, torch.zeros_like(score)), dim=1)


def example():
    scripts = ROOT / "scripts"
    h1 = load(scripts / "E20c_h1_final_evaluator.py")
    gi = load(scripts / "A5_4_gi_full_validation.py")
    deletion = load(scripts / "H3_2b_progressive_deletion.py")
    rank = load(scripts / "H3_2e_rank_audit.py")
    x = {"mri": torch.tensor([[5., -2.]]), "pet": torch.tensor([[-2.]]),
         "clinical": torch.tensor([[1.]])}
    signed, absolute, drops, error, delta = h1.explain(
        linear_logits, x, h1.REF, 0, "cpu", 64)
    profile = gi.gi_profile(linear_logits, x, h1.REF, 0)
    logits = {}
    for removed in deletion.SUBSETS:
        masked = {m: torch.zeros_like(v) if m in removed else v for m, v in x.items()}
        logits[removed] = linear_logits(masked, h1.REF)[0, 0].item()
    orders = list(itertools.permutations(h1.MODS))
    chosen = orders.index(tuple(sorted(h1.MODS, key=lambda m: -abs(signed[m]))))
    scores = [deletion.deletion_scores(logits, order) for order in orders]
    ranks = tuple(rank.rank_score(values, chosen) for values in zip(*scores))
    return signed, absolute, drops, error, delta, profile, ranks


if __name__ == "__main__":
    signed, _, drops, error, _, profile, ranks = example()
    print("Synthetic signed IG", signed)
    print("GI profile", profile.tolist())
    print("Zero-ablation effects", drops)
    print("Completeness error", error)
    print("Deletion midranks (signed, absolute)", tuple(map(float, ranks)))
