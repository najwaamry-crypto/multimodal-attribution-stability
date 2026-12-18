"""Run from the repository root with unittest discovery. No research inputs."""
import ast
import contextlib
import io
import itertools
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from examples.synthetic import ROOT, example, load

SCRIPTS = ROOT / "scripts"
EVALUATOR = SCRIPTS / "E20c_h1_final_evaluator.py"
TRANSFORMER = SCRIPTS / "H2_2f_train_transformers.py"


class SyntheticTests(unittest.TestCase):
    def test_dynamic_targets(self):
        # Inspect script-level consumers without running their top-level work.
        targets = set()
        count = 0
        for path in SCRIPTS.rglob("*.py"):
            text = path.read_text()
            if "spec_from_file_location" not in text:
                continue
            refs = {ROOT / n.value for n in ast.walk(ast.parse(text))
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)
                    and n.value.endswith(".py")}
            self.assertTrue(refs, path.name)
            targets.update(refs)
            # H2_2n runs analysis on import. Resolve its sole target directly.
            if path.name == "H2_2n_compare_validation.py":
                self.assertEqual(refs, {EVALUATOR})
                self.assertEqual(load(EVALUATOR).ROOT, ROOT)
            else:
                self.assertTrue(path.name.startswith(("H2_3", "H2_4", "H2_5", "H3_2", "A5_")))
                self.assertEqual(refs, {EVALUATOR, TRANSFORMER})
                consumer = load(path)
                self.assertEqual(consumer.ROOT, ROOT)
                loader = consumer.import_file if path.name.startswith("A5_") else consumer.load_module
                for target in refs:
                    self.assertEqual(loader(target.stem, target).ROOT, ROOT)
            count += len(refs)
        self.assertEqual(count, 29)
        self.assertEqual(targets, {EVALUATOR, TRANSFORMER})
        for path in targets:
            module = load(path)
            names = ("get_index", "tensor_features", "load_model", "explain", "LABEL_MAP") if path == EVALUATOR else ("TransformerFusion",)
            for name in names:
                self.assertTrue(hasattr(module, name))

    def test_permutations(self):
        h1, h2 = load(EVALUATOR), load(TRANSFORMER)
        cfg = json.loads((ROOT / "configs/pilot_h1_v1.json").read_text())
        orders = list(itertools.permutations(("mri", "pet", "clinical")))
        self.assertEqual(list(h1.ORDERS), orders)
        self.assertEqual(h2.ORDERS, orders)
        torch.manual_seed(7)
        x = {m: torch.randn(2, d) for m, d in cfg["data"]["input_dims"].items()}
        with torch.no_grad():
            for model in (h1.InvariantFusion(cfg), h1.InvariantFusion(cfg, matched=True),
                          h2.TransformerFusion(positional=False)):
                model.eval()
                ref = model(x, orders[0])
                for order in orders:
                    torch.testing.assert_close(model(x, order), ref, atol=1e-5, rtol=0)

    def test_normalization_and_evaluator_layout(self):
        # Copy sources only. All data and model states below are created here.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in (EVALUATOR, ROOT / "src/prepare_embeddings_h1.py",
                         ROOT / "configs/pilot_h1_v1.json"):
                target = root / path.relative_to(ROOT)
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(path, target)
            prep = load(root / "src/prepare_embeddings_h1.py")
            h1 = load(root / "scripts" / EVALUATOR.name)
            self.assertEqual(h1.ROOT, root.resolve())
            self.assertEqual(prep.ROOT, h1.ROOT)
            self.assertEqual(h1.OUT, h1.ROOT / "results/h1_e20_final_test_v1")
            with self.assertRaises(FileNotFoundError) as missing:
                h1.check_lock()
            self.assertEqual(Path(missing.exception.filename),
                             h1.ROOT / "reports/h1_protocol_lock/frozen_manifest_v1.json")
            cfg = json.loads((root / "configs/pilot_h1_v1.json").read_text())
            self.assertEqual(prep.INDEX, h1.ROOT / cfg["data"]["index"])
            self.assertEqual(prep.OUTPUT, h1.ROOT / cfg["data"]["embeddings"])
            prep.SOURCE.mkdir(parents=True)
            index = pd.DataFrame(dict(RID=-np.arange(1, 823),
                                      split=["train"]*576 + ["val"]*82 + ["test"]*164,
                                      diagnosis=["CN", "MCI", "Dementia"]*274))
            index.to_csv(prep.INDEX, index=False)
            arrays = {}
            for m, width in cfg["data"]["input_dims"].items():
                a = np.zeros((822, width))
                a[:576, 0] = [1., 5.] * 288
                a[576:, 0] = 103.
                a[576:, 1] = 1e-6
                arrays[m] = a
            np.savez(prep.INPUT, **arrays)
            with contextlib.redirect_stdout(io.StringIO()):
                prep.main()
            self.assertEqual(len(h1.get_index(cfg)), 822)
            features = h1.tensor_features(cfg, [0, 1, 576, 821], "cpu")
            for x in features.values():
                np.testing.assert_allclose(x[:, 0], [-1, 1, 50, 50])
                np.testing.assert_allclose(x[:, 1], [0, 0, 1, 1])
                self.assertTrue(torch.isfinite(x).all())
            torch.manual_seed(7)
            for name, folder in h1.FOLDERS.items():
                model = h1.make_model(name, cfg)
                checkpoint = root / "results/multiseed" / (folder + "_seed7/best_model.pt")
                checkpoint.parent.mkdir(parents=True)
                torch.save(dict(seed=7, model_state_dict=model.state_dict()), checkpoint)
                restored = h1.load_model(name, 7, cfg, "cpu")
                self.assertFalse(restored.training)
                torch.testing.assert_close(restored.state_dict(), model.state_dict())

    def test_attributions_and_ablation(self):
        signed, absolute, drops, error, delta, profile, ranks = example()
        expected = {"mri": 3., "pet": -2., "clinical": 1.}
        self.assertEqual(signed, expected)
        self.assertEqual(absolute["mri"], 7.)
        self.assertEqual(drops, expected)
        self.assertEqual(delta, 2.)
        self.assertAlmostEqual(error, 0.)
        np.testing.assert_allclose(profile, [3/6, -2/6, 1/6])
        np.testing.assert_allclose(ranks, [0.6, 0.6])
        load(EVALUATOR).smoke_test_metrics()

    def test_deletion_and_ties(self):
        deletion = load(SCRIPTS / "H3_2b_progressive_deletion.py")
        rank = load(SCRIPTS / "H3_2e_rank_audit.py").rank_score
        self.assertEqual(len(set(deletion.SUBSETS)), 8)
        effects = dict(mri=3, pet=-2, clinical=1)
        logits = {s: 2 - sum(effects[m] for m in s) for s in deletion.SUBSETS}
        self.assertEqual(deletion.deletion_scores(logits, ("pet", "mri", "clinical")),
                         (-0.5, 1.5))
        self.assertEqual(rank([0, 1, 2, 3, 4, 5], 5), 1.)
        self.assertEqual(rank([0, 1, 2, 3, 4, 5], 0), 0.)
        self.assertEqual(rank([1]*6, 2), 0.5)
        self.assertAlmostEqual(rank([0, 1, 1 + 1e-8, 3, 4, 5], 1), 0.3)
