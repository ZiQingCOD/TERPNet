"""Regression tests for matched ablations and inference. Run via unittest discovery."""
import itertools
import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torch import nn

from experiments.paired_heads import Probe
from experiments.paired_stats import holm
from experiments.queue import jobs, make_cfg
from terpnet import TERPNet, Trainer, build_model, count_params, gradient_label
from terpnet.deploy import fold_response, for_inference
from terpnet.engine import make_loaders, predict_logits, load_evaluation_weights
from terpnet.ops import SplitConcat, grouped_insert, periodic_rearrange
from terpnet.splits import filter_training
from tools.multi_seed import wilcoxon_exact
from tools.profile import model_orders, summarize, synchronize, time_forward
from tools.synthetic_probe import patch_coarse

torch.set_num_threads(2)


class Operators(unittest.TestCase):
    def test_folding(self):
        for m in (1, 2, 4, 8):
            block = SplitConcat(16, m=m).double().eval()
            x = torch.randn(2, 16, 10, 12, dtype=torch.float64)
            r = torch.randn(2, 1, 5, 6, dtype=torch.float64)
            reduced = fold_response(block)
            torch.testing.assert_close(block(x, r), reduced(x, r), rtol=1e-11, atol=1e-11)
        with self.assertRaises(ValueError):
            fold_response(SplitConcat(16, mode="multiply"))

    def test_compact_eval(self):
        net = TERPNet().eval()
        slim = for_inference(net)
        self.assertEqual(net.cfg.rapm_mode, "insert")
        self.assertEqual(len(net.sem.stages), 7)
        self.assertEqual(len(slim.sem.stages), 6)
        x = torch.randn(1, 3, 79, 83)
        with torch.no_grad():
            a, b = net(x), slim(x)
        for k in ("logits", "coarse", "texture", "texture_map"):
            torch.testing.assert_close(a[k], b[k], rtol=1e-4, atol=1e-5)

    def test_equal_width_isolated_contrasts(self):
        counts = []
        for arm in ("full", "contiguous", "gate", "rapm_only", "tem_rapm", "rapm_git"):
            torch.manual_seed(8)
            net = Probe(arm)
            if arm == "full":
                reference = net.state_dict()
            if arm in ("full", "contiguous", "gate"):
                counts.append(count_params(net))
            for k, v in net.state_dict().items():
                if k in reference:
                    self.assertTrue(torch.equal(v, reference[k]), (arm, k))
        self.assertEqual(len(set(counts)), 1)
        x = torch.ones(2, 16, 3, 4)
        r = torch.full_like(x[:, :1], 0.25)
        y = grouped_insert(x.chunk(4, 1), r, "multiply_matched")
        self.assertEqual(y.shape[1], 20)
        self.assertTrue((y == 0.25).all())
        z = periodic_rearrange(x, torch.zeros_like(x), 4)
        self.assertTrue(all(g.sum() == g.numel() / 2 for g in z.chunk(4, 1)))

    def test_corruption_axes_and_replacement(self):
        class Identity(nn.Module):
            def forward(self, x, y, z):
                return x
        m = SimpleNamespace(coarse=Identity())
        x = torch.zeros(1, 1, 12, 12)
        x[..., 0, 0] = 1
        for mode in ("flat", "shift", "invert", "clean"):
            patch_coarse(m, mode)
            y = m.coarse(x, x, x)
            if mode == "shift":
                self.assertEqual(y.nonzero().tolist(), [[0, 0, 1, 1]])
            if mode == "clean":
                self.assertTrue(torch.equal(x, y))

    def test_tta_alignment(self):
        class Echo(nn.Module):
            def forward(self, image):
                return {"logits": image[:, :1]}
        x = torch.randn(2, 3, 11, 13)
        inp = torch.stack((x, x.flip(-1), x.flip(-2)), 1)
        torch.testing.assert_close(predict_logits(Echo(), inp), x[:, :1])

    def test_gradient_protocol(self):
        gt = torch.zeros(2, 1, 16, 16)
        gt[1] = 1
        self.assertEqual(float(gradient_label(gt).sum()), 0)
        gt[0, 0, 4:8, 3:9] = 1
        self.assertFalse(torch.equal(gradient_label(gt), gradient_label(gt, kernel="prewitt")))
        with self.assertRaises(TypeError):
            build_model({"model": {"git_iterleave": False}})


class Pipeline(unittest.TestCase):
    def test_queue_config(self):
        args = SimpleNamespace(data=None, backbone_weights=None, cfg=Path("experiments/config_b4.json"))
        cfg = {job: make_cfg(args, edits) for job, seed, edits in
               jobs(["main", "op", "gate", "order", "rapm", "thr"], [1])}
        self.assertEqual(cfg["op_multiply_s1"]["model"]["rapm_mode"], "multiply")
        self.assertFalse(cfg["contiguous_s1"]["model"]["git_interleave"])
        self.assertFalse(cfg["rapm_only_s1"]["model"]["use_tem"])
        self.assertEqual(cfg["thr_nograd"]["train"]["grad_weight"], 0)
        self.assertNotIn("rapm_mode", cfg["main_b4_s1"]["model"])

    def test_separate_splits_and_duplicates(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ("Imgs", "GT"):
                dest = root / "Train" / sub
                dest.mkdir(parents=True)
                for i in range(10):
                    Image.new("RGB", (64, 64), color=(i, 0, 0)).save(dest / f"{i}.png")
            cfg = {"data": {"root": tmp, "workers": 0, "size": 64}, "train": {"batch_size": 2}}
            train, val = make_loaders(cfg, seed=2, val_split=0.2)
            self.assertTrue(train.dataset.train)
            self.assertFalse(val.dataset.train)
            self.assertFalse(set(train.dataset.pairs) & set(val.dataset.pairs))
            self.assertEqual(len(val.dataset), 2)
            pairs = train.dataset.pairs
            keep, removed = filter_training(pairs + [pairs[1]], {"test": pairs[:1]})
            self.assertEqual((len(keep), len(removed)), (7, 2))

    def test_resume_ema_and_optimizer(self):
        cfg = {"model": {"width_mult": 0.25, "texture_width": 16,
                         "cg": 8, "tem_mid": 4, "ncd_mid": 8, "coarse_mid": 8},
               "train": {"epochs": 2, "ema": True}}
        with TemporaryDirectory() as folder:
            trainer = Trainer(cfg, out_dir=folder)
            data = [(torch.randn(2, 3, 64, 64), torch.rand(2, 1, 64, 64), ["a", "b"])]
            trainer.run(data, max_epochs=1)
            snapshot = torch.load(Path(folder) / "last.pth", weights_only=False)
            self.assertTrue(snapshot["opt"]["state"])
            self.assertEqual(load_evaluation_weights(trainer.model, Path(folder) / "last.pth"), ("ema", 0))
            mismatch = build_model({"model": {**cfg["model"], "git_interleave": False}})
            with self.assertRaises(ValueError):
                load_evaluation_weights(mismatch, Path(folder) / "last.pth")
            trial = Trainer(cfg, out_dir=folder)
            trial.run(data, max_epochs=2, resume=True)
            self.assertEqual(trial.sched.last_epoch, 2)
            self.assertFalse(torch.equal(trainer.ema.texture_head.weight, trial.ema.texture_head.weight))

    def test_balanced_order(self):
        block = list(model_orders(["a", "b", "c"], 3, random.Random(0), True))
        for pos in zip(*block):
            self.assertEqual(len(set(pos)), 3)
        with self.assertRaises(ValueError):
            list(model_orders(["a", "b"], 3, random.Random(0), True))

    def test_latency(self):
        with patch("torch.mps.synchronize") as sync:
            synchronize("mps")
            sync.assert_called_once()
        with patch("torch.cuda.synchronize") as sync:
            synchronize("cuda:1")
            sync.assert_called_once_with(torch.device("cuda:1"))
        self.assertEqual(summarize([1, 2, 3])["fps"], 500)
        self.assertEqual(len(time_forward(nn.Identity(), torch.ones(1), 2, 3)), 3)

    def test_signed_ranks(self):
        self.assertEqual(wilcoxon_exact([1]*8, [0]*8), 2/256)
        self.assertEqual(wilcoxon_exact([0]*4, [0]*4), 1)
        for x in itertools.permutations([1, -1, 1, 0]):
            self.assertEqual(wilcoxon_exact(x, [0]*4), 1)
        np.testing.assert_allclose(holm([0.04, 0.005, 0.01]), [0.04, 0.015, 0.02])
        with self.assertRaises(ValueError):
            wilcoxon_exact([1, 2], [1])

    def test_foreground_strata(self):
        from experiments.area_diagnostic import area_bins, effects, BINS
        bins = area_bins([0, .049, .05, .20, 1])
        np.testing.assert_array_equal(bins, [0, 0, 1, 2, 2])
        result = effects(np.array([[1, 3, 2, 3, 5], [2, 4, 3, 3, 5]]), bins)
        self.assertEqual(result[BINS[0]]["values"], [2, 3])
        self.assertEqual(result["large_minus_small"]["values"], [2, 1])
        with self.assertRaises(ValueError):
            area_bins([float("nan")])
        with self.assertRaises(ValueError):
            effects(np.ones((2, 4)), bins)
