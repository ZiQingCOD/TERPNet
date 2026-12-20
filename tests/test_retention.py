"""Tests for learned texture recovery, same-input invariants and control arms."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from terpnet.retention import RetentionStream, redistribute, avg, mix_texture
from terpnet.ops import grouped_insert


class Constraints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_moments_and_bounds(self):
        torch.manual_seed(5)
        p = torch.rand(7, 1, 19, 25, dtype=torch.double)
        p[:3] = torch.tensor([0., .3, 1.]).view(-1, 1, 1, 1)
        h = torch.rand_like(p)*30
        h[3] = 0
        h[4] = 2
        s = torch.linspace(0., 1., len(p), dtype=p.dtype).view(-1, 1, 1, 1)
        q = torch.rand_like(p, requires_grad=True)
        a = redistribute(q, p, h, s)
        self.assertTrue((a >= 0).all() and (a <= 1).all())
        self.assertGreater(a[5].std().item(), .005)
        for w in (1, p, p*h):
            self.assertLess(avg((a-s)*w).abs().max().item(), 1e-10)
        torch.testing.assert_close(redistribute(q[:1], p[:1], h[:1], s[:1]), a[:1])
        (a*q).mean().backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        self.assertGreater(q.grad.abs().sum(), 0)

    def test_endpoints(self):
        x = torch.randn(2, 16, 7, 8)
        r = torch.rand_like(x[:, :1])
        for a, mode in ((0., "multiply_matched"), (1., "insert")):
            coefficient = torch.full_like(avg(r), a)
            expected = grouped_insert(x.chunk(4, 1), r, mode)
            torch.testing.assert_close(mix_texture(x, r, coefficient, coefficient, 4), expected)

    def test_stage_specific_absolute_mass(self):
        t = torch.randn(2, 16, 12, 12)
        z = torch.randn(2, 1, 3, 3)
        mod = RetentionStream(16, 4, 3, "retention")
        with self.assertRaises(ValueError):
            mod(t, z, "shift")
        mod.eval()
        for case in (None, "uniform", "shift", "fixed", "multiply"):
            obs = []
            out = mod(t, z, case, obs)
            self.assertTrue(torch.isfinite(out[0]).all())
            self.assertEqual(len(obs), 3)
            for p, h, s, a in obs:
                g = 1-p+p*a
                target = 1-p+p*s
                torch.testing.assert_close(avg(g*h), avg(target*h), atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(avg(g), avg(target), atol=1e-6, rtol=1e-6)
        mod.train()
        y = mod(t, z)[0]
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(mod.controller.grad).all())
        self.assertGreater(mod.controller.grad.abs().sum(), 0)

    def test_gradient_projection(self):
        p, h, q, s = [torch.rand((1, 1, 4, 5), dtype=torch.double, requires_grad=True)
                      for _ in range(4)]
        self.assertTrue(torch.autograd.gradcheck(redistribute, (q, p, h, s[:, :, :1, :1])))


@unittest.skipUnless(importlib.util.find_spec("torchvision"), "torchvision required")
class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_identical_starts(self):
        from torchvision.models import resnet18
        from experiments.retention_train import build, initial_state, common_hash, ARMS, read, CONFIG
        state = resnet18(weights=None).state_dict()
        params, hashes = {}, {}
        for arm in ARMS:
            net, cfg = build(read(CONFIG), 20, arm, state)
            params[arm] = net.n_params()
            hashes[arm] = common_hash(initial_state(net)[0])
            self.assertEqual(net.eval()(torch.rand(2, 3, 64, 64))["logits"].shape, (2, 1, 64, 64))
        self.assertEqual(len({hashes[k] for k in ARMS if k != "multiply"}), 1)
        self.assertEqual(params["local"], params["uniform"])
        self.assertEqual(params["local"]-params["matched"], 4)
        self.assertLess(params["multiply"], params["matched"])

    def test_development_split(self):
        from experiments.retention_train import split
        names = [str(i) for i in range(4031)]
        t, v = split(names, 383)
        self.assertEqual(len(t), 3648)
        self.assertEqual(len(v), 383)
        self.assertFalse(set(t)&set(v))
        self.assertEqual(set(v), {4030-i for i in split(names[::-1], 383)[1]})

    def test_resume_matches_uninterrupted(self):
        from experiments.retention_train import CONFIG, fit, read, load_state
        from torchvision.models import resnet18
        cfg = read(CONFIG)
        cfg["train"].update(epochs=3, batch_size=2)
        cfg["study"]["checkpoints"] = [1, 3]
        cfg["data"]["size"] = 64
        state = resnet18(weights=None).state_dict()
        rng = np.random.default_rng(4)
        data = rng.integers(0, 256, (6, 64, 64, 3), dtype=np.uint8), rng.integers(0, 2, (6, 64, 64), dtype=np.uint8)
        args = (cfg, "local", 20, state, data, np.arange(4), np.arange(4, 6), "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a", Path(tmp)/"b"
            fit(*args, a, "smoke")
            fit(*args, b, "smoke", stop=1)
            fit(*args, b, "smoke")
            first, second = [load_state(path/"epoch_03.pth")["model"] for path in (a, b)]
            for k, v in first.items():
                torch.testing.assert_close(v, second[k], atol=0, rtol=0)
            self.assertGreater(read(b/"train.json")["controller_delta"], 0)
