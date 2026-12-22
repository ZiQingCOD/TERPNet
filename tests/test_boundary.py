"""Operator invariants and intervention checks without external weights."""
import unittest

import torch

from terpnet.boundary import ARMS, INTERVENTIONS, band, build, correction, high_pass
from experiments.boundary_train import CONFIG, common_hash, criterion, initial_state, read


class BoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_band(self):
        mask = torch.zeros(1, 1, 9, 9)
        for v in [mask, 1-mask]:
            self.assertEqual(band(v).sum().item(), 0)
            self.assertEqual(high_pass(v).abs().sum().item(), 0)
        mask[..., 4:] = 1
        expected = torch.zeros_like(mask)
        expected[..., 2:6] = 1
        torch.testing.assert_close(band(mask), expected)
        torch.testing.assert_close(band(1-mask), expected)

    def test_matched_interventions(self):
        torch.manual_seed(17)
        e = torch.rand(5, 1, 21, 35, dtype=torch.double)
        u = torch.randn_like(e).tanh()
        u[0] = 0
        e[1] = 0
        e[2] = 1
        s = torch.linspace(.1, 4, len(e)).view(-1, 1, 1, 1).double()
        normal = correction(e, u, s, "boundary")
        torch.testing.assert_close(normal, e*u*s)
        torch.testing.assert_close(correction(e, u, s, "fixed"), 2*e*u)
        for mode in ("uniform", "shift"):
            delta = correction(e, u, s, mode)
            self.assertTrue((delta*u >= 0).all())
            torch.testing.assert_close(delta.abs().mean((2, 3)), normal.abs().mean((2, 3)))
            torch.testing.assert_close(delta[-1:], correction(e[-1:], u[-1:], s[-1:], mode))
            self.assertGreater((normal-delta).abs().max(), .01)

    def test_gradients(self):
        e = torch.rand(2, 1, 4, 5, dtype=torch.double, requires_grad=True)
        d = torch.randn_like(e, requires_grad=True)
        a = torch.rand(2, 1, 1, 1, dtype=torch.double, requires_grad=True)
        for key in ["uniform", "boundary"]:
            self.assertTrue(torch.autograd.gradcheck(lambda *x: correction(*x, key), (e,d,a)))

    def test_shared_initialization_and_training(self):
        full, common, partial = set(), set(), set()
        x = torch.randn(2, 3, 64, 64)
        y = (torch.rand(2, 1, 64, 64) > .8).float()
        for arm in ARMS:
            torch.manual_seed(5)
            net = build(read(CONFIG), arm)
            initial, h = initial_state(net)
            common.add(common_hash(initial))
            if arm != "prior":
                partial.add(common_hash(initial, True))
            if arm in ("boundary", "uniform", "unsupervised"):
                full.add(h)
            with self.assertRaises(ValueError):
                net(x, ("shift",))
            out = net(x)
            loss = criterion(out, y, net.grad_label(y), arm, .3)
            self.assertEqual(loss[3].item() > 0, arm in ("boundary", "uniform", "auxiliary"))
            loss[-1].backward()
            self.assertTrue(all(q.grad is not None and torch.isfinite(q.grad).all() for q in net.parameters()))
        self.assertEqual([len(common),len(partial),len(full)], [1,1,1])

    def test_inference(self):
        net = build(read(CONFIG), "boundary").eval()
        x = torch.randn(2, 3, 64, 96)
        with torch.inference_mode():
            plain, z = net(x), net(x, INTERVENTIONS)
            torch.testing.assert_close(plain["logits"], z["logits"])
            torch.testing.assert_close(z["off"], z["base"])
            torch.testing.assert_close(z["fixed"], z["logits"])
            self.assertEqual(z["edge_logits"].shape, (2,1,64,96))
            self.assertTrue(((z["strength"] > 0) & (z["strength"] < 4)).all())
            with self.assertRaises(ValueError):
                net(x[:, :, :-1])


class ScoringTests(unittest.TestCase):
    def test_threshold_and_tolerance(self):
        import numpy as np
        from experiments.boundary_eval import score_batch
        y = np.zeros((1,64,64),np.uint8)
        y[0,30,30] = 1
        x = np.zeros_like(y,dtype=float)
        x[0,30,32] = .5
        row = score_batch(["a"],y,{"model":x})["model"][0]
        self.assertAlmostEqual(row[4],1.)
        self.assertAlmostEqual(row[5],0.)
        self.assertAlmostEqual(row[6],1.)

    def test_macro_weight_and_sign(self):
        from experiments.boundary_stats import analyze, TESTS, SCORES
        cfg = read(CONFIG)
        rows = []
        for s in cfg["study"]["seeds"]:
            for e in cfg["study"]["checkpoints"]:
                for sp in TESTS if e==30 else ("NC4K",):
                    for arm in ARMS:
                        modes = ("model", *INTERVENTIONS) if e==30 and arm=="boundary" else ("model",)
                        for m in modes:
                            x = .4 + (.2 if arm=="boundary" and sp=="CAMO" else 0) - (.1 if m=="off" else 0)
                            rows.append(dict(seed=s, arm=arm, epoch=e, split=sp, mode=m,
                                             **dict.fromkeys(SCORES,x)))
        z = analyze(rows,cfg)["milestones"]["30"]["Macro"]["boundary_F"]
        self.assertAlmostEqual(z["boundary_minus"]["uniform"]["mean"],.05)
        self.assertAlmostEqual(z["boundary_minus"]["uniform"]["wilcoxon_p"],.03125)
        self.assertAlmostEqual(z["interventions"]["off"]["mean"],-.1)


class PolarityTests(unittest.TestCase):
    def test_error_transitions(self):
        import numpy as np
        from experiments.boundary_direction import classify
        gt = np.array([[1,0],[1,0]], np.uint8)
        a = np.array([[.1,.4],[.8,.9]])
        result = classify("case",gt,a,1-a)
        for k in ("fixed_fn", "fixed_fp", "new_fn", "new_fp"):
            self.assertEqual(result[k],1)
