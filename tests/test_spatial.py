"""Local routing, counterfactual controls, gradients, scoring and audit guards."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from terpnet import build_model, TERPNetLoss
from terpnet.metrics import weighted_fmeasure
from terpnet.ops import grouped_insert
from terpnet.scale import mix_inputs
from terpnet.spatial import local_gate, SPATIAL_MODES

EXTRAS = all(importlib.util.find_spec(k) for k in ("cv2", "torchvision"))


class Routing(unittest.TestCase):
    def test_map_and_controls(self):
        t = torch.randn(2, 8, 9, 12)
        r = torch.rand_like(t[:, :1])
        g = local_gate(t, r)
        self.assertTrue((g >= 0).all() and (g <= 1).all())
        torch.testing.assert_close(local_gate(t, r, "spatial_mean"), g.mean((-1, -2), keepdim=True))
        torch.testing.assert_close(local_gate(t, r, "spatial_shift"), g.roll((4, 6), (-2, -1)))
        torch.testing.assert_close(local_gate(t[:1], r[:1]), g[:1])
        for bad in ("spatial_unknown", "insert"):
            with self.assertRaises(ValueError):
                local_gate(t, r, bad)
        with self.assertRaises(ValueError):
            local_gate(t, r[:, :, :-1])

    def test_uniform_inputs_and_borders(self):
        t = torch.ones(2, 8, 5, 7)
        r = t[:, :1].clone()
        for v in (0., 1.):
            torch.testing.assert_close(local_gate(t, r*v), r)
        torch.testing.assert_close(local_gate(t, r*.5), .5*r)
        torch.testing.assert_close(local_gate(t, r*.5, "spatial_no_texture"), 0*r)
        torch.testing.assert_close(local_gate(t, r*.5, "spatial_no_uncertainty"), r)
        r[:, :, :, 3:] = 0
        w = local_gate(t, r)
        torch.testing.assert_close(w[:, :, :, 2:4], torch.full_like(w[:, :, :, 2:4], .5))
        torch.testing.assert_close(local_gate(t, r, "spatial_no_range"), torch.ones_like(r))

    def test_explicit_and_fused_gradients(self):
        t = torch.rand(2, 8, 5, 6, dtype=torch.double, requires_grad=True)
        r = torch.rand_like(t[:, :1], requires_grad=True)
        a = grouped_insert(t.chunk(4, 1), r)
        b = grouped_insert(t.chunk(4, 1), r, "multiply_matched")
        for w, ref in ((torch.zeros_like(r), a), (torch.ones_like(r), b)):
            torch.testing.assert_close(mix_inputs(t, r, w, 4), ref)
        w = local_gate(t, r)
        result, ref = mix_inputs(t, r, w, 4), (1-w)*a + w*b
        torch.testing.assert_close(result, ref)
        v = torch.randn_like(ref)
        first = torch.autograd.grad(result, (t, r), v, retain_graph=True)
        second = torch.autograd.grad(ref, (t, r), v)
        for x, y in zip(first, second):
            torch.testing.assert_close(x, y, rtol=1e-10, atol=1e-10)


@unittest.skipUnless(EXTRAS, "Install requirements-spatial.txt")
class SpatialPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_network_and_interventions(self):
        from experiments.spatial_eval import local_forward, ABLATIONS
        from experiments.spatial_strength import forward
        from experiments.spatial_train import initial_state, ROOT, ARMS
        cfg = json.loads((ROOT/"configs/spatial/resnet18.json").read_text())
        x = torch.randn(2, 3, 64, 64)
        hashes = []
        for mode in ARMS.values():
            cfg["model"]["rapm_mode"] = mode
            torch.manual_seed(15)
            net = build_model(cfg)
            hashes.append(initial_state(net)[1])
            self.assertEqual(net.n_params(), 11415951)
            if mode != "spatial":
                continue
            pred = net(x)
            target = (torch.rand_like(pred["logits"]) > .4).float()
            TERPNetLoss(coarse_weight=.5)(pred, target, net.grad_label(target))["loss"].backward()
            for p in net.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
            net.eval()
            with torch.no_grad():
                y, _ = local_forward(net, x, ABLATIONS)
                z, _ = forward(net, x)
                torch.testing.assert_close(z["intact"], y["model"].sigmoid()[:, 0])
                for m in SPATIAL_MODES:
                    net.cfg.rapm_mode = net.rapm.mode = m
                    torch.testing.assert_close(net(x)["logits"], y["model" if m == "spatial" else m])
            with self.assertRaises(ValueError):
                net.sem.initialize({})
        self.assertEqual(len(set(hashes)), 1)

    def test_matching(self):
        from experiments.spatial_strength import insertion_maps, average
        t = torch.rand(3, 5, 7, 9)
        r = torch.rand_like(t[:, :1])
        r[0] = 0.
        maps = insertion_maps(t, r)
        for a, b in (("reduced", "no_u"), ("matched_texture_off", "intact")):
            self.assertTrue(((maps[a] >= 0) & (maps[a] <= 1)).all())
            torch.testing.assert_close(average(maps[a]), average(maps[b]), atol=1e-6, rtol=0)

    def test_metrics(self):
        import cv2
        from experiments.spatial_metrics import boundary_f, contour, BAND, weighted_f
        rng = np.random.default_rng(10)
        p = rng.random((32, 40), dtype=np.float32)
        for gt in (p > .7, np.ones_like(p), np.zeros_like(p)):
            self.assertAlmostEqual(weighted_f(p, gt), weighted_fmeasure(p, gt), places=10)
        g = np.zeros_like(p)
        g[6:19, 7:21] = 1
        edge = contour(g)
        for pred, expected in ((g, 1), (np.roll(g, 2, 0), 1), (g*0, 0)):
            self.assertAlmostEqual(boundary_f(pred, edge, cv2.dilate(edge, BAND)), expected)
        self.assertEqual(boundary_f(g*0, contour(g*0), contour(g*0)), 1)

    def test_audit_rejects_modified_and_unpaired_rows(self):
        from experiments.spatial_stats import check_table, file_hash
        with TemporaryDirectory() as root:
            p = Path(root)/"a.csv"
            p.write_text("name,MAE\na,0.3\nb,0.1\n")
            rec = dict(n=2, sha256=file_hash(p), MAE=.2)
            check_table(p, ["a", "b"], rec, ["MAE"])
            with self.assertRaises(ValueError):
                check_table(p, ["b", "a"], rec, ["MAE"])
            p.write_text("name,MAE\na,0.1\nb,0.3\n")
            with self.assertRaises(ValueError):
                check_table(p, ["a", "b"], rec, ["MAE"])


if __name__ == "__main__":
    unittest.main()
