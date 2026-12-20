"""Scale routing must reduce to the matched operators at both endpoints."""
import json
from pathlib import Path
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from experiments.paired_heads import Probe
from experiments.scale_train import MODES
from experiments.scale_eval import model_spec, check_prior
from experiments.scale_stats import paired
from experiments.queue import jobs
from terpnet import build_model, TERPNetLoss
from terpnet.deploy import for_inference, fold_response
from terpnet.ops import grouped_insert
from terpnet.scale import route_weight, mix_inputs


class Scale(unittest.TestCase):
    def test_mix_matches_explicit_endpoints_and_gradients(self):
        for groups in (1, 2, 4, 8):
            x = torch.randn(3, 8, 9, 13, dtype=torch.double, requires_grad=True)
            r = torch.rand_like(x[:, :1], requires_grad=True)
            g = torch.tensor([0., .4, 1.], dtype=x.dtype).view(3, 1, 1, 1).requires_grad_()
            a = grouped_insert(x.chunk(groups, 1), r)
            b = grouped_insert(x.chunk(groups, 1), r, "multiply_matched")
            ref = a * (1 - g) + b * g
            y = mix_inputs(x, r, g, groups)
            torch.testing.assert_close(y, ref)
            v = torch.randn_like(y)
            for u, w in zip(torch.autograd.grad(y, (x, r, g), v),
                            torch.autograd.grad(ref, (x, r, g), v)):
                torch.testing.assert_close(u, w, rtol=1e-11, atol=1e-11)
        with self.assertRaises(ValueError):
            mix_inputs(x, r, g, 3)

    def test_area_response_is_per_image(self):
        a = torch.tensor([0., .05, .1, .2, 1.]).view(-1, 1, 1, 1)
        reverse = (1 - a).expand(-1, 1, 12, 11)
        g = route_weight(reverse)
        torch.testing.assert_close(g.flatten(), torch.tensor([0., .2, .5, .8, 1/1.01]))
        torch.testing.assert_close(g + route_weight(reverse, "scale_inverse"), torch.ones_like(g))
        torch.testing.assert_close(route_weight(reverse, "scale_fixed"), torch.full_like(g, .5))
        torch.testing.assert_close(route_weight(reverse[2:3]), g[2:3])
        with self.assertRaises(ValueError):
            route_weight(reverse, "wrong")

    def test_same_initialization_and_no_label_input(self):
        states = []
        for mode in MODES.values():
            torch.manual_seed(30)
            probe = Probe("full", rapm_mode=mode).eval()
            states.append(probe.state_dict())
            for key in states[0]:
                self.assertTrue(torch.equal(states[0][key], states[-1][key]))
        self.assertEqual(model_spec("clamped"), ("adaptive", "full", "scale_fixed"))
        self.assertEqual(model_spec("inverted"), ("adaptive", "full", "scale_inverse"))
        self.assertEqual(model_spec("fixed"), ("fixed", "full", "scale_fixed"))

    def test_supervision_and_pruning(self):
        cfg = dict(model=dict(rapm_mode="scale_adaptive", width_mult=.25, texture_width=16,
                              cg=8, tem_mid=4, ncd_mid=8, coarse_mid=8))
        net = build_model(cfg).eval()
        x = torch.randn(2, 3, 67, 73)
        y = net(x)
        mask = (torch.rand_like(y["logits"]) > .5).float()
        base = TERPNetLoss()(y, mask)["loss"]
        loss = TERPNetLoss(coarse_weight=.5)(y, mask)["loss"]
        target = F.interpolate(mask, size=y["coarse"].shape[2:], mode="area")
        torch.testing.assert_close(loss - base, .5 * F.binary_cross_entropy_with_logits(y["coarse"], target))
        loss.backward()
        self.assertTrue(torch.isfinite(net.coarse.head.weight.grad).all())
        self.assertGreater(net.coarse.head.weight.grad.abs().sum().item(), 0)
        compact = for_inference(net)
        torch.testing.assert_close(y["logits"], compact(x)["logits"])
        with self.assertRaises(ValueError):
            fold_response(net.rapm.stages[0].gsc)

    def test_queue_and_configs(self):
        variants = ["adaptive", "fixed", "insert_aux", "gate_aux"]
        planned = list(jobs(variants, [0, 1]))
        self.assertEqual(len(planned), 8)
        for arm, (name, _, edits) in zip(variants, planned):
            path = Path(__file__).resolve().parents[1] / "configs" / "scale" / f"{arm}.json"
            cfg = json.loads(path.read_text())
            self.assertEqual(name, f"scale_{arm}_s0")
            self.assertEqual(cfg["model"]["rapm_mode"], edits["model"]["rapm_mode"])
            self.assertEqual(edits["train"]["coarse_weight"], .5)

    def test_statistics(self):
        v = np.arange(8) * .001
        scores = dict(adaptive=v+.002, fixed=v, insert=v, multiply=v, full=v)
        result = paired(scores, primary=True)
        self.assertEqual(result["fixed"]["holm_p"], 6/256)
        self.assertAlmostEqual(result["auxiliary_bce"]["mean"], 0.)

    def test_legacy_guard(self):
        meta = dict(weights="w", size=224, exclusions=[], torch="t", torchvision="v",
                    device="cpu", splits={"Train": 4031})
        opts = dict(epochs=2, batch=32, lr=.001, device="cpu", torch="t")
        check_prior(dict(cache=meta, **opts), dict(features=meta, **opts))
        with self.assertRaises(ValueError):
            check_prior(dict(cache=meta, **opts), dict(features={**meta, "exclusions": ["x"]}, **opts))

    def test_external_head_keys(self):
        from tempfile import TemporaryDirectory
        from experiments.scale_external import load_external
        model = torch.nn.Linear(4, 2)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "weights.pt"
            state = model.state_dict()
            for k in ["weight", "bias"]:
                state["context_encoder._fc." + k] = torch.ones(1)
            torch.save(state, path)
            self.assertEqual(len(load_external(model, path)), 2)
            state["unknown"] = torch.ones(2)
            torch.save(state, path)
            with self.assertRaises(ValueError):
                load_external(model, path)

    def test_end_to_end_pairing(self):
        from tempfile import TemporaryDirectory
        from experiments.scale_end_to_end import collect, METRICS, NAMES
        from experiments.queue import SPLITS
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "results").mkdir()
            for name, seed, edits in jobs(NAMES.values(), [0, 1]):
                sub = root / "runs" / name
                sub.mkdir(parents=True)
                edits["train"]["paired_init"] = True
                (sub / "config.json").write_text(json.dumps(edits))
                data = {sp: {"n": 10, **{k: 0.6 for k in METRICS}} for sp in SPLITS}
                target = root / "results" / f"{name}.json"
                target.write_text(json.dumps(data))
            out = collect(root, [0, 1])
            self.assertEqual(out["splits"]["NC4K"]["S_alpha"]["paired"]["fixed"]["holm_p"], 1.)
            data["NC4K"]["n"] = 9
            target.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                collect(root, [0, 1])

    def test_post_hoc_calibration(self):
        from experiments.scale_calibration import adjust, fit_affine
        self.assertEqual(fit_affine([0, 0], [.4, .6]), (0, .5))
        self.assertEqual(fit_affine([0, 1], [1, 0]), (0, .5))
        self.assertEqual(fit_affine([0, .5], [0, 1]), (2, 0))
        with self.assertRaises(ValueError):
            fit_affine([0], [1])
        r = torch.linspace(0, 1, 64).view(4, 1, 4, 4)
        gate = route_weight(r)
        t = torch.zeros_like(r)
        _, _, same = adjust(1, 0)(None, (t, r, gate))
        torch.testing.assert_close(gate, same)
        _, _, zeros = adjust(1, -2)(None, (t, r, gate))
        torch.testing.assert_close(zeros, torch.zeros_like(gate))
