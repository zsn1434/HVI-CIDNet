import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F

from experiments import bg, bg_quadratic as bq, hvi_quadratic as q9
from experiments.aa import thumbnail
from experiments.runner import Objective


class BGQuadraticTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.model = bq.QuadraticAgreementCIDNet()
        self.model.theta0.copy_(torch.tensor([.126, .754, .374, .232, .419, .388, .044, -.247, .007]))
        self.x = torch.rand(2, 3, 24, 32)
        self.x[:, :, 0, 0] = 0.
        self.x[:, :, 1, 0] = .5
        self.x[:, :, 2, 0] = torch.tensor([1., 1., 0.])

    def test_bg_initialization_and_all_noncoordinate_paths_preserved(self):
        torch.manual_seed(13)
        baseline = bg.AgreementCIDNet()
        expected = {k: v for k, v in baseline.state_dict().items() if not k.startswith('beta_')}
        self.assertEqual(set(self.model.state_dict()), {*expected, 'theta0'})
        for key, value in expected.items():
            torch.testing.assert_close(self.model.state_dict()[key], value, atol=0, rtol=0)
        torch.testing.assert_close(self.model.HVIT(self.x), baseline.HVIT(self.x))
        self.assertFalse(self.model.theta0.requires_grad)
        # At theta=0 and beta=0 both paths use MaxRGB and must predict the same state.
        self.model.theta0.zero_()
        zero = self.x.new_zeros(1, 1, 1, 1)
        hvi = baseline.encode_color(self.x, zero)
        stem = baseline.encode_intensity_input(self.x, hvi[:, 2:])
        with torch.no_grad():
            torch.testing.assert_close(self.model.predict_state(*self.model.input_features(self.x)),
                                       baseline.predict_state(hvi, stem, zero, self.x), rtol=0, atol=0)

    def test_coordinate_roundtrip_and_both_observations(self):
        ref = q9.QuadraticCIDNet()
        ref.theta0.copy_(self.model.theta0)
        hvi, _, theta, _ = self.model.input_features(self.x)
        self.assertGreater(float(hvi[0, 2, 2, 0]), 1.)
        torch.testing.assert_close(hvi, ref.encode(self.x))
        torch.testing.assert_close(self.model.decode_color(hvi, theta), self.x, atol=2e-6, rtol=1e-5)
        self.model.trans.gated2 = True
        self.model.trans.alpha = .8
        torch.testing.assert_close(self.model.decode_color(hvi, theta), self.x*.8, atol=2e-6, rtol=1e-5)

        phases = F.pixel_unshuffle(self.x, 2).unflatten(1, (3, 4))
        for view, (i, j) in zip(self.model.half_evidence(self.x, theta), [(0, 3), (1, 2)]):
            rgb = (phases[:, :, i] + phases[:, :, j]) * .5
            torch.testing.assert_close(view[:, :1], ref.encode(rgb)[:, 2:])
            torch.testing.assert_close(view[:, 1:], bg.coordinates(rgb, .5)[:, 1:])

    def test_preclamp_target_and_gradients(self):
        m = self.model
        gt = self.x.roll(2, dims=-1)
        args = argparse.Namespace(preclamp_i_weight=.7)
        objective = Objective(0, edge_weight=0, ssim_weight=0)
        with torch.no_grad():
            state = m.predict_state(*m.input_features(self.x))
            expected = (sum(objective(m, m(self.x), gt))
                        + .7 * F.smooth_l1_loss(state[:, 2:], m.input_features(gt)[0][:, 2:]))
        actual = bq.backward(m, self.x, thumbnail(self.x), gt, objective, args)
        torch.testing.assert_close(actual, expected)
        for module in (m.propagated, m.skip_weight[-1], m.coarse[-1], m.fine[-1]):
            grad = module.weight.grad
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(grad.abs().sum().item(), 0)

    def test_train_calibration_and_restore(self):
        parser = argparse.ArgumentParser()
        bq.options(parser)
        args = parser.parse_args(['--blind-skip', '--no-fine-head'])
        bq.configure(self.model, vars(args))
        with tempfile.TemporaryDirectory() as folder:
            args.out = Path(folder)
            args.train_dir = args.out / 'Train'
            args.val_dir = args.out / 'Val'
            paths = []
            for name, image in zip(('Low', 'Normal'), self.x):
                path = args.train_dir / name / '1.png'
                path.parent.mkdir(parents=True)
                Image.fromarray(image.permute(1, 2, 0).mul(245).byte().numpy()).save(path)
                paths.append(path)
            with contextlib.redirect_stdout(io.StringIO()):
                bq.prepare(self.model, args)
            stats = json.loads((args.out / 'calibration.json').read_text())
            self.assertEqual(stats['theta'], q9.calibrate([paths], args.ridge)['theta'])
            torch.testing.assert_close(self.model.theta0, torch.tensor(stats['theta']))
            args.val_dir = args.train_dir
            with self.assertRaises(ValueError):
                bq.prepare(self.model, args)
        restored = bq.QuadraticAgreementCIDNet()
        restored.load_state_dict(self.model.state_dict())
        bq.configure(restored, vars(args))
        self.assertTrue(restored.blind_skip)
        self.assertFalse(restored.fine_enabled)
        with torch.no_grad():
            torch.testing.assert_close(restored(self.x), self.model(self.x))


if __name__ == '__main__':
    unittest.main()
