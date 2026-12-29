"""Check V4 training, warm start, resume and eval without loading the model."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / 'experiments' / 'run_bg_dual_structure.sh'


class DualStructureLauncherTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.data = Path(root.name) / 'image pairs'
        self.out = Path(root.name) / 'model runs'
        mock = Path(root.name) / 'mock python'
        mock.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
        mock.chmod(0o700)
        self.env = {'PATH': os.environ['PATH'], 'BG_PYTHON': str(mock)}

    def launch(self, action, dataset, *extra, invalid=False, warning=None, **env):
        result = subprocess.run(['bash', LAUNCHER, action, dataset, self.data, self.out, *extra],
                                env={**self.env, **env}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2 if invalid else 0, result.stderr)
        if invalid:
            self.assertFalse(result.stdout)
            return
        if warning:
            self.assertIn(warning, result.stderr)
        args = json.loads(result.stdout)
        self.assertEqual(args[:3], ['-m', 'experiments.bg_dual_structure',
                                    'train' if action == 'resume' else action])
        self.assertNotIn('--group', args)
        return args

    def check_options(self, args, **opts):
        for key, value in opts.items():
            flag = '--' + key.replace('_', '-')
            self.assertEqual(args.count(flag), 1)
            self.assertEqual(args[args.index(flag) + 1], str(value))

    def test_real_from_scratch_and_warm_start(self):
        (self.data / 'Test').mkdir(parents=True)
        cmd = self.launch('train', 'real', warning='No Val')
        self.check_options(cmd, train_dir=self.data / 'Train', seed=1140625143,
                           out=self.out / 'real/seed_1140625143/bg_dual_structure',
                           epochs=1500, lr='0.0001', eval_every=1, eval_protocol='lolv2-real',
                           crop=0, batch_size=1, l1_weight=0, ssim_weight=0, edge_weight=0,
                           hvi_weight=1, perceptual_weight='0.01')
        for flag in ('--init-i2-no-obs', '--resume', '--val-dir', '--gt-mean'):
            self.assertNotIn(flag, cmd)
        for extra in [('--init-i2-no-obs', 'from run/best.pt'), ('--init-i2-no-obs=best.pt',)]:
            args = self.launch('train', 'real', '--workers', '0', *extra, BG_VAL='held out')
            self.check_options(args, workers=0, val_dir='held out')
            self.assertEqual(tuple(args[-len(extra):]), extra)

    def test_synthetic_resume_and_eval(self):
        run = self.out / 'syn/seed_7/bg_dual_structure'
        cmd = self.launch('resume', 'syn', BG_SEED='7', BG_TRAIN='train dir', BG_VAL='val dir')
        self.check_options(cmd, seed=7, crop=0, batch_size=1, train_dir='train dir', val_dir='val dir',
                           out=run, epochs=500, eval_every=10, eval_protocol='plain')
        self.assertIn('--resume', cmd)
        run.mkdir(parents=True)
        for name in ('latest.pt', 'best.pt'):
            (run / name).touch()
            cmd = self.launch('eval', 'syn', '--lpips', BG_SEED='7', BG_TEST='test dir')
            self.check_options(cmd, seed=7, checkpoint=run / name, val_dir='test dir', eval_protocol='plain')
            self.assertIn('--lpips', cmd)
            self.assertNotIn('--train-dir', cmd)

    def test_v1_layout_and_overlapping_validation_warning(self):
        for name in ('our485', 'eval15'):
            (self.data / name).mkdir(parents=True)
        (self.data / 'Val').symlink_to(self.data / 'eval15', target_is_directory=True)
        cmd = self.launch('train', 'v1', warning='validation overlaps')
        self.check_options(cmd, crop=256, batch_size=8, epochs=1500, eval_every=10,
                           train_dir=self.data / 'our485', val_dir=self.data / 'Val', eval_protocol='lolv1')
        test = self.launch('eval', 'v1')
        self.check_options(test, val_dir=self.data / 'eval15', eval_protocol='lolv1')
        for args in (cmd, test):
            self.assertIn('--gt-mean', args)

    def test_reject_protocol_overrides_and_conflicting_initializations(self):
        for flag in ('--group=x', '--se', '--gt-mean', '--eval-prot', '--resume', '--init=other.pt',
                     '--train-dir', '--val-dir', '--out', '--checkpoint'):
            self.launch('train', 'real', flag, invalid=True)
        for action in ('resume', 'eval'):
            for flag in ('--init-i2-no-obs', '--init-i2-no-obs=x', '--init-i2'):
                self.launch(action, 'real', flag, invalid=True)
        self.launch('train', 'syn', BG_SEED='../bad', invalid=True)
        self.launch('train', 'unsupported', invalid=True)
