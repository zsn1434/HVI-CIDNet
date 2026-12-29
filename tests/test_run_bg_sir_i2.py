"""Inspect launch arguments without importing PyTorch or loading image pairs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / 'experiments' / 'run_bg_sir_i2.sh'


def option(cmd, flag):
    return cmd[cmd.index(flag) + 1]


class SirI2LauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / 'image pairs'
        self.out = Path(tmp.name) / 'training runs'
        mock = Path(tmp.name) / 'mock python'
        mock.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
        mock.chmod(0o700)
        self.env = {'PATH': os.environ['PATH'], 'BG_PYTHON': str(mock)}

    def launch(self, action, dataset, *extra, invalid=False, warning=False, **env):
        cmd = ['bash', LAUNCHER, action, dataset, self.data, self.out, *extra]
        result = subprocess.run(cmd, env={**self.env, **env}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2 if invalid else 0, result.stderr)
        self.assertEqual('validation overlaps' in result.stderr, warning)
        if invalid:
            self.assertFalse(result.stdout)
            return
        args = json.loads(result.stdout)
        self.assertEqual(args[:3], ['-m', 'experiments.bg_sir_i2', 'train' if action == 'resume' else action])
        self.assertNotIn('--group', args)
        return args

    def test_real_training_does_not_select_on_test(self):
        (self.data / 'Test').mkdir(parents=True)
        args = self.launch('train', 'real', '--workers', '0', '--device=cpu')
        self.assertEqual(args[-3:], ['--workers', '0', '--device=cpu'])
        for flag in ('--resume', '--init', '--gt-mean', '--val-dir', '--checkpoint'):
            self.assertNotIn(flag, args)
        run = self.out / 'real/seed_1140625143/bg_sir_i2'
        for flag, value in {'--seed': 1140625143, '--epochs': 1500, '--lr': 0.0001, '--eval-every': 1,
                            '--train-dir': self.data / 'Train', '--out': run,
                            '--eval-protocol': 'lolv2-real', '--crop': 0, '--batch-size': 1,
                            '--l1-weight': 0, '--ssim-weight': 0, '--edge-weight': 0,
                            '--hvi-weight': 1, '--perceptual-weight': 0.01}.items():
            self.assertEqual(option(args, flag), str(value))
        test = self.launch('eval', 'real')
        self.assertEqual(option(test, '--val-dir'), str(self.data / 'Test'))
        self.assertEqual(option(test, '--eval-protocol'), 'lolv2-real')

    def test_synthetic_resume_and_eval_checkpoint(self):
        run = self.out / 'syn/seed_7/bg_sir_i2'
        train = self.launch('resume', 'syn', BG_SEED='7', BG_TRAIN='train dir', BG_VAL='held out')
        self.assertIn('--resume', train)
        for flag, value in (('--epochs', '500'), ('--train-dir', 'train dir'), ('--val-dir', 'held out'),
                            ('--crop', '0'), ('--batch-size', '1'), ('--out', str(run)), ('--eval-every', '10')):
            self.assertEqual(option(train, flag), value)
        run.mkdir(parents=True)
        for checkpoint in ('latest.pt', 'best.pt'):
            (run / checkpoint).touch()
            ev = self.launch('eval', 'syn', '--lpips', BG_SEED='7', BG_TEST='test dir')
            self.assertIn('--lpips', ev)
            self.assertEqual(option(ev, '--checkpoint'), str(run / checkpoint))
            self.assertEqual(option(ev, '--val-dir'), 'test dir')
            for flag in ('--resume', '--train-dir', '--out', '--epochs'):
                self.assertNotIn(flag, ev)
            for args in (train, ev):
                self.assertEqual(option(args, '--eval-protocol'), 'plain')
                self.assertEqual(option(args, '--seed'), '7')
                self.assertNotIn('--gt-mean', args)

    def test_v1_split_defaults_and_environment_overrides(self):
        for split in ('our485', 'eval15', 'Val'):
            (self.data / split).mkdir(parents=True)
        train = self.launch('train', 'v1')
        self.assertEqual(option(train, '--crop'), '256')
        self.assertEqual(option(train, '--batch-size'), '8')
        self.assertEqual(option(train, '--epochs'), '1500')
        self.assertEqual(option(train, '--eval-every'), '10')
        self.assertEqual(option(train, '--train-dir'), str(self.data / 'our485'))
        self.assertEqual(option(train, '--val-dir'), str(self.data / 'Val'))
        test = self.launch('eval', 'v1')
        self.assertEqual(option(test, '--val-dir'), str(self.data / 'eval15'))
        other = self.launch('train', 'v1', BG_TRAIN='custom train', BG_VAL='custom val')
        self.assertEqual(option(other, '--train-dir'), 'custom train')
        self.assertEqual(option(other, '--val-dir'), 'custom val')
        check = self.launch('eval', 'v1', BG_TEST='custom test')
        self.assertEqual(option(check, '--val-dir'), 'custom test')
        for cmd in (train, test, other, check):
            self.assertEqual(option(cmd, '--eval-protocol'), 'lolv1')
            self.assertIn('--gt-mean', cmd)

    def test_validation_overlap_warning(self):
        (self.data / 'Test').mkdir(parents=True)
        (self.data / 'Val').symlink_to(self.data / 'Test', target_is_directory=True)
        self.launch('train', 'real', warning=True)
        self.launch('resume', 'real', BG_VAL='same', BG_TRAIN='same', warning=True)

    def test_invalid_actions_seeds_and_managed_options(self):
        self.launch('eval', 'unknown', invalid=True)
        self.launch('unknown', 'real', invalid=True)
        for seed in ('../bad', '-1', '3.5'):
            self.launch('eval', 'real', invalid=True, BG_SEED=seed)
        for flag in ('--group=x', '--seed=3', '--se', '--resume', '--init', '--checkpoint=x',
                     '--train-dir', '--val-dir', '--out', '--eval-prot', '--gt-mean'):
            with self.subTest(flag=flag):
                self.launch('train', 'real', flag, invalid=True)
