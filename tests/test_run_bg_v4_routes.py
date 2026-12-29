"""Check V4 launches against the shared runner without loading a checkpoint."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / 'experiments' / 'run_bg_v4_routes.sh'


class RoutesLauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / 'image pairs'
        self.out = Path(tmp.name) / 'run root'
        mock = Path(tmp.name) / 'mock python'
        mock.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
        mock.chmod(0o700)
        self.env = {'PATH': os.environ['PATH'], 'BG_PYTHON': str(mock)}

    def launch(self, group, action, dataset, *extra, invalid=False, warning=None, **env):
        result = subprocess.run(['bash', LAUNCHER, group, action, dataset, self.data, self.out, *extra],
                                env={**self.env, **env}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2 if invalid else 0, result.stderr)
        if invalid:
            self.assertFalse(result.stdout)
            return
        if warning:
            self.assertIn(warning, result.stderr)
        cmd = json.loads(result.stdout)
        self.assertEqual(cmd[:3], ['-m', 'experiments.bg_v4_routes', 'train' if action == 'resume' else action])
        self.check(cmd, group=group, seed=env.get('BG_SEED', '1140625143'))
        return cmd

    def check(self, cmd, **expected):
        for key, value in expected.items():
            flag = '--' + key.replace('_', '-')
            self.assertEqual(cmd.count(flag), 1)
            self.assertEqual(cmd[cmd.index(flag) + 1], str(value))

    def test_real_defaults_and_separate_outputs(self):
        (self.data / 'Test').mkdir(parents=True)
        for group in ('hv', 'color', 'color_hv', 'frequency'):
            with self.subTest(group=group):
                cmd = self.launch(group, 'train', 'real', warning='No Val')
                self.check(cmd, train_dir=self.data / 'Train', epochs=1500, eval_every=1, crop=0, batch_size=1,
                           out=self.out / 'real/seed_1140625143/bg_v4_routes' / group, eval_protocol='lolv2-real',
                           lr='0.0001', l1_weight=0, ssim_weight=0, edge_weight=0, hvi_weight=1,
                           perceptual_weight='0.01')
                self.assertFalse({'--gt-mean', '--val-dir', '--resume', '--init-v4', '--init-i2-no-obs'} & set(cmd))

    def test_warm_start_and_custom_paths(self):
        for extra in [('--init-v4', 'model dir/best.pt'), ('--init-i2-no-obs=file.pt',)]:
            cmd = self.launch('hv', 'train', 'syn', '--workers', '0', *extra,
                              BG_TRAIN='train dir', BG_VAL='val dir', BG_SEED='2009891128')
            self.check(cmd, workers=0, train_dir='train dir', val_dir='val dir', crop=0, batch_size=1,
                       out=self.out / 'syn/seed_2009891128/bg_v4_routes/hv', epochs=500, eval_every=10,
                       eval_protocol='plain')
            self.assertEqual(tuple(cmd[-len(extra):]), extra)

    def test_resume_v1_validation_warning_and_eval(self):
        for name in ('our485', 'eval15'):
            (self.data / name).mkdir(parents=True)
        (self.data / 'Val').symlink_to(self.data / 'eval15', target_is_directory=True)
        run = self.out / 'v1/seed_7/bg_v4_routes/color_hv'
        cmd = self.launch('color_hv', 'resume', 'v1', BG_SEED='7', warning='validation overlaps')
        self.check(cmd, train_dir=self.data / 'our485', val_dir=self.data / 'Val', epochs=1500, eval_every=10,
                   crop=256, batch_size=8, out=run, eval_protocol='lolv1')
        self.assertIn('--gt-mean', cmd)
        self.assertIn('--resume', cmd)
        run.mkdir(parents=True)
        for name, test in [('latest.pt', ''), ('best.pt', 'test dir')]:
            (run / name).touch()
            cmd = self.launch('color_hv', 'eval', 'v1', '--lpips', BG_SEED='7', BG_TEST=test)
            self.check(cmd, val_dir=test or self.data / 'eval15', checkpoint=run / name, eval_protocol='lolv1')
            self.assertIn('--gt-mean', cmd)
            self.assertIn('--lpips', cmd)
            self.assertNotIn('--train-dir', cmd)

    def test_reject_unknown_settings_and_overrides(self):
        self.launch('own', 'train', 'real', invalid=True)
        self.launch('hv', 'run', 'real', invalid=True)
        self.launch('hv', 'train', 'bad', invalid=True)
        self.launch('hv', 'train', 'real', BG_SEED='../x', invalid=True)
        self.launch('hv', 'train', 'real', '--init-v4=x', '--init-i2-no-obs', 'y', invalid=True)
        for flag in ('--group=x', '--se', '--gt-mean', '--eval-prot', '--resume', '--init=bad.pt',
                     '--train-dir', '--val-dir', '--out', '--checkpoint'):
            self.launch('color', 'train', 'real', flag, invalid=True)
        for action in ('resume', 'eval'):
            for flag in ('--init-v4=x', '--init-i2-no-obs', '--init-i2'):
                self.launch('frequency', action, 'syn', flag, invalid=True)
