"""Exercise the real Bash launcher using a recording executable instead of training."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / 'experiments' / 'run_bg_hue_reconstruction.sh'
GROUPS = ['multiscale_exposure', 'frequency_chroma', 'bilateral_mapping', 'progressive_decoder',
          'exposure_chroma']


class HueReconstructionLauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / 'image pairs'
        self.out = Path(tmp.name) / 'training runs'
        mock = Path(tmp.name) / 'mock python'
        mock.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv))\n')
        mock.chmod(0o700)
        self.env = {'PATH': os.environ['PATH'], 'BG_PYTHON': str(mock)}

    def launch(self, action, dataset, group, *extra, invalid=False, warning=None, **env):
        result = subprocess.run(['bash', LAUNCHER, action, dataset, self.data, self.out, group, *extra],
                                env={**self.env, **env}, text=True, capture_output=True)
        self.assertEqual(result.returncode, 2 if invalid else 0, result.stderr)
        if invalid:
            self.assertFalse(result.stdout)
            return
        if warning:
            self.assertIn(warning, result.stderr)
        parse = shlex.split if env.get('DRY_RUN') == '1' else json.loads
        commands = [parse(line) for line in result.stdout.splitlines()]
        for cmd in commands:
            self.assertEqual(cmd[:4], [self.env['BG_PYTHON'], '-m', 'experiments.bg_hue_reconstruction',
                                       'eval' if action == 'eval' else 'train'])
            self.check(cmd, seed=env.get('BG_SEED', '1140625143'))
        return commands

    def check(self, cmd, **expected):
        for name, value in expected.items():
            flag = '--' + name.replace('_', '-')
            self.assertEqual(cmd.count(flag), 1, cmd)
            self.assertEqual(cmd[cmd.index(flag) + 1], str(value))

    def test_serial_matches_individual_dry_runs_and_real_defaults(self):
        cmds = self.launch('train', 'real', 'all', '--lpips', warning='No Val')
        self.assertEqual(len(cmds), len(GROUPS))
        for cmd, group in zip(cmds, GROUPS):
            self.assertEqual([cmd], self.launch('train', 'real', group, '--lpips', DRY_RUN='1'))
            self.check(cmd, group=group, train_dir=self.data / 'Train', epochs=1500, eval_every=1,
                       crop=0, batch_size=1, eval_protocol='lolv2-real', lr='0.0001',
                       l1_weight=0, ssim_weight=0, edge_weight=0, hvi_weight=1, perceptual_weight='0.01',
                       out=self.out / 'real/seed_1140625143/bg_hue_reconstruction' / group)
            self.assertIn('--lpips', cmd)
            self.assertFalse({'--resume', '--init', '--init-i2-hue', '--gt-mean', '--val-dir'} & set(cmd))
        self.assertFalse(self.out.exists())

    def test_resume_all_reuses_latest_and_initializes_new_groups_only(self):
        root = self.out / 'syn/seed_2009891128/bg_hue_reconstruction'
        (root / GROUPS[0]).mkdir(parents=True)
        (root / GROUPS[0] / 'latest.pt').touch()
        cmds = self.launch('resume', 'syn', 'all', '--workers', '0', '--init-i2-hue=base dir/best.pt',
                           BG_SEED='2009891128', BG_TRAIN='custom train', BG_VAL='custom val')
        self.assertIn('--resume', cmds[0])
        self.assertNotIn('--init-i2-hue', cmds[0])
        for group, cmd in zip(GROUPS, cmds):
            self.check(cmd, crop=0, batch_size=1, epochs=500, eval_every=10, eval_protocol='plain',
                       group=group, out=root / group, workers=0, train_dir='custom train', val_dir='custom val')
            if group != GROUPS[0]:
                self.check(cmd, init_i2_hue='base dir/best.pt')
                self.assertNotIn('--resume', cmd)
        cmd, = self.launch('train', 'syn', GROUPS[1], '--init', 'CIDNet.pt')
        self.check(cmd, init='CIDNet.pt')

    def test_v1_splits_alias_and_evaluation_checkpoint_preference(self):
        for split in ('our485', 'eval15'):
            (self.data / split).mkdir(parents=True)
        (self.data / 'Val').symlink_to(self.data / 'eval15', target_is_directory=True)
        run = self.out / 'v1/seed_1140625143/bg_hue_reconstruction/exposure_chroma'
        cmd, = self.launch('resume', 'lolv1', 'exposure_chroma', warning='validation overlaps')
        self.check(cmd, train_dir=self.data / 'our485', val_dir=self.data / 'Val', epochs=1500,
                   eval_every=10, crop=256, batch_size=8, out=run, eval_protocol='lolv1')
        self.assertIn('--resume', cmd)
        self.assertIn('--gt-mean', cmd)
        run.mkdir(parents=True)
        for name, test in [('latest.pt', ''), ('best.pt', 'custom test')]:
            (run / name).touch()
            ev, = self.launch('eval', 'v1', 'exposure_chroma', '--lpips', BG_TEST=test)
            self.check(ev, val_dir=test or self.data / 'eval15', checkpoint=run / name, eval_protocol='lolv1')
            self.assertIn('--gt-mean', ev)
            self.assertIn('--lpips', ev)
            self.assertFalse({'--resume', '--out', '--train-dir'} & set(ev))

    def test_invalid_selection_or_identity_override_fails_before_first_job(self):
        for group in ('hue', 'multiscale_exposure frequency_chroma', 'all/..', '*'):
            self.launch('train', 'real', group, invalid=True)
        self.launch('fit', 'real', 'all', invalid=True)
        self.launch('train', 'x', 'all', invalid=True)
        self.launch('train', 'real', 'all', BG_SEED='../bad', invalid=True)
        self.launch('train', 'real', 'all', DRY_RUN='typo', invalid=True)
        for flag in ('--group=x', '--se', '--gt-mean', '--eval-prot', '--resume', '--train-dir',
                     '--val-dir', '--out', '--checkpoint', '--init-i2-hue', '--init='):
            self.launch('train', 'real', 'all', flag, invalid=True)
        self.launch('train', 'syn', 'all', '--init=x', '--init-i2-hue=y', invalid=True)
        self.launch('eval', 'syn', 'all', '--init=x', invalid=True)
        self.launch('resume', 'syn', 'frequency_chroma', '--init-i2-hue=x', invalid=True)
