import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / 'experiments' / 'run_bg_hue.sh'


class HueLauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / 'image pairs'
        self.out = Path(tmp.name) / 'training runs'
        mock = Path(tmp.name) / 'mock python'
        mock.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
        mock.chmod(0o700)
        self.env = {'PATH': os.environ['PATH'], 'BG_PYTHON': str(mock)}

    def launch(self, action, dataset, group, *extra, invalid=False, **env):
        result = subprocess.run(['bash', LAUNCHER, action, dataset, self.data, self.out, group, *extra],
                                env={**self.env, **env}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2 if invalid else 0, result.stderr)
        if invalid:
            self.assertFalse(result.stdout)
            return
        return [json.loads(line) for line in result.stdout.splitlines()]

    def check_options(self, cmd, **options):
        for name, value in options.items():
            flag = '--' + name.replace('_', '-')
            self.assertEqual(cmd.count(flag), 1, flag)
            self.assertEqual(cmd[cmd.index(flag) + 1], str(value), flag)

    def test_real_both_and_all_run_in_order(self):
        for selection in ('both', 'all'):
            groups = ['hue_joint', 'i2_no_obs']
            if selection == 'all':
                groups.append('i2_additive')
            cmds = self.launch('train', 'real', selection, '--hue-weight', '0.03', '--workers', '0')
            self.assertEqual(len(cmds), len(groups))
            for group, cmd in zip(groups, cmds):
                self.assertEqual(cmd[:3], ['-m', 'experiments.bg_hue', 'train'])
                self.assertNotIn('--resume', cmd)
                self.assertNotIn('--init', cmd)
                self.assertNotIn('--gt-mean', cmd)
                self.check_options(cmd, group=group, seed=1140625143, train_dir=self.data / 'Train',
                                   val_dir=self.data / 'Val', out=self.out / 'real/seed_1140625143/bg_hue' / group,
                                   epochs=1500, lr='0.0001', eval_every=10, hvi_weight=1, perceptual_weight=0.01,
                                   eval_protocol='lolv2-real', crop=0, batch_size=1, l1_weight=0, ssim_weight=0,
                                   edge_weight=0, hue_weight=0.03, workers=0)

    def test_syn_resume_and_eval_use_the_same_run(self):
        run = self.out / 'syn/seed_7/bg_hue/i2_no_obs'
        train, = self.launch('resume', 'syn', 'i2_no_obs', BG_SEED='7', BG_TRAIN='tr', BG_VAL='va')
        self.assertEqual(train[2], 'train')
        self.assertIn('--resume', train)
        self.check_options(train, group='i2_no_obs', seed=7, epochs=500, crop=0, batch_size=1,
                           train_dir='tr', val_dir='va', eval_protocol='plain', out=run)
        cmd, = self.launch('eval', 'syn', 'i2_no_obs', '--lpips', BG_SEED='7')
        self.assertEqual(cmd[2], 'eval')
        self.check_options(cmd, group='i2_no_obs', seed=7, checkpoint=run / 'best.pt',
                           val_dir=self.data / 'Test', eval_protocol='plain')
        self.assertIn('--lpips', cmd)
        self.assertNotIn('--out', cmd)
        self.assertNotIn('--resume', cmd)

    def test_v1_eval15_and_explicit_test_override(self):
        (self.data / 'eval15').mkdir(parents=True)
        train, = self.launch('train', 'v1', 'hue_joint', '--hue-weight=0.02')
        self.check_options(train, group='hue_joint', crop=256, batch_size=8, epochs=1500, eval_protocol='lolv1')
        self.assertIn('--gt-mean', train)
        self.assertIn('--hue-weight=0.02', train)
        cmd, = self.launch('eval', 'v1', 'i2_additive')
        self.check_options(cmd, val_dir=self.data / 'eval15', group='i2_additive', eval_protocol='lolv1')
        self.assertIn('--gt-mean', cmd)
        cmd, = self.launch('eval', 'v1', 'hue_joint', BG_TEST='test override')
        self.check_options(cmd, val_dir='test override')

    def test_reject_unknown_group_and_managed_overrides(self):
        self.launch('train', 'real', 'unknown', invalid=True)
        for arg in ('--grou', '--group=i2_no_obs', '--seed=1', '--resume', '--init', '--train-dir',
                    '--val-dir', '--out', '--checkpoint', '--eval-protocol=plain', '--gt-mean'):
            with self.subTest(arg=arg):
                self.launch('train', 'real', 'both', arg, invalid=True)
