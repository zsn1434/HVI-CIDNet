import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / 'experiments' / 'run_bg_unified.sh'


class UnifiedLauncherTest(unittest.TestCase):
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

    def test_main_and_all_are_paired_runs(self):
        for selection in ('main', 'all'):
            groups = ['i2_only', 'max_corrected', 'unified']
            if selection == 'all':
                groups += ['max_only', 'i2_additive']
            cmds = self.launch('train', 'real', selection, '--workers', '0')
            self.assertEqual([cmd[cmd.index('--group') + 1] for cmd in cmds], groups)
            for group, cmd in zip(groups, cmds):
                self.assertEqual(cmd[:3], ['-m', 'experiments.bg_unified', 'train'])
                self.assertNotIn('--resume', cmd)
                self.assertNotIn('--init', cmd)
                self.assertEqual(cmd[-2:], ['--workers', '0'])
                for flag, value in (('--seed', '1140625143'), ('--epochs', '1500'), ('--lr', '0.0001'),
                                    ('--eval-protocol', 'lolv2-real'), ('--crop', '0'), ('--batch-size', '1'),
                                    ('--l1-weight', '0'), ('--edge-weight', '0'), ('--ssim-weight', '0'),
                                    ('--out', str(self.out / 'real/seed_1140625143' / group))):
                    self.assertEqual(cmd[cmd.index(flag) + 1], value)

    def test_resume_and_eval_match_the_selected_group(self):
        run = self.out / 'syn/seed_7/max_corrected'
        train, = self.launch('resume', 'syn', 'max_corrected', BG_SEED='7', BG_TRAIN='tr', BG_VAL='va')
        self.assertEqual(train[2], 'train')
        self.assertIn('--resume', train)
        for flag, value in (('--epochs', '500'), ('--train-dir', 'tr'), ('--val-dir', 'va'),
                            ('--eval-protocol', 'plain'), ('--out', str(run))):
            self.assertEqual(train[train.index(flag) + 1], value)
        cmd, = self.launch('eval', 'syn', 'max_corrected', '--lpips', BG_SEED='7', BG_TEST='te')
        self.assertEqual(cmd[2], 'eval')
        self.assertEqual(cmd[cmd.index('--group') + 1], 'max_corrected')
        self.assertIn(str(run / 'best.pt'), cmd)
        self.assertIn('te', cmd)
        self.assertIn('--lpips', cmd)
        self.assertNotIn('--out', cmd)

    def test_lolv1_protocol_and_extra_flags(self):
        (self.data / 'eval15').mkdir(parents=True)
        train, = self.launch('train', 'v1', 'unified', '--epochs', '2', '--device=cpu')
        self.assertEqual(train[-3:], ['--epochs', '2', '--device=cpu'])
        self.assertEqual(train[train.index('--crop') + 1], '256')
        self.assertEqual(train[train.index('--batch-size') + 1], '8')
        cmd, = self.launch('eval', 'v1', 'unified')
        self.assertIn(str(self.data / 'eval15'), cmd)
        self.assertIn('lolv1', cmd)
        self.assertIn('--gt-mean', cmd)

    def test_reject_unknown_group_and_managed_overrides(self):
        self.launch('train', 'real', 'unknown', invalid=True)
        for arg in ('--grou', '--group=max_only', '--seed=1', '--resume', '--val-dir', '--out', '--checkpoint'):
            with self.subTest(arg=arg):
                self.launch('train', 'real', 'main', arg, invalid=True)
