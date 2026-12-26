import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / 'experiments' / 'run_bg_anchor.sh'
GROUPS = ('relative', 'transport', 'consensus')


def option(command, flag):
    return command[command.index(flag) + 1]


class AnchorLauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.data = root / 'image pairs'
        self.out = root / 'training runs'
        mock = root / 'mock python'
        mock.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
        mock.chmod(0o700)
        self.env = {'PATH': os.environ['PATH'], 'BG_PYTHON': str(mock)}

    def launch(self, action, dataset, selection, *extra, invalid=False, **env):
        result = subprocess.run(['bash', LAUNCHER, action, dataset, self.data, self.out, selection, *extra],
                                env={**self.env, **env}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2 if invalid else 0, result.stderr)
        if invalid:
            self.assertFalse(result.stdout)
            return
        return [json.loads(line) for line in result.stdout.splitlines()]

    def test_all_runs_three_full_groups_from_scratch_with_real_defaults(self):
        cmds = self.launch('train', 'real', 'all')
        self.assertEqual([option(c, '--group') for c in cmds], list(GROUPS))
        for group, cmd in zip(GROUPS, cmds):
            self.assertEqual([cmd], self.launch('train', 'real', group))
            self.assertEqual(cmd[:3], ['-m', 'experiments.bg_anchor', 'train'])
            for flag in ('--resume', '--init', '--init-response', '--gt-mean'):
                self.assertNotIn(flag, cmd)
            for key, value in {'--seed': 1140625143, '--epochs': 1500, '--lr': 0.0001, '--eval-every': 10,
                               '--train-dir': self.data / 'Train', '--val-dir': self.data / 'Val',
                               '--out': self.out / 'real/seed_1140625143/bg_anchor' / group,
                               '--eval-protocol': 'lolv2-real', '--crop': 0, '--batch-size': 1,
                               '--l1-weight': 0, '--ssim-weight': 0, '--edge-weight': 0,
                               '--hvi-weight': 1, '--perceptual-weight': 0.01}.items():
                self.assertEqual(option(cmd, key), str(value))

    def test_warm_start_is_opt_in_for_fresh_runs_only(self):
        path = self.out.parent / 'response best.pt'
        self.launch('train', 'real', 'all', invalid=True, BG_RESPONSE=path)
        path.touch()
        extra = ['--epochs', '3', '--batch-size', '2', '--lr=0.00001']
        for cmd in self.launch('train', 'real', 'all', *extra, BG_RESPONSE=path):
            self.assertEqual(option(cmd, '--init-response'), str(path))
            self.assertEqual(cmd[-len(extra):], extra)
            self.assertNotIn('--resume', cmd)
        for action in ('resume', 'eval'):
            self.launch(action, 'real', 'all', invalid=True, BG_RESPONSE=path)

    def test_resume_and_evaluate_same_seed_directories(self):
        train = self.launch('resume', 'syn', 'all', BG_SEED='7', BG_TRAIN='train dir', BG_VAL='held out')
        test = self.launch('eval', 'syn', 'all', '--lpips', BG_SEED='7', BG_TEST='test dir')
        self.assertEqual(len(train), len(GROUPS))
        self.assertEqual(len(test), len(GROUPS))
        for group, cmd, ev in zip(GROUPS, train, test):
            run = self.out / 'syn/seed_7/bg_anchor' / group
            self.assertEqual(cmd[2], 'train')
            self.assertIn('--resume', cmd)
            for flag, value in (('--epochs', '500'), ('--train-dir', 'train dir'), ('--val-dir', 'held out'),
                                ('--crop', '0'), ('--batch-size', '1'), ('--out', str(run))):
                self.assertEqual(option(cmd, flag), value)
            self.assertEqual(ev[2], 'eval')
            self.assertIn('--lpips', ev)
            self.assertEqual(option(ev, '--checkpoint'), str(run / 'best.pt'))
            self.assertEqual(option(ev, '--val-dir'), 'test dir')
            for flag in ('--resume', '--train-dir', '--out'):
                self.assertNotIn(flag, ev)
            for c in (cmd, ev):
                self.assertEqual(option(c, '--eval-protocol'), 'plain')
                self.assertEqual(option(c, '--seed'), '7')
                self.assertEqual(option(c, '--group'), group)
                self.assertNotIn('--gt-mean', c)
                self.assertNotIn('--init-response', c)

    def test_v1_protocol_and_eval15(self):
        train, = self.launch('train', 'v1', 'relative')
        self.assertEqual(option(train, '--crop'), '256')
        self.assertEqual(option(train, '--batch-size'), '8')
        self.assertEqual(option(train, '--epochs'), '1500')
        (self.data / 'eval15').mkdir(parents=True)
        ev, = self.launch('eval', 'v1', 'relative')
        self.assertEqual(option(ev, '--val-dir'), str(self.data / 'eval15'))
        other, = self.launch('eval', 'v1', 'relative', BG_TEST='fixed')
        self.assertEqual(option(other, '--val-dir'), 'fixed')
        for cmd in (train, ev, other):
            self.assertEqual(option(cmd, '--eval-protocol'), 'lolv1')
            self.assertIn('--gt-mean', cmd)

    def test_reject_invalid_selections_and_managed_overrides(self):
        self.launch('train', 'real', 'unknown', invalid=True)
        self.launch('eval', 'unknown', 'all', invalid=True)
        self.launch('unknown', 'real', 'all', invalid=True)
        self.launch('eval', 'real', 'all', invalid=True, BG_SEED='../bad')
        for arg in ('--group', '--group=transport', '--grou=relative', '--seed=3', '--se', '--resume',
                    '--init', '--init-response=x', '--init-r', '--checkpoint=x', '--train-dir', '--val-dir',
                    '--out', '--eval-prot', '--gt-mean'):
            with self.subTest(arg=arg):
                self.launch('train', 'real', 'all', arg, invalid=True)
