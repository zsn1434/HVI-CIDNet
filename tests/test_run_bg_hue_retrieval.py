import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / 'experiments' / 'run_bg_hue_retrieval.sh'
GROUPS = ('retrieve', 'shared', 'decoder')


def option(cmd, flag):
    return cmd[cmd.index(flag) + 1]


class HueRetrievalLauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / 'image pairs'
        self.out = Path(tmp.name) / 'training runs'
        mock = Path(tmp.name) / 'mock python'
        mock.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
        mock.chmod(0o700)
        self.env = {'PATH': os.environ['PATH'], 'BG_PYTHON': str(mock)}

    def launch(self, action, dataset, selection, *extra, invalid=False, warning=False, **env):
        cmd = ['bash', LAUNCHER, action, dataset, self.data, self.out, selection, *extra]
        result = subprocess.run(cmd, env={**self.env, **env}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2 if invalid else 0, result.stderr)
        self.assertEqual('validation overlaps' in result.stderr, warning)
        if invalid:
            self.assertFalse(result.stdout)
            return
        return [json.loads(line) for line in result.stdout.splitlines()]

    def test_all_matches_individual_real_runs_without_validation(self):
        (self.data / 'Test').mkdir(parents=True)
        extra = ('--workers', '0', '--device=cpu')
        cmds = self.launch('train', 'real', 'all', *extra)
        self.assertEqual(tuple(option(cmd, '--group') for cmd in cmds), GROUPS)
        for cmd, group in zip(cmds, GROUPS):
            self.assertEqual([cmd], self.launch('train', 'real', group, *extra))
            self.assertEqual(cmd[:3], ['-m', 'experiments.bg_hue_retrieval', 'train'])
            self.assertEqual(cmd[-3:], list(extra))
            for flag in ('--resume', '--init', '--gt-mean', '--val-dir', '--checkpoint'):
                self.assertNotIn(flag, cmd)
            run = self.out / 'real/seed_1140625143/bg_hue_retrieval' / group
            for flag, value in {'--seed': 1140625143, '--epochs': 1500, '--lr': 0.0001, '--eval-every': 1,
                                '--train-dir': self.data / 'Train', '--out': run,
                                '--eval-protocol': 'lolv2-real', '--crop': 0, '--batch-size': 1,
                                '--l1-weight': 0, '--ssim-weight': 0, '--edge-weight': 0,
                                '--hvi-weight': 1, '--perceptual-weight': 0.01}.items():
                self.assertEqual(option(cmd, flag), str(value))

    def test_synthetic_resume_and_eval_prefer_best_per_group(self):
        train = self.launch('resume', 'syn', 'all', BG_SEED='7', BG_TRAIN='train dir', BG_VAL='held out')
        self.assertEqual(tuple(option(cmd, '--group') for cmd in train), GROUPS)
        root = self.out / 'syn/seed_7/bg_hue_retrieval'
        for group, cmd in zip(GROUPS, train):
            run = root / group
            self.assertEqual(cmd[2], 'train')
            self.assertIn('--resume', cmd)
            for flag, value in (('--epochs', '500'), ('--train-dir', 'train dir'), ('--val-dir', 'held out'),
                                ('--crop', '0'), ('--batch-size', '1'), ('--out', str(run)), ('--eval-every', '10')):
                self.assertEqual(option(cmd, flag), value)
            run.mkdir(parents=True)
            (run / 'latest.pt').touch()
        (root / 'shared/best.pt').touch()
        test = self.launch('eval', 'syn', 'all', '--lpips', BG_SEED='7', BG_TEST='test dir')
        self.assertEqual(len(train), len(test))
        for group, cmd, ev in zip(GROUPS, train, test):
            self.assertEqual(ev[:3], ['-m', 'experiments.bg_hue_retrieval', 'eval'])
            self.assertIn('--lpips', ev)
            checkpoint = 'best.pt' if group == 'shared' else 'latest.pt'
            self.assertEqual(option(ev, '--checkpoint'), str(root / group / checkpoint))
            self.assertEqual(option(ev, '--val-dir'), 'test dir')
            for flag in ('--resume', '--train-dir', '--out', '--epochs'):
                self.assertNotIn(flag, ev)
            for args in (cmd, ev):
                self.assertEqual(option(args, '--eval-protocol'), 'plain')
                self.assertEqual(option(args, '--seed'), '7')
                self.assertEqual(option(args, '--group'), group)
                self.assertNotIn('--gt-mean', args)

    def test_v1_split_defaults_and_environment_overrides(self):
        train, = self.launch('train', 'v1', 'decoder')
        test, = self.launch('eval', 'v1', 'decoder')
        self.assertEqual(option(train, '--train-dir'), str(self.data / 'Train'))
        self.assertEqual(option(test, '--val-dir'), str(self.data / 'Test'))
        for split in ('our485', 'eval15'):
            (self.data / split).mkdir(parents=True)
        resume, = self.launch('resume', 'v1', 'decoder')
        self.assertNotIn('--val-dir', resume)
        (self.data / 'Val').mkdir()
        train, = self.launch('train', 'v1', 'decoder')
        self.assertEqual(option(train, '--crop'), '256')
        self.assertEqual(option(train, '--batch-size'), '8')
        self.assertEqual(option(train, '--epochs'), '1500')
        self.assertEqual(option(train, '--eval-every'), '10')
        self.assertEqual(option(train, '--train-dir'), str(self.data / 'our485'))
        self.assertEqual(option(train, '--val-dir'), str(self.data / 'Val'))
        test, = self.launch('eval', 'v1', 'decoder')
        self.assertEqual(option(test, '--val-dir'), str(self.data / 'eval15'))
        other, = self.launch('train', 'v1', 'decoder', BG_TRAIN='custom train', BG_VAL='custom val')
        self.assertEqual(option(other, '--train-dir'), 'custom train')
        self.assertEqual(option(other, '--val-dir'), 'custom val')
        check, = self.launch('eval', 'v1', 'decoder', BG_TEST='custom test')
        self.assertEqual(option(check, '--val-dir'), 'custom test')
        for cmd in (train, resume, test, other, check):
            self.assertEqual(option(cmd, '--eval-protocol'), 'lolv1')
            self.assertIn('--gt-mean', cmd)

    def test_warn_when_validation_aliases_test_or_train(self):
        (self.data / 'Test').mkdir(parents=True)
        (self.data / 'Val').symlink_to(self.data / 'Test', target_is_directory=True)
        self.launch('train', 'real', 'all', warning=True)
        self.launch('resume', 'real', 'all', BG_VAL='same', BG_TRAIN='same', warning=True)
        self.launch('train', 'v1', 'all', BG_VAL='same', BG_TEST='same', warning=True)

    def test_reject_invalid_selection_or_override_before_first_job(self):
        for group in ('', 'unknown', 'retrieve/..'):
            self.launch('train', 'real', group, invalid=True)
        self.launch('eval', 'unknown', 'all', invalid=True)
        self.launch('unknown', 'real', 'all', invalid=True)
        for seed in ('../bad', '-1', '3.5'):
            self.launch('eval', 'real', 'all', invalid=True, BG_SEED=seed)
        for arg in ('--group', '--group=shared', '--grou=decoder', '--seed=3', '--se', '--resume',
                    '--init', '--checkpoint=x', '--train-dir', '--val-dir', '--out', '--eval-prot', '--gt-mean'):
            with self.subTest(arg=arg):
                self.launch('train', 'real', 'all', arg, invalid=True)
