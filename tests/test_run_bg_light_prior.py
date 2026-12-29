import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / 'experiments' / 'run_bg_light_prior.sh'


def option(cmd, flag):
    return cmd[cmd.index(flag) + 1]


class LightPriorLauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / 'image pairs'
        self.out = Path(tmp.name) / 'training runs'
        mock = Path(tmp.name) / 'mock python'
        mock.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
        mock.chmod(0o700)
        self.env = {'PATH': os.environ['PATH'], 'BG_PYTHON': str(mock)}

    def launch(self, action, dataset, selection, *extra, invalid=False, **env):
        cmd = ['bash', LAUNCHER, action, dataset, self.data, self.out, selection, *extra]
        result = subprocess.run(cmd, env={**self.env, **env}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2 if invalid else 0, result.stderr)
        if invalid:
            self.assertFalse(result.stdout)
            return
        return [json.loads(line) for line in result.stdout.splitlines()]

    def test_selections_and_individual_runs(self):
        methods = ('replace', 'concat', 'residual')
        sets = {
            'stage1': ['hue_' + method for method in methods],
            'controls': ['max_base', 'y_base', 'i2_base'],
        }
        for method in methods:
            sets['stage2_' + method] = [f'{p}_{method}' for p in ('gray', 'adapt', 'boundary')]
        for selection, groups in sets.items():
            with self.subTest(selection=selection):
                cmds = self.launch('train', 'real', selection)
                self.assertEqual([option(c, '--group') for c in cmds], groups)
                for group, cmd in zip(groups, cmds):
                    self.assertEqual([cmd], self.launch('train', 'real', group))
                    self.assertEqual(cmd[:3], ['-m', 'experiments.bg_light_prior', 'train'])
                    run = self.out / 'real/seed_1140625143/bg_light_prior' / group
                    self.assertEqual(option(cmd, '--out'), str(run))
                    self.assertNotIn('--resume', cmd)
                    self.assertNotIn('--init', cmd)

    def test_real_protocol_and_prior_option(self):
        cmd, = self.launch('train', 'real', 'hue_concat', '--prior-weight', '0.2', '--device=cpu')
        self.assertEqual(cmd[-3:], ['--prior-weight', '0.2', '--device=cpu'])
        self.assertNotIn('--gt-mean', cmd)
        for key, value in {'--seed': 1140625143, '--epochs': 1500, '--lr': 0.0001, '--eval-every': 10,
                           '--train-dir': self.data / 'Train', '--val-dir': self.data / 'Val',
                           '--eval-protocol': 'lolv2-real', '--crop': 0, '--batch-size': 1,
                           '--l1-weight': 0, '--ssim-weight': 0, '--edge-weight': 0,
                           '--hvi-weight': 1, '--perceptual-weight': 0.01}.items():
            self.assertEqual(option(cmd, key), str(value))

    def test_i2_hue_has_its_own_run_with_the_same_hue_protocol(self):
        for dataset in ('real', 'v1', 'syn'):
            for action in ('train', 'resume', 'eval'):
                with self.subTest(dataset=dataset, action=action):
                    original, = self.launch(action, dataset, 'hue_residual')
                    actual, = self.launch(action, dataset, 'i2_hue_residual')
                    self.assertEqual(actual, [v.replace('hue_residual', 'i2_hue_residual') for v in original])

    def test_resume_and_eval_paths(self):
        train = self.launch('resume', 'syn', 'stage2_replace', BG_SEED='7', BG_TRAIN='train dir', BG_VAL='held out')
        test = self.launch('eval', 'syn', 'stage2_replace', '--lpips', BG_SEED='7', BG_TEST='test dir')
        self.assertEqual(len(train), len(test))
        for cmd, ev in zip(train, test):
            group = option(cmd, '--group')
            run = self.out / 'syn/seed_7/bg_light_prior' / group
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

    def test_v1_only_uses_eval15_for_evaluation(self):
        (self.data / 'eval15').mkdir(parents=True)
        train, = self.launch('train', 'v1', 'hue_residual')
        self.assertEqual(option(train, '--crop'), '256')
        self.assertEqual(option(train, '--batch-size'), '8')
        self.assertEqual(option(train, '--epochs'), '1500')
        self.assertEqual(option(train, '--val-dir'), str(self.data / 'Val'))
        ev, = self.launch('eval', 'v1', 'hue_residual')
        self.assertEqual(option(ev, '--val-dir'), str(self.data / 'eval15'))
        other, = self.launch('eval', 'v1', 'hue_residual', BG_TEST='fixed')
        self.assertEqual(option(other, '--val-dir'), 'fixed')
        for cmd in (train, ev, other):
            self.assertEqual(option(cmd, '--eval-protocol'), 'lolv1')
            self.assertIn('--gt-mean', cmd)

    def test_reject_invalid_selection_or_override_before_first_job(self):
        for group in ('stage2', 'stage2_unknown', 'gray_other', 'unknown_residual', 'hue_replace/..'):
            self.launch('train', 'real', group, invalid=True)
        self.launch('eval', 'unknown', 'stage1', invalid=True)
        self.launch('unknown', 'real', 'stage1', invalid=True)
        self.launch('eval', 'real', 'stage1', invalid=True, BG_SEED='../bad')
        for arg in ('--group', '--group=y_base', '--grou=i2_base', '--seed=3', '--se', '--resume',
                    '--init', '--checkpoint=x', '--train-dir', '--val-dir', '--out', '--eval-prot', '--gt-mean'):
            with self.subTest(arg=arg):
                self.launch('train', 'real', 'stage1', arg, invalid=True)
