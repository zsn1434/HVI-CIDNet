import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parents[1] / 'experiments' / 'run_bg_scene.sh'
SETS = {
    'main': ['i2_additive', 'scene_rgb', 'scene_hvi'],
    'controls': ['i2_additive', 'scalar_rgb', 'cnn_rgb', 'scene_rgb', 'scene_hvi'],
    'placement': ['scene_rgb', 'scene_i', 'scene_hv', 'scene_hvi'],
}


def option(cmd, flag):
    return cmd[cmd.index(flag) + 1]


class SceneLauncherTest(unittest.TestCase):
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

    def test_selection_and_unique_run_directories(self):
        for selection, groups in SETS.items():
            with self.subTest(selection=selection):
                cmds = self.launch('train', 'real', selection)
                self.assertEqual([option(c, '--group') for c in cmds], groups)
        cmds = self.launch('train', 'real', 'all')
        self.assertCountEqual([option(c, '--group') for c in cmds], set().union(*SETS.values()))
        for cmd in cmds:
            group = option(cmd, '--group')
            self.assertEqual([cmd], self.launch('train', 'real', group))
            self.assertEqual(cmd[:3], ['-m', 'experiments.bg_scene', 'train'])
            self.assertEqual(option(cmd, '--out'), str(self.out / 'real/seed_1140625143/bg_scene' / group))
            self.assertNotIn('--resume', cmd)
            self.assertNotIn('--init', cmd)
            self.assertNotIn('--apply-at', cmd)

    def test_real_protocol_and_extra_flags(self):
        extra = ['--workers', '0', '--device=cpu', '--calibration-weight', '0.01']
        cmd, = self.launch('train', 'real', 'scene_hvi', *extra)
        self.assertEqual(cmd[-len(extra):], extra)
        self.assertNotIn('--gt-mean', cmd)
        for key, value in {'--seed': 1140625143, '--epochs': 1500, '--lr': 0.0001, '--eval-every': 10,
                           '--train-dir': self.data / 'Train', '--val-dir': self.data / 'Val',
                           '--eval-protocol': 'lolv2-real', '--crop': 0, '--batch-size': 1,
                           '--l1-weight': 0, '--ssim-weight': 0, '--edge-weight': 0,
                           '--hvi-weight': 1, '--perceptual-weight': 0.01}.items():
            self.assertEqual(option(cmd, key), str(value))

    def test_resume_then_evaluate_each_checkpoint(self):
        train = self.launch('resume', 'syn', 'main', BG_SEED='7', BG_TRAIN='train dir', BG_VAL='held out')
        test = self.launch('eval', 'syn', 'main', '--lpips', BG_SEED='7', BG_TEST='test dir')
        self.assertEqual(len(train), len(test))
        self.assertEqual([option(c, '--group') for c in train], SETS['main'])
        for cmd, ev in zip(train, test):
            group = option(cmd, '--group')
            run = self.out / 'syn/seed_7/bg_scene' / group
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

    def test_v1_prefers_eval15_and_honours_explicit_override(self):
        train, = self.launch('train', 'v1', 'scene_rgb')
        self.assertEqual(option(train, '--crop'), '256')
        self.assertEqual(option(train, '--batch-size'), '8')
        self.assertEqual(option(train, '--epochs'), '1500')
        default, = self.launch('eval', 'v1', 'scene_rgb')
        self.assertEqual(option(default, '--val-dir'), str(self.data / 'Test'))
        (self.data / 'eval15').mkdir(parents=True)
        ev, = self.launch('eval', 'v1', 'scene_rgb')
        self.assertEqual(option(ev, '--val-dir'), str(self.data / 'eval15'))
        other, = self.launch('eval', 'v1', 'scene_rgb', BG_TEST='fixed')
        self.assertEqual(option(other, '--val-dir'), 'fixed')
        for cmd in (train, ev, default, other):
            self.assertEqual(option(cmd, '--eval-protocol'), 'lolv1')
            self.assertIn('--gt-mean', cmd)

    def test_eval_override_changes_placement_but_keeps_source_checkpoint(self):
        for group in ('scene_rgb', 'scene_hvi'):
            original, = self.launch('eval', 'real', group, '--diagnostics')
            self.assertNotIn('--apply-at', original)
            for mode in ('rgb', 'i', 'hv', 'hvi'):
                with self.subTest(group=group, mode=mode):
                    cmd, = self.launch('eval', 'real', group, '--diagnostics', BG_APPLY=mode)
                    self.assertEqual(option(cmd, '--apply-at'), mode)
                    self.assertEqual(option(cmd, '--group'), group)
                    self.assertEqual(option(cmd, '--checkpoint'), option(original, '--checkpoint'))
                    self.assertIn('--diagnostics', cmd)
        cmds = self.launch('eval', 'syn', 'placement', BG_APPLY='rgb')
        self.assertEqual([option(c, '--group') for c in cmds], SETS['placement'])
        self.assertTrue(all(option(c, '--apply-at') == 'rgb' for c in cmds))

    def test_reject_invalid_placement_overrides(self):
        for action in ('train', 'resume'):
            self.launch(action, 'real', 'scene_rgb', invalid=True, BG_APPLY='i')
        for group in ('main', 'controls', 'all', 'i2_additive'):
            self.launch('eval', 'real', group, invalid=True, BG_APPLY='i')
        self.launch('eval', 'real', 'scene_hvi', invalid=True, BG_APPLY='bad')
        for arg in ('--apply-at', '--apply-at=i', '--app=rgb'):
            self.launch('eval', 'real', 'scene_hvi', arg, invalid=True)

    def test_reject_invalid_selections_and_managed_overrides(self):
        self.launch('train', 'real', 'unknown', invalid=True)
        self.launch('eval', 'unknown', 'all', invalid=True)
        self.launch('unknown', 'real', 'all', invalid=True)
        self.launch('eval', 'real', 'main', invalid=True, BG_SEED='../bad')
        for arg in ('--group', '--group=scene_rgb', '--grou=scene_hvi', '--seed=3', '--se', '--resume',
                    '--init', '--checkpoint=x', '--train-dir', '--val-dir', '--out', '--eval-prot', '--gt-mean'):
            with self.subTest(arg=arg):
                self.launch('train', 'real', 'all', arg, invalid=True)
