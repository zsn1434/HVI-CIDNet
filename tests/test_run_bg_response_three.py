import os
import subprocess
import tempfile
import unittest
from pathlib import Path


LAUNCHER = Path(__file__).resolve().parents[1] / 'experiments' / 'run_bg_response_three.sh'
MODES = {'warm_lca2': 'lca2', 'online_lca2': 'lca2', 'online_all_lca': 'all-lca'}


class ThreeLauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / 'image pairs'
        self.out = Path(tmp.name) / 'output runs'
        self.root = self.out / 'three_dynamic/real/seed_7'
        self.teacher = self.out / 'real/response/seed_7/best.pt'
        mock = Path(tmp.name) / 'mock python'
        mock.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
        mock.chmod(0o700)
        self.env = dict(PATH=os.environ['PATH'], BG_PYTHON=str(mock), BG_SEED='7',
                        SCENE_MAP='train scenes.csv', BG_BANK='ignored bank.pt')

    def launch(self, action, group, *extra, dataset='real', error=None, **env):
        result = subprocess.run(['bash', LAUNCHER, action, dataset, self.data, self.out, group, *extra],
                                env={**self.env, **env}, capture_output=True, text=True)
        if error is not None:
            self.assertEqual(result.returncode, 2)
            self.assertIn(error, result.stderr)
            self.assertFalse(result.stdout)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        cmd = result.stdout.splitlines()
        self.assertEqual(cmd[:3], ['-m', 'experiments.bg_local_response_all_lca', 'eval' if action == 'eval' else 'train'])
        self.assertEqual(cmd.count('-m'), 1)
        self.assertEqual(cmd[cmd.index('--memory-mode') + 1], MODES[group])
        self.assertNotIn('--bank', cmd)
        self.assertNotIn('ignored bank.pt', cmd)
        self.assertEqual('--resume' in cmd, action == 'resume')
        self.assertEqual('--init-bg-local-response' in cmd, (action, group) == ('train', 'warm_lca2'))
        return cmd

    def test_warm_dynamic_schedule_and_initialization(self):
        self.launch('train', 'warm_lca2', error='BG_RESPONSE')
        self.teacher.parent.mkdir(parents=True)
        self.teacher.touch()
        train = self.launch('train', 'warm_lca2')
        self.assertEqual(train[train.index('--init-bg-local-response') + 1], str(self.teacher))
        resume = self.launch('resume', 'warm_lca2', BG_RESPONSE='missing.pt')
        for cmd in (train, resume):
            for flag, expected in (('--online-warmup', '0'), ('--online-refresh', '50'), ('--online-ramp', '1'),
                                   ('--epochs', '100'), ('--eval-every', '5'), ('--lr', '0.00001'),
                                   ('--out', str(self.root / 'warm_lca2')), ('--scene-map', 'train scenes.csv')):
                self.assertEqual(cmd[cmd.index(flag) + 1], expected)

    def test_online_groups_start_without_external_files(self):
        for group in ('online_lca2', 'online_all_lca'):
            for action in ('train', 'resume'):
                with self.subTest(group=group, action=action):
                    cmd = self.launch(action, group, BG_RESPONSE='missing.pt')
                    self.assertNotIn('missing.pt', cmd)
                    self.assertNotIn('--online-warmup', cmd)  # Use the runner's adaptive default.
                    for flag, expected in (('--out', str(self.root / group)), ('--scene-map', 'train scenes.csv'),
                                           ('--epochs', '1500'), ('--lr', '0.0001'), ('--eval-every', '10'),
                                           ('--l1-weight', '0'), ('--edge-weight', '0'), ('--ssim-weight', '0'),
                                           ('--eval-protocol', 'lolv2-real')):
                        self.assertEqual(cmd[cmd.index(flag) + 1], expected)

    def test_eval_all_modes_and_checkpoint_selection(self):
        for group in MODES:
            cmd = self.launch('eval', group, '--lpips', BG_RESPONSE='missing.pt')
            self.assertIn(str(self.root / group / 'best.pt'), cmd)
            self.assertIn(str(self.data / 'Test'), cmd)
            self.assertIn('--lpips', cmd)
            self.assertNotIn('--scene-map', cmd)
            self.assertNotIn('--out', cmd)
        cmd = self.launch('eval', 'warm_lca2', BG_CHECKPOINT='chosen.pt', BG_TEST='other split')
        self.assertIn('chosen.pt', cmd)
        self.assertIn('other split', cmd)

    def test_overrides_and_extra_options(self):
        checkpoint = self.out.parent / 'teacher.pt'
        checkpoint.touch()
        cmd = self.launch('train', 'warm_lca2', '--device=cpu', '--online-refresh', '12', '--epochs', '2',
                          BG_RESPONSE=str(checkpoint), BG_RUN='alt', BG_TRAIN='train pairs', BG_VAL='val pairs')
        self.assertEqual(cmd[-5:], ['--device=cpu', '--online-refresh', '12', '--epochs', '2'])
        self.assertIn(str(checkpoint), cmd)
        self.assertIn(str(self.root / 'alt'), cmd)
        self.assertIn('train pairs', cmd)
        self.assertIn('val pairs', cmd)

    def test_dataset_settings(self):
        (self.data / 'eval15').mkdir(parents=True)
        for dataset, protocol, epochs, crop, batch in (('v1', 'lolv1', '1500', '256', '8'),
                                                       ('syn', 'plain', '500', '0', '1')):
            cmd = self.launch('train', 'online_lca2', dataset=dataset, SCENE_MAP='')
            self.assertNotIn('--scene-map', cmd)
            for flag, expected in (('--eval-protocol', protocol), ('--epochs', epochs), ('--crop', crop),
                                   ('--batch-size', batch)):
                self.assertEqual(cmd[cmd.index(flag) + 1], expected)
        cmd = self.launch('eval', 'online_all_lca', dataset='v1')
        self.assertIn('--gt-mean', cmd)
        self.assertIn(str(self.data / 'eval15'), cmd)

    def test_old_names_and_reserved_args_are_rejected(self):
        for prefix in ('warm', 'online'):
            self.launch('train', prefix + '_global', error=prefix + '_lca2')
        for option in ('--memory-mode=joint', '--memory-mo', '--bank=bad', '--init-bg-local-response',
                       '--init=bad', '--resume', '--out', '--scene-map', '--seed=999'):
            self.launch('train', 'online_lca2', option, error='launcher sets')
