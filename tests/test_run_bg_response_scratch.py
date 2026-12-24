import os
import subprocess
import tempfile
import unittest
from pathlib import Path


LAUNCHER = Path(__file__).resolve().parents[1] / 'experiments' / 'run_bg_response_scratch.sh'


class ScratchLauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / 'image pairs'
        self.out = Path(tmp.name) / 'run dirs'
        mock = Path(tmp.name) / 'mock python'
        mock.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
        mock.chmod(0o700)
        self.env = dict(PATH=os.environ['PATH'], BG_PYTHON=str(mock), BG_RESPONSE='ignored.pt')

    def launch(self, action, dataset, source, mode, *extra, error=False, **env):
        result = subprocess.run(['bash', LAUNCHER, action, dataset, self.data, self.out, source, mode, *extra],
                                env={**self.env, **env}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2 if error else 0, result.stderr)
        args = result.stdout.splitlines()
        self.assertNotIn('ignored.pt', args)
        self.assertFalse(any(a.startswith('--init') for a in args))
        return args

    def test_fresh_runs_and_bank_selection(self):
        for source, suffix in [('offline', 'memory'), ('online', 'online'), ('fixed', 'online')]:
            for mode in ('off', 'global', 'gain', 'joint', 'shuffle'):
                with self.subTest(source=source, mode=mode):
                    cmd = self.launch('train', 'real', source, mode, '--workers', '3')
                    self.assertEqual(cmd[:3], ['-m', 'experiments.bg_local_response_' + suffix, 'train'])
                    self.assertEqual(cmd[-2:], ['--workers', '3'])
                    self.assertNotIn('--resume', cmd)
                    self.assertEqual('--bank' in cmd, source == 'offline' and mode != 'off')
                    self.assertEqual('--online-refresh' in cmd, source == 'fixed')
                    if source == 'fixed':
                        self.assertEqual(cmd[cmd.index('--online-refresh') + 1], '0')
                    root = self.out / 'real' / 'response_scratch' / 'seed_1140625143'
                    self.assertEqual(cmd[cmd.index('--out') + 1], str(root / source / mode))
                    if '--bank' in cmd:
                        self.assertIn(str(self.out / 'real/response_memory/seed_1140625143/bank.pt'), cmd)
                    for flag, value in [('--memory-mode', mode), ('--epochs', '1500'), ('--lr', '0.0001'),
                                        ('--eval-every', '10'), ('--eval-protocol', 'lolv2-real'),
                                        ('--l1-weight', '0'), ('--ssim-weight', '0'), ('--edge-weight', '0')]:
                        self.assertEqual(cmd[cmd.index(flag) + 1], value)

    def test_resume_and_eval(self):
        env = dict(BG_BANK='saved bank.pt', BG_SEED='7', BG_RUN='custom', BG_TRAIN='train', BG_VAL='val')
        cmd = self.launch('resume', 'syn', 'offline', 'global', **env)
        self.assertIn('--resume', cmd)
        self.assertIn('saved bank.pt', cmd)
        self.assertEqual(cmd[cmd.index('--epochs') + 1], '500')
        self.assertIn('plain', cmd)
        self.assertIn('val', cmd)
        self.assertIn(str(self.out / 'syn/response_scratch/seed_7/offline/custom'), cmd)
        (self.data / 'eval15').mkdir(parents=True)
        cmd = self.launch('eval', 'v1', 'online', 'joint', '--lpips', **env)
        self.assertIn(str(self.data / 'eval15'), cmd)
        self.assertIn(str(self.out / 'v1/response_scratch/seed_7/online/custom/best.pt'), cmd)
        self.assertIn('--gt-mean', cmd)
        self.assertIn('--lpips', cmd)
        self.assertNotIn('--bank', cmd)
        self.assertNotIn('--memory-mode', cmd)
        cmd = self.launch('eval', 'v1', 'offline', 'joint', BG_TEST='custom test', BG_CHECKPOINT='old.pt', **env)
        for value in ('custom test', 'old.pt', 'saved bank.pt'):
            self.assertIn(value, cmd)

    def test_invalid_settings(self):
        self.launch('train', 'real', 'invalid', 'joint', error=True)
        self.launch('train', 'real', 'online', 'invalid', error=True)
        self.launch('train', 'real', 'fixed', 'joint', '--online-refresh=3', error=True)
        for flag in ('--init-bg-local-response=x', '--init=x', '--bank=x', '--memory-mode=off', '--resume'):
            self.launch('train', 'real', 'online', 'joint', flag, error=True)
