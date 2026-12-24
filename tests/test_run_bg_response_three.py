import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path


LAUNCHER = Path(__file__).resolve().parents[1] / 'experiments' / 'run_bg_response_three.sh'


class ThreeLauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / 'output runs'
        self.bank = self.out / 'three/real/response_memory/seed_7/global.pt'
        self.teacher = self.out / 'real/response/seed_7/best.pt'
        mock = Path(tmp.name) / 'mock python'
        mock.write_text('#!/usr/bin/env bash\nprintf "%q " "$@"\necho\n')
        mock.chmod(0o700)
        self.env = dict(PATH=os.environ['PATH'], BG_PYTHON=str(mock), BG_SEED='7', SCENE_MAP='train scenes.csv')

    def launch(self, action, group, *extra, error=None, **env):
        result = subprocess.run(['bash', LAUNCHER, action, 'real', 'data dir', self.out, group, *extra],
                                env={**self.env, **env}, capture_output=True, text=True)
        if error is not None:
            self.assertEqual(result.returncode, 2)
            self.assertIn(error, result.stderr)
            self.assertFalse(result.stdout)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return [shlex.split(line) for line in result.stdout.splitlines()]

    def test_warm_auto_build_then_reuse(self):
        self.launch('train', 'warm_global', error='BG_RESPONSE')
        self.teacher.parent.mkdir(parents=True)
        self.teacher.touch()
        build, train = self.launch('train', 'warm_global', '--device', 'cpu', '--lr', '0.00003')
        self.assertEqual(build[1], 'experiments.build_response_bank')
        self.assertIn('--global-only', build)
        self.assertEqual(build[build.index('--scene-map') + 1], 'train scenes.csv')
        self.assertEqual(build[build.index('--device') + 1], 'cpu')
        self.assertEqual(build[build.index('--output') + 1], str(self.bank))
        self.assertNotIn('--lr', build)
        self.assertEqual(train[train.index('--bank') + 1], str(self.bank))
        self.assertEqual(train[train.index('--init-bg-local-response') + 1], str(self.teacher))
        self.assertEqual(train[train.index('--out') + 1], str(self.bank.parent / 'warm_global'))
        self.assertEqual(train[-4:], ['--device', 'cpu', '--lr', '0.00003'])
        self.assertNotIn('--scene-map', train)
        self.bank.parent.mkdir(parents=True)
        self.bank.touch()
        reused, = self.launch('train', 'warm_global')
        self.assertEqual(reused[1:3], ['experiments.bg_local_response_memory', 'train'])

    def test_warm_overrides_and_no_teacher_on_resume_or_eval(self):
        self.launch('resume', 'warm_global', error='BG_BANK')
        self.out.mkdir()
        checkpoint = self.out / 'teacher.pt'
        checkpoint.touch()
        build, train = self.launch('train', 'warm_global', '--device=cpu', BG_RESPONSE=str(checkpoint),
                                   BG_BANK=str(self.bank), BG_RUN='alt')
        self.assertIn('--device=cpu', build)
        self.assertIn(str(checkpoint), train)
        self.assertIn(str(self.bank.parent / 'alt'), train)
        bank = self.out / 'saved bank.pt'
        bank.touch()
        resume, = self.launch('resume', 'warm_global', BG_BANK=str(bank))
        evaluate, = self.launch('eval', 'warm_global', '--lpips', BG_BANK=str(bank))
        self.assertIn('--resume', resume)
        self.assertIn('--lpips', evaluate)
        for cmd in (resume, evaluate):
            self.assertIn(str(bank), cmd)
            self.assertNotIn('--init-bg-local-response', cmd)

    def test_online_groups_use_scratch_without_external_files(self):
        for group, mode, module in (('online_global', 'global', 'online'), ('online_all_lca', 'all-lca', 'all_lca')):
            run = self.out / 'three/real/response_scratch/seed_7/online' / group
            for action in ('train', 'resume', 'eval'):
                with self.subTest(group=group, action=action):
                    cmd, = self.launch(action, group, BG_RESPONSE='missing.pt', BG_BANK='missing.pt')
                    self.assertEqual(cmd[1], 'experiments.bg_local_response_' + module)
                    self.assertNotIn('missing.pt', cmd)
                    self.assertNotIn('--bank', cmd)
                    self.assertEqual('--resume' in cmd, action == 'resume')
                    if action == 'eval':
                        self.assertIn(str(run / 'best.pt'), cmd)
                        self.assertNotIn('--scene-map', cmd)
                    else:
                        self.assertIn(str(run), cmd)
                        self.assertIn('train scenes.csv', cmd)
                        self.assertEqual(cmd[cmd.index('--memory-mode') + 1], mode)

    def test_reserved_args_cannot_relabel_run(self):
        for option in ('--memory-mode=joint', '--memory-mo', '--bank=bad', '--init-bg-local-response',
                       '--init=bad', '--resume', '--out', '--scene-map', '--seed=999'):
            self.launch('train', 'warm_global', option, error='launcher sets')
