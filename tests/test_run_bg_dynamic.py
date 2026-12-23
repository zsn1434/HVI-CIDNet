import contextlib
import io
import os
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import run_bg_dynamic


class DynamicLauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / 'image pairs'
        self.out = Path(tmp.name) / 'out'
        env = patch.dict(os.environ, {k: '' for k in ('BG_SEED', 'BG_TRAIN', 'BG_VAL', 'BG_TEST')})
        env.start()
        self.addCleanup(env.stop)

    def preview(self, *args, action='train'):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            run_bg_dynamic.main([action, 'real', str(self.data), str(self.out), '--dry-run', *args])
        return [shlex.split(line) for line in stream.getvalue().splitlines()]

    def test_defaults_holdout_and_seeds(self):
        cmds = self.preview('--holdout', '30', '--seeds', '3', '7', '--', '--lpips',
                            '--init-bg-local', '/old local.pt')
        self.assertEqual([cmd[2] for cmd in cmds], ['experiments.bg_local_rms', 'experiments.bg_local_dynamic'] * 2)
        self.assertEqual(len({cmd[cmd.index('--out')+1] for cmd in cmds}), 4)
        for cmd in cmds:
            self.assertIn(str(self.out / 'real' / 'split' / 'Val'), cmd)
            self.assertIn('/old local.pt', cmd)
            self.assertIn('--lpips', cmd)
            self.assertNotIn('--scheme', cmd)
            self.assertNotIn('--equal-weights', cmd)
        self.assertFalse(self.out.exists())

    def test_four_combinations_and_option_routing(self):
        cmds = self.preview('--schemes', 'e0', 'e1', 'e2', 'e3', '--',
                            '--condition-mode=beta', '--modulation-strength', '0',
                            '--beta-mode', 'fixed', '--fixed-beta', '1')
        self.assertEqual([c[2] for c in cmds], ['experiments.bg_local', 'experiments.bg_local_rms',
                                              'experiments.bg_local_dynamic', 'experiments.bg_local_dynamic'])
        for i, cmd in enumerate(cmds):
            self.assertEqual('--condition-mode' in cmd, i in (2, 3))
            self.assertEqual('--modulation-strength' in cmd, i in (2, 3))
            self.assertEqual('--equal-weights' in cmd, i == 3)
            self.assertEqual(cmd[cmd.index('--fixed-beta') + 1], '1.0')

    def test_resume_and_eval(self):
        run = self.out / 'real' / 'e3' / 'seed_1140625143'
        run.mkdir(parents=True)
        (run / 'latest.pt').touch()
        cmd, = self.preview('--schemes', 'e3', '--', '--init-bg-local=old.pt', '--condition-mode', 'features')
        self.assertIn('--resume', cmd)
        self.assertIn('--equal-weights', cmd)
        self.assertIn('features', cmd)
        self.assertNotIn('--init-bg-local', cmd)
        self.assertNotIn('old.pt', cmd)
        cmd, = self.preview('--schemes', 'e3', action='eval')
        self.assertIn(str(run / 'best.pt'), cmd)
        self.assertIn(str(self.data / 'Test'), cmd)
        self.assertNotIn('--equal-weights', cmd)  # Restored from checkpoint.

    def test_invalid_comparisons_rejected_before_launch(self):
        for flags in [('--init-bg-local=old.pt',), ('--intensity-order', '1'), ('--equal-weights',),
                      ('--beta-mode', 'fixed'), ('--fixed-beta=0.1',), ('--modulation-strength=nan',),
                      ('--modulation-strength=1.1',), ('--condition-mode', 'invalid')]:
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                self.preview('--schemes', 'e0', 'e1', 'e2', '--', *flags)
        with self.assertRaises(SystemExit):
            self.preview('--schemes', 'e1', '--', '--condition-mode', 'features')
