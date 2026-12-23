import contextlib
import csv
import io
import json
import os
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import run_bg_geometry as suite


class GeometryLauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / 'data'
        self.out = Path(tmp.name) / 'out'
        self.run = self.out / 'real' / 'e5' / 'seed_1140625143'
        env = patch.dict(os.environ, {k: '' for k in ('BG_SEED', 'BG_TRAIN', 'BG_VAL', 'BG_TEST')})
        env.start()
        self.addCleanup(env.stop)

    def invoke(self, action, *args):
        log = io.StringIO()
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            suite.main([action, 'real', str(self.data), str(self.out), *args])
        return [shlex.split(line) for line in log.getvalue().splitlines()]

    def test_defaults_seeds_and_fixed_control(self):
        commands = self.invoke('train', '--holdout', '7', '--seeds', '11', '23', '--dry-run',
                               '--', '--lpips', '--fixed-beta=0.25', '--init-bg-local', '/old local.pt')
        self.assertEqual(len(commands), 8)
        for cmd, scheme in zip(commands, suite.SCHEMES * 2):
            self.assertEqual(cmd[2], 'experiments.bg_local_geometry')
            self.assertEqual(cmd[cmd.index('--scheme') + 1], scheme)
            self.assertEqual('--fixed-beta' in cmd, scheme == 'e6')
            self.assertIn(str(self.out / 'real' / 'split' / 'Val'), cmd)
            self.assertIn('/old local.pt', cmd)
            self.assertIn('--lpips', cmd)
        self.assertFalse(self.out.exists())

    def test_controls_and_auto_resume(self):
        cmds = self.invoke('train', '--schemes', 'e0', 'e1', 'e2', 'e5', '--dry-run',
                           '--', '--structure-weight', '0.02', '--structure-axis', 'global', '--device', 'cpu')
        self.assertEqual([cmd[2] for cmd in cmds[:3]], list(suite.CONTROLS.values()))
        for i, cmd in enumerate(cmds):
            self.assertEqual('--structure-weight' in cmd, i in (1, 3))
            self.assertEqual('--structure-axis' in cmd, i in (1, 3))
            self.assertEqual('--scheme' in cmd, i == 3)
            self.assertIn('--device', cmd)
        self.run.mkdir(parents=True)
        (self.run / 'latest.pt').touch()
        cmd, = self.invoke('train', '--schemes', 'e5', '--dry-run', '--', '--init-bg-local', 'old.pt')
        self.assertIn('--resume', cmd)
        self.assertNotIn('--init-bg-local', cmd)
        self.assertNotIn('old.pt', cmd)

    def test_reject_invalid_controls_before_launch(self):
        for extra in (('--structure-weight', '-1'), ('--fixed-beta=2',),
                      ('--seed', '42'), ('--beta-mode', 'fixed'), ('--init-bg-local=old.pt',)):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.invoke('train', '--schemes', 'e0', 'e4', 'e6', '--dry-run', '--', *extra)

    def test_same_epoch_diagnostics_and_test_protocol(self):
        self.run.mkdir(parents=True)
        rows = [{'epoch': 10, 'psnr': 22., 'gate_mean': .01},
                {'epoch': 20, 'psnr': 24., 'gate_mean': .13, 'active_fraction': .8},
                {'epoch': 23, 'gate_mean': .5}]
        (self.run / 'metrics.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        self.invoke('summary', '--schemes', 'e5')
        with (self.out / 'real' / 'summary.csv').open() as stream:
            row, = csv.DictReader(stream)
        self.assertEqual((row['last_epoch'], row['best_epoch'], row['gate_mean'], row['active_fraction']),
                         ('23', '20', '0.13', '0.8'))
        (self.run / 'config.json').write_text(json.dumps({'scheme': 'e5', 'lpips': True}))
        cmd, = self.invoke('eval', '--schemes', 'e5', '--dry-run')
        self.assertIn('--lpips', cmd)
        self.assertIn(str(self.run / 'best.pt'), cmd)
        self.assertIn('lolv2-real', cmd)
        self.assertNotIn('--scheme', cmd)
        self.assertIn(str(self.data / 'Test'), cmd)
