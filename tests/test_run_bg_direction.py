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

from experiments import run_bg_direction as suite


class DirectionLauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / 'paired data'
        self.out = Path(tmp.name) / 'out'
        self.run = self.out / 'real' / 'e6' / 'seed_1140625143'
        env = patch.dict(os.environ, {k: '' for k in ('BG_SEED', 'BG_TRAIN', 'BG_VAL', 'BG_TEST')})
        env.start()
        self.addCleanup(env.stop)

    def invoke(self, action, *flags):
        log = io.StringIO()
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            suite.main([action, 'real', str(self.data), str(self.out), *flags])
        return [shlex.split(line) for line in log.getvalue().splitlines()]

    def test_defaults_and_routing(self):
        cmds = self.invoke('train', '--seeds', '1', '2', '--holdout', '12', '--dry-run', '--',
                           '--anchor-window=5', '--readout-weight', '0.2', '--fixed-beta', '.75',
                           '--drift-mode', 'shuffle', '--init-bg-local', '/old local.pt')
        self.assertEqual(len({c[c.index('--out') + 1] for c in cmds}), 10)
        for cmd, scheme in zip(cmds, suite.SCHEMES * 2):
            self.assertEqual(cmd[2], 'experiments.bg_local_direction')
            self.assertEqual(cmd[cmd.index('--scheme')+1], scheme)
            self.assertIn(str(self.out / 'real' / 'split' / 'Val'), cmd)
            self.assertIn('/old local.pt', cmd)
            self.assertEqual('--fixed-beta' in cmd, scheme in ('e4', 'e5', 'e6'))
            self.assertEqual('--anchor-window' in cmd, scheme != 'e2')
            self.assertEqual('--readout-weight' in cmd, scheme == 'e6')
            self.assertEqual('--drift-mode' in cmd, scheme == 'e6')
        self.assertFalse(self.out.exists())

    def test_controls(self):
        cid, old, fixed, new = self.invoke('train', '--schemes', 'e0', 'e1', 'max', 'e4', '--dry-run',
                                         '--', '--init=cid.pt', '--local-mode', 'off', '--b-source=hvi',
                                         '--no-orthogonalization', '--fixed-beta', '1', '--lpips')
        self.assertEqual(cid[2], 'experiments.baseline')
        for arg in ('--local-mode', 'off', '--b-source=hvi', '--no-orthogonalization'):
            self.assertNotIn(arg, cid)
            self.assertIn(arg, old)
        for cmd in (cid, old, fixed, new):
            self.assertIn('cid.pt', cmd)
            self.assertIn('--lpips', cmd)
            self.assertEqual('--scheme' in cmd, cmd is new)
        self.assertEqual(old[2], 'experiments.bg_local')
        self.assertNotIn('--fixed-beta', old)
        self.assertEqual(fixed[fixed.index('--beta-mode') + 1], 'fixed')
        self.assertEqual(float(fixed[fixed.index('--fixed-beta') + 1]), 0)
        self.assertEqual(float(new[new.index('--fixed-beta') + 1]), 1)

    def test_invalid_options(self):
        for extra in (('--fixed-beta=nan',), ('--fixed-beta=2',), ('--anchor-window', '2'),
                      ('--anchor-window=-1',), ('--readout-weight=inf',), ('--readout-weight=-1',),
                      ('--drift-mode=bogus',), ('--drift-mode=off', '--readout-weight=.1'), ('--init-bg-local', 'old.pt'), ('--beta-mode=image',),
                      ('--intensity-order', '2'), ('--interpolation=geometric',)):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.invoke('train', '--schemes', 'e0', 'e4', 'e6', '--dry-run', '--', *extra)
        for flag in ('--fixed-beta=1', '--anchor-window=5', '--drift-mode=off', '--readout-weight=0'):
            with self.subTest(flag=flag), self.assertRaises(SystemExit):
                self.invoke('train', '--schemes', 'e2', '--dry-run', '--', flag)

    def test_resume_summary_and_eval(self):
        self.run.mkdir(parents=True)
        (self.run / 'latest.pt').touch()
        cmd, = self.invoke('train', '--schemes', 'e6', '--dry-run', '--', '--init-bg-local=old.pt')
        self.assertIn('--resume', cmd)
        self.assertNotIn('old.pt', cmd)
        rows = [{'epoch': 10, 'psnr': 23, 'drift_abs': .15}, {'epoch': 11, 'drift_abs': .23}]
        (self.run / 'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        self.invoke('summary', '--schemes', 'e6')
        with (self.out / 'real' / 'summary.csv').open() as stream:
            row, = csv.DictReader(stream)
        self.assertEqual((row['last_epoch'], row['best_epoch'], row['drift_abs']), ('11', '10', '0.15'))
        cmd, = self.invoke('eval', '--schemes', 'e6', '--dry-run')
        self.assertIn(str(self.run / 'best.pt'), cmd)
        self.assertIn(str(self.data / 'Test'), cmd)
        self.assertNotIn('--scheme', cmd)
