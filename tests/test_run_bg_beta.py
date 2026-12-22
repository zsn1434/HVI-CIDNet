import contextlib
import csv
import io
import json
import os
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import run_bg_beta


class LauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / 'input data'
        self.out = Path(tmp.name) / 'experiments'
        self.run_path = self.out / 'real' / 'pixel' / 'seed_1140625143'
        env = patch.dict(os.environ, {k: '' for k in ('BG_SEED', 'BG_TRAIN', 'BG_VAL', 'BG_TEST')})
        env.start()
        self.addCleanup(env.stop)

    def invoke(self, action, *args, dataset='real'):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            run_bg_beta.main([action, dataset, str(self.data), str(self.out), *args])
        return stream.getvalue().splitlines()

    def test_five_defaults_seeds_and_holdout_preview(self):
        lines = self.invoke('train', '--dry-run', '--seeds', '3', '7', '--holdout', '12',
                            '--', '--epochs', '2', '--exposure-source', 'synthetic')
        commands = [shlex.split(line) for line in lines]
        self.assertEqual(len(commands), 10)
        self.assertEqual([cmd[cmd.index('--scheme')+1] for cmd in commands], list(run_bg_beta.SCHEMES)*2)
        self.assertEqual(len({cmd[cmd.index('--out')+1] for cmd in commands}), 10)
        for cmd in commands:
            self.assertEqual(cmd[:4], [sys.executable, '-m', 'experiments.bg_beta', 'train'])
            self.assertIn(str(self.out / 'real' / 'split' / 'Val'), cmd)
            self.assertEqual(cmd[-4:], ['--epochs', '2', '--exposure-source', 'synthetic'])
            self.assertIn('lolv2-real', cmd)
        self.assertFalse(self.out.exists())

    def test_baseline_gets_shared_options_only_and_auto_resume_omits_init(self):
        self.run_path.mkdir(parents=True)
        (self.run_path / 'latest.pt').touch()
        lines = self.invoke('train', '--schemes', 'baseline', 'pixel', 'gray', '--dry-run',
                            '--', '--init-bg-local', '/old/local.pt', '--pair-weight=0.04', '--device', 'cpu')
        base, resume, fresh = map(shlex.split, lines)
        self.assertIn('experiments.bg_local', base)
        for arg in ['--scheme', '--init-bg-local', '/old/local.pt', '--pair-weight=0.04']:
            self.assertNotIn(arg, base)
        self.assertEqual(base[-2:], ['--device', 'cpu'])
        self.assertIn('--resume', resume)
        self.assertNotIn('--init-bg-local', resume)
        self.assertNotIn('/old/local.pt', resume)
        self.assertNotIn('--resume', fresh)
        self.assertIn('--init-bg-local', fresh)

    def test_disjoint_splits_and_protected_arguments(self):
        for extra in [('--scheme', 'multi'), ('--out=somewhere',), ('--val-d', 'Test'), ('--seed', '3')]:
            with self.assertRaises(SystemExit):
                self.invoke('train', '--dry-run', '--', *extra)
        with self.assertRaises(SystemExit):
            self.invoke('train', '--holdout', '0')
        with patch.dict(os.environ, BG_VAL=str(self.data / 'Test')), self.assertRaises(SystemExit):
            self.invoke('train', '--dry-run')
        with self.assertRaises(SystemExit):
            self.invoke('train')

    def test_summary_uses_metrics_at_best_validation_psnr(self):
        self.run_path.mkdir(parents=True)
        rows = [{'epoch': 10, 'psnr': 23., 'ssim': .90, 'lpips': .05},
                {'epoch': 20, 'psnr': 24., 'ssim': .88, 'lpips': .08, 'beta_mean': .77},
                {'epoch': 21, 'loss': .05}]
        (self.run_path / 'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        self.invoke('summary', '--schemes', 'pixel')
        with (self.out / 'real' / 'summary.csv').open() as stream:
            row, = csv.DictReader(stream)
        self.assertEqual((row['last_epoch'], row['best_epoch']), ('21', '20'))
        self.assertEqual((row['psnr'], row['ssim'], row['lpips']), ('24.0', '0.88', '0.08'))
        self.assertEqual(row['beta_mean'], '0.77')

    def test_eval_restores_validation_protocol_and_writes_test_csv(self):
        self.run_path.mkdir(parents=True)
        (self.data / 'Test').mkdir(parents=True)
        (self.run_path / 'best.pt').touch()
        cfg = {'scheme': 'pixel', 'eval_protocol': 'plain', 'alpha': .75, 'gt_mean': True}
        (self.run_path / 'config.json').write_text(json.dumps(cfg))
        with patch('experiments.run_bg_beta.subprocess.run') as run:
            run.return_value.stdout = 'model information\n{"psnr": 25, "ssim": 0.88}\n'
            self.invoke('eval', '--schemes', 'pixel', '--', '--device', 'cpu')
            cmd = run.call_args[0][0]
            self.assertIn(str(self.data / 'Test'), cmd)
            self.assertIn(str(self.run_path / 'best.pt'), cmd)
            self.assertIn('--gt-mean', cmd)
            self.assertIn('plain', cmd)
            self.assertIn('0.75', cmd)
        with (self.out / 'real' / 'test.csv').open() as stream:
            row, = csv.DictReader(stream)
        self.assertEqual(row['psnr'], '25')
        self.assertEqual(row['lpips'], '')

    def test_v1_and_syn_presets(self):
        (self.data / 'our485').mkdir(parents=True)
        (self.data / 'eval15').mkdir()
        v1 = self.invoke('train', '--schemes', 'gray', '--dry-run', dataset='v1')[0]
        self.assertIn('our485', v1)
        self.assertIn('--gt-mean', v1)
        self.assertIn('eval15', self.invoke('eval', '--dry-run', dataset='v1')[0])
        syn = self.invoke('train', '--dry-run', dataset='syn')[0]
        self.assertIn('--epochs 500', syn)
        self.assertIn('--eval-protocol plain', syn)


if __name__ == '__main__':
    unittest.main()
