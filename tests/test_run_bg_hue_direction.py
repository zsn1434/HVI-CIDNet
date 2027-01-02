"""Check the direction launcher without loading the model or touching training data."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / 'experiments' / 'run_bg_hue_direction.sh'
GROUPS = ('protect', 'decompose', 'decision')


class HueDirectionLauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / 'image pairs'
        self.out = Path(tmp.name) / 'training runs'
        mock = Path(tmp.name) / 'mock python'
        mock.write_text(f'#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv))\n')
        mock.chmod(0o700)
        self.env = {'PATH': os.environ['PATH'], 'BG_PYTHON': str(mock), 'BG_SEED': '7'}

    def launch(self, action, dataset, group, *extra, dry=False, invalid=False):
        result = subprocess.run(['bash', LAUNCHER, action, dataset, self.data, self.out, group, *extra],
                                env={**self.env, 'DRY_RUN': '1' if dry else '0'},
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 2 if invalid else 0, result.stderr)
        if invalid:
            self.assertFalse(result.stdout)
            return
        parse = shlex.split if dry else json.loads
        commands = [parse(line) for line in result.stdout.splitlines()]
        for cmd in commands:
            self.assertEqual(cmd[:4], [self.env['BG_PYTHON'], '-m', 'experiments.bg_hue_direction',
                                       'eval' if action == 'eval' else 'train'])
        return commands

    def check(self, cmd, **expected):
        for key, value in expected.items():
            flag = '--' + key.replace('_', '-')
            self.assertEqual(cmd.count(flag), 1, cmd)
            self.assertEqual(cmd[cmd.index(flag) + 1], str(value))

    def test_scratch_runs_match_individual_dry_runs_across_datasets(self):
        for dataset, protocol, epochs, crop, batch in [('real', 'lolv2-real', 1500, 0, 1),
                                                       ('syn', 'plain', 500, 0, 1),
                                                       ('v1', 'lolv1', 1500, 256, 8)]:
            cmds = self.launch('train', dataset, 'all')
            self.assertEqual(len(cmds), len(GROUPS))
            for group, cmd in zip(GROUPS, cmds):
                self.assertEqual([cmd], self.launch('train', dataset, group, dry=True))
                self.check(cmd, group=group, seed=7, train_dir=self.data / 'Train', epochs=epochs,
                           crop=crop, batch_size=batch, eval_protocol=protocol,
                           out=self.out / dataset / 'seed_7/bg_hue_direction' / group)
                self.assertEqual('--gt-mean' in cmd, dataset == 'v1')
                self.assertFalse({'--resume', '--init-i2-hue', '--init', '--val-dir'} & set(cmd))
        self.assertFalse(self.out.exists())

    def test_only_explicit_resume_reuses_an_existing_checkpoint(self):
        root = self.out / 'real/seed_7/bg_hue_direction'
        (root / 'protect').mkdir(parents=True)
        (root / 'protect/latest.pt').touch()
        warm = ('--init-i2-hue', 'baseline dir/best.pt', '--prior-weight', '.02', '--decision-weight', '.03')
        for action in ('train', 'resume'):
            cmds = self.launch(action, 'real', 'all', *warm, dry=True)
            self.assertEqual(len(cmds), len(GROUPS))
            for group, cmd in zip(GROUPS, cmds):
                self.check(cmd, group=group, prior_weight='.02')
                if group == 'decision':
                    self.check(cmd, decision_weight='.03')
                if action == 'resume' and group == 'protect':
                    self.assertIn('--resume', cmd)
                    self.assertNotIn('--init-i2-hue', cmd)
                else:
                    self.assertNotIn('--resume', cmd)
                    self.check(cmd, init_i2_hue='baseline dir/best.pt')

    def test_eval_uses_each_groups_own_checkpoint_and_lolv1_alias(self):
        (self.data / 'eval15').mkdir(parents=True)
        root = self.out / 'v1/seed_7/bg_hue_direction'
        for group in GROUPS:
            (root / group).mkdir(parents=True)
            (root / group / 'latest.pt').touch()
        (root / 'decompose/best.pt').touch()
        cmds = self.launch('eval', 'lolv1', 'all')
        self.assertEqual(len(cmds), len(GROUPS))
        for group, cmd in zip(GROUPS, cmds):
            filename = 'best.pt' if group == 'decompose' else 'latest.pt'
            self.check(cmd, group=group, checkpoint=root / group / filename, val_dir=self.data / 'eval15')
            self.assertFalse({'--out', '--resume', '--init-i2-hue'} & set(cmd))

    def test_reject_other_families_and_unsafe_overrides_before_launch(self):
        for group in ('split', 'exposure_chroma', 'protect decompose'):
            self.launch('train', 'syn', group, invalid=True)
        for arg in ('--group=decision', '--out=x', '--res', '--resume', '--checkpoint=x', '--seed=8'):
            self.launch('train', 'syn', 'all', arg, invalid=True)
        self.launch('train', 'syn', 'all', '--init=x', '--init-i2-hue=y', invalid=True)
        self.launch('resume', 'syn', 'protect', '--init-i2-hue=x', invalid=True)
        self.launch('eval', 'syn', 'all', '--init-i2-hue=x', invalid=True)
