"""Compare CIDNet (e0), BG Local (e1), input direction (e2–e6) and BG Local MaxRGB (max).

Put extra training options after --. E0 has no BG Local heads.
"""
import argparse
import math

from experiments import run_bg_beta as suite

SCHEMES = ('e2', 'e3', 'e4', 'e5', 'e6')
CONTROLS = {'e0': 'experiments.baseline', 'e1': 'experiments.bg_local', 'max': 'experiments.bg_local'}
DIAGNOSTICS = ('beta_mean', 'floor_fraction', 'axis_floor_fraction', 'clip_fraction',
               'drift_abs', 'gate_mean', 'gate_std', 'readout_loss')
LOCAL_FLAGS = {'--local-mode', '--b-source', '--no-orthogonalization', '--coarse-loss-weight',
               '--fine-gradient-weight', '--region-mean-weight', '--preclamp-i-weight'}
SHARED = suite.SHARED_FLAGS - {'--beta-mode', '--fixed-beta', '--interpolation', '--intensity-order'}


def training_options(schemes, scheme, extra):
    """Validate the whole comparison before starting its first run."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    init = parser.add_mutually_exclusive_group()
    init.add_argument('--init')
    init.add_argument('--init-bg-local')
    parser.add_argument('--anchor-window', type=int)
    parser.add_argument('--fixed-beta', type=float)
    parser.add_argument('--readout-weight', type=float)
    parser.add_argument('--drift-mode', choices=('dynamic', 'shuffle', 'constant', 'off'))
    opts, remaining = parser.parse_known_args(extra)
    if opts.init_bg_local is not None and not set(schemes).isdisjoint(CONTROLS):
        raise ValueError('--init-bg-local is available only for E2–E6. Use --init for shared initialization.')
    if opts.anchor_window is not None and (opts.anchor_window < 1 or opts.anchor_window % 2 == 0):
        raise ValueError('--anchor-window must be positive and odd')
    if opts.fixed_beta is not None and not 0 <= opts.fixed_beta <= 1:
        raise ValueError('--fixed-beta must be in [0, 1]')
    if opts.readout_weight is not None and (opts.readout_weight < 0 or not math.isfinite(opts.readout_weight)):
        raise ValueError('--readout-weight must be nonnegative and finite')

    if opts.drift_mode == 'off' and opts.readout_weight:
        raise ValueError('--drift-mode off requires zero --readout-weight')

    result = []
    keep = True
    for token in remaining:
        if token.startswith('--'):
            flag = token.split('=')[0]
            if flag not in SHARED:
                raise ValueError(f'{flag} is unsupported. The scheme determines the brightness coordinate.')
            if flag in LOCAL_FLAGS and set(schemes) == {'e0'}:
                raise ValueError(f'{flag} requires a BG Local scheme')
            keep = scheme != 'e0' or flag not in LOCAL_FLAGS
        if keep:
            result.append(token)
    routes = {'anchor_window': ('e3', 'e4', 'e5', 'e6'), 'fixed_beta': ('e4', 'e5', 'e6'),
              'readout_weight': ('e6',), 'drift_mode': ('e6',)}
    for name, value in vars(opts).items():
        if value is None:
            continue
        flag = '--' + name.replace('_', '-')
        if name in routes:
            if set(schemes).isdisjoint(routes[name]):
                raise ValueError(f'{flag} requires one of {routes[name]}')
            if scheme not in routes[name]:
                continue
        result.extend((flag, str(value)))
    if scheme == 'max':
        result.extend(('--beta-mode', 'fixed', '--fixed-beta', '0'))
    return result


def command(args, dirs, run, scheme, seed, extra):
    if args.action == 'train':
        extra = training_options(args.schemes, scheme, extra)
    module = CONTROLS.get(scheme, 'experiments.bg_local_direction')
    cmd = suite.command(args, dirs, run, scheme, seed, extra, module=module, emit_scheme=scheme in SCHEMES)
    if scheme == 'e0' and args.action == 'train':
        # The shared launcher adds the BG Local default unconditionally.
        i = cmd.index('--local-mode')
        del cmd[i:i+2]
    return cmd


def main(argv=None):
    suite.launch(argv, description=__doc__, choices=(*CONTROLS, *SCHEMES), defaults=SCHEMES,
                 build_command=command, diagnostics=DIAGNOSTICS)


if __name__ == '__main__':
    main()
