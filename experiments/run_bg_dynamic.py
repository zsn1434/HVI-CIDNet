"""Run BG Local RMS (E1) and dynamic modulation (E2), optionally baseline E0 and combined E3.

Put training options after --. The launcher chooses the coordinate from the scheme.
"""
import argparse

from experiments import run_bg_beta as suite

MODULES = {'e0': 'experiments.bg_local', 'e1': 'experiments.bg_local_rms',
           'e2': 'experiments.bg_local_dynamic', 'e3': 'experiments.bg_local_dynamic'}
DYNAMIC = {'e2', 'e3'}


def training_options(schemes, scheme, extra):
    """Reject incompatible options before starting any training in the group."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    init = parser.add_mutually_exclusive_group()
    init.add_argument('--init')
    init.add_argument('--init-bg-local')
    parser.add_argument('--intensity-order', type=float, choices=(2.,))
    parser.add_argument('--interpolation', choices=('geometric',))
    parser.add_argument('--beta-mode', choices=('image', 'fixed', 'shared'))
    parser.add_argument('--fixed-beta', type=float)
    parser.add_argument('--condition-mode', choices=('joint', 'beta', 'features'))
    parser.add_argument('--modulation-strength', type=float)
    opts, shared = parser.parse_known_args(extra)
    for arg in shared:
        key = arg.split('=')[0]
        if key.startswith('--') and key not in suite.SHARED_FLAGS:
            raise ValueError(f'{key} is unsupported in this suite. Use --schemes to select the coordinate.')
    if opts.init_bg_local is not None and 'e0' in schemes:
        raise ValueError('E0 cannot use --init-bg-local. Use --init for a shared CIDNet initialization.')
    if (opts.beta_mode == 'fixed') != (opts.fixed_beta is not None):
        raise ValueError('Use --beta-mode fixed and --fixed-beta together')
    if opts.fixed_beta is not None and not 0 <= opts.fixed_beta <= 1:
        raise ValueError('--fixed-beta must be in [0, 1]')
    if opts.modulation_strength is not None and not 0 <= opts.modulation_strength <= 1:
        raise ValueError('--modulation-strength must be in [0, 1]')
    for name, value in vars(opts).items():
        if value is None:
            continue
        flag = '--' + name.replace('_', '-')
        if name in ('condition_mode', 'modulation_strength'):
            if DYNAMIC.isdisjoint(schemes):
                raise ValueError(f'{flag} requires E2 or E3')
            if scheme not in DYNAMIC:
                continue
        shared.extend((flag, str(value)))
    if scheme == 'e3':
        shared.append('--equal-weights')
    return shared


def command(args, dirs, run, scheme, seed, extra):
    if args.action == 'train':
        extra = training_options(args.schemes, scheme, extra)
    return suite.command(args, dirs, run, scheme, seed, extra, module=MODULES[scheme], emit_scheme=False)


def main(argv=None):
    suite.launch(argv, description=__doc__, choices=tuple(MODULES), defaults=('e1', 'e2'),
                 build_command=command, diagnostics=())


if __name__ == '__main__':
    main()
