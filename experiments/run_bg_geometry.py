"""Run E3–E6 together or include E0–E2 controls. Put model and training flags after --."""
import argparse
import math

from experiments import run_bg_beta as suite

SCHEMES = ('e3', 'e4', 'e5', 'e6')
CONTROLS = {'e0': 'experiments.bg_local', 'e1': 'experiments.bg_local_structure',
            'e2': 'experiments.bg_local_response'}
DIAGNOSTICS = ('beta_mean', 'local_shift', 'gate_mean', 'gate_peak', 'active_fraction', 'loss_structure',
               'valid_windows', 'draft_out_fraction', 'floor_fraction')


def training_options(schemes, scheme, extra):
    """Check the requested comparison before launching the first potentially long run."""
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument('--init-bg-local')
    options.add_argument('--fixed-beta', type=float)
    options.add_argument('--structure-axis', choices=('local', 'global'))
    options.add_argument('--structure-temperature', type=float)
    options.add_argument('--structure-weight', type=float)
    options.add_argument('--structure-target', choices=('max', 'luma'))
    opts, shared = options.parse_known_args(extra)
    for arg in shared:
        key = arg.split('=')[0]
        if key.startswith('--') and (key == '--beta-mode' or key not in suite.SHARED_FLAGS):
            raise ValueError(f'{key} is unsupported in this suite. E6 controls the fixed global beta.')
    if opts.init_bg_local and 'e0' in schemes:
        raise ValueError('E0 cannot use --init-bg-local. Use --init for a shared CIDNet initialization.')
    if opts.fixed_beta is not None and ('e6' not in schemes or not 0 <= opts.fixed_beta <= 1):
        raise ValueError('--fixed-beta requires E6 and a value in [0, 1]')
    if opts.structure_temperature is not None and (
            not math.isfinite(opts.structure_temperature) or opts.structure_temperature < .02):
        raise ValueError('--structure-temperature must be finite and at least 0.02')
    if opts.structure_weight is not None and (
            not math.isfinite(opts.structure_weight) or opts.structure_weight < 0):
        raise ValueError('--structure-weight must be finite and nonnegative')
    for name, value in vars(opts).items():
        if value is None:
            continue
        flag = '--' + name.replace('_', '-')
        if name.startswith('structure_'):
            if set(schemes) <= {'e0', 'e2'}:
                raise ValueError(f'{flag} needs E1 or one of E3–E6')
            if scheme in ('e0', 'e2'):
                continue
        if name == 'fixed_beta' and scheme != 'e6':
            continue
        shared += [flag, str(value)]
    return shared


def command(args, dirs, run, scheme, seed, extra):
    if args.action == 'train':
        extra = training_options(args.schemes, scheme, extra)
    module = CONTROLS.get(scheme, 'experiments.bg_local_geometry')
    return suite.command(args, dirs, run, scheme, seed, extra, module=module, emit_scheme=scheme in SCHEMES)


def main(argv=None):
    suite.launch(argv, description=__doc__, choices=(*CONTROLS, *SCHEMES), defaults=SCHEMES,
                 build_command=command, diagnostics=DIAGNOSTICS)


if __name__ == '__main__':
    main()
