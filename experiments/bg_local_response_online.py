"""Scratch or warm-started Response with a train-only bank refreshed by the current model."""
import hashlib
import json
import warnings
from pathlib import Path

from experiments import bg_local_response as response
from experiments import bg_local_response_memory as memory
from experiments import runner
from experiments.build_response_bank import collect
from experiments.response_bank import (LOCAL_MODES, ExperienceBank, check_split, fingerprints,
                                       scene_groups, validate_bank)


VARIANT = 'bg_local_response_online'
RESUME_KEYS = (*response.RESUME_KEYS, *memory.MEMORY_KEYS, 'online_warmup', 'online_refresh',
               'online_ramp', 'online_history', 'train_fingerprint')


def blend_history(current, previous, history):
    """Same image and same spatial support across refreshes. Never average key encoders."""
    if previous is None or history == 0:
        return
    if previous['hashes'] != current['hashes'] or not previous['groups'].equal(current['groups']):
        raise ValueError('Cannot merge banks with different training pairs or scene groups')
    for name in ('scores', 'gains'):
        if name in current:
            current[name].lerp_(previous[name], history)


class OnlineResponseCIDNet(memory.MemoryResponseCIDNet):
    def __init__(self):
        super().__init__()
        self.memory_strength = 0.
        self.last_refresh = 0
        self.entries = None
        self.train_hashes = []

    def install(self, data):
        # Save the CPU records together with each student checkpoint. The device
        # copy uses non-persistent buffers, just like the offline experiment.
        bank = None
        if data is not None:
            local = 'encoder' in data
            validate_bank(data, local, getattr(self, 'probe_sites', ()))
            bank = ExperienceBank(self, data, local=local).to(self.gain.device)
        self.entries, self.bank = data, bank

    def get_extra_state(self):
        return dict(entries=self.entries, last_refresh=self.last_refresh,
                    strength=self.memory_strength, train_hashes=self.train_hashes)

    def set_extra_state(self, state):
        self.train_hashes = state['train_hashes']
        self.last_refresh = state['last_refresh']
        self.memory_strength = state['strength']
        self.install(state['entries'])


def options(parser, *, all_lca=False):
    response.options(parser)
    memory.retrieval_options(parser, all_lca=all_lca)
    parser.add_argument('--online-warmup', type=int, help='Epochs without memory (default 0 with a Response checkpoint, 10 for full scratch runs)')
    parser.add_argument('--online-refresh', type=int, default=50, help='Refresh interval in epochs, 0 freezes first bank')
    parser.add_argument('--online-ramp', type=int, default=10, help='Epochs to reach full retrieval strength')
    parser.add_argument('--online-history', type=float, default=.25, help='Fraction of old scores/gains to retain')
    parser.add_argument('--scene-map', type=Path, help='Optional train-only CSV with low,scene columns')


def setup_run(model, args, config, validation):
    if args.init or args.shuffle_beta:
        raise ValueError('Use scratch initialization or a supported Response checkpoint. Do not use --init or --shuffle-beta.')
    if model.memory_mode == 'off':
        return
    if args.command == 'eval':
        check_split(model.train_hashes, validation)
        if model.memory_mode in LOCAL_MODES and model.bank is not None and not hasattr(model.bank, 'encoder'):
            raise ValueError('Expected local records in the online checkpoint')
        print(f'Frozen checkpoint bank: last refresh={model.last_refresh}, '
              f'strength={model.memory_strength:.3f}', flush=True)
        return

    warm = getattr(args, 'source_checkpoint', None) is not None
    if args.online_warmup is None:
        args.online_warmup = 0 if warm else min(10, max(1, args.epochs // 10))
    if args.online_warmup == 0 and not (warm or getattr(args, 'resume', False)):
        raise ValueError('Use warmup >= 1 when training from scratch')
    if args.online_warmup < 0 or args.online_refresh < 0 or args.online_ramp < 1:
        raise ValueError('Use warmup >= 0, refresh >= 0 and ramp >= 1')
    if not 0 <= args.online_history < 1:
        raise ValueError('--online-history must be in [0, 1)')
    if args.online_warmup >= args.epochs:
        warnings.warn('This run ends in warmup. No memory will be used.')
    # These are the original, ordered Train pairs, never the augmented crops.
    model.train_pairs = runner.Pairs(args.train_dir)
    model.train_hashes = fingerprints(model.train_pairs.pairs)
    model.train_groups = scene_groups(model.train_pairs.pairs, model.train_hashes, args.scene_map)
    if len(model.train_groups.unique()) < 2:
        raise ValueError('Need at least two distinct Train groups for online retrieval')
    check_split(model.train_hashes, validation)
    identity = json.dumps([model.train_hashes, model.train_groups.tolist()])
    args.train_fingerprint = hashlib.sha256(identity.encode()).hexdigest()


def before_epoch(model, args, epoch):
    if model.memory_mode == 'off' or epoch <= args.online_warmup:
        return
    if model.bank is None or (args.online_refresh and epoch - model.last_refresh >= args.online_refresh):
        print(f'Epoch {epoch}: measuring current Response on Train without retrieval', flush=True)
        data = collect(model, model.train_pairs, model.train_hashes, model.train_groups,
                       args.eval_protocol, args.alpha, local=model.memory_mode in LOCAL_MODES)
        blend_history(data, model.entries, args.online_history)
        model.install(data)
        model.last_refresh = epoch
    # Gates both the beta interpolation and the gain on the CAB message.
    model.memory_strength = min(1., (epoch - args.online_warmup) / args.online_ramp)


def after_epoch(model, args, epoch):
    stats = memory.after_epoch(model, args, epoch)
    stats.update(bank_refreshed=model.last_refresh == epoch, last_refresh=model.last_refresh,
                 memory_strength=model.memory_strength)
    return stats


if __name__ == '__main__':
    runner.main(VARIANT, OnlineResponseCIDNet, memory.backward, options, configure=memory.configure,
                resume_keys=RESUME_KEYS, train_dataset=memory.MemoryCrops, setup_run=setup_run,
                before_epoch=before_epoch, after_epoch=after_epoch)
