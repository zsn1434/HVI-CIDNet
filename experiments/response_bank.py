"""Fixed experience bank shared by the Response builder, training and inference."""
import copy
import csv
import hashlib
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from experiments import ay, bg_brightness
from experiments.memory_retrieval import BETAS, GRID, THUMB, descriptor, global_query, local_keys, local_vote
from net.CIDNet import CIDNet


FORMAT = 'bg_local_response_bank_v1'
LOCAL_MODES = ('joint', 'shuffle', 'all-lca', 'lca2')


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()


def image_hash(path):
    with Image.open(path) as im:
        pixels = im.convert('RGB')
        digest = hashlib.sha256(str(pixels.size).encode())
        digest.update(pixels.tobytes())
        return digest.hexdigest()


def fingerprints(pairs):
    return [(image_hash(low), image_hash(gt)) for low, gt in pairs]


def scene_groups(pairs, hashes, scene_map=None):
    """Union duplicate inputs/targets and optional capture groups, including transitive matches."""
    scenes = {}
    if scene_map:
        with open(scene_map, newline='', encoding='utf-8-sig') as stream:
            rows = csv.DictReader(stream)
            if not {'low', 'scene'} <= set(rows.fieldnames or []):
                raise ValueError('Expected CSV columns low,scene')
            for row in rows:
                name, scene = row['low'].strip(), row['scene'].strip()
                if not name or not scene or name in scenes:
                    raise ValueError(f'Invalid/duplicate scene assignment for {name}')
                scenes[name] = scene
        if set(scenes) != {low.name for low, _ in pairs}:
            raise ValueError('Scene CSV must list each Train low filename exactly once')

    parent = list(range(len(pairs)))
    seen = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, ((low, _), (x, y)) in enumerate(zip(pairs, hashes)):
        for key in (('image', x), ('image', y), ('scene', scenes.get(low.name, i))):
            parent[root(i)] = root(seen.setdefault(key, i))
    return torch.tensor([root(i) for i in range(len(pairs))])


def check_response(model):
    if (model.beta_mode != 'image' or model.interpolation != 'geometric' or
            model.intensity_order != 2. or model.equal_weights or model.response_mode != 'joint'
            or model.response_branch != 'both'):
        raise ValueError('Bank requires image beta, weighted geometric order 2 and joint/both Response')


def thumbnail(rgb):
    return F.interpolate(rgb, size=THUMB, mode='area')


class KeyEncoder(nn.Module):
    """Snapshot only the teacher layers up to the input of LCA2."""
    beta_mode = 'image'
    equal_weights = False
    intensity_order = 2.
    interpolation = 'geometric'
    radius = ay.AdaptiveCoordinateCIDNet.radius
    encode_color = ay.AdaptiveCoordinateCIDNet.encode_color
    encode_light = bg_brightness.PowerMeanCoordinate.encode_light
    half_encoder = CIDNet.half_encoder

    def __init__(self, model):
        super().__init__()
        for name in ('trans', 'HVE_block0', 'IE_block0', 'HVE_block1', 'IE_block1',
                     'HV_LCA1', 'I_LCA1', 'HVE_block2', 'IE_block2'):
            setattr(self, name, copy.deepcopy(getattr(model, name)))
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, low, beta):
        hvi = self.encode_color(low, beta)
        _, hv, light = self.half_encoder(hvi, self.IE_block0(hvi[:, 2:]))
        return local_keys(self.HVE_block2(hv), self.IE_block2(light))


def load_bank(path, *, local, expected_hash=None, train=None, validation=None):
    path = Path(path)
    digest = file_hash(path)
    if expected_hash and digest != expected_hash:
        raise ValueError('Bank SHA-256 differs from the checkpoint. Use the original bank.')
    data = torch.load(path, map_location='cpu', weights_only=True)
    if data.get('format') != FORMAT or data.get('betas') != BETAS:
        raise ValueError('Incompatible Response bank format or beta anchors')
    hashes = data['hashes']
    n = len(hashes)
    if not n:
        raise ValueError('Empty Response bank')
    if train is not None and fingerprints(train.pairs) != hashes:
        raise ValueError('Train pairs or their ordering changed. Rebuild the bank.')
    check_split(hashes, validation)
    validate_bank(data, local)
    return data, digest


def check_split(hashes, validation):
    if validation is not None:
        members = {x for pair in hashes for x in pair}
        for low, gt in validation.pairs:
            if image_hash(low) in members or image_hash(gt) in members:
                raise ValueError(f'Bank and validation/test overlap at {low.name}')


def validate_bank(data, local, sites=()):
    if tuple(data.get('sites', ())) != sites:
        raise ValueError('LCA site layout does not match the bank')
    n = len(data['hashes'])
    shapes = {'keys': (n, 52), 'scores': (n, 3), 'groups': (n,)}
    if local:
        if 'encoder' not in data:
            raise ValueError('Local retrieval needs a full bank. Rebuild without --global-only.')
        cells = GRID[0] * GRID[1]
        layout = (n, len(BETAS), cells)
        shapes.update(local_keys=(*layout, 144), gains=(*layout, len(sites)) if sites else layout)
    for name, shape in shapes.items():
        if data[name].shape != shape or not torch.isfinite(data[name]).all():
            raise ValueError(f'Invalid bank field {name}, expected finite values of shape {shape}')


class ExperienceBank(nn.Module):
    """Device-aware external state. Only its SHA-256 and path go into training checkpoints."""
    def __init__(self, model, data, *, local):
        super().__init__()
        self.teacher_sha256 = data.get('teacher_sha256')
        self.eval_protocol = data.get('eval_protocol')
        for name in ('keys', 'scores', 'groups'):
            self.register_buffer(name, data[name], persistent=False)
        if local:
            self.encoder = KeyEncoder(model)
            self.encoder.load_state_dict(data['encoder'])
            # Keep the prefix on the model device without optimizing or serializing it again.
            for module in self.encoder.modules():
                for name, p in list(module.named_parameters(recurse=False)):
                    delattr(module, name)
                    module.register_buffer(name, p.detach(), persistent=False)
                for name, buf in list(module.named_buffers(recurse=False)):
                    module.register_buffer(name, buf, persistent=False)
            for name in ('local_keys', 'gains'):
                self.register_buffer(name, data[name], persistent=False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def retrieve(self, low, ids, k, temperature):
        exclude = None if ids is None else self.groups[ids, None] == self.groups[None, :]
        alternate = F.avg_pool2d(low, 3, 1, 1, count_include_pad=False)
        return global_query(descriptor(low), descriptor(alternate), self.keys, self.scores,
                            exclude, k, temperature)

    @torch.no_grad()
    def vote(self, low, beta, neighbors):
        query = self.encoder(low, beta)
        return local_vote(query, beta, neighbors.index, neighbors.valid, self.local_keys, self.gains)
