"""Shared encoder, decoder and training entry point for AF-wide backbone experiments."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.af_wide import WideResidualCIDNet
from experiments.runner import main, standard_backward


def conv(inputs, outputs, kernel=1):
    return nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False)


def resize(tensor, size):
    return F.interpolate(tensor, size=size, mode='bilinear', align_corners=False)


class AFBackbone(WideResidualCIDNet):
    def down_to_quarter(self, hv, light):
        return self.HVE_block2(hv), self.IE_block2(light), (hv, light)

    def half_to_quarter(self, hv, light, guide):
        return self.down_to_quarter(hv, light)

    def quarter_encoder(self, hv, light, hvi):
        return hv, light, self.HV_LCA2(hv, light), self.I_LCA2(light, hv)

    def quarter_decoder(self, hv, light, hvi):
        # AF-wide's I_LCA5 output is bypassed. AU explicitly reconnects it.
        return self.HV_LCA5(hv, light), light

    def encode_stages(self, hvi, stem, *, skip_guide=None, quarter_exchange=None, modulate=None,
                      hv_stem=None):
        hv0, hv, light = self.half_encoder(hvi, stem, modulate=modulate, hv_stem=hv_stem)
        hv, light, half_skip = self.half_to_quarter(hv, light, skip_guide)
        exchange = self.quarter_encoder if quarter_exchange is None else quarter_exchange
        before_exchange = light
        hv, light, hv_skip, light_skip = exchange(hv, light, hvi)
        if modulate is not None:
            # In BG Local, only the quarter-resolution skip receives I_LCA2.
            light_skip = modulate(before_exchange, light_skip)
        hv, light = self.bottleneck(self.HVE_block3(hv), self.IE_block3(light), modulate=modulate)
        hv = self.HVD_block3(hv, hv_skip)
        light = self.ID_block3(light, light_skip)
        hv, light = self.quarter_decoder(hv, light, hvi)
        return hvi, hv, light, half_skip, (hv0, stem)

    def up_to_half(self, hv, light, skip):
        hv_skip, light_skip = skip
        return self.HVD_block2(hv, hv_skip), self.ID_block2(light, light_skip)

    def up_to_full(self, hv, light, skip):
        hv_skip, light_skip = skip
        hv_next = self.HV_LCA6(hv, light)
        light_next = self.I_LCA6(light, hv)
        return self.HVD_block1(hv_next, hv_skip), self.ID_block1(light_next, light_skip)

    def output_delta(self, hv, light):
        return torch.cat((self.HVD_block0(hv), self.ID_block0(light)), 1)

    def proposal(self, hv, light, half_skip, full_skip):
        hv, light = self.up_to_half(hv, light, half_skip)
        hv, light = self.up_to_full(hv, light, full_skip)
        return self.output_delta(hv, light)

    def decode(self, hvi, hv, light, half_skip, full_skip):
        residual = self.refine_residual(hvi, self.proposal(hv, light, half_skip, full_skip))
        return self.trans.PHVIT(hvi + residual)

    def enhance(self, hvi, stem, auxiliary=None, *, context=None):
        return self.decode(*self.encode_stages(hvi, stem))


def run(variant, model, options, configure, keys, *, backward=standard_backward, dataset=None,
        prepare_train=None, before_epoch=None):
    main(variant, model, backward, options, configure=configure, resume_keys=keys,
         train_dataset=dataset, prepare_train=prepare_train, before_epoch=before_epoch,
         init_variant=('af_wide', WideResidualCIDNet))
