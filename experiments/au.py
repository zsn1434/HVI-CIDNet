"""AU: region-weighted channel attention on the connected I/HV quarter-scale paths."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.af_backbone import AFBackbone, conv, resize, run
from experiments.c import RegionCIDNet
from net.LCA import CAB


class RegionalCAB(CAB):
    def __init__(self):
        super().__init__(dim=72, num_heads=4, bias=False)
        self.values = nn.ModuleList(nn.Sequential(conv(72, 16), conv(16, 72)) for _ in range(3))
        for projection in self.values:
            nn.init.zeros_(projection[-1].weight)

    def forward(self, x, y, weights=None):
        if weights is None:
            return super().forward(x, y)
        q = self.q_dwconv(self.q(x)).reshape(x.size(0), self.num_heads, -1, x.size(2) * x.size(3))
        k, v = self.kv_dwconv(self.kv(y)).chunk(2, dim=1)
        k = k.reshape_as(q)
        result = torch.zeros_like(q)
        for weight, projection in zip(weights.split(1, dim=1), self.values):
            weight = weight.flatten(2).unsqueeze(2)
            # sqrt(w) on both sides gives weighted channel cosine similarity.
            root = weight.clamp_min(1e-12).sqrt()
            query = F.normalize(q * root, dim=-1)
            key = F.normalize(k * root, dim=-1)
            scores = (query @ key.transpose(-1, -2)) * self.temperature
            values = (v + projection(v)).reshape_as(q)
            result = result + weight * (scores.softmax(-1) @ values)
        return self.project_out(result.reshape_as(x))


class RegionalCIDNet(AFBackbone):
    def __init__(self):
        super().__init__()
        for block in (self.HV_LCA2, self.I_LCA2, self.HV_LCA5, self.I_LCA5):
            block.ffn = RegionalCAB()
        self.encoder_router = nn.Sequential(conv(6, 24, 3), nn.SiLU(), conv(24, 3))
        self.decoder_router = nn.Sequential(conv(6, 24, 3), nn.SiLU(), conv(24, 3))
        self.path_gains = nn.Parameter(torch.zeros(3))
        self.region_mode = 'regional'

    def weights(self, router, hv, light, hvi):
        if self.region_mode == 'links':
            return None
        if self.region_mode == 'uniform':
            return hv.new_full((hv.size(0), 3, *hv.shape[-2:]), 1 / 3)
        regions = resize(RegionCIDNet.region_statistics(hvi), hv.shape[-2:])
        cues = torch.cat((regions, hv.abs().mean(1, keepdim=True),
                          light.abs().mean(1, keepdim=True)), 1)
        return router(cues).softmax(1)

    @staticmethod
    def interact(hv, light, hv_block, light_block, weights):
        def attend(x, y, block):
            return x + block.ffn(block.norm(x), block.norm(y), weights)

        color = attend(hv, light, hv_block)
        lum = attend(light, hv, light_block)
        # The original HV and I feed-forward blocks have different residual paths.
        return hv_block.gdfn(hv_block.norm(color)), lum + light_block.gdfn(light_block.norm(lum))

    def quarter_encoder(self, hv, light, hvi):
        weights = self.weights(self.encoder_router, hv, light, hvi)
        color, lum = self.interact(hv, light, self.HV_LCA2, self.I_LCA2, weights)
        return (hv + self.path_gains[0] * (color - hv),
                light + self.path_gains[1] * (lum - light), color, lum)

    def quarter_decoder(self, hv, light, hvi):
        weights = self.weights(self.decoder_router, hv, light, hvi)
        color, lum = self.interact(hv, light, self.HV_LCA5, self.I_LCA5, weights)
        return color, light + self.path_gains[2] * (lum - light)


def options(parser):
    parser.add_argument('--region-mode', choices=('regional', 'uniform', 'links'), default='regional')


def configure(model, config):
    model.region_mode = config['region_mode']


if __name__ == '__main__':
    run('au', RegionalCIDNet, options, configure, ('region_mode',))
