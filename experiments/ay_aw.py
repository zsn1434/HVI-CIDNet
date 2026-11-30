"""AY × AW factorial control: use AW updates in AY's intensity coordinates."""
from experiments import aw, ay
from experiments.aa import ContextCrops
from experiments.af_backbone import run


class OrderedCoordinateCIDNet(ay.AdaptiveCoordinateCIDNet, aw.OrderedColorCIDNet):
    def restoration_state(self, hvi, hv, light, half_skip, full_skip):
        return self.ordered_state(hvi, hv, light, half_skip, full_skip)


def options(parser):
    ay.options(parser)
    aw.options(parser)


def configure(model, config):
    ay.configure(model, config)
    aw.configure(model, config)


if __name__ == '__main__':
    run('ay_aw', OrderedCoordinateCIDNet, options, configure, ('beta_mode', 'chroma_mode'),
        backward=ay.backward, dataset=ContextCrops)
