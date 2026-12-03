"""AY variants that pass low-image evidence through the half-resolution skip."""
from experiments import ay


class CoordinatePyramid(ay.AdaptiveCoordinateCIDNet):
    def __init__(self):
        super().__init__()
        self.encoder_enabled = True
        self.decoder_enabled = True

    def input_features(self, rgb, small=None):
        return (*super().input_features(rgb, small), rgb)

    def predict_state(self, hvi, stem, beta, rgb):
        stages = self.encode_stages(hvi, stem, skip_guide=(rgb, beta))
        return self.restoration_state(*stages)

    def enhance(self, hvi, stem, beta, rgb):
        return self.decode_color(self.predict_state(hvi, stem, beta, rgb), beta)


def options(parser):
    ay.options(parser)
    parser.add_argument('--ay-encoder', action='store_true')
    parser.add_argument('--ay-decoder', action='store_true')


def configure(model, config):
    ay.configure(model, config)
    model.encoder_enabled = not config['ay_encoder']
    model.decoder_enabled = not config['ay_decoder']


CONFIG_KEYS = ('beta_mode', 'ay_encoder', 'ay_decoder')
