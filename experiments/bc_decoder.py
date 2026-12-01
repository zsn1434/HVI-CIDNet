"""BC decoder in isolation, with AY's original sampling paths."""
from experiments import ay
from experiments.aa import ContextCrops
from experiments.af_backbone import run
from experiments.bc import CoordinateDecoderCIDNet, decoder_configure, decoder_options

if __name__ == '__main__':
    run('bc_decoder', CoordinateDecoderCIDNet, decoder_options, decoder_configure,
        ('beta_mode', 'decoder'), backward=ay.backward, dataset=ContextCrops)
