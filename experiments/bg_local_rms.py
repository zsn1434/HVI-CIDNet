"""BG Local with an equal-weight RMS endpoint for the geometric coordinate."""
from experiments import ay, bg_brightness, bg_local
from experiments.runner import main

VARIANT = 'bg_local_rms'


class RMSLocalCIDNet(bg_local.LocalCIDNet):
    """Keep the original beta predictor and both branches, changing only I_2."""
    equal_weights = True


def configure(model, config):
    bg_local.configure(model, config)
    if model.intensity_order != 2. or model.interpolation != 'geometric':
        raise ValueError('The RMS and dynamic experiments require geometric interpolation of order 2')


if __name__ == '__main__':
    main(VARIANT, RMSLocalCIDNet, bg_local.backward, bg_local.local_options,
         configure=configure, resume_keys=bg_local.RESUME_KEYS, train_dataset=ay.ContextCrops,
         evaluation_predictor=bg_brightness.evaluation_predictor,
         init_variant=(bg_local.VARIANT, bg_local.LocalCIDNet))
