"""Offline versioned calibration candidates, not completed acceptance evidence."""
from .reference import E4Finite, decoded_inputs, scale_values


GENERATOR_VERSION = 'mxfp8-bounded-v1'
CALIBRATION_SEEDS = tuple(range(8))
HELDOUT_SEEDS = tuple(range(100, 104))
STRATA = ('dense', 'coordinates', 'beta_zero', 'beta_one', 'beta_alternating',
          'gate_zero', 'gate_max', 'gate_mixed', 'tiny', 'cancellation',
          'correlated', 'boundary')


def make_case(B, C, H, HV, *, seed, stratum='dense'):
    """Return (latent_raw, carriers_with_scales, decoded_actual_inputs) on CPU.

    Share the versioned prepared-coefficient/latent strata. Each q/k/v has
    independent seeded scale codes across token/head/K32 groups. The tiny
    stratum exercises nonzero E4M3 subnormals at scale126, plus tiny FP32 h0.
    """
    import torch
    from ascend_fla.ops.kda_fwd import _hif8_module
    if stratum not in STRATA:
        raise ValueError('unknown calibration stratum')
    raw, _, _ = _hif8_module('fixtures').make_case(B, C, H, HV, seed=seed, stratum=stratum)
    gen = torch.Generator(device='cpu').manual_seed(seed + 1000003)
    carriers = dict(raw)
    encoder = E4Finite()
    for name in ('q', 'k', 'v'):
        scales = torch.randint(126, 129, tuple(raw[name].shape[:-1]) + (4,),
                               generator=gen, dtype=torch.uint8)
        if stratum == 'tiny':
            scales.fill_(126)
            signs = torch.arange(raw[name].numel()).reshape(raw[name].shape) % 2 * 2 - 1
            raw[name] = signs.float() * (2**-10 if name in ('q', 'k') else 2**-9)
        carriers['scale_' + name] = scales
        dense = scale_values(scales).repeat_interleave(32, dim=-1)
        carriers[name] = encoder(raw[name], 1.0 / dense, dense)[2]
    return raw, carriers, decoded_inputs(carriers)
