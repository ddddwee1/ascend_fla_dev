"""Versioned offline calibration inputs, separate from production execution.

Seed sets are disjoint and declared before numerical-budget calibration. This
module supplies data only; neither calibration nor held-out acceptance has been
completed by creating it. Development checks must use other seeds.
"""
from .codec import FiniteHF8


GENERATOR_VERSION = 'hif8-bounded-v1'
CALIBRATION_SEEDS = tuple(range(8))
HELDOUT_SEEDS = tuple(range(100, 104))
STRATA = ('dense', 'coordinates', 'beta_zero', 'beta_one', 'beta_alternating',
          'gate_zero', 'gate_max', 'gate_mixed', 'tiny', 'cancellation',
          'correlated', 'boundary')


def make_case(B, C, H, HV, *, seed, stratum='dense'):
    """Return ``(latent_raw, byte_carriers, decoded_actual_inputs)`` on CPU.

    Raw serves only input-quantization attribution. The public byte ABI's
    semantic oracle always consumes decoded_actual_inputs.
    """
    import torch
    from ._common import validate_shapes
    T = 64 * C
    shapes = dict(q=(B, T, H, 128), k=(B, T, H, 128), v=(B, T, HV, 128),
                  g=(B, T, HV, 128), beta=(B, T, HV), h0=(B, HV, 128, 128))
    validate_shapes(shapes)
    if stratum not in STRATA:
        raise ValueError('unknown calibration stratum')
    gen = torch.Generator(device='cpu').manual_seed(seed)
    def uniform(name, radius):
        return (torch.rand(shapes[name], generator=gen) * 2 - 1) * radius
    raw = {n: uniform(n, 1/16 if n in ('q', 'k') else 1/4)
           for n in ('q', 'k', 'v', 'h0')}
    raw['g'] = -torch.rand(shapes['g'], generator=gen) / 64
    raw['beta'] = torch.rand(shapes['beta'], generator=gen)
    if stratum in ('coordinates', 'cancellation', 'correlated', 'boundary'):
        for name in ('q', 'k', 'v', 'h0'):
            indices = torch.arange(raw[name].numel()).reshape(raw[name].shape)
            radius = 1/16 if name in ('q', 'k') else 1/4
            # Distinct batch/head/token/channel phases survive GQA and chunking.
            phase = indices + indices // 128 + 3 * (indices // (128 * T))
            raw[name] = ((phase * (7 if name == 'k' else 3) % 31).float() / 15 - 1) * radius
        if stratum == 'correlated':
            raw['k'] = raw['k'].abs()
            raw['q'] = raw['k'].clone()
        if stratum in ('cancellation', 'boundary'):
            for name in ('q', 'k', 'v', 'h0'):
                signs = torch.arange(raw[name].numel()).reshape(raw[name].shape) % 2 * 2 - 1
                radius = 1/16 if name in ('q', 'k') else 1/4
                raw[name] = signs.float() * (radius if stratum == 'boundary' else radius / 2)
            if stratum == 'cancellation':
                raw['k'].fill_(1/32)
                raw['v'].fill_(0)
            else:
                raw['g'] = -(torch.arange(raw['g'].numel()).reshape(raw['g'].shape) % 2).float() / 64
                raw['beta'] = (torch.arange(raw['beta'].numel()).reshape(raw['beta'].shape) % 2).float()
    if stratum == 'tiny':
        for name in ('q', 'k', 'v', 'h0'):
            signs = torch.arange(raw[name].numel()).reshape(raw[name].shape) % 2 * 2 - 1
            raw[name] = signs.float() * (2**-22 if name in ('q', 'k') else 2**-20)
    if stratum == 'beta_zero':
        raw['beta'].zero_()
    if stratum == 'beta_one':
        raw['beta'].fill_(1)
    if stratum == 'beta_alternating':
        raw['beta'] = (torch.arange(raw['beta'].numel()).reshape(raw['beta'].shape) % 2).float()
    if stratum == 'gate_zero':
        raw['g'].zero_()
    if stratum == 'gate_max':
        raw['g'].fill_(-1/64)
    if stratum == 'gate_mixed':
        raw['g'] = -(torch.arange(128).reshape(1, 1, 1, 128) % 3).float().expand(shapes['g']).clone() / 128
    carriers, decoded = dict(raw), dict(raw)
    encoder = FiniteHF8()
    for name in ('q', 'k', 'v'):
        _, carriers[name], decoded[name] = encoder(raw[name])
    return raw, carriers, decoded
