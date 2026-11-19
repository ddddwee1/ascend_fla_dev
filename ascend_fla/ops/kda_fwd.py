"""Checked exploratory low-bit KDA forward on A5; no device work on import."""
import functools
import importlib
import importlib.util
from pathlib import Path
import sys


@functools.lru_cache(maxsize=None)
def _hif8_module(suffix):
    name = '_ascend_fla_kda_hif8'
    if name not in sys.modules:
        root = Path(__file__).resolve().parents[2] / 'kernels/projects/a5/kda_fwd_hif8'
        spec = importlib.util.spec_from_file_location(
            name, root / '__init__.py', submodule_search_locations=[str(root)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return importlib.import_module(name + '.' + suffix)


@functools.lru_cache(maxsize=None)
def _mxfp8_module(suffix):
    name = '_ascend_fla_kda_mxfp8'
    if name not in sys.modules:
        root = Path(__file__).resolve().parents[2] / 'kernels/projects/a5/kda_fwd_mxfp8'
        spec = importlib.util.spec_from_file_location(
            name, root / '__init__.py', submodule_search_locations=[str(root)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return importlib.import_module(name + '.' + suffix)


def chunk_kda_hif8(q, k, v, g, beta, h0, *, scale=None, block_dim=1, device='a5'):
    """Return fresh FP32 ``(o, ht)`` for token-major HiF8 byte carriers.

    q/k: uint8 [B,T,H,128]; v: uint8 [B,T,HV,128]; g: FP32 [B,T,HV,128];
    beta: FP32 [B,T,HV]; required h0: FP32 [B,HV,128,128] (K first).
    B=1/2, T=64/128/192, (H,HV)=(1,1)/(1,2)/(2,2)/(2,4). Every input must
    be contiguous, 32-byte aligned and on one NPU, with no gradients.

    Supplied decoded q/k/v define the mathematical input; no activation or
    normalization is applied. Require finite decoded |q/k|<=1/16, |v/h0|<=1/4,
    g in [-1/64,0] (natural logarithm), beta in [0,1]. These bounds are checked
    natively. F/J retain native HF8 Cube bases and add three paired-FP16 residual
    cross products each. Six other contractions use paired FP16,
    accumulation and recurrent state are FP32. Scale is fixed to 128**-0.5.

    This checked API synchronizes the caller's current stream twice and reads
    only 256-byte status records to reject invalid inputs/nonfinite results.
    Intermediate storage remains alive through the final synchronization.
    Empirical budgets are frozen in the reference modules; public regression
    and bounded native execution are recorded in the research status.
    Independent R2 saved-output replay passed 192/192 under the frozen
    RMS-normalized/max-absolute gates; final qualification remains pending.
    Asynchronous latency, graph capture and performance are unverified.
    """
    inputs = dict(q=q, k=k, v=v, g=g, beta=beta, h0=h0)
    shape = _hif8_module('_common').validate_inputs(
        inputs, scale=scale, block_dim=block_dim, device=device)
    import torch
    with torch.npu.device(q.device):
        _hif8_module('_target').require_supported_target()
        _hif8_module('_target').require_configured_framework_target()
        return _hif8_module('_entry').execute(q, k, v, g, beta, h0, shape)


def chunk_kda_mxfp8(q, k, v, g, beta, h0, *, scale_q, scale_k, scale_v,
                     scale=None, block_dim=1, device='a5'):
    """Return fresh FP32 ``(o, ht)`` for E4M3FN byte carriers on A5.

    Uses the HiF8 entry's bounded shapes and decoded value domain. Required
    uint8 E8M0 scale_q/k/v have shape [B,T,H/H/HV,4], one per 32 K/V channels;
    only codes 126/127/128 (1/2,1,2) are accepted. F/J retain native MXFP8
    Cube bases plus three paired-FP16 residual cross products each. Other
    contractions use paired FP16, with FP32 state and accumulation.
    The checked call synchronizes the current stream three times, reading
    only 256-byte status records. Empirical budgets remain frozen; bounded
    public/native evidence is recorded in the research status. Independent R2
    saved-output replay passed 192/192 under the frozen RMS-normalized/max-absolute
    gates; final qualification remains pending.
    See kernels/projects/a5/kda_fwd_mxfp8/README.md for the complete contract.
    """
    return _mxfp8_module('_entry').chunk_kda_mxfp8(
        q, k, v, g, beta, h0, scale_q=scale_q, scale_k=scale_k,
        scale_v=scale_v, scale=scale, block_dim=block_dim, device=device)


__all__ = ['chunk_kda_hif8', 'chunk_kda_mxfp8']
