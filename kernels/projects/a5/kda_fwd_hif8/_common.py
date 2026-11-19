"""Metadata and allocation/launch helpers; importing this module needs no NPU."""
from dataclasses import dataclass


CHUNK = 64
FEATURE = 128
SCALE = FEATURE ** -0.5
# GM tile loads/stores use complete 32-byte datablocks. All physical row
# pitches are multiples of 32; nonzero storage offsets are allowed if aligned.
ALIGNMENT = 32


@dataclass(frozen=True)
class Shape:
    B: int
    T: int
    H: int
    HV: int

    @property
    def C(self):
        return self.T // CHUNK

    @property
    def group(self):
        return self.HV // self.H


def validate_shapes(shapes):
    """Pure metadata contract, also usable without torch or device imports."""
    q = tuple(shapes['q'])
    v = tuple(shapes['v'])
    if len(q) != 4 or len(v) != 4:
        raise ValueError('HiF8 KDA: q and v must have rank 4')
    B, T, H, K = q
    BV, TV, HV, V = v
    if (B not in (1, 2) or T not in (64, 128, 192)
            or (H, HV) not in ((1, 1), (1, 2), (2, 2), (2, 4))
            or K != FEATURE or V != FEATURE or BV != B or TV != T):
        raise ValueError('HiF8 KDA: unsupported shape; require B=1/2, T=64/128/192, '
                         '(H,HV)=(1,1)/(1,2)/(2,2)/(2,4), K=V=128')
    expected = dict(q=q, k=q, v=v, g=v, beta=(B, T, HV), h0=(B, HV, FEATURE, FEATURE))
    for name, shape in expected.items():
        if tuple(shapes[name]) != shape:
            raise ValueError(f'HiF8 KDA: {name} shape must be {shape}')
    return Shape(B, T, H, HV)


def validate_physical_storage(inputs, *, operator='HiF8 KDA'):
    """Query storage tags, accepting legacy int or the canonical backend enum.

    ND (2) and ordinary rank4 NCHW (0) describe this dense-input ABI. Canonical
    enum identity follows torch_npu.npu._format.Format's captured IntEnum API.
    No arbitrary integer coercion, object repr, conversion or fallback is used.
    """
    import enum
    import sys
    import types
    try:
        import torch_npu
    except ImportError as error:
        raise RuntimeError(f'{operator}: torch_npu.get_npu_format is required') from error
    getter = getattr(torch_npu, 'get_npu_format', None)
    if not callable(getter):
        raise RuntimeError(f'{operator}: torch_npu.get_npu_format is required')
    formats = {}
    for name, tensor in inputs.items():
        try:
            physical_format = getter(tensor)
        except Exception as error:
            raise ValueError(f'{operator}: cannot verify {name} physical NPU format') from error
        if type(physical_format) is int:
            code = physical_format  # Legacy API; bool/int subclasses are excluded.
        else:
            owner = sys.modules.get('torch_npu.npu._format')
            canonical = vars(torch_npu).get('Format')
            valid = (type(owner) is types.ModuleType
                     and type(canonical) is type(enum.IntEnum)
                     and vars(owner).get('Format') is canonical
                     and canonical.__module__ == 'torch_npu.npu._format'
                     and canonical.__bases__ == (enum.IntEnum,))
            if valid:
                members = canonical.__members__
                valid = all(type(members.get(key)) is canonical
                            and int.__int__(members[key]) == value
                            for key, value in (('NCHW', 0), ('ND', 2), ('FRACTAL_NZ', 29)))
            if not valid or type(physical_format) is not canonical:
                raise ValueError(f'{operator}: {name} has unsupported physical NPU format representation')
            code = int.__int__(physical_format)  # Explicit base operation, not __int__ dispatch.
        if not (code == 2 or code == 0 and len(tensor.shape) == 4):
            raise ValueError(f'{operator}: {name} must use dense ND (2) or rank4 NCHW (0) physical storage; '
                             f'got {code}')
        formats[name] = code
    return formats


def validate_inputs(inputs, *, scale, block_dim, device):
    import torch
    if device != 'a5':
        raise ValueError('HiF8 KDA: device must be a5')
    if type(block_dim) is not int or block_dim != 1:
        raise ValueError('HiF8 KDA: block_dim must be 1')
    if scale is not None and (type(scale) not in (float, int) or scale != SCALE):
        raise ValueError('HiF8 KDA: scale must be None or 128**-0.5')
    for name, tensor in inputs.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f'HiF8 KDA: {name} must be a torch.Tensor')
    shape = validate_shapes({n: tuple(t.shape) for n, t in inputs.items()})
    for name, tensor in inputs.items():
        dtype = torch.uint8 if name in ('q', 'k', 'v') else torch.float32
        if tensor.dtype != dtype:
            raise TypeError(f'HiF8 KDA: {name} dtype must be {dtype}')
        if tensor.device.type != 'npu' or tensor.device != inputs['q'].device:
            raise ValueError(f'HiF8 KDA: {name} must be on the same NPU as q')
        if not tensor.is_contiguous():
            raise ValueError(f'HiF8 KDA: {name} must be contiguous')
        if tensor.data_ptr() % ALIGNMENT:
            raise ValueError(f'HiF8 KDA: {name} data pointer must be 32-byte aligned')
        if tensor.requires_grad:
            raise ValueError(f'HiF8 KDA: {name} must not require gradients')
    validate_physical_storage(inputs)
    return shape


VALUE_ERRORS = {
    1: 'HiF8 KDA: q decoded values must be finite and within [-1/16,1/16]',
    2: 'HiF8 KDA: k decoded values must be finite and within [-1/16,1/16]',
    3: 'HiF8 KDA: v decoded values must be finite and within [-1/4,1/4]',
    4: 'HiF8 KDA: g values must be finite and within [-1/64,0]',
    5: 'HiF8 KDA: beta values must be finite and within [0,1]',
    6: 'HiF8 KDA: h0 values must be finite and within [-1/4,1/4]',
    7: 'HiF8 KDA: nonfinite transport source or FP16 intermediate',
    8: 'HiF8 KDA: nonfinite output or final state',
}


def read_status(status, stream):
    """Only a 256-byte error record crosses to host; tensor values stay native."""
    stream.synchronize()
    codes = status.cpu().tolist()
    failures = [int(code) for code in codes if code]
    if failures:
        code = min(failures)
        if code not in VALUE_ERRORS:
            raise RuntimeError('HiF8 KDA: invalid native validation status')
        error = ValueError if code <= 6 else FloatingPointError
        raise error(VALUE_ERRORS[code])
