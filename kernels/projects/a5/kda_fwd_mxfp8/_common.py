"""Pure metadata validation; shares the fixed KDA shape contract lazily."""


def shared(suffix):
    from ascend_fla.ops.kda_fwd import _hif8_module
    return _hif8_module(suffix)


def validate_shapes(shapes):
    shape = shared('_common').validate_shapes(shapes)
    for name, heads in (('scale_q', shape.H), ('scale_k', shape.H), ('scale_v', shape.HV)):
        expected = (shape.B, shape.T, heads, 4)
        if tuple(shapes[name]) != expected:
            raise ValueError(f'MXFP8 KDA: {name} shape must be {expected}; four logical K/V32 scales')
    return shape


def validate_inputs(inputs, *, scale, block_dim, device):
    import torch
    common = shared('_common')
    if device != 'a5':
        raise ValueError('MXFP8 KDA: device must be a5')
    if type(block_dim) is not int or block_dim != 1:
        raise ValueError('MXFP8 KDA: block_dim must be 1')
    if scale is not None and (type(scale) not in (float, int) or scale != common.SCALE):
        raise ValueError('MXFP8 KDA: scale must be None or 128**-0.5')
    for name, tensor in inputs.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f'MXFP8 KDA: {name} must be a torch.Tensor')
    shape = validate_shapes({n: tuple(t.shape) for n, t in inputs.items()})
    for name, tensor in inputs.items():
        dtype = torch.uint8 if name in ('q', 'k', 'v', 'scale_q', 'scale_k', 'scale_v') else torch.float32
        if tensor.dtype != dtype:
            raise TypeError(f'MXFP8 KDA: {name} dtype must be {dtype}')
        if tensor.device.type != 'npu' or tensor.device != inputs['q'].device:
            raise ValueError(f'MXFP8 KDA: {name} must be on the same NPU as q')
        if not tensor.is_contiguous():
            raise ValueError(f'MXFP8 KDA: {name} must be contiguous')
        if tensor.data_ptr() % common.ALIGNMENT:
            raise ValueError(f'MXFP8 KDA: {name} data pointer must be 32-byte aligned')
        if tensor.requires_grad:
            raise ValueError(f'MXFP8 KDA: {name} must not require gradients')
    common.validate_physical_storage(inputs, operator='MXFP8 KDA')
    return shape


def read_status(status, stream):
    """Copy only the native 256-byte status, never input/output tensor data."""
    stream.synchronize()
    failures = [int(code) for code in status.cpu().tolist() if code]
    if failures:
        code = min(failures)
        if code == 9:
            raise ValueError('MXFP8 KDA: scale_q/k/v codes must be 126, 127 or 128')
        errors = shared('_common').VALUE_ERRORS
        if code not in errors:
            raise RuntimeError('MXFP8 KDA: invalid native validation status')
        error = ValueError if code <= 6 else FloatingPointError
        raise error(errors[code].replace('HiF8 KDA:', 'MXFP8 KDA:'))
