"""Current-stream orchestration with native validation and fresh outputs.

No host tensor mathematics. All allocations remain live through status sync.
Private verification may pass a trace dict; the public result is only (o, ht).
"""
from ._common import read_status, shared, validate_inputs


def execute(q, k, v, g, beta, h0, shape, *, scale_q, scale_k, scale_v, trace=None):
    import torch
    from . import kernel as native
    common = shared('kernel')
    stream = torch.npu.current_stream(q.device)
    retained = []
    status = torch.empty((64,), dtype=torch.int32, device=q.device)
    retained.append(status)

    def empty(shape, dtype=torch.float32):
        value = torch.empty(shape, dtype=dtype, device=q.device)
        retained.append(value)
        return value

    def launch(label, function, *args):
        if trace is not None:
            trace.setdefault('schedule', []).append(label)
        function[None, 1](*args)

    def check(value, lower, upper, code):
        launch('validation/' + str(code), common.check_range,
               value.reshape(-1), status, lower, upper, code)

    def decode(label, payload, scales):
        planes = empty((payload.numel() // 256, 4, 64))
        decoded = empty(tuple(payload.shape))
        dense = empty(tuple(payload.shape))
        launch(label + '/E4_decode_planes', native.decode_planes, payload.reshape(-1, 256), planes)
        launch(label + '/restore_logical_order', native.reorder_planes, planes, decoded.reshape(-1))
        launch(label + '/native_E8_scale', native.input_scale, decoded.reshape(-1), scales.reshape(-1, 4), dense.reshape(-1))
        if trace is not None:
            trace.setdefault('decoded_inputs', {})[label] = dense
        return dense

    def quant(label, value):
        half = empty(tuple(value.shape), torch.float16)
        launch(label + '/FP32_to_FP16_RINT', common.narrow_half, value.reshape(-1, 128), half.reshape(-1, 128))
        launch(label + '/finite_FP16', common.check_half, half.reshape(-1), status)
        if trace is not None:
            trace.setdefault('quantization_snapshots', []).append((label, value, half, None))
        return half

    def mx_quant(label, value, inverse, scales, side, phase):
        normalized = empty(tuple(value.shape))
        half = empty(tuple(value.shape), torch.float16)
        widened = empty(tuple(value.shape))
        codes = empty(tuple(value.shape), torch.uint8)
        ctrl = empty((6,), torch.int64)
        launch(label + '/FP32_inverse_scale_FP16_RNE', native.scale_narrow,
               value.reshape(64, 128), inverse.reshape(64, 128), normalized.reshape(64, 128), half.reshape(64, 128))
        launch(label + '/finite_FP16', common.check_half, half.reshape(-1), status)
        launch(label + '/FP16_exact_FP32_widen', native.widen_half_a, half.reshape(64, 128), widened.reshape(64, 128))
        launch(label + '/FP32_E4M3FN_ROUND_R_sat', native.encode_f32, widened.reshape(128, 64), codes.reshape(128, 64), ctrl)
        if trace is not None:
            trace.setdefault('controls', []).append((label, ctrl))
            trace.setdefault('mx_quantization_snapshots', []).append(dict(
                name=label, source=value, inverse=inverse, scale=scales,
                normalized=normalized, half=half, widened=widened,
                codes=codes, side=side, phase=phase))
        return codes

    def score(label, a, b, sa, sb):
        out = empty((64, 64))
        # Storage-sharing contiguous K64 panels; no host tensor computation.
        sa0, sa1 = sa[0].reshape(64, 1, 2), sa[1].reshape(64, 1, 2)
        sb0, sb1 = sb[0].reshape(1, 64, 2), sb[1].reshape(1, 64, 2)
        launch(label + '/MXFP8_Cube_FP32_acc', native.mx_score, a, b, sa0, sa1, sb0, sb1, out)
        if trace is not None:
            trace.setdefault('score_snapshots', []).append(dict(
                name=label, a=a, b=b, scale_a=sa, scale_b=sb, out=out))
        return out

    def transpose(label, payload):
        if payload.dtype == torch.float32:
            function, suffix = native.transpose_f32, '/native_FP32_transpose'
        elif payload.dtype == torch.float16:
            function, suffix = common.transpose_half, '/native_FP16_transpose'
        else:
            raise ValueError('transpose expects FP32 or FP16 elements')
        out = empty((payload.shape[1], payload.shape[0]), payload.dtype)
        launch(label + suffix, function, payload, out)
        return out

    def mm(label, a, b):
        if a.dtype != b.dtype or a.dtype != torch.float16 or a.shape[1] != b.shape[0]:
            raise ValueError('Cube requires matching paired FP16 operands and K')
        if any(d not in (64, 128) for d in (*a.shape, *b.shape)):
            raise RuntimeError('MXFP8 KDA: invalid internal Cube dimensions')
        out = empty((a.shape[0], b.shape[1]))
        function = common.cube_mm_f16
        precision = 'FP16'
        launch(label + '/' + precision + '_Cube_FP32_acc', function, a, b, out)
        return out

    def score_parts(label, source, payload, inverse):
        planes = empty((32, 4, 64))
        decoded = empty(tuple(source.shape))
        high = empty(tuple(source.shape))
        residual = empty(tuple(source.shape))
        launch(label + '/actual_E4_high_decode', native.decode_planes, payload.reshape(32, 256), planes)
        launch(label + '/restore_high_logical_order', native.reorder_planes, planes, decoded.reshape(-1))
        launch(label + '/actual_internal_E8_scale', native.restore_score_scale,
               decoded.reshape(-1), inverse.reshape(-1), high.reshape(-1))
        # Both operands have8192 contiguous elements. Reshaping [128,64] to
        # [64,128] preserves linear element i, so shared subtraction is exact
        # in address mapping; it does not transpose or change RHS scale axes.
        launch(label + '/original_FP32_minus_actual_high', common.residual,
               source.reshape(64, 128), high.reshape(64, 128), residual.reshape(64, 128))
        high_half = quant(label + '/high', high)
        residual_half = quant(label + '/residual', residual)
        if trace is not None:
            trace.setdefault('score_decompositions', []).append(dict(
                name=label, source=source, payload=payload, inverse=inverse, high=high,
                high_half=high_half, residual=residual, residual_half=residual_half))
        return high_half, residual_half

    def compensate(label, base, left, right):
        high_a, residual_a = left
        high_b, residual_b = right
        c1 = mm(label + '/high_x_residual', high_a, residual_b)
        c2 = mm(label + '/residual_x_high', residual_a, high_b)
        c3 = mm(label + '/residual_x_residual', residual_a, residual_b)
        out = empty((64, 64))
        launch(label + '/base_plus_c1_plus_c2_plus_c3_FP32', common.combine_score, base, c1, c2, c3, out)
        return out

    def pair(label, source):
        # All scale data stays on device; host consumes only shape/dtype metadata.
        partial = empty((64,))
        exponent = empty((1,), torch.int32)
        high = empty(tuple(source.shape), torch.float16)
        low = empty(tuple(source.shape), torch.float16)
        launch(label + '/partial_absmax_finite', common.pair_partial_max,
               source.reshape(-1), partial, status)
        launch(label + '/zero_safe_exponent', common.pair_exponent, partial, exponent)
        launch(label + '/normalized_RNE16_pair', common.split_pair,
               source.reshape(-1), exponent, high.reshape(-1), low.reshape(-1))
        launch(label + '/high/finite_FP16', common.check_half, high.reshape(-1), status)
        launch(label + '/low/finite_FP16', common.check_half, low.reshape(-1), status)
        result = dict(high=high, low=low, exponent=exponent)
        if trace is not None:
            trace.setdefault('pair_splits', []).append(dict(
                name=label, source=source, partial=partial, **result))
        return result

    def pair_product(label, left, right):
        hh = mm(label + '/hh', left['high'], right['high'])
        hl = mm(label + '/hl', left['high'], right['low'])
        lh = mm(label + '/lh', left['low'], right['high'])
        ll = mm(label + '/ll', left['low'], right['low'])
        out = empty((left['high'].shape[0], right['high'].shape[1]))
        launch(label + '/restore_four_terms_FP32', common.combine_pair,
               hh.reshape(-1), hl.reshape(-1), lh.reshape(-1), ll.reshape(-1),
               left['exponent'], right['exponent'], out.reshape(-1))
        if trace is not None:
            trace.setdefault('pair_products', []).append(dict(
                name=label, left=left, right=right, hh=hh, hl=hl, lh=lh, ll=ll, out=out))
        return out

    completed = False
    try:
        launch('validation/init', common.init_status, status)
        # Reject all unsupported E8 codes before any decoder or scale consumer.
        for name, scales in (('scale_q', scale_q), ('scale_k', scale_k), ('scale_v', scale_v)):
            launch('validation/' + name, native.check_scale_codes, scales.reshape(-1), status)
        read_status(status, stream)
        # Decoding and validation are native. Unsupported values fail before any
        # recurrence consumer; only the error record is copied to the host.
        qdq, kdq, vdq = decode('q', q, scale_q), decode('k', k, scale_k), decode('v', v, scale_v)
        for value, lower, upper, code in (
            (qdq, -1/16, 1/16, 1), (kdq, -1/16, 1/16, 2),
            (vdq, -1/4, 1/4, 3), (g, -1/64, 0.0, 4),
            (beta, 0.0, 1.0, 5), (h0, -1/4, 1/4, 6),
        ):
            check(value, lower, upper, code)
        read_status(status, stream)
        o = empty(tuple(v.shape))
        ht = empty(tuple(h0.shape))
        # The same validated metadata determines host scheduling, device load/store
        # coordinates, GQA mapping, output extents and final-chunk selection.
        for b in range(shape.B):
            for hv in range(shape.HV):
                h = hv // shape.group
                state = h0.reshape(shape.B * shape.HV, 128, 128)[b * shape.HV + hv]
                for chunk in range(shape.C):
                    prefix = f'b{b}/hv{hv}/chunk{chunk}'
                    start = chunk * 64
                    G = empty((64, 128))
                    transforms = [empty((64, 128)) for _ in range(6)]
                    qp, kp, km, qa, ka, kt = transforms
                    vc, bc = empty((64, 128)), empty((1, 64))
                    launch(prefix + '/gate_cumsum_FP32', common.scan_gate, g, G, b, start, hv)
                    launch(prefix + '/balanced_and_absolute_factors_FP32', common.prepare_rows,
                           qdq, kdq, G, *transforms, b, start, h)
                    launch(prefix + '/gather_prepared_v_beta', common.gather_inputs, vdq, beta, vc, bc, b, start, hv)
                    sa, sb = empty((2, 64, 2), torch.uint8), empty((2, 64, 2), torch.uint8)
                    ia, ib = empty((64, 128)), empty((128, 64))
                    phase = (hv + 2 * chunk) % 3
                    launch(prefix + '/native_K32_scale_inverse', native.score_scales, sa, sb, ia, ib, phase)
                    km_t = transpose(prefix + '/Kminus_T', km)
                    km8 = mx_quant(prefix + '/Kminus_for_F_J', km_t, ib, sb, 'right', phase)
                    kp8 = mx_quant(prefix + '/Kplus_for_F', kp, ia, sa, 'left', phase)
                    qp8 = mx_quant(prefix + '/Qplus_for_J', qp, ia, sa, 'left', phase)
                    Fbase = score(prefix + '/F', kp8, km8, sa, sb)
                    Jbase = score(prefix + '/J', qp8, km8, sa, sb)
                    # Share the original right payload, scale and decomposition.
                    right = score_parts(prefix + '/Kminus_for_F_J', km_t, km8, ib)
                    F = compensate(prefix + '/F_compensation', Fbase,
                                   score_parts(prefix + '/Kplus_for_F', kp, kp8, ia), right)
                    J = compensate(prefix + '/J_compensation', Jbase,
                                   score_parts(prefix + '/Qplus_for_J', qp, qp8, ia), right)
                    L, lower_j, A = empty((64, 64)), empty((64, 64)), empty((64, 64))
                    launch(prefix + '/strict_L_inclusive_J_select', common.mask_scores, F, J, bc, L, lower_j)
                    launch(prefix + '/native_unit_lower_solve', common.triangular_solve, L, bc, A)
                    # V5: nine normalized operand pairs, shared by identity.
                    Ap = pair(prefix + '/A_for_W_U', A)
                    Kap = pair(prefix + '/Kabs_for_W', ka)
                    Vp = pair(prefix + '/v_for_U', vc)
                    W = pair_product(prefix + '/W', Ap, Kap)
                    U = pair_product(prefix + '/U', Ap, Vp)
                    Sp = pair(prefix + '/old_FP32_state_for_WS_QS', state)
                    Wp = pair(prefix + '/W_for_WS', W)
                    Qap = pair(prefix + '/Qabs_for_QS', qa)
                    WS = pair_product(prefix + '/WS', Wp, Sp)
                    QS = pair_product(prefix + '/QS', Qap, Sp)
                    D = empty((64, 128))
                    launch(prefix + '/D_equals_U_minus_WS_FP32', common.residual, U, WS, D)
                    Dp = pair(prefix + '/D_for_JD_KtD', D)
                    Jp = pair(prefix + '/Jlower_for_JD', lower_j)
                    JD = pair_product(prefix + '/JD', Jp, Dp)
                    launch(prefix + '/output_scale_after_DQ', common.output_rows, QS, JD, o, b, start, hv)
                    Ktp = pair(prefix + '/Ktail_for_KtD', kt)
                    KtpT = dict(high=transpose(prefix + '/Ktail_high_T', Ktp['high']),
                                low=transpose(prefix + '/Ktail_low_T', Ktp['low']),
                                exponent=Ktp['exponent'])
                    update = pair_product(prefix + '/KtD', KtpT, Dp)
                    # Both old-state Cube consumers have completed before this ordered
                    # kernel is reached; state itself remains FP32 and is never overwritten.
                    new_state = ht.reshape(shape.B * shape.HV, 128, 128)[b * shape.HV + hv] if chunk == shape.C - 1 else empty((128, 128))
                    launch(prefix + '/state_decay_add_FP32', common.update_state, state, update, G, new_state)
                    state = new_state
        check(o, -3.4028234663852886e38, 3.4028234663852886e38, 8)
        check(ht, -3.4028234663852886e38, 3.4028234663852886e38, 8)
        # All three synchronizations are part of the checked API cost. No asynchronous
        # latency or graph-capture compatibility is claimed.
        read_status(status, stream)
        if trace is not None:
            trace['retained'] = retained
        completed = True
        return o, ht
    finally:
        # Keep raw-pointer workspaces alive even when a later JIT/launch raises.
        # Successful calls already synchronized while reading final status.
        if not completed:
            stream.synchronize()


def chunk_kda_mxfp8(q, k, v, g, beta, h0, *, scale_q, scale_k, scale_v,
                     scale=None, block_dim=1, device='a5'):
    """Checked exploratory A5 forward; see README.md for the bounded ABI.

    q/k/v are E4M3FN uint8 carriers; the required scale_q/k/v are uint8 E8M0
    codes in logical groups of32 channels. F/J use native MX bases plus three
    paired-FP16 residual cross products each. Return fresh FP32 (o, ht).
    """
    inputs = dict(q=q, k=k, v=v, g=g, beta=beta, h0=h0,
                  scale_q=scale_q, scale_k=scale_k, scale_v=scale_v)
    shape = validate_inputs(inputs, scale=scale, block_dim=block_dim, device=device)
    import torch
    with torch.npu.device(q.device):
        shared('_target').require_supported_target()
        shared('_target').require_configured_framework_target()
        return execute(q, k, v, g, beta, h0, shape,
                       scale_q=scale_q, scale_k=scale_k, scale_v=scale_v)
