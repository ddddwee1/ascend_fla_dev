"""Independent CPU E4M3FN/E8M0 quantization and KDA policy reference.

Imports no kernel, PyPTO or accelerator. Shared CPU recurrence/chunk algebra
uses decoded external bytes. Ideal FP32 exp/products plus disclosed rounding
model the policy, not exact hardware instruction order. Frozen empirical
budgets qualify only the documented finite calibration domain.
"""
from .codec import MAG, decode, scale


POLICY_VERSION = 'native-lowbit-score-normalized-two-part-transport-v5'
NUMERICAL_BUDGET = {'o': {'primary_D_vs_FLA': {'rms_normalized_error': 0.0527, 'max_abs': 0.000146},
       'secondary_D_vs_Q': {'rms_normalized_error': 0.000424, 'max_abs': 4.4e-06},
       'quality_Q_vs_FLA': {'rms_normalized_error': 0.0523, 'max_abs': 0.000142}},
 'ht': {'primary_D_vs_FLA': {'rms_normalized_error': 0.00794, 'max_abs': 0.000247},
        'secondary_D_vs_Q': {'rms_normalized_error': 2.33e-05, 'max_abs': 3.8e-05},
        'quality_Q_vs_FLA': {'rms_normalized_error': 0.00791, 'max_abs': 0.000209}}}

# Frozen v2 budget origin, retained unchanged for the v4 challenge.
# The calibration source hashes below are historical, not v4 qualification.
# Provenance is data, never a runtime loader.
NUMERICAL_BUDGET_METADATA = {'schema': 'kda-frozen-numerical-acceptance/1',
 'frozen_at_utc': '2026-11-12T23:25:51Z',
 'approved_draft_sha256': '3ed5edff0f822d2371c9281575a52b690ac5ca6bf98a2224f96fbd6e7aa21894',
 'budget_origin_policy_version': 'native-lowbit-single-fp16-residual-v2',
 'current_policy_qualification': 'v5_not_executed',
 'source_identity_role': 'historical_v2_budget_origin_only',
 'source_aggregate_sha256': '497fb1066b255bd5b3e8c725ee1f385fa5fe80ec6c3ebf9702f6951c9c887d42',
 'source_manifest_sha256': '93e1d79620a944ba3b24ac73f42d37a25069a3f342d8cc5e6e869d32f9198dd2',
 'fla_commit': 'e52dbc0ea19d3a40d7ab7f9eed855d2b473994d2',
 'fla_source_sha256': '60a32285d4b67068ff633b48bbe8ab31028066d24f00d27e12199a88fc73f016',
 'calibration': {'official_cpu_cases': 472,
                 'native_unique_cases': 48,
                 'native_shapes_per_format': 24,
                 'native_stream_repeats': 4,
                 'native_total_calls': 52,
                 'previous_native_calls': 4},
 'heldout_status': 'not_executed_at_freeze',
 'claim_scope': 'Empirical envelope on finite qualified domain; no universal accuracy, '
                'model-quality or performance claim.',
 'policy': {'fixed_reference_rms_floor': 9.5367431640625e-07,
            'headroom': 1.25,
            'rounding': 'toward positive infinity,3 significant digits via Decimal',
            'joint_gate': 'both rms_normalized_error AND max_abs; '
                          'allfinite/ABI/domain/reject/stream/reproducibility separate',
            'primary_formula': 'ceil3sig(1.25*(P_CPU472_on_FLA_floor+I_native48_on_SAME_FLA_floor)+max_CPU472_S_ind_minus_FLA_uncertainty)',
            'primary_abs_formula': 'ceil3sig(1.25*(maxabs_CPU472_Q_minus_FLA+maxabs_native48_D_minus_Q)+maxabs_CPU472_S_ind_minus_FLA)',
            'secondary_formula': 'ceil3sig(1.25*max_native48_D_minus_Q_on_OWN_Q_floor);abs '
                                 'similarly; extra margin0',
            'quality_formula': 'ceil3sig(1.25*P_CPU472+max_CPU472_S_ind_minus_FLA_uncertainty);abs '
                               'similarly',
            'interpretation': 'Empirical candidate envelope challenged by heldout; measured-array '
                              'triangle inequality exact;1.25 headroom and oracle allowance '
                              'empirical, not universal all-value/native-operation bound. Oracle '
                              'allowance conservatively double counts part of primary discrepancy; '
                              'secondary observedI includes native/CPU rounding.',
            'native_scope': 'A5 Ascend950PR_957b, privateCANN9.2.0, declared block1; repeated '
                            'default/nondefault streams, not differentblockdims.'},
 'bound_inputs': {'cpu472_jsonl_sha256': '21bdbb6b3a62c2dccc75e841903632663090f374e40c59d5bfb276248140e5e9',
                  'native52_receipt_sha256': '11bf511369c7cea95356a59d425104e8a533ac4aa6223bdc26500dd93663623a',
                  'native52_result_sha256': '84e46f8416e5c52dd30ffb53e36444d5a4d703af42c3c6f13d53aee9ef13fde4',
                  'native4_receipt_sha256': '9797df8f68b936ae7b3320ec02c2fc53652876497b26e52e79c3f433ce5b90d3',
                  'native4_result_sha256': '26b1aed0f9c27696930e30485d045cb87fc8f4ed81e5fd026881c557c85cceef',
                  'negative_controls_jsonl_sha256': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
                  'negative_controls_receipt_sha256': '886efd865a0a58f8d57221f8b495789a4964dfdce4b43301fb26e67a053a0012'},
 'format': 'mxfp8',
 'calibration_terms': {'o': {'P_FLA_rms_max': 0.041785745657606274,
                             'P_abs_max': 0.00011312775313854218,
                             'I_common_FLA_rms_max': 0.0003392072539427937,
                             'I_own_Q_rms_max': 0.0003388001048471088,
                             'I_abs_max': 3.5189295886084437e-06,
                             'oracle_FLA_rms_allowance': 7.952516264823248e-06,
                             'oracle_abs_allowance': 5.774199962615967e-08},
                       'ht': {'P_FLA_rms_max': 0.0063237619566547405,
                              'P_abs_max': 0.00016649067401885986,
                              'I_common_FLA_rms_max': 1.856264662001503e-05,
                              'I_own_Q_rms_max': 1.8562622537362727e-05,
                              'I_abs_max': 3.0396506190299988e-05,
                              'oracle_FLA_rms_allowance': 3.84352878385142e-06,
                              'oracle_abs_allowance': 1.4901161193847656e-07}}}


def _cpu_fp32(value):
    import torch
    if value.device.type != 'cpu' or value.dtype != torch.float32:
        raise ValueError('MX reference requires CPU FP32 input')


class E4Finite:
    """Independent nearest-finite tie-even encoding, signed zero, saturation."""
    def __init__(self):
        import torch
        self.mag = torch.tensor(MAG, dtype=torch.float32)
        self.table = torch.tensor([decode(c) for c in range(256)], dtype=torch.float32)

    def codes(self, value):
        import torch
        _cpu_fp32(value)
        if not bool(torch.isfinite(value).all()):
            raise ValueError('finite-only E4M3FN encoder contract')
        u = value.abs().contiguous()
        upper = torch.searchsorted(self.mag, u).clamp(0, 126)
        lower = (upper - 1).clamp(0, 126)
        da = (u - self.mag[lower]).abs()
        db = (self.mag[upper] - u).abs()
        up = (db < da) | ((db == da) & ((upper & 1) == 0))
        index = torch.where(up, upper, lower)
        return (index + 128 * torch.signbit(value).long()).to(torch.uint8)

    def __call__(self, value, inverse, scales):
        import torch
        for x in (value, inverse, scales):
            _cpu_fp32(x)
        normalized = value * inverse
        half = normalized.half()
        if not bool(torch.isfinite(half).all()):
            raise ValueError('MX reference nonfinite FP16 intermediate')
        codes = self.codes(half.float())
        return normalized, half, codes, self.table[codes.long()] * scales


def scale_values(codes):
    import torch
    if codes.device.type != 'cpu' or codes.dtype != torch.uint8:
        raise ValueError('MX reference requires CPU uint8 scale codes')
    if not bool(((codes >= 126) & (codes <= 128)).all()):
        raise ValueError('MX reference scale codes must be 126/127/128')
    return torch.tensor([0.5, 1.0, 2.0], dtype=torch.float32)[codes.long() - 126]


def decode_input(payload, scales):
    import torch
    if payload.device.type != 'cpu' or payload.dtype != torch.uint8:
        raise ValueError('MX reference requires CPU uint8 E4M3FN carriers')
    if tuple(scales.shape) != tuple(payload.shape[:-1]) + (4,) or payload.shape[-1] != 128:
        raise ValueError('MX reference requires four K/V32 scales per128 channels')
    table = torch.tensor([decode(c) for c in range(256)], dtype=torch.float32)
    return table[payload.long()] * scale_values(scales).repeat_interleave(32, dim=-1)


def decoded_inputs(carriers):
    return {name: decode_input(carriers[name], carriers['scale_' + name])
            if name in ('q', 'k', 'v') else carriers[name]
            for name in ('q', 'k', 'v', 'g', 'beta', 'h0')}


def logical_scales(phase):
    """Independent logical reduction-K32 policy; never external input scales.

    Acode[m,r]=126+(m+r+phase)%3, Bcode[r,n]=126+(2*r+n+2*phase)%3.
    Physical serialization is two K64 panels of [64,2] bytes per operand.
    """
    import torch
    if phase not in (0, 1, 2):
        raise ValueError('MX score phase must be 0/1/2')
    m, r, n = torch.arange(64)[:, None], torch.arange(4), torch.arange(64)[None, :]
    left = (126 + (m + r[None, :] + phase) % 3).to(torch.uint8)
    right = (126 + (2 * r[:, None] + n + 2 * phase) % 3).to(torch.uint8)
    sa = torch.stack([left[:, :2], left[:, 2:]])
    sb = torch.stack([right[:2].T, right[2:].T]).contiguous()
    return (sa, sb, scale_values(left).repeat_interleave(32, dim=1),
            scale_values(right).repeat_interleave(32, dim=0))


def physical_scale_dense(physical, side):
    import torch
    if tuple(physical.shape) != (2, 64, 2):
        raise ValueError('expected two128-byte K64 scale planes')
    groups = torch.stack([physical[g // 2, :, g % 2] for g in range(4)], dim=1)
    values = scale_values(groups)
    if side == 'left':
        return values.repeat_interleave(32, dim=1)
    if side == 'right':
        return values.T.repeat_interleave(32, dim=0)
    raise ValueError('scale side must be left/right')


def _common_reference():
    from ascend_fla.ops.kda_fwd import _hif8_module
    return _hif8_module('reference')


def recurrence(values):
    return _common_reference().recurrence(values)


def normalized_pair(value, name='', trace=None, coordinates=None):
    """Independent CPU POLICY pair; no device helpers or measured snapshots.

    Exact binary64 powers avoid an intermediate FP32 2**149 infinity. Each
    transformed value/residual is explicitly FP32 before the RNE16 cast.
    Gradual-underflow reference semantics are not a native FTZ claim.
    """
    import math
    import torch
    if value.device.type != 'cpu' or value.dtype != torch.float32:
        raise ValueError('normalized policy requires CPU FP32 source')
    if not bool(torch.isfinite(value).all()):
        raise ValueError('normalized policy requires finite source')
    maximum = float(torch.amax(torch.abs(value)))
    exponent = math.frexp(maximum)[1] if maximum else 0
    normalized = (value.double() * math.ldexp(1.0, -exponent)).float()
    high = normalized.half().float()
    residual = normalized - high
    low = (residual * 65536.0).half().float()
    result = dict(high=high, low=low, exponent=exponent)
    if trace is not None:
        trace.setdefault('pair_splits', []).append(dict(
            name=name, coordinates=coordinates, source=value.clone(),
            normalized=normalized, residual=residual, **result))
    return result


def pair_product(left, right, name='', trace=None, coordinates=None):
    """Four ideal FP32 contractions, individual FP32 ldexp, ordered FP32 sum."""
    import math
    hh = left['high'].matmul(right['high'])
    hl = left['high'].matmul(right['low'])
    lh = left['low'].matmul(right['high'])
    ll = left['low'].matmul(right['low'])
    exponent = left['exponent'] + right['exponent']
    terms = [(part.double() * math.ldexp(1.0, exponent - shift)).float()
             for part, shift in ((hh, 0), (hl, 16), (lh, 16), (ll, 32))]
    out = ((terms[0] + terms[1]) + terms[2]) + terms[3]
    if trace is not None:
        trace.setdefault('pair_products', []).append(dict(
            name=name, coordinates=coordinates, left=left, right=right,
            hh=hh, hl=hl, lh=lh, ll=ll, terms=terms, out=out))
    return out


def chunk_graph(values, *, quantized=False, trace=None):
    encoder = E4Finite() if quantized else None

    def score_quantizer(value, site, b, hv, chunk):
        phase = (hv + 2 * chunk) % 3
        sa, sb, ls, rs = logical_scales(phase)
        right = site == 'Kminus_for_F_J'
        source, scales = (value.T.contiguous(), rs) if right else (value, ls)
        normalized, half, payload, result = encoder(source, 1.0 / scales, scales)
        if trace is not None:
            trace.setdefault('mx_sites', []).append(dict(
                b=b, hv=hv, chunk=chunk, site=site, phase=phase,
                source=source, normalized=normalized, half=half,
                codes=payload, scale=sb if right else sa, decoded=result))
        return result.T.contiguous() if right else result

    return _common_reference().chunk_graph(values, quantized=quantized, trace=trace,
                                           score_quantizer=score_quantizer if quantized else None,
                                           pair_split=normalized_pair if quantized else None,
                                           pair_mm=pair_product if quantized else None)


def metric(got, reference):
    return _common_reference().metric(got, reference)
