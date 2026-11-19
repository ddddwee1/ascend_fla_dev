"""Independent CPU KDA recurrence and balanced chunk/policy algebra.

No device kernel, PyPTO, torch_npu, or production execution is imported. These
FP32 math helpers can also consume independently decoded MX inputs. The policy
graph models ideal FP32 products/exp and each disclosed narrowing boundary;
it is not a bit-exact hardware oracle. Frozen empirical budgets are metadata only.
"""
from .codec import FiniteHF8, decode


POLICY_VERSION = 'native-lowbit-score-normalized-two-part-transport-v5'
NUMERICAL_BUDGET = {'o': {'primary_D_vs_FLA': {'rms_normalized_error': 0.053, 'max_abs': 8.65e-05},
       'secondary_D_vs_Q': {'rms_normalized_error': 0.000425, 'max_abs': 2.21e-06},
       'quality_Q_vs_FLA': {'rms_normalized_error': 0.0526, 'max_abs': 8.43e-05}},
 'ht': {'primary_D_vs_FLA': {'rms_normalized_error': 0.00779, 'max_abs': 0.000137},
        'secondary_D_vs_Q': {'rms_normalized_error': 2.8e-05, 'max_abs': 2.63e-05},
        'quality_Q_vs_FLA': {'rms_normalized_error': 0.00777, 'max_abs': 0.000111}}}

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
 'format': 'hif8',
 'calibration_terms': {'o': {'P_FLA_rms_max': 0.04204053627401828,
                             'P_abs_max': 6.734579801559448e-05,
                             'I_common_FLA_rms_max': 0.0003402710148158861,
                             'I_own_Q_rms_max': 0.0003398653794419176,
                             'I_abs_max': 1.7632846720516682e-06,
                             'oracle_FLA_rms_allowance': 7.952516264823248e-06,
                             'oracle_abs_allowance': 5.774199962615967e-08},
                       'ht': {'P_FLA_rms_max': 0.0062057861150515556,
                              'P_abs_max': 8.828938007354736e-05,
                              'I_common_FLA_rms_max': 2.237124130468212e-05,
                              'I_own_Q_rms_max': 2.237218144070885e-05,
                              'I_abs_max': 2.1010637283325195e-05,
                              'oracle_FLA_rms_allowance': 3.84352878385142e-06,
                              'oracle_abs_allowance': 1.4901161193847656e-07}}}
SCALE = 128 ** -0.5


def _inputs(x):
    import torch
    if set(x) != {'q', 'k', 'v', 'g', 'beta', 'h0'}:
        raise ValueError('reference requires q/k/v/g/beta/h0')
    if any(t.device.type != 'cpu' or t.dtype != torch.float32 for t in x.values()):
        raise ValueError('reference requires CPU FP32 decoded inputs')
    B, T, H, K = x['q'].shape
    BV, TV, HV, V = x['v'].shape
    if (B != BV or T != TV or K != 128 or V != 128 or HV % H
            or T % 64 or x['k'].shape != x['q'].shape
            or x['g'].shape != x['v'].shape or x['beta'].shape != (B, T, HV)
            or x['h0'].shape != (B, HV, K, V)):
        raise ValueError('invalid decoded reference shapes')
    return B, T, H, HV


def decoded_inputs(carriers):
    """Decode actual public byte inputs for S/Q; retain prepared coefficients."""
    return {name: decode(value) if name in ('q', 'k', 'v') else value
            for name, value in carriers.items()}


def recurrence(x):
    """Token recurrence: per-key-channel decay, delta prediction, rank-1 update."""
    import torch
    B, T, H, HV = _inputs(x)
    state = x['h0'].clone()
    out = torch.empty_like(x['v'])
    mapping = torch.arange(HV) // (HV // H)
    for t in range(T):
        kt = x['k'][:, t, mapping].reshape(B * HV, 128)
        qt = x['q'][:, t, mapping].reshape(B * HV, 128)
        state = (state * x['g'][:, t].exp().unsqueeze(-1)).reshape(B * HV, 128, 128)
        prediction = torch.bmm(kt.unsqueeze(1), state).squeeze(1)
        delta = x['v'][:, t].reshape(B * HV, 128) - prediction
        beta_k = x['beta'][:, t].reshape(B * HV, 1) * kt
        state = (state + torch.bmm(beta_k.unsqueeze(-1), delta.unsqueeze(1))).reshape(B, HV, 128, 128)
        out[:, t] = torch.bmm((qt * SCALE).unsqueeze(1), state.reshape(B * HV, 128, 128)).reshape(B, HV, 128)
    return out, state


def compensated_score(source_a, source_b, high_a, high_b):
    """Policy model: native low-bit base plus three paired-FP16 products.

    Subtraction uses original FP32 operands, before their initial FP16 round.
    The decoded low-bit highs are FP16-exact for both bounded formats; this
    check prevents the CPU model silently modeling a different high product.
    FP16 residual subnormal behavior still requires native consumer evidence.
    """
    import torch
    ah, bh = high_a.half().float(), high_b.half().float()
    if not torch.equal(ah, high_a) or not torch.equal(bh, high_b):
        raise ValueError('decoded score high must be exactly FP16 representable')
    ra = (source_a - high_a).half().float()
    rb = (source_b - high_b).half().float()
    if not bool(torch.isfinite(ra).all()) or not bool(torch.isfinite(rb).all()):
        raise ValueError('reference nonfinite FP16 score residual')
    # Ideal FP32 model of the original native low-bit base. Native Cube order
    # and conversion underflow are measured separately from policy quality.
    base = high_a @ high_b
    return ((base + ah @ rb) + ra @ bh) + ra @ rb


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
    maximum = float(value.abs().max())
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
    hh = left['high'] @ right['high']
    hl = left['high'] @ right['low']
    lh = left['low'] @ right['high']
    ll = left['low'] @ right['low']
    exponent = left['exponent'] + right['exponent']
    terms = [(part.double() * math.ldexp(1.0, exponent - shift)).float()
             for part, shift in ((hh, 0), (hl, 16), (lh, 16), (ll, 32))]
    out = ((terms[0] + terms[1]) + terms[2]) + terms[3]
    if trace is not None:
        trace.setdefault('pair_products', []).append(dict(
            name=name, coordinates=coordinates, left=left, right=right,
            hh=hh, hl=hl, lh=lh, ll=ll, terms=terms, out=out))
    return out


def chunk_graph(x, *, quantized=False, trace=None, score_quantizer=None,
                pair_split=None, pair_mm=None):
    """Balanced chunk algebra; optional compensated low-bit F/J policy.

    The MX reference may provide ``score_quantizer(value, site, b, hv,
    chunk)`` returning independently decoded CPU FP32 operands. Transposition
    policy belongs to that format's reference; default HiF8 commutes with T.
    MX also supplies its own independent CPU pair split/product functions.
    With quantized=False this is a separate algebraic check of the recurrence.
    """
    import torch
    B, T, H, HV = _inputs(x)
    encoder = FiniteHF8() if quantized and score_quantizer is None else None
    output = torch.empty_like(x['v'])
    final = torch.empty_like(x['h0'])
    lower = torch.arange(64)[:, None] > torch.arange(64)[None, :]
    inclusive = torch.arange(64)[:, None] >= torch.arange(64)[None, :]
    eye = torch.eye(64, dtype=torch.float32)
    for b in range(B):
        for hv in range(HV):
            state = x['h0'][b, hv].clone()
            for chunk in range(T // 64):
                def narrow(name, value, score=False):
                    if not quantized:
                        return value
                    if score:
                        if score_quantizer is None:
                            half, payload, result = encoder(value)
                        else:
                            half = payload = None
                            result = score_quantizer(value, name, b, hv, chunk)
                    else:
                        half, payload = value.half(), None
                        if not bool(torch.isfinite(half).all()):
                            raise ValueError('reference nonfinite FP16 intermediate')
                        result = half.float()
                    if trace is not None:
                        trace.setdefault('sites', []).append(dict(
                            b=b, hv=hv, chunk=chunk, name=name,
                            fp32=value.clone(), fp16=half, payload=payload, decoded=result))
                    return result

                sl = slice(chunk * 64, (chunk + 1) * 64)
                h = hv // (HV // H)
                qi, ki, vi = x['q'][b, sl, h], x['k'][b, sl, h], x['v'][b, sl, hv]
                gi, bi = x['g'][b, sl, hv], x['beta'][b, sl, hv]
                G, accum = torch.empty_like(gi), torch.zeros(128, dtype=torch.float32)
                for row in range(64):
                    accum = accum + gi[row]
                    G[row] = accum
                mid = G[-1] * 0.5
                plus, minus = torch.exp(G - mid), torch.exp(mid - G)
                qp, kp, km = qi * plus, ki * plus, ki * minus
                qa, ka, kt = qi * torch.exp(G), ki * torch.exp(G), ki * torch.exp(G[-1] - G)
                km8 = narrow('Kminus_for_F_J', km, True)
                kp8 = narrow('Kplus_for_F', kp, True)
                qp8 = narrow('Qplus_for_J', qp, True)
                if quantized:
                    F = compensated_score(kp, km.T, kp8, km8.T)
                    J = compensated_score(qp, km.T, qp8, km8.T)
                else:
                    # Keep the independent unquantized algebra exact to its math.
                    F, J = kp @ km.T, qp @ km.T
                L = torch.where(lower, bi[:, None] * F, 0.0)
                Jlower = torch.where(inclusive, J, 0.0)
                # An independent library solve checks the native column-forward
                # substitution; no device solve implementation is reused.
                A = torch.linalg.solve_triangular(eye + L, torch.diag(bi), upper=False, unitriangular=True)
                if quantized:
                    split_policy = normalized_pair if pair_split is None else pair_split
                    mm_policy = pair_product if pair_mm is None else pair_mm
                    coord = (b, hv, chunk)
                    def split(name, source):
                        return split_policy(source, name, trace, coord)
                    def product(name, left, right):
                        return mm_policy(left, right, name, trace, coord)
                    Ap = split('A_for_W_U', A)
                    Kap = split('Kabs_for_W', ka)
                    Vp = split('v_for_U', vi)
                    W, U = product('W', Ap, Kap), product('U', Ap, Vp)
                    Sp = split('old_FP32_state_for_WS_QS', state)
                    WS = product('WS', split('W_for_WS', W), Sp)
                    QS = product('QS', split('Qabs_for_QS', qa), Sp)
                    D = U - WS
                    Dp = split('D_for_JD_KtD', D)
                    JD = product('JD', split('Jlower_for_JD', Jlower), Dp)
                    Ktp = split('Ktail_for_KtD', kt)
                    KtpT = dict(high=Ktp['high'].T, low=Ktp['low'].T,
                                exponent=Ktp['exponent'])
                    update = product('KtD', KtpT, Dp)
                else:
                    # The unquantized S algebra never uses the transport policy.
                    W, U = A @ ka, A @ vi
                    WS, QS = W @ state, qa @ state
                    D = U - WS
                    JD, update = Jlower @ D, kt.T @ D
                output[b, sl, hv] = (QS + JD) * SCALE
                # Both old-state consumers use the same Sh before advancing.
                state = torch.exp(G[-1])[:, None] * state + update
            final[b, hv] = state
    return output, final


def metric(got, reference):
    """Unfloored offline metrics, without an invented pass/fail threshold."""
    import torch
    if got.shape != reference.shape:
        raise ValueError('metric shape mismatch')
    diff = got.double() - reference.double()
    rn = float(torch.linalg.vector_norm(reference.double()))
    dn = float(torch.linalg.vector_norm(diff))
    return dict(relative_l2=dn / rn if rn else (0.0 if dn == 0 else None),
                max_abs=float(diff.abs().max()), reference_l2=rn, difference_l2=dn,
                finite=bool(torch.isfinite(got).all()))
