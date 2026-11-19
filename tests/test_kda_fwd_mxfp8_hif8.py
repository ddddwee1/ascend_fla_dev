"""Frozen low-bit KDA acceptance: independent authority, policy and joint gates.

Default CPU CI needs no accelerator or FLA checkout. Explicit official-CPU or
native qualification requires a caller-provided hash-pinned local FLA source;
missing dependencies are failures. No test downloads code or selects heldout.
"""
import ast
import ctypes
import hashlib
import importlib
import itertools
import math
import os
from pathlib import Path
import subprocess
import sys
import types
from unittest import mock

import pytest

from ascend_fla.ops import kda_fwd as public
from ascend_fla.ops.kda_fwd import (
    _hif8_module, _mxfp8_module, chunk_kda_hif8, chunk_kda_mxfp8)


ROOT = Path(__file__).resolve().parents[1]
UNIT = ROOT / 'kernels/projects/a5/kda_fwd_hif8'
GRID = tuple((B, C, H, HV) for B, C, (H, HV) in itertools.product(
    (1, 2), (1, 2, 3), ((1, 1), (1, 2), (2, 2), (2, 4))))
NATIVE = os.environ.get('ASCEND_FLA_TEST_HIF8_NATIVE') == '1'
MX_NATIVE = os.environ.get('ASCEND_FLA_TEST_MXFP8_NATIVE') == '1'
OFFICIAL_CPU = os.environ.get('ASCEND_FLA_TEST_KDA_OFFICIAL_CPU') == '1'
FLA_SOURCE_SHA256 = '60a32285d4b67068ff633b48bbe8ab31028066d24f00d27e12199a88fc73f016'
RMS_FLOOR = 2 ** -20
GATES = ('primary_D_vs_FLA', 'secondary_D_vs_Q', 'quality_Q_vs_FLA')


@pytest.fixture(scope='module')
def native_target():
    # Explicit test-controller setup. The public operator only checks it.
    for dependency in ('torch', 'torch_npu', 'pypto', 'pypto_pro'):
        try:
            importlib.import_module(dependency)
        except ImportError as error:
            pytest.fail(f'explicit native qualification requires {dependency}: {error}', pytrace=False)
    import pypto
    from pypto_pro.runtime.platform import get_platform_info
    pypto.platform.npuarch = '3510'
    get_platform_info(force_refresh=True)



def _load_official_fla():
    """Load only caller-supplied official naive.py bytes after SHA verification.

    FLA e52dbc0... supports token-major GQA itself; do not expand heads, transpose
    state, or use ascend_fla.reference.kda as a substitute authority.
    """
    location = os.environ.get('ASCEND_FLA_KDA_NAIVE_PATH')
    if not location:
        pytest.fail('explicit qualification requires ASCEND_FLA_KDA_NAIVE_PATH pointing to '
                    'the pinned official FLA naive.py; no download is performed', pytrace=False)
    path = Path(location)
    if not path.is_absolute() or not path.is_file():
        pytest.fail('ASCEND_FLA_KDA_NAIVE_PATH must name an existing absolute local file', pytrace=False)
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != FLA_SOURCE_SHA256:
        pytest.fail(f'official FLA source SHA256 mismatch: got {digest}, expected {FLA_SOURCE_SHA256}',
                    pytrace=False)
    module = types.ModuleType('_pinned_official_fla_kda')
    module.__file__ = str(path)
    try:
        exec(compile(source, str(path), 'exec'), module.__dict__)
    except ImportError as error:
        pytest.fail(f'pinned official FLA oracle dependency is missing: {error}', pytrace=False)
    return module


@pytest.fixture(scope='module')
def official_fla():
    return _load_official_fla()


def test_official_oracle_requires_explicit_path_and_exact_bytes(monkeypatch, tmp_path):
    monkeypatch.delenv('ASCEND_FLA_KDA_NAIVE_PATH', raising=False)
    with pytest.raises(pytest.fail.Exception, match='requires ASCEND_FLA_KDA_NAIVE_PATH'):
        _load_official_fla()
    monkeypatch.setenv('ASCEND_FLA_KDA_NAIVE_PATH', 'relative/naive.py')
    with pytest.raises(pytest.fail.Exception, match='existing absolute local file'):
        _load_official_fla()
    wrong = tmp_path / 'naive.py'
    wrong.write_text("raise AssertionError('unverified source must never execute')\n")
    monkeypatch.setenv('ASCEND_FLA_KDA_NAIVE_PATH', str(wrong))
    with pytest.raises(pytest.fail.Exception, match='official FLA source SHA256 mismatch'):
        _load_official_fla()


def _official_semantics(fla, actual):
    # Exactly the calibration wrapper: token-major FP32 decoded q/k/v,
    # prepared log-g/beta, required K-first h0, default K**-0.5, internal GQA.
    return fla.naive_recurrent_kda(actual['q'], actual['k'], actual['v'], actual['g'],
        actual['beta'], initial_state=actual['h0'], output_final_state=True)


def _accuracy(got, reference):
    """Calibration metric in FP64, fixed2^-20 denominator floor, raw L2 retained."""
    import torch
    assert got.device.type == reference.device.type == 'cpu', 'accuracy requires whole CPU tensors'
    assert got.dtype == reference.dtype == torch.float32, 'accuracy requires FP32 outputs'
    assert got.shape == reference.shape and got.numel() > 0, 'accuracy shape mismatch'
    assert bool(torch.isfinite(got).all()), 'actual output must be finite'
    assert bool(torch.isfinite(reference).all()), 'reference output must be finite'
    r, d = reference.double(), got.double() - reference.double()
    rn, dn = float(torch.linalg.vector_norm(r)), float(torch.linalg.vector_norm(d))
    rms, drms = rn / math.sqrt(r.numel()), dn / math.sqrt(r.numel())
    return dict(relative_l2=dn / rn if rn else (0.0 if dn == 0 else None),
                relative_l2_defined=bool(rn or dn == 0), difference_l2=dn,
                max_abs=float(d.abs().max()), reference_l2=rn, reference_rms=rms,
                reference_max_abs=float(r.abs().max()), difference_rms=drms,
                rms_normalized_error=drms / max(rms, RMS_FLOOR),
                reference_rms_floor=RMS_FLOOR, reference_rms_floor_active=rms < RMS_FLOOR,
                finite=True)


def _assert_joint_gate(metrics, budget, label):
    assert metrics['finite'], f'{label}: output must be finite'
    for key in ('rms_normalized_error', 'max_abs'):
        value = metrics[key]
        assert math.isfinite(value) and value <= budget[key], (
            f'{label}: {key}={value!r} exceeds frozen limit {budget[key]!r}; metrics={metrics!r}')


def _assert_accuracy(got, expected, reference, output, gate):
    metrics = _accuracy(got, expected)
    _assert_joint_gate(metrics, reference.NUMERICAL_BUDGET[output][gate], f'{output}/{gate}')
    return metrics


@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
@pytest.mark.parametrize('output', ('o', 'ht'))
@pytest.mark.parametrize('gate', GATES)
def test_frozen_joint_gate_requires_each_metric_and_finite(fmt, output, gate):
    reference = (_hif8_module if fmt == 'hif8' else _mxfp8_module)('reference')
    budget = reference.NUMERICAL_BUDGET[output][gate]
    good = dict(finite=True, rms_normalized_error=budget['rms_normalized_error'], max_abs=budget['max_abs'])
    _assert_joint_gate(good, budget, 'inclusive boundary')
    for key in ('rms_normalized_error', 'max_abs'):
        bad = dict(good, **{key: math.nextafter(budget[key], math.inf)})
        with pytest.raises(AssertionError, match=key):
            _assert_joint_gate(bad, budget, 'single metric violation')
    with pytest.raises(AssertionError, match='finite'):
        _assert_joint_gate(dict(good, finite=False), budget, 'nonfinite')


@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
@pytest.mark.parametrize('output', ('o', 'ht'))
@pytest.mark.parametrize('gate', GATES)
@pytest.mark.parametrize('failure', ('rms_only', 'maxabs_only', 'nonfinite'))
def test_synthetic_bad_outputs_fail_each_frozen_gate(fmt, output, gate, failure):
    torch = pytest.importorskip('torch')
    reference = (_hif8_module if fmt == 'hif8' else _mxfp8_module)('reference')
    budget = reference.NUMERICAL_BUDGET[output][gate]
    shape = (1, 64, 1, 128) if output == 'o' else (1, 1, 128, 128)
    if failure == 'rms_only':
        expected = torch.zeros(shape, dtype=torch.float32)
        actual = torch.full_like(expected, 2 * RMS_FLOOR * budget['rms_normalized_error'])
        metrics = _accuracy(actual, expected)
        assert metrics['max_abs'] < budget['max_abs']
        assert metrics['rms_normalized_error'] > budget['rms_normalized_error']
        reason = 'rms_normalized_error'
    elif failure == 'maxabs_only':
        expected = torch.ones(shape, dtype=torch.float32)
        actual = expected.clone()
        actual.reshape(-1)[0] += 2 * budget['max_abs']
        metrics = _accuracy(actual, expected)
        assert metrics['rms_normalized_error'] < budget['rms_normalized_error']
        assert metrics['max_abs'] > budget['max_abs']
        reason = 'max_abs'
    else:
        expected = torch.zeros(shape, dtype=torch.float32)
        actual = expected.clone()
        actual.reshape(-1)[-1] = math.nan
        reason = 'finite'
    with pytest.raises(AssertionError, match=reason):
        _assert_accuracy(actual, expected, reference, output, gate)


def test_accuracy_floor_zero_reference_and_nonfinite_reference():
    torch = pytest.importorskip('torch')
    zero = torch.zeros((1, 64, 1, 128), dtype=torch.float32)
    exact = _accuracy(zero, zero)
    assert exact['relative_l2'] == 0 and exact['relative_l2_defined']
    assert exact['rms_normalized_error'] == 0 and exact['reference_rms_floor_active']
    nonzero = torch.full_like(zero, RMS_FLOOR / 4)
    metrics = _accuracy(nonzero, zero)
    assert metrics['relative_l2'] is None and not metrics['relative_l2_defined']
    assert metrics['rms_normalized_error'] == 0.25
    bad = zero.clone()
    bad.reshape(-1)[-1] = math.inf
    with pytest.raises(AssertionError, match='reference output must be finite'):
        _accuracy(zero, bad)


@pytest.mark.skipif(not OFFICIAL_CPU, reason='set ASCEND_FLA_TEST_KDA_OFFICIAL_CPU=1')
@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
@pytest.mark.parametrize('shape,stratum', (((1, 1, 1, 1), 'cancellation'),
                                          ((2, 3, 2, 4), 'coordinates')))
def test_official_cpu_quality_gate(fmt, shape, stratum, official_fla):
    loader = _hif8_module if fmt == 'hif8' else _mxfp8_module
    fixture, reference = loader('fixtures'), loader('reference')
    _, _, actual = fixture.make_case(*shape, seed=7, stratum=stratum)
    authority = _official_semantics(official_fla, actual)
    policy = reference.chunk_graph(actual, quantized=True)
    for output, got, expected in zip(('o', 'ht'), policy, authority):
        _assert_accuracy(got, expected, reference, output, 'quality_Q_vs_FLA')


def shapes(B, C, H, HV):
    return dict(q=(B, C*64, H, 128), k=(B, C*64, H, 128),
                v=(B, C*64, HV, 128), g=(B, C*64, HV, 128),
                beta=(B, C*64, HV), h0=(B, HV, 128, 128))


def test_public_import_has_no_device_or_torch_import():
    script = ('import sys; import ascend_fla.ops.kda_fwd; '
              'assert not ({"torch", "torch_npu", "pypto", "pypto_pro"} & set(sys.modules))')
    subprocess.run([sys.executable, '-B', '-c', script], cwd=ROOT, check=True)


@pytest.mark.parametrize('B,C,H,HV', GRID)
def test_supported_metadata(B, C, H, HV):
    shape = _hif8_module('_common').validate_shapes(shapes(B, C, H, HV))
    assert (shape.B, shape.C, shape.H, shape.HV, shape.group) == (B, C, H, HV, HV//H)


@pytest.mark.parametrize('name,shape,message', [
    ('q', (1, 63, 1, 128), 'unsupported shape'),
    ('q', (3, 64, 1, 128), 'unsupported shape'),
    ('q', (1, 64, 1, 64), 'unsupported shape'),
    ('v', (1, 64, 3, 128), 'unsupported shape'),
    ('v', (1, 64, 1), 'rank 4'),
    ('k', (1, 64, 2, 128), 'k shape must be'),
    ('g', (1, 64, 1, 64), 'g shape must be'),
    ('beta', (1, 64), 'beta shape must be'),
    ('h0', (1, 1, 128, 64), 'h0 shape must be'),
])
def test_metadata_rejects(name, shape, message):
    candidate = shapes(1, 1, 1, 1)
    candidate[name] = shape
    with pytest.raises(ValueError, match=message):
        _hif8_module('_common').validate_shapes(candidate)


def _simt_function(name, unit=UNIT):
    """Execute the actual scalar SIMT helper source without importing PyPTO.

    This checks index maps/status ownership only, not native lowering or VF/Cube
    behavior. A dict-backed tensor catches every illegal physical address.
    """
    tree = ast.parse((unit / 'kernel.py').read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    function.decorator_list = []
    simt = types.SimpleNamespace(lane=0)
    simt.linear_thread_idx = lambda: simt.lane
    simt.cast = lambda value, dtype: dtype(value).value
    namespace = dict(pl=types.SimpleNamespace(range=range, simt=simt),
                     I32=ctypes.c_int32, F32=ctypes.c_float)
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(module, str(UNIT / 'kernel.py'), 'exec'), namespace)
    return namespace[name], simt


class Physical:
    def __init__(self, shape, initial=None):
        self.shape = shape
        self.values = {} if initial is None else dict(initial)
        self.writes = {}

    def _key(self, key):
        key = key if isinstance(key, tuple) else (key,)
        assert len(key) == len(self.shape)
        assert all(0 <= i < n for i, n in zip(key, self.shape)), (key, self.shape)
        return key

    def __getitem__(self, key):
        key = self._key(key)
        return self.values.get(key, key)

    def __setitem__(self, key, value):
        key = self._key(key)
        self.writes[key] = self.writes.get(key, 0) + 1
        self.values[key] = value


@pytest.mark.parametrize('B,C,H,HV', GRID)
def test_actual_simt_gather_map_covers_grid(B, C, H, HV):
    gather, simt = _simt_function('_gather_inputs')
    v, beta = Physical((B, C*64, HV, 128)), Physical((B, C*64, HV))
    for b, hv, chunk in itertools.product(range(B), range(HV), range(C)):
        vc, bc = Physical((64, 128)), Physical((1, 64))
        for lane in range(64):
            simt.lane = lane
            gather(v, beta, vc, bc, b, chunk*64, hv)
        assert len(vc.writes) == 64*128 and set(vc.writes.values()) == {1}
        assert len(bc.writes) == 64 and set(bc.writes.values()) == {1}
        for row, col in itertools.product(range(64), range(128)):
            assert vc[row, col] == (b, chunk*64+row, hv, col)
        assert all(bc[0, row] == (b, chunk*64+row, hv) for row in range(64))


@pytest.mark.parametrize('count', (8192, 16384, 24576, 32768, 49152, 65536, 98304, 196608))
def test_actual_simt_decode_restore_map(count):
    reorder, simt = _simt_function('_reorder')
    planes, dense = Physical((count//256, 4, 64)), Physical((count,))
    for lane in range(64):
        simt.lane = lane
        reorder(planes, dense)
    assert len(dense.writes) == count and set(dense.writes.values()) == {1}
    for i in range(count):
        assert dense[i] == (i//256, i % 4, (i % 256)//4)


@pytest.mark.parametrize('count', (64, 8192, 196608))
@pytest.mark.parametrize('value', (math.nan, math.inf, -math.inf, -0.0625001, 0.0625001))
@pytest.mark.parametrize('last', (False, True))
def test_actual_native_status_first_last_rejects(count, value, last):
    init, simt_init = _simt_function('_init_status')
    check, simt = _simt_function('_check_range')
    status = Physical((64,))
    for lane in range(64):
        simt_init.lane = lane
        init(status)
    assert len(status.writes) == 64 and set(status.writes.values()) == {1}
    x = Physical((count,), { (i,): 0.0 for i in range(count) })
    x.values[(count-1 if last else 0,)] = value
    for lane in range(64):
        simt.lane = lane
        check(x, status, -1/16, 1/16, 1)
    assert sorted(status.values.values()).count(1) == 1
    # Later valid checking must retain the failure in its uniquely owned slot.
    x.values[(count-1 if last else 0,)] = 1/16
    for lane in range(64):
        simt.lane = lane
        check(x, status, -1/16, 1/16, 2)
    assert sorted(status.values.values()).count(1) == 1
    assert 2 not in status.values.values()


def test_codec_specials_ties_and_proof_boundary():
    codec = _hif8_module('codec')
    assert math.isnan(codec.hf8_value(0x80))
    assert codec.hf8_value(0x6f) == math.inf
    assert codec.hf8_value(0xef) == -math.inf
    for value, expected in ((1.0625, 1.125), (-1.0625, -1.125), (65504, 32768)):
        assert codec.hf8_value(codec.hf8_round_a_sat_finite(value)) == expected
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match='finite-only'):
            codec.hf8_round_a_sat_finite(value)


@pytest.mark.parametrize('B,C,H,HV', GRID)
def test_independent_cpu_chunk_matches_token_recurrence(B, C, H, HV):
    torch = pytest.importorskip('torch')
    fixture, reference = _hif8_module('fixtures'), _hif8_module('reference')
    _, _, decoded = fixture.make_case(B, C, H, HV, seed=2026111350, stratum='coordinates')
    recurrence = reference.recurrence(decoded)
    chunk = reference.chunk_graph(decoded)
    for actual, expected in zip(chunk, recurrence):
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    # FP32 algebra agreement is separate from the frozen quality gate.
    trace = {}
    policy = reference.chunk_graph(decoded, quantized=True, trace=trace)
    assert len(trace['sites']) == B * HV * C * 3
    assert len(trace['pair_splits']) == B * HV * C * 9
    assert len(trace['pair_products']) == B * HV * C * 6
    for part in trace['pair_splits']:
        torch.testing.assert_close(part['high'], part['normalized'].half().float(), rtol=0, atol=0)
        torch.testing.assert_close(part['low'], (part['residual'] * 65536).half().float(), rtol=0, atol=0)
    assert all(bool(torch.isfinite(t).all()) for t in policy)
    assert reference.NUMERICAL_BUDGET_METADATA['heldout_status'] == 'not_executed_at_freeze'


def test_generator_seed_split_and_value_strata():
    torch = pytest.importorskip('torch')
    fixture = _hif8_module('fixtures')
    assert len(fixture.CALIBRATION_SEEDS) == 8 and len(fixture.HELDOUT_SEEDS) == 4
    assert not set(fixture.CALIBRATION_SEEDS) & set(fixture.HELDOUT_SEEDS)
    for stratum in fixture.STRATA:
        _, _, x = fixture.make_case(1, 1, 1, 2, seed=2026111350, stratum=stratum)
        for name, lo, hi in (('q', -1/16, 1/16), ('k', -1/16, 1/16),
                             ('v', -1/4, 1/4), ('h0', -1/4, 1/4),
                             ('g', -1/64, 0), ('beta', 0, 1)):
            assert bool(torch.isfinite(x[name]).all())
            assert float(x[name].min()) >= lo and float(x[name].max()) <= hi


def test_public_cpu_device_and_dtype_reject_without_framework():
    torch = pytest.importorskip('torch')
    _, carriers, _ = _hif8_module('fixtures').make_case(1, 1, 1, 1, seed=2026111350)
    with pytest.raises(ValueError, match='q must be on the same NPU as q'):
        chunk_kda_hif8(**carriers)
    bad = dict(carriers, q=carriers['q'].float())
    with pytest.raises(TypeError, match='q dtype must be torch.uint8'):
        chunk_kda_hif8(**bad)
    assert 'pypto_pro' not in sys.modules and 'torch_npu' not in sys.modules


def _assert_native_inputs_unchanged(device_inputs, frozen_inputs):
    import torch
    for name, tensor in device_inputs.items():
        actual = tensor.cpu()  # Whole D2H before byte views, including NaN payloads.
        assert torch.equal(actual.view(torch.uint8), frozen_inputs[name].view(torch.uint8)), (
            f'{name}: public call modified input bytes')


def _native_cpu_outputs(result, device_inputs):
    import torch
    assert len(result) == 2
    for tensor, name in zip(result, ('v', 'h0')):
        assert tensor.device == device_inputs['q'].device
        assert tensor.shape == device_inputs[name].shape and tensor.dtype == torch.float32
        assert tensor.is_contiguous()
        assert all(tensor.data_ptr() != value.data_ptr() for value in device_inputs.values())
    assert result[0].data_ptr() != result[1].data_ptr()
    outputs = tuple(tensor.cpu() for tensor in result)  # Whole D2H before CPU checks.
    assert all(bool(torch.isfinite(tensor).all()) for tensor in outputs)
    return outputs


def _assert_native_mxfp8_gates(outputs, decoded, official_fla):
    reference = _mxfp8_module('reference')
    authority = _official_semantics(official_fla, decoded)
    policy = reference.chunk_graph(decoded, quantized=True)
    for name, actual, expected, quantized in zip(('o', 'ht'), outputs, authority, policy):
        _assert_accuracy(actual, expected, reference, name, 'primary_D_vs_FLA')
        _assert_accuracy(actual, quantized, reference, name, 'secondary_D_vs_Q')
        _assert_accuracy(quantized, expected, reference, name, 'quality_Q_vs_FLA')


@pytest.mark.parametrize('fmt', (
    pytest.param('hif8', marks=pytest.mark.skipif(not NATIVE, reason='set ASCEND_FLA_TEST_HIF8_NATIVE=1')),
    pytest.param('mxfp8', marks=pytest.mark.skipif(not MX_NATIVE, reason='set ASCEND_FLA_TEST_MXFP8_NATIVE=1'))))
@pytest.mark.parametrize('B,C,H,HV', GRID)
def test_native_public_numerical_qualification(fmt, B, C, H, HV, official_fla, native_target):
    """Both formats, all24 shapes, consumed calibration0; no heldout claim."""
    import torch
    loader = _hif8_module if fmt == 'hif8' else _mxfp8_module
    fixture, reference = loader('fixtures'), loader('reference')
    stratum = fixture.STRATA[GRID.index((B, C, H, HV)) % len(fixture.STRATA)]
    _, inputs, decoded = fixture.make_case(B, C, H, HV, seed=0, stratum=stratum)
    expected = _official_semantics(official_fla, decoded)
    policy = reference.chunk_graph(decoded, quantized=True)
    frozen_inputs = {name: value.clone() for name, value in inputs.items()}
    device_inputs = {name: value.to('npu') for name, value in inputs.items()}
    invoke = chunk_kda_hif8 if fmt == 'hif8' else chunk_kda_mxfp8
    stream = torch.npu.current_stream(device_inputs['q'].device)
    result = None
    try:
        result = invoke(**device_inputs)
        assert len(result) == 2
        for name, tensor, shape, authority, quantized in zip(
                ('o', 'ht'), result, (inputs['v'].shape, inputs['h0'].shape), expected, policy):
            assert tensor.device == device_inputs['q'].device
            assert tensor.shape == shape and tensor.dtype == torch.float32
            assert tensor.is_contiguous()
            assert all(t.data_ptr() != tensor.data_ptr() for t in device_inputs.values())
            actual = tensor.cpu()  # Whole D2H before any CPU math or slicing.
            _assert_accuracy(actual, authority, reference, name, 'primary_D_vs_FLA')
            _assert_accuracy(actual, quantized, reference, name, 'secondary_D_vs_Q')
            _assert_accuracy(quantized, authority, reference, name, 'quality_Q_vs_FLA')
        assert result[0].data_ptr() != result[1].data_ptr()
        _assert_native_inputs_unchanged(device_inputs, frozen_inputs)
    finally:
        stream.synchronize()


@pytest.mark.skipif(not NATIVE, reason='explicit native verification run required')
@pytest.mark.parametrize('name', ('q', 'k', 'v', 'g', 'beta', 'h0'))
@pytest.mark.parametrize('last', (False, True))
def test_native_public_value_rejection(name, last, native_target):
    import torch
    import torch_npu  # noqa: F401; required by explicit native_target
    _, inputs, _ = _hif8_module('fixtures').make_case(2, 3, 2, 4, seed=2026111350)
    bad = inputs[name].clone()
    codec = _hif8_module('codec')
    invalid = ((0x80, 0x6f, 0xef,
                codec.hf8_round_a_sat_finite(1/8 if name != 'v' else 1/2),
                codec.hf8_round_a_sat_finite(-1/8 if name != 'v' else -1/2))
               if name in ('q', 'k', 'v') else
               (math.nan, math.inf, -math.inf,
                {'g': 1/64, 'beta': 1.01, 'h0': 0.251}[name],
                {'g': -1/32, 'beta': -0.01, 'h0': -0.251}[name]))
    for value in invalid:
        bad.reshape(-1)[-1 if last else 0] = value
        case = {key: (bad if key == name else tensor).to('npu') for key, tensor in inputs.items()}
        with pytest.raises(ValueError, match=f'{name} .*values must be finite'):
            chunk_kda_hif8(**case)


@pytest.mark.skipif(not NATIVE, reason='explicit native verification run required')
def test_native_public_value_boundaries_and_alignment(native_target):
    import torch
    import torch_npu  # noqa: F401; required by explicit native_target
    _, inputs, _ = _hif8_module('fixtures').make_case(1, 1, 1, 2, seed=2026111350, stratum='boundary')
    # CPU construction only; .to('npu') and allocation require no built-in math.
    case = {}
    for name, tensor in inputs.items():
        offset = 32 // tensor.element_size()
        backing = torch.empty(tensor.numel() + offset, dtype=tensor.dtype)
        backing[offset:].copy_(tensor.reshape(-1))
        device = backing.to('npu')
        case[name] = device[offset:].reshape(tensor.shape)
    chunk_kda_hif8(**case)
    misaligned = torch.empty(inputs['q'].numel() + 1, dtype=torch.uint8).to('npu')[1:].reshape(inputs['q'].shape)
    with pytest.raises(ValueError, match='q data pointer must be 32-byte aligned'):
        chunk_kda_hif8(**dict(case, q=misaligned))


def _native_mxfp8_rejects_then_recovers(cpu_cases, message, official_fla):
    """Observe rejection, byte preservation, and a valid call on one caller stream.

    This exercises the normal ValueError cleanup path. It cannot expose private
    status bytes or establish recovery from a fatal device fault.
    """
    import torch
    _, recovery, decoded = _mxfp8_module('fixtures').make_case(1, 1, 1, 1, seed=2026111350)
    for name in ('scale_q', 'scale_k', 'scale_v'):
        assert set(recovery[name].reshape(-1).tolist()) == {126, 127, 128}
    frozen_recovery = {name: value.clone() for name, value in recovery.items()}
    stream = torch.npu.Stream()
    retained = []
    with torch.npu.stream(stream):
        try:
            for inputs in cpu_cases:
                frozen = {name: value.clone() for name, value in inputs.items()}
                case = {name: value.to('npu') for name, value in inputs.items()}
                retained.append(case)
                with pytest.raises(ValueError, match=message):
                    chunk_kda_mxfp8(**case)
                _assert_native_inputs_unchanged(case, frozen)
            valid = {name: value.to('npu') for name, value in recovery.items()}
            retained.append(valid)
            result = chunk_kda_mxfp8(**valid)
            retained.append(result)
            outputs = _native_cpu_outputs(result, valid)
            _assert_native_inputs_unchanged(valid, frozen_recovery)
            _assert_native_mxfp8_gates(outputs, decoded, official_fla)
        finally:
            stream.synchronize()  # Keep every failed case/view alive until drained.


@pytest.mark.skipif(not MX_NATIVE, reason='set ASCEND_FLA_TEST_MXFP8_NATIVE=1')
@pytest.mark.parametrize('name', ('scale_q', 'scale_k', 'scale_v'))
@pytest.mark.parametrize('last', (False, True))
def test_native_mxfp8_scale_value_rejection(name, last, official_fla, native_target):
    _, inputs, _ = _mxfp8_module('fixtures').make_case(2, 3, 2, 4, seed=2026111350)
    cases = []
    for code in (0, 125, 129, 254, 255):
        candidate = {key: tensor.clone() for key, tensor in inputs.items()}
        # Zero the affected K32 payload block so an otherwise-valid decoded
        # value cannot compete with the unsupported external scale rejection.
        payload = candidate[name.removeprefix('scale_')].reshape(-1, 32)
        payload[-1 if last else 0].zero_()
        candidate[name].reshape(-1)[-1 if last else 0] = code
        cases.append(candidate)
    _native_mxfp8_rejects_then_recovers(cases, 'scale_q/k/v codes must be 126, 127 or 128', official_fla)


@pytest.mark.skipif(not MX_NATIVE, reason='set ASCEND_FLA_TEST_MXFP8_NATIVE=1')
@pytest.mark.parametrize('name', ('q', 'k', 'v', 'g', 'beta', 'h0'))
@pytest.mark.parametrize('last', (False, True))
def test_native_mxfp8_decoded_value_rejection(name, last, official_fla, native_target):
    _, inputs, _ = _mxfp8_module('fixtures').make_case(2, 3, 2, 4, seed=2026111350)
    if name in ('q', 'k', 'v'):
        codec = _mxfp8_module('codec')
        magnitude = 1/2 if name == 'v' else 1/8
        # E4M3FN has two NaNs, no infinity. Use scale1 at the affected point;
        # the remaining scales/payloads stay in the fixture's valid domain.
        invalid = (codec.encode_finite(magnitude), codec.encode_finite(-magnitude), 127, 255)
        inputs[name].reshape(-1, 32)[-1 if last else 0].zero_()
        inputs['scale_' + name].reshape(-1)[-1 if last else 0] = 127
    else:
        invalid = (math.nan, math.inf, -math.inf,
                   {'g': 1/64, 'beta': 1.01, 'h0': 0.251}[name],
                   {'g': -1/32, 'beta': -0.01, 'h0': -0.251}[name])
    cases = []
    for value in invalid:
        candidate = {key: tensor.clone() for key, tensor in inputs.items()}
        candidate[name].reshape(-1)[-1 if last else 0] = value
        cases.append(candidate)
    _native_mxfp8_rejects_then_recovers(cases, f'{name} .*values must be finite', official_fla)


@pytest.mark.skipif(not MX_NATIVE, reason='set ASCEND_FLA_TEST_MXFP8_NATIVE=1')
def test_native_mxfp8_value_boundaries_and_alignment(official_fla, native_target):
    import torch
    _, inputs, decoded = _mxfp8_module('fixtures').make_case(
        1, 1, 1, 2, seed=2026111350, stratum='boundary')
    frozen = {name: tensor.clone() for name, tensor in inputs.items()}
    case, retained = {}, []
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        try:
            for name, tensor in inputs.items():
                offset = 32 // tensor.element_size()
                backing = torch.zeros(tensor.numel() + offset, dtype=tensor.dtype)
                backing[offset:].copy_(tensor.reshape(-1))
                device = backing.to('npu')
                retained.append(device)
                case[name] = device[offset:].reshape(tensor.shape)
                assert case[name].storage_offset() == offset and case[name].data_ptr() % 32 == 0
            result = chunk_kda_mxfp8(**case)
            retained.append(result)
            outputs = _native_cpu_outputs(result, case)
            _assert_native_inputs_unchanged(case, frozen)
            _assert_native_mxfp8_gates(outputs, decoded, official_fla)
            for name in ('q', 'scale_v'):
                tensor = inputs[name]
                backing = torch.zeros(tensor.numel() + 1, dtype=tensor.dtype)
                backing[1:].copy_(tensor.reshape(-1))
                device = backing.to('npu')
                retained.append(device)
                candidate = dict(case, **{name: device[1:].reshape(tensor.shape)})
                retained.append(candidate)
                assert candidate[name].data_ptr() % 32 == 1
                with pytest.raises(ValueError, match=f'{name} data pointer must be 32-byte aligned'):
                    chunk_kda_mxfp8(**candidate)
                _assert_native_inputs_unchanged(candidate, frozen)
        finally:
            stream.synchronize()


@pytest.mark.parametrize('display,arch,accepted', (
    ('DAV_3510', '3510', True), ('3510', '2201', False)))
def test_framework_target_uses_refreshed_public_info(display, arch, accepted):
    # The setter's display is not the authoritative architecture value. The
    # operator must never rewrite it or depend on private enum aliases.
    platform = types.SimpleNamespace(npuarch=display)
    getter = mock.Mock(return_value=types.SimpleNamespace(arch=arch))
    modules = {'pypto': types.SimpleNamespace(platform=platform),
               'pypto_pro.runtime.platform': types.SimpleNamespace(get_platform_info=getter)}
    with mock.patch.dict(sys.modules, modules), mock.patch('builtins.open', side_effect=AssertionError('file access')):
        guard = _hif8_module('_target').require_configured_framework_target
        if accepted:
            guard()
        else:
            with pytest.raises(RuntimeError, match='configure PyPTO target arch3510'):
                guard()
    getter.assert_called_once_with(force_refresh=True)
    assert vars(platform) == {'npuarch': display}


def test_canonical_mxfp8_thin_forward_preserves_arguments_and_result():
    inputs = [object() for _ in range(6)]
    scales = dict(scale_q=object(), scale_k=object(), scale_v=object())
    result = (object(), object())
    entry = types.SimpleNamespace(chunk_kda_mxfp8=mock.Mock(return_value=result))
    with mock.patch.object(public, '_mxfp8_module', return_value=entry) as loader:
        assert chunk_kda_mxfp8(*inputs, **scales) is result
        loader.assert_called_once_with('_entry')
        entry.chunk_kda_mxfp8.assert_called_once_with(
            *inputs, **scales, scale=None, block_dim=1, device='a5')
        entry.chunk_kda_mxfp8.reset_mock()
        options = dict(scale=128**-0.5, block_dim=7, device='invalid')
        assert chunk_kda_mxfp8(*inputs, **scales, **options) is result
        entry.chunk_kda_mxfp8.assert_called_once_with(*inputs, **scales, **options)
        entry.chunk_kda_mxfp8.side_effect = ValueError('owned entry rejection')
        with pytest.raises(ValueError, match='owned entry rejection'):
            chunk_kda_mxfp8(*inputs, **scales)
    assert 'chunk_kda_mxfp8' in public.__all__


def test_canonical_mxfp8_requires_all_external_scales():
    for missing in ('scale_q', 'scale_k', 'scale_v'):
        scales = {name: object() for name in ('scale_q', 'scale_k', 'scale_v') if name != missing}
        with mock.patch.object(public, '_mxfp8_module') as loader:
            with pytest.raises(TypeError, match=missing):
                chunk_kda_mxfp8(*(object() for _ in range(6)), **scales)
            loader.assert_not_called()


def test_mxfp8_loader_and_shared_imports_remain_lazy():
    script = """
import sys
from ascend_fla.ops.kda_fwd import _mxfp8_module, _hif8_module
entry = _mxfp8_module('_entry')
assert entry is _mxfp8_module('_entry')
assert entry.shared('_common') is _hif8_module('_common')
_mxfp8_module('reference')
_mxfp8_module('fixtures')
assert not ({'torch', 'torch_npu', 'pypto', 'pypto_pro'} & set(sys.modules))
assert '_ascend_fla_kda_mxfp8.kernel' not in sys.modules
assert '_ascend_fla_kda_hif8.kernel' not in sys.modules
"""
    subprocess.run([sys.executable, '-B', '-c', script], cwd=ROOT, check=True)


def mx_shapes(B, C, H, HV):
    return dict(shapes(B, C, H, HV), scale_q=(B, C*64, H, 4),
                scale_k=(B, C*64, H, 4), scale_v=(B, C*64, HV, 4))


@pytest.mark.parametrize('B,C,H,HV', GRID)
def test_mxfp8_supported_metadata(B, C, H, HV):
    shape = _mxfp8_module('_common').validate_shapes(mx_shapes(B, C, H, HV))
    assert (shape.B, shape.C, shape.H, shape.HV, shape.group) == (B, C, H, HV, HV//H)


@pytest.mark.parametrize('name', ('scale_q', 'scale_k', 'scale_v'))
@pytest.mark.parametrize('bad_shape', ((2, 192, 2, 3), (2, 192, 2, 5), (2, 192, 2), (2, 192, 1, 4)))
def test_mxfp8_scale_metadata_rejects(name, bad_shape):
    candidate = mx_shapes(2, 3, 2, 2)
    candidate[name] = bad_shape
    with pytest.raises(ValueError, match=name + ' shape must be'):
        _mxfp8_module('_common').validate_shapes(candidate)


def test_mxfp8_scalar_codec_and_external_scale_contract():
    codec = _mxfp8_module('codec')
    assert tuple(codec.scale(code) for code in (126, 127, 128)) == (0.5, 1.0, 2.0)
    for code in (0, 125, 129, 254, 255):
        with pytest.raises(ValueError, match='bounded scale codes only'):
            codec.scale(code)
    assert math.isnan(codec.decode(127)) and math.isnan(codec.decode(255))
    assert math.copysign(1, codec.decode(codec.encode_finite(-0.0))) == -1
    # Adjacent E4 ties use the even payload, with finite overflow saturation.
    for value, expected in ((1.0625, 1.0), (1.1875, 1.25), (-1.0625, -1.0), (1000, 448)):
        assert codec.decode(codec.encode_finite(value)) == expected
    assert _mxfp8_module('reference').NUMERICAL_BUDGET['o']['primary_D_vs_FLA']['max_abs'] == 0.000146


@pytest.mark.parametrize('B,C,H,HV', ((1, 1, 1, 2), (2, 3, 2, 4)))
def test_mxfp8_cpu_references_and_fixture_domain(B, C, H, HV):
    torch = pytest.importorskip('torch')
    fixture, reference = _mxfp8_module('fixtures'), _mxfp8_module('reference')
    seed = 2026111350
    assert seed not in fixture.CALIBRATION_SEEDS + fixture.HELDOUT_SEEDS
    _, carriers, decoded = fixture.make_case(B, C, H, HV, seed=seed, stratum='coordinates')
    assert tuple(carriers['scale_q'].shape) == (B, C*64, H, 4)
    assert tuple(carriers['scale_v'].shape) == (B, C*64, HV, 4)
    for name in ('q', 'k', 'v'):
        codes = carriers['scale_' + name]
        assert bool(((codes >= 126) & (codes <= 128)).all())
        torch.testing.assert_close(reference.decode_input(carriers[name], codes), decoded[name], rtol=0, atol=0)
    for name, lo, hi in (('q', -1/16, 1/16), ('k', -1/16, 1/16),
                         ('v', -1/4, 1/4), ('h0', -1/4, 1/4),
                         ('g', -1/64, 0), ('beta', 0, 1)):
        assert bool(torch.isfinite(decoded[name]).all())
        assert float(decoded[name].min()) >= lo and float(decoded[name].max()) <= hi
    for actual, expected in zip(reference.chunk_graph(decoded), reference.recurrence(decoded)):
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    trace = {}
    policy = reference.chunk_graph(decoded, quantized=True, trace=trace)
    assert len(trace['mx_sites']) == 3 * B * HV * C
    assert all(bool(torch.isfinite(value).all()) for value in policy)
    # The frozen low-bit budget is separate from FP32 algebra agreement.
    assert reference.NUMERICAL_BUDGET_METADATA['heldout_status'] == 'not_executed_at_freeze'
    with pytest.raises(ValueError, match='q must be on the same NPU as q'):
        chunk_kda_mxfp8(**carriers)
    bad = dict(carriers, q=carriers['q'].float())
    with pytest.raises(TypeError, match='q dtype must be torch.uint8'):
        chunk_kda_mxfp8(**bad)


@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
def test_all_finite_decoded_score_highs_are_fp16_exact(fmt):
    """At most256 format codes, including the smallest decoded finite values."""
    torch = pytest.importorskip('torch')
    codec = (_hif8_module if fmt == 'hif8' else _mxfp8_module)('codec')
    decode = codec.hf8_value if fmt == 'hif8' else codec.decode
    finite = [decode(code) for code in range(256) if math.isfinite(decode(code))]
    assert len(finite) == (253 if fmt == 'hif8' else 254)
    for scale in ((1.0,) if fmt == 'hif8' else (0.5, 1.0, 2.0)):
        values = torch.tensor(finite, dtype=torch.float32) * scale
        assert torch.equal(values.half().float(), values)


@pytest.mark.parametrize('phase', (0, 1, 2))
@pytest.mark.parametrize('side,shape', [('left', (64, 128)), ('right', (128, 64))])
def test_actual_mx_score_scale_restore_preserves_payload_orientation(phase, side, shape):
    torch = pytest.importorskip('torch')
    reference = _mxfp8_module('reference')
    sa, sb, left, right = reference.logical_scales(phase)
    physical = reference.physical_scale_dense(sa if side == 'left' else sb, side)
    expected = left if side == 'left' else right
    assert torch.equal(physical, expected)
    # Execute exact scalar helper AST with coordinate-distinct values and
    # checked addresses. Flattened i retains the original orientation.
    function, simt = _simt_function('_restore_score_scale', ROOT / 'kernels/projects/a5/kda_fwd_mxfp8')
    values = torch.arange(8192, dtype=torch.float32).reshape(shape) / 8192
    decoded = Physical((8192,), {(i,): float(v) for i, v in enumerate(values.reshape(-1))})
    inverse = Physical((8192,), {(i,): float(v) for i, v in enumerate(expected.reciprocal().reshape(-1))})
    out = Physical((8192,))
    for lane in range(64):
        simt.lane = lane
        function(decoded, inverse, out)
    assert len(out.writes) == 8192 and set(out.writes.values()) == {1}
    actual = torch.tensor([out[i] for i in range(8192)]).reshape(shape)
    torch.testing.assert_close(actual, values * expected, rtol=0, atol=0)
    # Shared residual kernel consumes a contiguous [64,128] view: every
    # linear element has the same source/high/destination address on both sides.
    assert values.reshape(64, 128).untyped_storage().data_ptr() == values.untyped_storage().data_ptr()
    for i in range(8192):
        assert values.reshape(-1)[i] == values.reshape(64, 128)[i // 128, i % 128]


def test_score_compensation_models_both_residuals_and_original_fp32():
    torch = pytest.importorskip('torch')
    reference = _hif8_module('reference')
    # Terms include residual x residual and initial half-rounding information.
    ah = torch.tensor([[1., -2.], [.5, 3.]])
    bh = torch.tensor([[2., .5], [-1., 1.]])
    a = ah + torch.tensor([[.0003, -.0007], [.00017, -.0004]])
    b = bh + torch.tensor([[.0006, -.0002], [.0003, .0004]])
    ra, rb = (a-ah).half().float(), (b-bh).half().float()
    expected = (((ah @ bh) + ah @ rb) + ra @ bh) + ra @ rb
    actual = reference.compensated_score(a, b, ah, bh)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for incomplete in ((ah @ bh) + ah @ rb, (ah @ bh) + ra @ bh,
                       ((ah @ bh) + ah @ rb) + ra @ bh):
        assert not torch.equal(actual, incomplete)
    wrong_ra, wrong_rb = (a.half().float()-ah).half().float(), (b.half().float()-bh).half().float()
    wrong = (((ah @ bh) + ah @ wrong_rb) + wrong_ra @ bh) + wrong_ra @ wrong_rb
    assert not torch.equal(actual, wrong)


@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
@pytest.mark.parametrize('stratum', ('dense', 'cancellation'))
def test_known_calibration_score_repair_improves_both_outputs(fmt, stratum, monkeypatch):
    """Paired repair regression on already-consumed calibration seed7."""
    torch = pytest.importorskip('torch')
    loader = _hif8_module if fmt == 'hif8' else _mxfp8_module
    fixture, reference = loader('fixtures'), loader('reference')
    _, _, x = fixture.make_case(1, 1, 1, 1, seed=7, stratum=stratum)
    semantic = reference.recurrence(x)
    trace = {}
    repaired = reference.chunk_graph(x, quantized=True, trace=trace)
    common = _hif8_module('reference')
    with monkeypatch.context() as diagnostic:
        # Reproduce the original policy without adding a production legacy knob.
        diagnostic.setattr(common, 'compensated_score', lambda a, b, ah, bh: ah @ bh)
        baseline = reference.chunk_graph(x, quantized=True)
    for got, old, exact in zip(repaired, baseline, semantic):
        assert reference.metric(got, exact)['relative_l2'] < reference.metric(old, exact)['relative_l2']
    assert reference.NUMERICAL_BUDGET_METADATA['heldout_status'] == 'not_executed_at_freeze'
    assert reference.POLICY_VERSION == 'native-lowbit-score-normalized-two-part-transport-v5'
    assert fixture.GENERATOR_VERSION.endswith('-v1')
    sites = trace['sites']
    for site in sites:
        if site['name'] in ('Kminus_for_F_J', 'Kplus_for_F', 'Qplus_for_J'):
            assert torch.equal(site['decoded'].half().float(), site['decoded'])


@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
@pytest.mark.parametrize('fail_stage', (None, 'combine_score', 'pair_partial_max', 'pair_exponent', 'split_pair', 'combine_pair'))
def test_compensated_native_schedule_keeps_lowbit_base_and_error_lifetime(fmt, fail_stage, monkeypatch):
    """CPU launch/lifetime proof, not VF/Cube or native numerical execution."""
    import weakref
    torch = pytest.importorskip('torch')
    loader = _hif8_module if fmt == 'hif8' else _mxfp8_module
    entry = loader('_entry')
    retained_refs, calls, syncs = [], [], []
    def alive():
        assert retained_refs and all(ref() is not None for ref in retained_refs)
    def synchronize():
        alive()
        syncs.append('sync')
    stream = types.SimpleNamespace(synchronize=synchronize)
    monkeypatch.setattr(torch, 'npu', types.SimpleNamespace(current_stream=lambda device: stream), raising=False)
    def status_check(status, selected_stream):
        assert selected_stream is stream
        alive()
        syncs.append('status')
    monkeypatch.setattr(entry, 'read_status', status_check)
    class Function:
        def __init__(self, name): self.name = name
        def __getitem__(self, launch):
            assert launch == (None, 1)
            def call(*args):
                # Native launch arguments may be temporary views. The raw-pointer
                # lifetime belongs to their storage-owning base allocation.
                def storage_owner(value):
                    while value._base is not None:
                        value = value._base
                    return value
                refs = [weakref.ref(storage_owner(arg)) for arg in args if isinstance(arg, torch.Tensor)]
                retained_refs.extend(refs)
                calls.append((self.name, refs))
                if fail_stage == self.name:
                    raise RuntimeError('injected ' + self.name + ' failure')
            return call
    class Native(types.ModuleType):
        def __getattr__(self, name):
            function = Function(name)
            setattr(self, name, function)
            return function
    for unit, unit_loader in (('hif8', _hif8_module), ('mxfp8', _mxfp8_module)):
        unit_loader('_common')  # pure metadata module; ensures parent exists
        package_name = '_ascend_fla_kda_' + unit
        name = package_name + '.kernel'
        injected = Native(name)
        monkeypatch.setitem(sys.modules, name, injected)
        monkeypatch.setattr(sys.modules[package_name], 'kernel', injected, raising=False)
    if fmt == 'mxfp8':
        # Bypass the production loader cache only for the injected kernel mock.
        monkeypatch.setattr(entry, 'shared', lambda suffix: sys.modules['_ascend_fla_kda_hif8.kernel']
                            if suffix == 'kernel' else _hif8_module(suffix))
    shape = _hif8_module('_common').validate_shapes(shapes(1, 1, 1, 1))
    inputs = {name: torch.empty(extent, dtype=torch.uint8 if name in ('q','k','v') else torch.float32)
              for name, extent in shapes(1, 1, 1, 1).items()}
    kwargs = {}
    if fmt == 'mxfp8':
        kwargs = {'scale_' + name: torch.empty((1,64,1,4), dtype=torch.uint8) for name in ('q','k','v')}
    trace = {}
    if fail_stage is not None:
        with pytest.raises(RuntimeError, match='injected ' + fail_stage + ' failure'):
            entry.execute(**inputs, shape=shape, trace=trace, **kwargs)
        assert syncs[-1] == 'sync' and syncs.count('sync') == 1
        return
    o, ht = entry.execute(**inputs, shape=shape, trace=trace, **kwargs)
    alive()
    assert o.shape == inputs['v'].shape and ht.shape == inputs['h0'].shape
    names = [name for name, _ in calls]
    assert names.count('cube_mm' if fmt == 'hif8' else 'mx_score') == 2
    assert names.count('cube_mm_f16') == 30  # six score corrections + six four-term products
    assert names.count('combine_score') == 2
    assert names.count('pair_partial_max') == names.count('pair_exponent') == 9
    assert names.count('split_pair') == 9 and names.count('combine_pair') == 6
    assert names.count('residual') == 4  # three source-high plus U-WS
    assert len(trace['score_decompositions']) == 3
    assert names.count('restore_score_scale') == (3 if fmt == 'mxfp8' else 0)
    assert len(trace['controls']) == 3
    assert syncs == ['status'] * (2 if fmt == 'hif8' else 3)
    schedule = trace['schedule']
    base_indices = [i for i, name in enumerate(schedule) if name.endswith(('/F/HF8_Cube_FP32_acc','/J/HF8_Cube_FP32_acc','/F/MXFP8_Cube_FP32_acc','/J/MXFP8_Cube_FP32_acc'))]
    combine_indices = [i for i, name in enumerate(schedule) if name.endswith('/base_plus_c1_plus_c2_plus_c3_FP32')]
    assert len(base_indices) == len(combine_indices) == 2 and max(base_indices) < min(combine_indices)
    for part in trace['score_decompositions']:
        assert part['high'].shape == part['source'].shape
        assert part['residual'].shape == part['source'].shape

    # A, state and D are shared by identity, including their exponent storage.
    parts = trace['pair_splits']
    products = trace['pair_products']
    assert len(parts) == 9 and len(products) == 6
    W, U, WS, QS, JD, KtD = products
    assert W['left'] is U['left']
    assert WS['right'] is QS['right']
    assert JD['right'] is KtD['right']
    assert KtD['left']['exponent'] is parts[-1]['exponent']
    for part in parts:
        label = part['name']
        sequence = [label + '/' + suffix for suffix in (
            'partial_absmax_finite', 'zero_safe_exponent', 'normalized_RNE16_pair',
            'high/finite_FP16', 'low/finite_FP16')]
        positions = [schedule.index(item) for item in sequence]
        assert positions == sorted(positions)
        assert part['exponent'].dtype == torch.int32
    for product in products:
        label = product['name']
        positions = [schedule.index(label + '/' + term + '/FP16_Cube_FP32_acc')
                     for term in ('hh', 'hl', 'lh', 'll')]
        positions.append(schedule.index(label + '/restore_four_terms_FP32'))
        assert positions == sorted(positions)
        assert all(product[term].dtype == torch.float32 for term in ('hh','hl','lh','ll','out'))
    assert schedule.index(W['name'] + '/restore_four_terms_FP32') < schedule.index(
        next(p['name'] for p in parts if p['name'].endswith('/W_for_WS')) + '/partial_absmax_finite')


@pytest.mark.parametrize('count', (4096, 8192, 16384))
@pytest.mark.parametrize('bad', (None, math.nan, math.inf, -math.inf))
def test_normalized_partial_max_is_complete_and_latches_first_error(count, bad):
    maximum, simt = _simt_function('_pair_partial_max')
    simt.max, simt.abs = max, abs
    source = Physical((count,), {(i,): (-1 if i % 2 else 1) * (i + 1) / count
                                 for i in range(count)})
    if bad is not None:
        source.values[(count-1,)] = bad
    partial = Physical((64,))
    status = Physical((64,), {(i,): 0 for i in range(64)})
    status.values[(0,)] = 3  # preserve an earlier independent domain error
    for lane in range(64):
        simt.lane = lane
        maximum(source, partial, status)
    assert len(partial.writes) == 64 and set(partial.writes.values()) == {1}
    assert status[0] == 3
    assert status[63] == (7 if bad is not None else 0)
    for lane in range(64):
        expected = max(abs(source[i]) for i in range(lane, count, 64)
                       if math.isfinite(source[i]))
        assert partial[lane] == expected


@pytest.mark.parametrize('peak', (0., 2**-149, 2**-126, 0.5, 1., 2**127,
                                  float.fromhex('0x1.fffffep127')))
def test_normalized_exponent_covers_zero_and_full_fp32_domain(peak):
    exponent_kernel, simt = _simt_function('_pair_exponent')
    simt.max = max
    calls = []
    def ilogb(value):
        assert value > 0 and math.isfinite(value)
        calls.append(value)
        return math.frexp(value)[1]-1
    simt.ilogb = ilogb
    partial = Physical((64,), {(i,): peak if i == 63 else 0. for i in range(64)})
    exponent = Physical((1,))
    for lane in range(64):
        simt.lane = lane
        exponent_kernel(partial, exponent)
    assert exponent.writes == {(0,): 1}
    assert exponent[0] == (math.frexp(peak)[1] if peak else 0)
    assert len(calls) == bool(peak)


@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
@pytest.mark.parametrize('magnitude', (0., 2**-149, 2**-126, 2**-40, 2**-14,
                                     0.5, 1., float.fromhex('0x1.fffffep127')))
def test_normalized_pair_range_and_absolute_reconstruction_bound(fmt, magnitude):
    torch = pytest.importorskip('torch')
    reference = (_hif8_module if fmt == 'hif8' else _mxfp8_module)('reference')
    x = torch.tensor([magnitude, -magnitude, magnitude/3, -magnitude/7, 0.], dtype=torch.float32)
    trace = {}
    pair = reference.normalized_pair(x, trace=trace)
    e = pair['exponent']
    assert -148 <= e <= 128
    assert bool(torch.isfinite(pair['high']).all()) and bool(torch.isfinite(pair['low']).all())
    assert float(pair['high'].abs().max()) <= 1 and float(pair['low'].abs().max()) <= 16
    restored = (pair['high'].double() + pair['low'].double() * 2**-16) * math.ldexp(1., e)
    bound = math.ldexp(2**-22 + 2**-41, e)
    assert float((restored-x.double()).abs().max()) <= bound
    if magnitude:
        assert float(trace['pair_splits'][0]['normalized'].abs().max()) >= 0.5


@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
def test_normalized_four_cross_terms_preserve_cancellation_residual(fmt):
    torch = pytest.importorskip('torch')
    reference = (_hif8_module if fmt == 'hif8' else _mxfp8_module)('reference')
    delta = 2**-12
    a = torch.tensor([[1+delta, 1.]], dtype=torch.float32)
    b = torch.tensor([[1+delta], [-(1+2*delta)]], dtype=torch.float32)
    left, right = reference.normalized_pair(a), reference.normalized_pair(b)
    trace = {}
    got = reference.pair_product(left, right, trace=trace)
    truth = a.double() @ b.double()
    torch.testing.assert_close(got.double(), truth, rtol=0, atol=0)
    assert float(got[0, 0]) == delta**2
    product, = trace['pair_products']
    assert float(product['ll'].abs().max()) > 0
    omitted = (product['terms'][0]+product['terms'][1])+product['terms'][2]
    assert float(omitted[0, 0]) == 0.


@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
def test_normalized_midpoint_and_power_boundary_jump_has_error_certificate(fmt):
    torch = pytest.importorskip('torch')
    reference = (_hif8_module if fmt == 'hif8' else _mxfp8_module)('reference')
    # Spent V3 half midpoint plus a normalization exponent transition.
    samples = [torch.tensor([1017712640,1017712641], dtype=torch.int32).view(torch.float32),
               torch.tensor([0x3f7fffff,0x3f800000], dtype=torch.int32).view(torch.float32)]
    for adjacent in samples:
        restored, bounds = [], []
        for x in adjacent:
            pair = reference.normalized_pair(x.reshape(1))
            restored.append(float(pair['high'][0])+float(pair['low'][0])*2**-16)
            restored[-1] = math.ldexp(restored[-1], pair['exponent'])
            bounds.append(math.ldexp(2**-22+2**-41, pair['exponent']))
        exact_jump = float(adjacent[1])-float(adjacent[0])
        assert abs((restored[1]-restored[0])-exact_jump) <= sum(bounds)
        # Adjacent FP32 values need not reconstruct to different exact outputs.


@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
def test_public_policy_shares_state_and_delta_and_uses_format_own_pair_math(fmt, monkeypatch):
    torch = pytest.importorskip('torch')
    loader = _hif8_module if fmt == 'hif8' else _mxfp8_module
    _, _, decoded = loader('fixtures').make_case(1, 1, 1, 1, seed=7, stratum='dense')
    reference = loader('reference')
    trace = {}
    baseline = reference.chunk_graph(decoded, quantized=True, trace=trace)
    W, U, WS, QS, JD, KtD = trace['pair_products']
    assert W['left'] is U['left']
    assert WS['right'] is QS['right'] and JD['right'] is KtD['right']
    assert len(trace['pair_splits']) == 9
    original, calls = reference.pair_product, []
    def altered(left, right, name='', trace=None, coordinates=None):
        result = original(left, right, name, trace, coordinates)
        if name == 'KtD':
            calls.append(name)
            result = result + 2**-10
        return result
    monkeypatch.setattr(reference, 'pair_product', altered)
    changed = reference.chunk_graph(decoded, quantized=True)
    assert calls == ['KtD']
    assert torch.equal(changed[0], baseline[0])
    assert not torch.equal(changed[1], baseline[1])


# Physical-storage admission regressions. Host providers prove metadata only.
# Opt-in NPU cases require separate authorization and exercise storage guards,
# not numerical qualification; production validation never converts storage.
def _storage_shapes(fmt):
    result = dict(q=(1, 64, 1, 128), k=(1, 64, 1, 128), v=(1, 64, 1, 128),
                  g=(1, 64, 1, 128), beta=(1, 64, 1), h0=(1, 1, 128, 128))
    if fmt == 'mxfp8':
        result.update(scale_q=(1, 64, 1, 4), scale_k=(1, 64, 1, 4), scale_v=(1, 64, 1, 4))
    return result


class _StorageMetadataTensor:
    """No data, backend or execution: logical metadata plus provider format."""
    def __init__(self, shape, dtype, physical_format=2, byte_offset=0):
        self.shape = shape
        self.dtype = dtype
        self.device = _STORAGE_DEVICE
        self.requires_grad = False
        self.physical_format = physical_format
        self.byte_offset = byte_offset

    def is_contiguous(self):
        return True

    def data_ptr(self):
        return 4096 + self.byte_offset

    def storage_offset(self):
        return self.byte_offset // (1 if self.dtype == 'uint8' else 4)


_STORAGE_DEVICE = types.SimpleNamespace(type='npu')


def _storage_loader_module(name):
    return any(name == prefix or name.startswith(prefix + '.')
               for prefix in ('_ascend_fla_kda_hif8', '_ascend_fla_kda_mxfp8'))


@pytest.fixture
def _storage_metadata_provider(monkeypatch):
    # Keep the existing suite's lru-cached loader objects and cache contents
    # untouched. All provider loads use their exact uncached implementations.
    cached = {name: module for name, module in sys.modules.items()
              if _storage_loader_module(name)}
    packages = [(module, dict(vars(module))) for module in cached.values()
                if hasattr(module, '__path__')]
    monkeypatch.setattr(public, '_hif8_module', public._hif8_module.__wrapped__)
    monkeypatch.setattr(public, '_mxfp8_module', public._mxfp8_module.__wrapped__)
    torch = types.SimpleNamespace(Tensor=_StorageMetadataTensor, uint8='uint8', float32='float32')
    queried = []

    def get_npu_format(tensor):
        queried.append(tensor)
        return tensor.physical_format

    backend = types.SimpleNamespace(get_npu_format=get_npu_format)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'torch_npu', backend)
    try:
        yield backend, queried
    finally:
        # Remove only this fixture's loader modules and restore original object
        # identities, including package child attributes set by relative imports.
        for name in tuple(sys.modules):
            if _storage_loader_module(name) and name not in cached:
                del sys.modules[name]
        sys.modules.update(cached)
        for package, before in packages:
            for name, value in tuple(vars(package).items()):
                if isinstance(value, types.ModuleType) and _storage_loader_module(value.__name__):
                    if name in before:
                        setattr(package, name, before[name])
                    else:
                        delattr(package, name)
            for name, value in before.items():
                if isinstance(value, types.ModuleType) and _storage_loader_module(value.__name__):
                    setattr(package, name, value)
        # monkeypatch teardown restores torch/torch_npu and both original cached
        # loader functions after this fixture has restored their module subtree.


def _storage_inputs(fmt, *, tag=2, byte_offset=0):
    return {name: _StorageMetadataTensor(shape, 'uint8' if name in
            ('q', 'k', 'v', 'scale_q', 'scale_k', 'scale_v') else 'float32',
            physical_format=tag if len(shape) == 4 else 2, byte_offset=byte_offset)
            for name, shape in _storage_shapes(fmt).items()}


def _storage_validate(fmt, inputs):
    common = (public._hif8_module if fmt == 'hif8' else public._mxfp8_module)('_common')
    return common.validate_inputs(inputs, scale=None, block_dim=1, device='a5')


@pytest.mark.parametrize('fmt,name', [(fmt, name) for fmt in ('hif8', 'mxfp8') for name in _storage_shapes(fmt)])
def test_storage_every_raw_input_rejects_logically_contiguous_packed_provider(_storage_metadata_provider, fmt, name):
    inputs = _storage_inputs(fmt)
    inputs[name].physical_format = 29
    assert inputs[name].is_contiguous()
    with pytest.raises(ValueError, match=name + ' must use dense'):
        _storage_validate(fmt, inputs)
    assert inputs[name] in _storage_metadata_provider[1]


@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
@pytest.mark.parametrize('tag', (2, 0))
def test_storage_dense_provider_and_aligned_nonzero_offset_remain_allowed(_storage_metadata_provider, fmt, tag):
    inputs = _storage_inputs(fmt, tag=tag, byte_offset=32)
    before = {name: tensor.storage_offset() for name, tensor in inputs.items()}
    shape = _storage_validate(fmt, inputs)
    assert (shape.B, shape.T, shape.H, shape.HV) == (1, 64, 1, 1)
    assert len(_storage_metadata_provider[1]) == len(inputs)
    assert all(value > 0 for value in before.values())
    assert before == {name: tensor.storage_offset() for name, tensor in inputs.items()}


@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
@pytest.mark.parametrize('tag', (None, -1, 1, 3, 29, True, '2', 2.0))
def test_storage_unknown_or_unconfirmed_format_rejects(_storage_metadata_provider, fmt, tag):
    inputs = _storage_inputs(fmt)
    inputs['g'].physical_format = tag
    reason = 'g must use dense' if type(tag) is int else 'g has unsupported physical NPU format representation'
    with pytest.raises(ValueError, match=reason):
        _storage_validate(fmt, inputs)


@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
def test_storage_nchw_tag_requires_rank4(_storage_metadata_provider, fmt):
    inputs = _storage_inputs(fmt)
    inputs['beta'].physical_format = 0
    with pytest.raises(ValueError, match='beta must use dense'):
        _storage_validate(fmt, inputs)


@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
def test_storage_missing_or_failing_format_getter_rejects(_storage_metadata_provider, monkeypatch, fmt):
    backend, _ = _storage_metadata_provider
    monkeypatch.delattr(backend, 'get_npu_format')
    with pytest.raises(RuntimeError, match='get_npu_format is required'):
        _storage_validate(fmt, _storage_inputs(fmt))
    monkeypatch.setattr(backend, 'get_npu_format', mock.Mock(side_effect=RuntimeError('unavailable')), raising=False)
    with pytest.raises(ValueError, match='cannot verify q physical NPU format'):
        _storage_validate(fmt, _storage_inputs(fmt))
    monkeypatch.setitem(sys.modules, 'torch_npu', None)
    with pytest.raises(RuntimeError, match='get_npu_format is required'):
        _storage_validate(fmt, _storage_inputs(fmt))


_STORAGE_NATIVE = os.environ.get('ASCEND_FLA_TEST_KDA_PHYSICAL_FORMAT_NATIVE') == '1'




@pytest.mark.skipif(not _STORAGE_NATIVE, reason='requires separately authorized native storage-guard run')
@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
def test_storage_native_dense_aligned_offset_metadata_only(fmt):
    import torch
    import torch_npu

    inputs, retained = {}, []
    for name, shape in _storage_shapes(fmt).items():
        dtype = torch.uint8 if name in ('q', 'k', 'v', 'scale_q', 'scale_k', 'scale_v') else torch.float32
        count = 1
        for extent in shape:
            count *= extent
        offset = 32 // torch.empty((), dtype=dtype).element_size()
        backing = torch.empty(count + offset, dtype=dtype, device='npu:0')
        retained.append(backing)
        inputs[name] = backing[offset:].reshape(shape)
        assert inputs[name].storage_offset() == offset and inputs[name].data_ptr() % 32 == 0
        assert torch_npu.get_npu_format(inputs[name]) in (0, 2)
    _storage_validate(fmt, inputs)  # No public/native operator is called.


def _storage_install_canonical_enum(monkeypatch, backend):
    """Host-only provider model of the captured canonical class/exports."""
    from enum import IntEnum

    class Format(IntEnum):
        NCHW = 0
        ND = 2
        FRACTAL_NZ = 29

        def __str__(self):
            return self.name

    Format.__module__ = 'torch_npu.npu._format'
    owner = types.ModuleType('torch_npu.npu._format')
    owner.Format = Format
    monkeypatch.setattr(backend, 'Format', Format, raising=False)
    monkeypatch.setitem(sys.modules, 'torch_npu.npu._format', owner)
    return Format, owner


class _StorageOpaqueFormat:
    def __int__(self):
        raise AssertionError('arbitrary integer coercion forbidden')

    def __repr__(self):
        raise AssertionError('unknown format repr forbidden')


@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
@pytest.mark.parametrize('member', ('ND', 'NCHW'))
def test_storage_canonical_enum_dense_without_arbitrary_int(_storage_metadata_provider, monkeypatch, fmt, member):
    backend, _ = _storage_metadata_provider
    Format, _ = _storage_install_canonical_enum(monkeypatch, backend)
    monkeypatch.setattr(Format, '__int__', mock.Mock(side_effect=AssertionError('enum __int__ dispatch forbidden')), raising=False)
    inputs = _storage_inputs(fmt, byte_offset=32)
    for tensor in inputs.values():
        tensor.physical_format = Format.ND if len(tensor.shape) != 4 else Format[member]
    _storage_validate(fmt, inputs)
    assert all(tensor.storage_offset() > 0 for tensor in inputs.values())


@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
def test_storage_canonical_nz_keeps_stable_safe_message(_storage_metadata_provider, monkeypatch, fmt):
    backend, _ = _storage_metadata_provider
    Format, _ = _storage_install_canonical_enum(monkeypatch, backend)
    monkeypatch.setattr(Format, '__repr__', mock.Mock(side_effect=AssertionError('enum repr forbidden')), raising=False)
    inputs = _storage_inputs(fmt)
    inputs['g'].physical_format = Format.FRACTAL_NZ
    with pytest.raises(ValueError) as caught:
        _storage_validate(fmt, inputs)
    label = 'HiF8' if fmt == 'hif8' else 'MXFP8'
    assert str(caught.value) == label + ' KDA: g must use dense ND (2) or rank4 NCHW (0) physical storage; got 29'


@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
@pytest.mark.parametrize('kind', ('foreign_enum', 'int_subclass', 'bool', 'opaque'))
def test_storage_foreign_representation_fails_without_coercion_or_repr(_storage_metadata_provider, monkeypatch, fmt, kind):
    from enum import IntEnum

    class Foreign(IntEnum):
        ND = 2

    class IntSubclass(int):
        def __repr__(self):
            raise AssertionError('foreign int repr forbidden')

    backend, _ = _storage_metadata_provider
    _storage_install_canonical_enum(monkeypatch, backend)
    inputs = _storage_inputs(fmt)
    inputs['g'].physical_format = dict(foreign_enum=Foreign.ND, int_subclass=IntSubclass(2), bool=True,
                                      opaque=_StorageOpaqueFormat())[kind]
    with pytest.raises(ValueError, match='g has unsupported physical NPU format representation'):
        _storage_validate(fmt, inputs)


@pytest.mark.parametrize('fmt', ('hif8', 'mxfp8'))
@pytest.mark.parametrize('fault', ('missing_export', 'missing_module', 'wrong_export', 'wrong_module', 'wrong_base'))
def test_storage_canonical_alias_failures_close(_storage_metadata_provider, monkeypatch, fmt, fault):
    from enum import Enum

    backend, _ = _storage_metadata_provider
    Format, owner = _storage_install_canonical_enum(monkeypatch, backend)
    inputs = _storage_inputs(fmt)
    inputs['g'].physical_format = Format.ND
    if fault == 'missing_export':
        monkeypatch.delattr(backend, 'Format')
    elif fault == 'missing_module':
        monkeypatch.delitem(sys.modules, 'torch_npu.npu._format')
    elif fault == 'wrong_export':
        monkeypatch.setattr(backend, 'Format', object())
    elif fault == 'wrong_module':
        monkeypatch.setattr(owner, 'Format', object())
    else:
        class WrongBase(Enum):
            NCHW = 0
            ND = 2
            FRACTAL_NZ = 29
        WrongBase.__module__ = 'torch_npu.npu._format'
        monkeypatch.setattr(backend, 'Format', WrongBase)
        monkeypatch.setattr(owner, 'Format', WrongBase)
        inputs['g'].physical_format = WrongBase.ND
    with pytest.raises(ValueError, match='g has unsupported physical NPU format representation'):
        _storage_validate(fmt, inputs)


def test_storage_tensor_getter_result_is_not_formatted_or_converted(monkeypatch):
    torch = pytest.importorskip('torch')
    value = torch.tensor(2)  # Future host CPU fixture only, never an NPU-format proof.
    monkeypatch.setattr(torch.Tensor, '__repr__', mock.Mock(side_effect=AssertionError('tensor repr forbidden')))
    monkeypatch.setattr(torch.Tensor, '__int__', mock.Mock(side_effect=AssertionError('tensor conversion forbidden')))
    monkeypatch.setitem(sys.modules, 'torch_npu', types.SimpleNamespace(get_npu_format=lambda tensor: value))
    with pytest.raises(ValueError, match='q has unsupported physical NPU format representation'):
        public._hif8_module('_common').validate_physical_storage({'q': types.SimpleNamespace(shape=(1, 64, 1, 128))})
