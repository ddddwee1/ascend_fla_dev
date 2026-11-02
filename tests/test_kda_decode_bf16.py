"""Native decode ABI and computational host-op regression checks.

These CPU proxy checks do not substitute for the separate NPU acceptance.
"""
import ast
import importlib
import json
import pathlib
import re

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes

decode = importlib.import_module('ascend_fla.ops.kda.fused_recurrent')

REPO = pathlib.Path(__file__).resolve().parent.parent
STEP = REPO / 'kernels/projects/a5/kda_fused_recurrent_bf16/kernels/step.py'
DECODE_ENTRIES = ('kda_decode_fp32_kernel', 'kda_decode_bf16_kernel')


def inputs(dtype, state=True):
    return dict(q=torch.randn(2, 2, 2, 128).to(dtype),
                k=torch.randn(2, 2, 2, 128).to(dtype),
                v=torch.randn(2, 2, 8, 128).to(dtype),
                g=torch.randn(2, 2, 8, 128), beta=torch.rand(2, 2, 8),
                initial_state=torch.randn(2, 8, 128, 128) if state else None)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('state', [False, True])
@pytest.mark.parametrize('return_state', [False, True])
def test_default_public_call_has_native_pointers_and_only_allocation(
        monkeypatch, dtype, state, return_state):
    data = inputs(dtype, state)
    snapshots = {n: x.clone() for n, x in data.items() if x is not None}
    captured = {}

    def kernel(ins, scalars, outs):
        captured.update(inputs=ins, scalars=scalars, outputs=outs)
        # The real aclnn call does not perform Torch arithmetic. Fill only the
        # proxy's actual returned buffers, outside the audited host operation.
        with _disable_current_modes():
            outs['o'].fill_(0.25)
            outs['final_state'].fill_(-0.5)

    def compiled(device, bd, selected_dtype):
        assert (device, bd, selected_dtype) == ('a5', 28, dtype)
        return kernel

    class Audit(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.operations = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.operations.append(str(func))
            return func(*args, **(kwargs or {}))

    monkeypatch.setattr(decode, '_compiled', compiled)
    with Audit() as audit:
        out, final = decode.fused_recurrent_kda(
            **data, scale=.3, output_final_state=return_state, block_dim=28)
    assert audit.operations == ['aten.empty.memory_format'] * 2
    for name in ('q', 'k', 'v', 'g', 'beta'):
        assert captured['inputs'][name] is data[name]
    assert captured['scalars'] == dict(B=2, T=2, H=2, HV=8, has_initial=int(state), scale=.3)
    initial = captured['inputs']['initial_state']
    assert initial is (data['initial_state'] if state else captured['outputs']['final_state'])
    assert out is captured['outputs']['o']
    assert out.dtype == dtype and out.shape == (2, 2, 8, 128)
    assert torch.equal(out, torch.full_like(out, .25))
    assert final is (captured['outputs']['final_state'] if return_state else None)
    if final is not None:
        assert final.dtype == torch.float32
        assert torch.equal(final, torch.full_like(final, -.5))
    for name, before in snapshots.items():
        assert torch.equal(data[name], before)


@pytest.mark.parametrize('name,dtype', [
    ('q', torch.float32), ('k', torch.float32),
    ('v', torch.float16), ('v', torch.float64),
    ('g', torch.bfloat16), ('beta', torch.bfloat16),
    ('initial_state', torch.bfloat16),
])
def test_invalid_dtype_rejected_before_compile(monkeypatch, name, dtype):
    data = inputs(torch.bfloat16)
    data[name] = data[name].to(dtype)
    monkeypatch.setattr(decode, '_compiled', lambda *a: pytest.fail('invalid ABI reached compilation'))
    with pytest.raises(ValueError, match='dtype|FP32|BF16'):
        decode.fused_recurrent_kda(**data)


@pytest.mark.parametrize('name', ['q', 'k', 'v', 'g', 'beta', 'initial_state'])
def test_noncontiguous_input_rejected_before_launch(monkeypatch, name):
    data = inputs(torch.bfloat16)
    data[name] = data[name].transpose(-1, -2).contiguous().transpose(-1, -2)
    assert not data[name].is_contiguous()
    monkeypatch.setattr(decode, '_compiled', lambda *a: pytest.fail('invalid layout reached compilation'))
    with pytest.raises(ValueError, match='contiguous'):
        decode.fused_recurrent_kda(**data)


def test_prepare_compiles_both_dtype_vendors_once(monkeypatch):
    compiler = importlib.import_module('ascend_fla.runtime.compile')
    calls = []
    kernels = {d: object() for d in (torch.float32, torch.bfloat16)}
    monkeypatch.setattr(decode, '_native_kernel', kernels.__getitem__)

    def compile_kernel(entry, **kwargs):
        calls.append((entry, kwargs))
        return entry

    monkeypatch.setattr(compiler, 'compile_kernel', compile_kernel)
    prep = decode._prep_runtime()
    prep.prepare.cache_clear()
    prep_kernels = set(prep.kernels('decode').values())
    assert len(prep_kernels) == 14
    decode._compiled.cache_clear()
    decode._compiled_pair.cache_clear()
    try:
        assert decode._compiled('a5', 4) is kernels[torch.float32]
        assert decode._compiled('a5', 4, torch.bfloat16) is kernels[torch.bfloat16]
        decode_calls = [row for row in calls if row[0] in kernels.values()]
        prep_calls = [row for row in calls if row[0] in prep_kernels]
        assert len(decode_calls) == 2
        assert {row[0] for row in decode_calls} == set(kernels.values())
        assert len(prep_calls) == len(prep_kernels)
        assert {row[0] for row in prep_calls} == prep_kernels
        assert len(calls) == len(prep_kernels) + len(kernels)
        assert all(kw == dict(device='a5', block_dim=4) for _, kw in calls)
    finally:
        prep.prepare.cache_clear()
        decode._compiled.cache_clear()
        decode._compiled_pair.cache_clear()


# --------------------------------------------------------------------------- KDA-P2
# The T=1 decode win is a SCHEDULING property, not an arithmetic one: nothing in
# the public outputs changes if someone collapses the two-slot state tile back to
# one, so no accuracy test would ever notice. These three guards are the only
# thing standing between a silent revert and a silently-false research doc.
# Pinned numbers come from the emitted CCE (AGENTS.md section 6: take the UB
# occupancy from what was emitted, not from arithmetic).


def _entry_body(name):
    """The `with auto_sync():` for-loop body of one decode entry, as AST."""
    tree = ast.parse(STEP.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f'{name} not found in {STEP}')


@pytest.mark.parametrize('entry', DECODE_ENTRIES)
def test_decode_state_tile_keeps_two_slots(entry):
    """`state` is a DBuff and the slot index is the per-core work counter.

    Both halves matter. A plain `Tensor` serialises load/compute/store per head
    again, which measured 1.26x-1.75x slower across the whole block_dim grid on
    real hardware -- and silently, because the outputs are bitwise identical
    either way. And the INDEX has to be the monotone work counter:
    `c1-multihead-o-corrupt` was exactly a two-credit buffer whose slot came
    from a counter that restarted per head, so slots collided for odd counts.
    `work` never restarts inside a participant's range, so slot i and slot i+1
    are always distinct.
    """
    func = _entry_body(entry)
    allocations = {
        target.id: node.value.func.id
        for node in ast.walk(func)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        for target in node.targets if isinstance(target, ast.Name)
    }
    assert allocations.get('state') == 'DBuff', (
        f'{entry}: state must stay a two-slot DBuff, found '
        f'{allocations.get("state")!r}; a single slot re-serialises the three '
        f'pipes per head (see docs/research/kda_decode_perf.md)')

    loops = [n for n in ast.walk(func) if isinstance(n, ast.For)
             and isinstance(n.target, ast.Name) and n.target.id == 'work']
    assert len(loops) == 1, f'{entry}: expected exactly one per-head work loop'
    subscripts = [n for n in ast.walk(loops[0]) if isinstance(n, ast.Subscript)
                  and isinstance(n.value, ast.Name) and n.value.id == 'state']
    assert len(subscripts) == 1, (
        f'{entry}: the state slot must be selected exactly once per head, '
        f'found {len(subscripts)} subscripts of `state`')
    index = subscripts[0].slice
    assert isinstance(index, ast.Name) and index.id == 'work', (
        f'{entry}: the slot index must be the monotone per-core work counter, '
        f'not {ast.dump(index)}')


def _emitted(entry_name, block_dim=4):
    pytest.importorskip('ascriptor', reason='needs the pinned ascriptor compiler')
    import importlib.util
    from ascriptor.runtime import compile_kernel

    spec = importlib.util.spec_from_file_location(f'_kdap2_{entry_name}', STEP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    artifact = compile_kernel(getattr(module, entry_name), backend='cce',
                              block_dim=block_dim)
    return {name: blob.decode() for name, blob in artifact.files.items()}


#: UB high-water mark of each decode entry, in bytes, read out of the emitted
#: CCE on 2026-11-02 (KDA-P2). 2 state slots x 64 KiB plus the streaming tiles.
UB_HIGH_WATER = {'kda_decode_fp32_kernel': 172544,    # 168.5 KiB
                 'kda_decode_bf16_kernel': 188928}    # 184.5 KiB


#: The trailing UB tile of each entry, and a sibling allocated with the SAME
#: shape and dtype. A `Tensor` prints only its offset, so the last tile's size
#: is not directly readable -- it is taken from the sibling's measured
#: offset-to-offset gap rather than recomputed from the DSL shapes.
UB_TAIL = {'kda_decode_fp32_kernel': ('ou', 'qu', 'ku'),
           'kda_decode_bf16_kernel': ('ob', 'qb', 'kb')}


@pytest.mark.parametrize('entry', DECODE_ENTRIES)
def test_decode_ub_occupancy_matches_the_emitted_cce(entry):
    """The UB budget is read from the emitted allocations, never hand-computed.

    KDA-P1 estimated 168.5 KiB for the FP32 entry this way before the change
    existed; this pins what the compiler actually emits. A failure here means
    the UB layout moved -- re-measure and update the number, do not widen the
    bound, because the 256 KiB ceiling is hardware and the emitted layout is
    the only thing that knows where the tiles really landed.
    """
    vec = _emitted(entry)[f'{entry}_vec.h']
    pattern = re.compile(
        r'const (DBuff|Tensor)<(\w+), Position::UB> (\w+)\(\(uint64_t\)\((\d+)\)'
        r'(?:, \(uint64_t\)\((\d+)\))?\)')
    found = {}
    for kind, dtype, name, offset, stride in pattern.findall(vec):
        found.setdefault(name, dict(kind=kind, dtype=dtype, offset=int(offset),
                                    stride=int(stride) if stride else None))

    state = found['state']
    assert state['kind'] == 'DBuff', (
        f'{entry}: emitted state is a {state["kind"]}, not a two-slot DBuff')
    assert state['stride'] == 128 * 128 * 4, (
        f'{entry}: emitted state slot stride is {state["stride"]}, expected a '
        f'64 KiB FP32 128x128 tile')

    # Tiles are laid out consecutively in declaration order, so every tile's
    # size is the gap to the next offset. Check that holds for the state slots
    # (whose span IS printed) before trusting it for the trailing tile.
    ordered = sorted(found.items(), key=lambda kv: kv[1]['offset'])
    gaps = {name: ordered[i + 1][1]['offset'] - info['offset']
            for i, (name, info) in enumerate(ordered[:-1])}
    assert gaps['state'] == 2 * state['stride'], (
        f'{entry}: the state tile occupies {gaps["state"]} bytes of layout but '
        f'declares 2 x {state["stride"]}; the allocator is not consecutive, so '
        f'the trailing tile\'s size cannot be inferred this way')

    tail, sib_a, sib_b = UB_TAIL[entry]
    assert ordered[-1][0] == tail, (
        f'{entry}: the last UB tile is {ordered[-1][0]}, not {tail}; update '
        f'UB_TAIL and re-measure')
    assert found[tail]['dtype'] == found[sib_a]['dtype'], (
        f'{entry}: {tail} and {sib_a} no longer share a dtype')
    tail_size = found[sib_b]['offset'] - found[sib_a]['offset']
    high_water = ordered[-1][1]['offset'] + tail_size
    assert high_water == UB_HIGH_WATER[entry], (
        f'{entry}: emitted UB high-water mark is {high_water} bytes '
        f'({high_water / 1024:.1f} KiB), pinned value is '
        f'{UB_HIGH_WATER[entry]}; re-measure and update the constant')

    capacity_kb = json.loads(
        (pathlib.Path(importlib.import_module('ascriptor').__file__).parent
         / 'devices/profiles/950.json').read_text())['capacities_kb']['ub']
    assert high_water <= capacity_kb * 1024, (
        f'{entry}: {high_water} bytes exceeds the {capacity_kb} KiB UB')


@pytest.mark.parametrize('entry', DECODE_ENTRIES)
def test_decode_stays_free_of_cube_work(entry):
    """No cube instruction appears, so there is no FP32-cube / HF32 exposure.

    KDA-P1 established zero exposure for both decode entries; KDA-P2 is a pure
    vector/movement change and must not introduce the first one. Checked on the
    emitted CCE rather than the DSL source because that is where a cube
    instruction would actually have to show up.
    """
    files = _emitted(entry)
    banned = ('mmad', 'matmul', 'l1_to_l0', 'Position::L0A', 'Position::L0B',
              'Position::L0C', 'conv2d')
    offenders = {}
    for name, text in files.items():
        if name in ('tensorutils_cce.h', 'scalar_math.h', 'manifest.json'):
            continue  # shared headers, not this kernel's instruction stream
        hits = sorted(token for token in banned if token in text)
        if hits:
            offenders[name] = hits
    assert not offenders, f'{entry}: cube work appeared in the emission: {offenders}'
