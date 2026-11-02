"""BF16 calibration, native graph ownership, public gates and fixed budgets."""
import ast
import importlib.util
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ascend_fla.ops import gdn_chunk_fwd as api

ROOT=Path(__file__).resolve().parents[1]/'kernels/projects/a5/gdn_chunk_fwd_bf16'
STAGES=ROOT/'kernels/stages.py'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


ref=load('bf01_test_ref',ROOT/'ref/reference.py')
oracle=load('bf01_test_oracle',ROOT/'ref/oracle.py')
stage_ref=load('bf01_test_stage_ref',ROOT/'ref/stages.py')


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def inputs(ratio=2,chunks=1,dtype='bfloat16'):
    return ref.make_inputs(dict(seed=7314,B=1,T=64*chunks,H=2,HV=2*ratio,dtype=dtype))


@pytest.mark.parametrize('dtype',['bfloat16','float32'])
@pytest.mark.parametrize('ratio',[1,2,4,8])
@pytest.mark.parametrize('chunks',[1,3])
def test_independent_block_and_stage_references(dtype,ratio,chunks):
    x=inputs(ratio,chunks,dtype);before={n:v.clone() for n,v in x.items()}
    b=ref.reference(x);stages=stage_ref.reference_stages(x)
    for n in b:assert ref.metric(stages[n],b[n])['relative_l2']<=1e-4
    if os.environ.get('FLA_GDN_NAIVE'):
        a=oracle.reference(x)
        for n in b:assert ref.metric(b[n],a[n])['relative_l2']<=1e-4
    for n in x:assert torch.equal(x[n],before[n])
    ref.validate_reference(x,b)


@pytest.mark.parametrize('dtype',['bfloat16','float32'])
@pytest.mark.parametrize('ratio',[1,2,3,8])
def test_allocation_graph_preserves_original_typed_inputs(monkeypatch,dtype,ratio):
    pipeline=api._native_pipeline();x=inputs(ratio,dtype=dtype)
    fake=tuple(SimpleNamespace(name=name) for name,_,_ in pipeline.GRAPH)
    monkeypatch.setattr(pipeline,'entries',lambda selected:fake)
    seen=[];ops=[]
    class Audit(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            ops.append(str(func));return func(*args,**(kwargs or {}))
    def launch(entry,sources,outputs,scalars):
        if not seen:
            for n in ('q','k','v'):assert sources[n] is x[n]
            assert scalars['HK']==2 and scalars['H']==2*ratio
        else:assert 'HK' not in scalars
        seen.append(entry.name)
        return outputs
    with Audit():got=pipeline.run(x,launch,retain_stages=False)
    assert len(seen)==5 and set(ops)=={'aten.empty.memory_format'}
    assert got['o'].shape==x['v'].shape and got['o'].dtype==x['v'].dtype
    assert got['final_state'].shape==(1,2*ratio,128,128)
    assert got['final_state'].dtype==torch.float32
    assert all(got['o'].data_ptr()!=value.data_ptr() for value in x.values())


def test_zero_floor_requires_exact_zero_and_negative_controls():
    x=inputs();x['beta'].zero_();expected=ref.reference(x)
    assert all(ref.floor(v)==0. and ref.budget(v,torch.bfloat16)==0. for v in expected.values())
    assert ref.acceptable(expected,expected,torch.bfloat16)
    bad={n:v.clone() for n,v in expected.items()};bad['o'].flatten()[0]=1e-30
    assert not ref.acceptable(bad,expected,torch.bfloat16)
    x=inputs();expected=ref.reference(x)
    for change in (lambda v:torch.zeros_like(v),lambda v:-v,lambda v:v*1.25):
        assert not ref.acceptable({n:change(v) for n,v in expected.items()},expected,torch.bfloat16)


def test_literal_oracle_hash_gate(tmp_path,monkeypatch):
    fake=tmp_path/'naive.py';fake.write_text("raise AssertionError('must not execute')\n")
    monkeypatch.setenv('FLA_GDN_NAIVE',str(fake));oracle.load.cache_clear()
    with pytest.raises(ValueError,match='FLA pin'):oracle.load()
    oracle.load.cache_clear()


@pytest.mark.parametrize('name',['q','k','v','g','beta'])
def test_bf16_public_rejects_noncontiguous_without_dispatch(monkeypatch,name):
    x=inputs();shape=x[name].shape
    x[name]=torch.empty((*shape[:-1],shape[-1]*2),dtype=x[name].dtype)[...,::2]
    monkeypatch.setattr(api,'_native_pipeline',lambda:pytest.fail('invalid input dispatched'))
    with pytest.raises(ValueError,match='contiguous'):
        api.chunk_gdn(**x,launcher='board')


@pytest.mark.parametrize('name',['g','beta'])
def test_gate_storage_requires_fp32(monkeypatch,name):
    x=inputs();x[name]=x[name].bfloat16()
    monkeypatch.setattr(api,'_native_pipeline',lambda:pytest.fail('invalid input dispatched'))
    with pytest.raises(ValueError,match='requires float32'):
        api.chunk_gdn(**x,launcher='board')


@pytest.mark.parametrize('option,value,match',[
    ('initial_state',torch.zeros(1,4,128,128),'initial_state'),
    ('head_first',True,'head_first'),('scale',1.,'scale'),
    ('block_dim',True,'block_dim'),('block_dim',3,'block_dim')])
def test_bf16_option_gates(monkeypatch,option,value,match):
    monkeypatch.setattr(api,'_native_pipeline',lambda:pytest.fail('invalid input dispatched'))
    with pytest.raises(ValueError,match=match):
        api.chunk_gdn(**inputs(),launcher='board',**{option:value})


# --- GDN-P2: the blocked causal triangle in scores_vf / wy_vf -----------------
# scores and wy are the SAME kernel objects for FP32 and BF16 (STAGES_F32 /
# STAGES_BF16 in stages.py), so these guards cover both dtype paths at once.
# They are reference-free and run without hardware: the blocked walk is only
# bitwise neutral if it visits exactly the same (i, j) pairs in the same
# per-row order as the flat walk it replaced, and that is decidable here.

def _tile_constants():
    source=STAGES.read_text()
    out={}
    for name in ('C','D','BLK'):
        found=re.search(rf'^{name} = (\d+)$',source,re.M)
        assert found,f'{name} missing from {STAGES}'
        out[name]=int(found.group(1))
    return out


def _flat_scores_walk(c):
    """The pre-GDN-P2 form: `for i in range(count)` / `for j in range(i + 1)`."""
    score=[];lower=[]
    for i in range(c):
        for j in range(i+1):
            score.append((i,j))
            if j<i:lower.append((i,j))
    return score,lower


def _blocked_scores_walk(c,blk):
    score=[];lower=[]
    for ibase in range(0,c,blk):
        for ii in range(blk):
            for jbase in range(0,ibase,blk):
                for jj in range(blk):
                    score.append((ibase+ii,jbase+jj));lower.append((ibase+ii,jbase+jj))
            for jj in range(blk):
                if jj<=ii:
                    score.append((ibase+ii,ibase+jj))
                    if jj<ii:lower.append((ibase+ii,ibase+jj))
    return score,lower


def _flat_wy_walk(c):
    """The pre-GDN-P2 form: `for i in range(0, count, 2)` / `for j in range(C): if j < i`."""
    return [(i,tuple(j for j in range(c) if j<i)) for i in range(0,c,2)]


def _blocked_wy_walk(c,blk):
    rows=[]
    for ibase in range(0,c,blk):
        for ii in range(0,blk,2):
            order=[jbase+jj for jbase in range(0,ibase,blk) for jj in range(blk)]
            order+= [ibase+jj for jj in range(blk) if jj<ii]
            rows.append((ibase+ii,tuple(order)))
    return rows


def test_blocked_triangle_constants_admit_the_blocking():
    c=_tile_constants()
    assert c['C']%c['BLK']==0,'BLK must tile C exactly or the diagonal block is wrong'
    assert c['BLK']%2==0,'wy_vf pairs rows inside a block via range(0, BLK, 2)'


def test_blocked_scores_walk_equals_the_flat_walk_exactly():
    c=_tile_constants()
    assert _blocked_scores_walk(c['C'],c['BLK'])==_flat_scores_walk(c['C'])


def test_blocked_wy_walk_preserves_every_row_pair_and_its_j_order():
    c=_tile_constants()
    # Order matters here, unlike scores: ur/un/wr/wn accumulate across j.
    assert _blocked_wy_walk(c['C'],c['BLK'])==_flat_wy_walk(c['C'])


def test_blocked_walk_drops_guards_only_below_the_diagonal():
    c=_tile_constants();blk=c['BLK']
    unguarded=[(ibase+ii,jbase+jj)
               for ibase in range(0,c['C'],blk) for ii in range(blk)
               for jbase in range(0,ibase,blk) for jj in range(blk)]
    assert unguarded,'the sub-diagonal blocks must carry work'
    assert all(j<i for i,j in unguarded),'an unguarded pair violated causality'


def _stage_loop_bounds(name):
    """Per `for` loop in one @vf stage: (callee, args, enclosing unroll targets)."""
    tree=ast.parse(STAGES.read_text())
    functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    assert name in functions,f'{name} missing from {STAGES}'
    rows=[]
    def walk(node,unrolled):
        for child in ast.iter_child_nodes(node):
            if isinstance(child,ast.For):
                call=child.iter
                callee=(call.func.id if isinstance(call,ast.Call)
                        and isinstance(call.func,ast.Name) else None)
                args=list(call.args) if isinstance(call,ast.Call) else []
                rows.append((callee,args,set(unrolled)))
                inner=set(unrolled)
                if callee=='unroll' and isinstance(child.target,ast.Name):
                    inner.add(child.target.id)
                walk(child,inner)
            else:
                walk(child,unrolled)
    walk(functions[name],set())
    return rows


@pytest.mark.parametrize('stage',['scores_vf','wy_vf'])
def test_shared_triangle_stages_keep_every_trip_count_compile_time(stage):
    """No loop bound may be derived from an enclosing VF induction variable.

    This is the property the pre-existing wy_vf source comment was protecting:
    on CANN 9.2 / 950PR a VF loop bounded directly by the enclosing VF induction
    variable omitted the last contribution. The blocking keeps every trip count
    constant; reintroducing a dependent bound would silently drop work, so guard
    it statically rather than hope a shape case catches it.
    """
    allowed={'C','D','BLK'}
    bounds=_stage_loop_bounds(stage)
    assert bounds,f'{stage} has no loops'
    assert any(callee=='unroll' for callee,_,_ in bounds),f'{stage} is not blocked'
    for callee,args,unrolled in bounds:
        assert callee in ('range','unroll'),f'{stage}: unexpected loop over {callee}'
        for arg in args:
            if isinstance(arg,ast.Constant) and isinstance(arg.value,int):
                continue
            if isinstance(arg,ast.Name) and arg.id in allowed:
                continue
            # An unroll induction variable is a real Python int at trace time.
            if callee=='unroll' and isinstance(arg,ast.Name) and arg.id in unrolled:
                continue
            pytest.fail(f'{stage}: loop bound {ast.unparse(arg)} is not compile-time')


@pytest.mark.parametrize('stage',['scores_vf','wy_vf'])
def test_shared_triangle_stages_no_longer_take_a_row_count(stage):
    tree=ast.parse(STAGES.read_text())
    functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    names=[a.arg for a in functions[stage].args.args]
    assert 'count' not in names,f'{stage} must walk the full C, not a dynamic count'
