# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Conversion/Cube idioms adapted under CANN Open Software License Agreement 2.0.
# See README.md for source identities and provenance.
"""写法：原始 VF/SIMT + Cube 语法糖。Native A5 HiF8 hybrid KDA.

F/J: native HF8 base plus three paired-FP16 residual cross products each;
V5 W/U/WS/QS/JD/KtD: nine shared dynamically normalized operand pairs;
each uses four native FP16 Cube dots with FP32 accumulation. Device SIMT
max/exponent/split and ldexp restoration retain FP32 carry. Unqualified candidate.
The arithmetic, tile addresses, CTRL60 save/clear/restore and conversion modes
come from the native-passed fixed-shape hybrid. Bounded V5 public/native
execution and 192/192 independent R2 saved-output replay under frozen numerical
gates are recorded in README.md; final qualification remains pending.
This is not an all-value verification claim.

Each launch is pure Vector/SIMT or Cube, block1, on the caller's stream. Physical
64/128 tiles and resource reservations remain fixed. Direct physical SIMT Tensor
arguments use STATIC axes because the declared822 lowering requires concrete
strides; these may specialize all 24 shapes. No binary reuse is claimed. Vector
load/store schedule axes remain dynamic and consume actual b/start/h/hv values.

Explicit Vec bytes (depth1): decode1280, narrow1536, encode768, scan32768,
prepare5120, mask33024, residual/output1536, score_combine1280, state2048.
V5 pair_partial_max/pair_exponent/split_pair/combine_pair use direct-GM
SIMT with no explicit Vec Tile reservation; each is a separate ordered launch; peak explicit
Vec remains33024 bytes, below the declared216KiB UB. No overlapping slots. Cube HF8 reserves
Mat8192/Left4096/Right4096/Acc16384; FP16 Mat16384/Left8192/Right8192/Acc16384.
SIMT registers/spills and compiler resource acceptance remain to be verified.
"""
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf

F32 = pl.DT_FP32
F16 = pl.DT_FP16
HF8 = pl.DT_HF8
U8 = pl.DT_UINT8
I32 = pl.DT_INT32


@pl.vector_function(mode='simt', max_threads=64)
def _init_status(status):
    # One writer for each of all 64 slots, no atomics or shared reductions.
    status[pl.simt.linear_thread_idx()] = 0


@pl.jit(arch='3510')
def init_status(status: pl.Tensor[[64], I32]):
    with pl.section_vector():
        _init_status[64](status)


@pl.vector_function(mode='simt', max_threads=64)
def _check_range(x, status, lower, upper, code):
    code = pl.simt.cast(code, I32)
    lane = pl.simt.linear_thread_idx()
    failed = status[lane]
    for i in pl.range(lane, x.shape[0], 64):
        value = x[i]
        # Ordered comparisons alone would accept NaN. These three independent
        # checks reject NaN and both infinities as well as out-of-domain values.
        if failed == 0:
            if value != value:
                failed = code
            if value < lower:
                failed = code
            if value > upper:
                failed = code
    status[lane] = failed


@pl.jit(arch='3510')
def check_range(x: pl.Tensor[[pl.STATIC], F32], status: pl.Tensor[[64], I32],
                lower: pl.DT_FP32, upper: pl.DT_FP32, code: pl.DT_INT32):
    with pl.section_vector():
        _check_range[64](x, status, lower, upper, code)


@pl.jit(arch='3510')
def check_half(x: pl.Tensor[[pl.STATIC], F16], status: pl.Tensor[[64], I32]):
    with pl.section_vector():
        _check_range[64](x, status, -65504.0, 65504.0, 7)


@pl.vector_function
def _decode(src, dst):
    p8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=HF8)
    p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    raw = vf.load_align(src, 0)
    a = vf.astype(raw, p8, dtype=F32, layout=pl.CastLayout.ZERO)
    b = vf.astype(raw, p8, dtype=F32, layout=pl.CastLayout.ONE)
    c = vf.astype(raw, p8, dtype=F32, layout=pl.CastLayout.TWO)
    d = vf.astype(raw, p8, dtype=F32, layout=pl.CastLayout.THREE)
    vf.store_align(dst, a, p32, [0, 0])
    vf.store_align(dst, b, p32, [1, 0])
    vf.store_align(dst, c, p32, [2, 0])
    vf.store_align(dst, d, p32, [3, 0])


@pl.jit(arch='3510', auto_mutex=True)
def decode_planes(raw: pl.Tensor[[pl.DYNAMIC, 256], HF8],
                  planes: pl.Tensor[[pl.DYNAMIC, 4, 64], F32]):
    sg = pl.make_tile_group(type=pl.TileType(shape=[1, 256], dtype=HF8,
        target_memory=pl.MemorySpace.Vec), addrs=0, mutex_ids='auto', depth=1)
    dg = pl.make_tile_group(type=pl.TileType(shape=[4, 64], dtype=F32,
        target_memory=pl.MemorySpace.Vec), addrs=0x100, mutex_ids='auto', depth=1)
    with pl.section_vector():
        for block in pl.range(raw.shape[0]):
            src = sg.current()
            dst = dg.current()
            pl.load(src, raw, [block, 0])
            _decode(src, dst)
            pl.store(planes, dst, [block, 0, 0], order=[1, 2])


@pl.vector_function(mode='simt', max_threads=64)
def _reorder(planes, dense):
    for i in pl.range(pl.simt.linear_thread_idx(), dense.shape[0], 64):
        dense[i] = planes[i // 256, i % 4, (i % 256) // 4]


@pl.jit(arch='3510')
def reorder_planes(planes: pl.Tensor[[pl.STATIC, 4, 64], F32],
                   dense: pl.Tensor[[pl.STATIC], F32]):
    with pl.section_vector():
        _reorder[64](planes, dense)


@pl.vector_function
def _narrow(src, dst):
    p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F16)
    for row in pl.range(2):
        for col in pl.range(0, 128, 64):
            x = vf.load_align(src, [row, col])
            y = vf.astype(x, p32, dtype=F16, layout=pl.CastLayout.ZERO,
                          round_mode=pl.VFRoundMode.CAST_RINT)
            # 64 FP32 containers -> 64 dense FP16, preserving logical order.
            vf.store_align(dst, y, p16, [row, col], dist=pl.StoreDist.PACK_B32)


@pl.jit(arch='3510', auto_mutex=True)
def narrow_half(x: pl.Tensor[[pl.DYNAMIC, 128], F32],
                half: pl.Tensor[[pl.DYNAMIC, 128], F16]):
    sg = pl.make_tile_group(type=pl.TileType(shape=[2, 128], dtype=F32,
        target_memory=pl.MemorySpace.Vec), addrs=0, mutex_ids='auto', depth=1)
    dg = pl.make_tile_group(type=pl.TileType(shape=[2, 128], dtype=F16,
        target_memory=pl.MemorySpace.Vec), addrs=0x400, mutex_ids='auto', depth=1)
    with pl.section_vector():
        for row in pl.range(0, x.shape[0], 2):
            src = sg.current()
            dst = dg.current()
            pl.load(src, x, [row, 0])
            _narrow(src, dst)
            pl.store(half, dst, [row, 0])


@pl.vector_function(mode='simt', max_threads=64)
def _pair_partial_max(source, partial, status):
    # Every lane owns one partial/status slot. Nonfinite values latch code7,
    # contribute zero, and never reach ilogb. No FP16 range restriction on x.
    lane = pl.simt.linear_thread_idx()
    peak = pl.simt.cast(0.0, F32)
    failed = status[lane]
    for i in pl.range(lane, source.shape[0], 64):
        value = source[i]
        invalid = pl.simt.cast(0, I32)
        if value != value:
            invalid = pl.simt.cast(1, I32)
        if value < -3.4028234663852886e38:
            invalid = pl.simt.cast(1, I32)
        if value > 3.4028234663852886e38:
            invalid = pl.simt.cast(1, I32)
        if invalid == 0:
            peak = pl.simt.max(peak, pl.simt.abs(value))
        else:
            if failed == 0:
                failed = pl.simt.cast(7, I32)
    partial[lane] = peak
    status[lane] = failed


@pl.jit(arch='3510')
def pair_partial_max(source: pl.Tensor[[pl.STATIC], F32],
                     partial: pl.Tensor[[64], F32], status: pl.Tensor[[64], I32]):
    with pl.section_vector():
        _pair_partial_max[64](source, partial, status)


@pl.vector_function(mode='simt', max_threads=64)
def _pair_exponent(partial, exponent):
    # A separate launch observes all64 partial writes; no block/warp barrier.
    if pl.simt.linear_thread_idx() == 0:
        peak = pl.simt.cast(0.0, F32)
        for lane in pl.range(64):
            peak = pl.simt.max(peak, partial[lane])
        power = pl.simt.cast(0, I32)
        if peak > 0.0:
            power = pl.simt.ilogb(peak) + pl.simt.cast(1, I32)
        exponent[0] = power


@pl.jit(arch='3510')
def pair_exponent(partial: pl.Tensor[[64], F32], exponent: pl.Tensor[[1], I32]):
    with pl.section_vector():
        _pair_exponent[64](partial, exponent)


@pl.vector_function(mode='simt', max_threads=64)
def _split_pair(source, exponent, high, low):
    power = exponent[0]
    for i in pl.range(pl.simt.linear_thread_idx(), source.shape[0], 64):
        value = source[i]
        # partial_max already latched failures. Sanitize only their dependent
        # computation so invalid inputs do not poison the scale/half planes.
        if value != value:
            value = pl.simt.cast(0.0, F32)
        if value < -3.4028234663852886e38:
            value = pl.simt.cast(0.0, F32)
        if value > 3.4028234663852886e38:
            value = pl.simt.cast(0.0, F32)
        normalized = pl.simt.ldexp(value, -power)
        h = pl.simt.cast(normalized, F16, mode=pl.RoundMode.CAST_RINT)
        widened = pl.simt.cast(h, F32)
        residual = normalized - widened
        l = pl.simt.cast(residual * 65536.0, F16, mode=pl.RoundMode.CAST_RINT)
        high[i] = h
        low[i] = l


@pl.jit(arch='3510')
def split_pair(source: pl.Tensor[[pl.STATIC], F32], exponent: pl.Tensor[[1], I32],
               high: pl.Tensor[[pl.STATIC], F16], low: pl.Tensor[[pl.STATIC], F16]):
    # Scalar Tensor stores address one half each; no VF packing/layout alias.
    # For finite FP32 source, e in[-148,128], |ldexp(x,-e)|<1 and |low|<=16.
    # No explicit flush/clamp. Actual822 scalar RINT/ldexp/subnormal behavior
    # still requires frontend, codegen and native consumer verification.
    with pl.section_vector():
        _split_pair[64](source, exponent, high, low)


@pl.vector_function(mode='simt', max_threads=64)
def _combine_pair(hh, hl, lh, ll, exponent_a, exponent_b, out):
    power = exponent_a[0] + exponent_b[0]
    for i in pl.range(pl.simt.linear_thread_idx(), out.shape[0], 64):
        # Direct exponent restoration never materializes 2**e or scaleA*scaleB.
        # Exponent sum is[-296,256]; individual term exponents reach[-328,256].
        a = pl.simt.ldexp(hh[i], power)
        b = pl.simt.ldexp(hl[i], power - pl.simt.cast(16, I32))
        c = pl.simt.ldexp(lh[i], power - pl.simt.cast(16, I32))
        d = pl.simt.ldexp(ll[i], power - pl.simt.cast(32, I32))
        ab = a + b
        abc = ab + c
        out[i] = abc + d


@pl.jit(arch='3510')
def combine_pair(hh: pl.Tensor[[pl.STATIC], F32], hl: pl.Tensor[[pl.STATIC], F32],
                 lh: pl.Tensor[[pl.STATIC], F32], ll: pl.Tensor[[pl.STATIC], F32],
                 exponent_a: pl.Tensor[[1], I32], exponent_b: pl.Tensor[[1], I32],
                 out: pl.Tensor[[pl.STATIC], F32]):
    with pl.section_vector():
        _combine_pair[64](hh, hl, lh, ll, exponent_a, exponent_b, out)


@pl.vector_function
def _encode(src, dst):
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F16)
    for row in pl.range(2):
        x = vf.load_align(src, [row, 0])
        y = vf.astype(x, p16, dtype=HF8, layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_ROUND, saturate=pl.SaturateMode.ON)
        # One byte in each B16 low byte -> 128 dense HF8 bytes per row.
        vf.store_align(dst, y, p16, [row, 0], dist=pl.StoreDist.PACK_B16)


@pl.jit(arch='3510', auto_mutex=True)
def encode_half(x: pl.Tensor[[pl.DYNAMIC, 128], F16],
                codes: pl.Tensor[[pl.DYNAMIC, 128], HF8],
                control: pl.Tensor[[6], pl.DT_INT64]):
    sg = pl.make_tile_group(type=pl.TileType(shape=[2, 128], dtype=F16,
        target_memory=pl.MemorySpace.Vec), addrs=0, mutex_ids='auto', depth=1)
    dg = pl.make_tile_group(type=pl.TileType(shape=[2, 128], dtype=HF8,
        target_memory=pl.MemorySpace.Vec), addrs=0x200, mutex_ids='auto', depth=1)
    with pl.section_vector():
        saved60 = pl.get_ctrl_spr(60, 60)
        pl.setval(control, 0, saved60)
        pl.setval(control, 1, pl.get_ctrl_spr(48, 48))
        pl.set_ctrl_spr(60, 60, 0)
        pl.setval(control, 2, pl.get_ctrl_spr(60, 60))
        pl.setval(control, 3, pl.get_ctrl_spr(48, 48))
        for row in pl.range(0, x.shape[0], 2):
            src = sg.current()
            dst = dg.current()
            pl.load(src, x, [row, 0])
            _encode(src, dst)
            pl.store(codes, dst, [row, 0])
        pl.set_ctrl_spr(60, 60, saved60)
        pl.setval(control, 4, pl.get_ctrl_spr(60, 60))
        pl.setval(control, 5, pl.get_ctrl_spr(48, 48))


@pl.vector_function
def _scan(tile):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    for col in pl.range(0, 128, 64):
        accum = vf.full(0.0, p, dtype=F32)
        for row in pl.range(64):
            x = vf.load_align(tile, [row, col])
            accum = vf.add(accum, x, p)
            vf.store_align(tile, accum, p, [row, col])


@pl.jit(arch='3510', auto_mutex=True)
def scan_gate(g: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC, 128], F32],
              G: pl.Tensor[[64, 128], F32], b: pl.DT_INT32, start: pl.DT_INT32, hv: pl.DT_INT32):
    group = pl.make_tile_group(type=pl.TileType(shape=[64, 128], dtype=F32,
        target_memory=pl.MemorySpace.Vec), addrs=0, mutex_ids='auto', depth=1)
    with pl.section_vector():
        tile = group.current()
        pl.load(tile, g, [b, start, hv, 0], order=[1, 3])
        _scan(tile)
        pl.store(G, tile, [0, 0])


@pl.vector_function
def _prepare(q, k, gate, tail, qp, kp, km, qa, ka, kt):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    zero = vf.full(0.0, p, dtype=F32)
    for col in pl.range(0, 128, 64):
        qr = vf.load_align(q, [0, col])
        kr = vf.load_align(k, [0, col])
        gr = vf.load_align(gate, [0, col])
        last = vf.load_align(tail, [0, col])
        mid = vf.muls(last, 0.5, p)
        plus = vf.exp_sub(gr, mid, p)
        minus = vf.exp_sub(mid, gr, p)
        absolute = vf.exp_sub(gr, zero, p)
        at_tail = vf.exp_sub(last, gr, p)
        q_plus = vf.mul(qr, plus, p)
        k_plus = vf.mul(kr, plus, p)
        k_minus = vf.mul(kr, minus, p)
        q_abs = vf.mul(qr, absolute, p)
        k_abs = vf.mul(kr, absolute, p)
        k_tail = vf.mul(kr, at_tail, p)
        vf.store_align(qp, q_plus, p, [0, col])
        vf.store_align(kp, k_plus, p, [0, col])
        vf.store_align(km, k_minus, p, [0, col])
        vf.store_align(qa, q_abs, p, [0, col])
        vf.store_align(ka, k_abs, p, [0, col])
        vf.store_align(kt, k_tail, p, [0, col])


@pl.jit(arch='3510', auto_mutex=True)
def prepare_rows(q: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC, 128], F32],
                 k: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC, 128], F32],
                 G: pl.Tensor[[64, 128], F32],
                 qp: pl.Tensor[[64, 128], F32], kp: pl.Tensor[[64, 128], F32],
                 km: pl.Tensor[[64, 128], F32], qa: pl.Tensor[[64, 128], F32],
                 ka: pl.Tensor[[64, 128], F32], kt: pl.Tensor[[64, 128], F32],
                 b: pl.DT_INT32, start: pl.DT_INT32, h: pl.DT_INT32):
    qg = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0, mutex_ids='auto', depth=1)
    kg = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x200, mutex_ids='auto', depth=1)
    gg = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x400, mutex_ids='auto', depth=1)
    tg = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x600, mutex_ids='auto', depth=1)
    qpg = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x800, mutex_ids='auto', depth=1)
    kpg = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0xa00, mutex_ids='auto', depth=1)
    kmg = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0xc00, mutex_ids='auto', depth=1)
    qag = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0xe00, mutex_ids='auto', depth=1)
    kag = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x1000, mutex_ids='auto', depth=1)
    ktg = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x1200, mutex_ids='auto', depth=1)
    with pl.section_vector():
        tail = tg.current()
        pl.load(tail, G, [63, 0])
        for row in pl.range(64):
            qr = qg.current()
            kr = kg.current()
            gr = gg.current()
            qpr = qpg.current()
            kpr = kpg.current()
            kmr = kmg.current()
            qar = qag.current()
            kar = kag.current()
            ktr = ktg.current()
            pl.load(qr, q, [b, start + row, h, 0], order=[1, 3])
            pl.load(kr, k, [b, start + row, h, 0], order=[1, 3])
            pl.load(gr, G, [row, 0])
            _prepare(qr, kr, gr, tail, qpr, kpr, kmr, qar, kar, ktr)
            pl.store(qp, qpr, [row, 0])
            pl.store(kp, kpr, [row, 0])
            pl.store(km, kmr, [row, 0])
            pl.store(qa, qar, [row, 0])
            pl.store(ka, kar, [row, 0])
            pl.store(kt, ktr, [row, 0])


@pl.vector_function(mode='simt', max_threads=64)
def _gather_inputs(v, beta, vc, bc, b, start, hv):
    lane = pl.simt.linear_thread_idx()
    bc[0, lane] = beta[b, start + lane, hv]
    for i in pl.range(lane, 64 * 128, 64):
        vc[i // 128, i % 128] = v[b, start + i // 128, hv, i % 128]


@pl.jit(arch='3510')
def gather_inputs(v: pl.Tensor[[pl.STATIC, pl.STATIC, pl.STATIC, 128], F32],
                  beta: pl.Tensor[[pl.STATIC, pl.STATIC, pl.STATIC], F32],
                  vc: pl.Tensor[[64, 128], F32], bc: pl.Tensor[[1, 64], F32],
                  b: pl.DT_INT32, start: pl.DT_INT32, hv: pl.DT_INT32):
    with pl.section_vector():
        _gather_inputs[64](v, beta, vc, bc, b, start, hv)


@pl.vector_function
def _mask(F, J, beta):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    pi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=I32)
    zero = vf.full(0.0, p, dtype=F32)
    column = vf.arange(0, dtype=I32, index_order=pl.IndexOrder.INCREASE_ORDER)
    for row in pl.range(64):
        f = vf.load_align(F, [row, 0])
        j = vf.load_align(J, [row, 0])
        b = vf.load_align(beta, row, dist=pl.LoadDist.BRC_B32)
        bf = vf.mul(f, b, p)
        strict = vf.lt(column, row, pi)
        inclusive = vf.lt(column, row + 1, pi)
        l = vf.select(bf, zero, strict)
        lower_j = vf.select(j, zero, inclusive)
        vf.store_align(F, l, p, [row, 0])
        vf.store_align(J, lower_j, p, [row, 0])


@pl.jit(arch='3510', auto_mutex=True)
def mask_scores(F: pl.Tensor[[64, 64], F32], J: pl.Tensor[[64, 64], F32],
                beta: pl.Tensor[[1, 64], F32], L: pl.Tensor[[64, 64], F32],
                Jlower: pl.Tensor[[64, 64], F32]):
    fg = pl.make_tile_group(type=pl.TileType(shape=[64, 64], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0, mutex_ids='auto', depth=1)
    jg = pl.make_tile_group(type=pl.TileType(shape=[64, 64], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x4000, mutex_ids='auto', depth=1)
    bg = pl.make_tile_group(type=pl.TileType(shape=[1, 64], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x8000, mutex_ids='auto', depth=1)
    with pl.section_vector():
        f = fg.current()
        j = jg.current()
        b = bg.current()
        pl.load(f, F, [0, 0])
        pl.load(j, J, [0, 0])
        pl.load(b, beta, [0, 0])
        _mask(f, j, b)
        pl.store(L, f, [0, 0])
        pl.store(Jlower, j, [0, 0])


@pl.vector_function(mode='simt', max_threads=64)
def _solve(L, beta, A):
    # Each column is independent. Previous-row GM reads belong to this thread.
    col = pl.simt.linear_thread_idx()
    for row in pl.range(64):
        value = pl.simt.cast(0.0, F32)
        if row == col:
            value = beta[0, row]
        for k in pl.range(row):
            value = value - L[row, k] * A[k, col]
        A[row, col] = value


@pl.jit(arch='3510')
def triangular_solve(L: pl.Tensor[[64, 64], F32],
                     beta: pl.Tensor[[1, 64], F32], A: pl.Tensor[[64, 64], F32]):
    with pl.section_vector():
        _solve[64](L, beta, A)


@pl.vector_function(mode='simt', max_threads=64)
def _transpose(src, dst):
    for i in pl.range(pl.simt.linear_thread_idx(), src.shape[0] * src.shape[1], 64):
        dst[i % src.shape[1], i // src.shape[1]] = src[i // src.shape[1], i % src.shape[1]]


@pl.jit(arch='3510')
def transpose_bytes(src: pl.Tensor[[64, 128], U8],
                    dst: pl.Tensor[[128, 64], U8]):
    with pl.section_vector():
        _transpose[64](src, dst)


@pl.jit(arch='3510')
def transpose_half(src: pl.Tensor[[64, 128], F16],
                   dst: pl.Tensor[[128, 64], F16]):
    # Typed element movement: half elements are never treated as U8 bytes.
    with pl.section_vector():
        _transpose[64](src, dst)


@pl.jit(arch='3510', auto_mutex=True)
def cube_mm(a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], HF8],
            b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], HF8],
            out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], F32]):
    ag = pl.make_tile_group(type=pl.TileType(shape=[64, 64], dtype=HF8, target_memory=pl.MemorySpace.Mat, layout=pl.NZ), addrs=0, mutex_ids='auto', depth=1)
    bg = pl.make_tile_group(type=pl.TileType(shape=[64, 64], dtype=HF8, target_memory=pl.MemorySpace.Mat, layout=pl.NZ), addrs=0x1000, mutex_ids='auto', depth=1)
    la = pl.make_tile_group(type=pl.TileType(shape=[64, 64], dtype=HF8, target_memory=pl.MemorySpace.Left, layout=pl.NZ), addrs=0, mutex_ids='auto', depth=1)
    lb = pl.make_tile_group(type=pl.TileType(shape=[64, 64], dtype=HF8, target_memory=pl.MemorySpace.Right, layout=pl.ZN), addrs=0, mutex_ids='auto', depth=1)
    cg = pl.make_tile_group(type=pl.TileType(shape=[64, 64], dtype=F32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ, fractal=1024), addrs=0, mutex_ids='auto', depth=1)
    with pl.section_cube():
        for mi in pl.range(0, a.shape[0], 64):
            for ni in pl.range(0, b.shape[1], 64):
                ac = cg.current()
                aa = ag.current()
                bb = bg.current()
                pl.load(aa, a, [mi, 0])
                pl.load(bb, b, [0, ni])
                pl.gemm(ac, aa, bb, l0a=la, l0b=lb, init=True)
                for ki in pl.range(64, a.shape[1], 64):
                    aa = ag.current()
                    bb = bg.current()
                    pl.load(aa, a, [mi, ki])
                    pl.load(bb, b, [ki, ni])
                    pl.gemm(ac, aa, bb, l0a=la, l0b=lb, init=False)
                pl.store(out, ac, [mi, ni])


@pl.jit(arch='3510', auto_mutex=True)
def cube_mm_f16(a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], F16],
            b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], F16],
            out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], F32]):
    ag = pl.make_tile_group(type=pl.TileType(shape=[64, 64], dtype=F16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ), addrs=0, mutex_ids='auto', depth=1)
    bg = pl.make_tile_group(type=pl.TileType(shape=[64, 64], dtype=F16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ), addrs=0x2000, mutex_ids='auto', depth=1)
    la = pl.make_tile_group(type=pl.TileType(shape=[64, 64], dtype=F16, target_memory=pl.MemorySpace.Left, layout=pl.NZ), addrs=0, mutex_ids='auto', depth=1)
    lb = pl.make_tile_group(type=pl.TileType(shape=[64, 64], dtype=F16, target_memory=pl.MemorySpace.Right, layout=pl.ZN), addrs=0, mutex_ids='auto', depth=1)
    cg = pl.make_tile_group(type=pl.TileType(shape=[64, 64], dtype=F32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ, fractal=1024), addrs=0, mutex_ids='auto', depth=1)
    with pl.section_cube():
        for mi in pl.range(0, a.shape[0], 64):
            for ni in pl.range(0, b.shape[1], 64):
                ac = cg.current()
                aa = ag.current()
                bb = bg.current()
                pl.load(aa, a, [mi, 0])
                pl.load(bb, b, [0, ni])
                pl.gemm(ac, aa, bb, l0a=la, l0b=lb, init=True)
                for ki in pl.range(64, a.shape[1], 64):
                    aa = ag.current()
                    bb = bg.current()
                    pl.load(aa, a, [mi, ki])
                    pl.load(bb, b, [ki, ni])
                    pl.gemm(ac, aa, bb, l0a=la, l0b=lb, init=False)
                pl.store(out, ac, [mi, ni])


@pl.vector_function
def _residual(u, ws, dst):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    for col in pl.range(0, 128, 64):
        x = vf.load_align(u, [0, col])
        y = vf.load_align(ws, [0, col])
        z = vf.sub(x, y, p)
        vf.store_align(dst, z, p, [0, col])


@pl.jit(arch='3510', auto_mutex=True)
def residual(u: pl.Tensor[[64, 128], F32], ws: pl.Tensor[[64, 128], F32],
             D: pl.Tensor[[64, 128], F32]):
    ug = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0, mutex_ids='auto', depth=1)
    wg = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x200, mutex_ids='auto', depth=1)
    dg = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x400, mutex_ids='auto', depth=1)
    with pl.section_vector():
        for row in pl.range(64):
            a = ug.current()
            b = wg.current()
            d = dg.current()
            pl.load(a, u, [row, 0])
            pl.load(b, ws, [row, 0])
            _residual(a, b, d)
            pl.store(D, d, [row, 0])


@pl.vector_function
def _output(qs, jd, dst):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    for col in pl.range(0, 128, 64):
        a = vf.load_align(qs, [0, col])
        b = vf.load_align(jd, [0, col])
        total = vf.add(a, b, p)
        scaled = vf.muls(total, 0.08838834764831845, p)
        vf.store_align(dst, scaled, p, [0, col])


@pl.jit(arch='3510', auto_mutex=True)
def output_rows(qs: pl.Tensor[[64, 128], F32], jd: pl.Tensor[[64, 128], F32],
                o: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC, 128], F32],
                b: pl.DT_INT32, start: pl.DT_INT32, hv: pl.DT_INT32):
    qg = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0, mutex_ids='auto', depth=1)
    jg = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x200, mutex_ids='auto', depth=1)
    og = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x400, mutex_ids='auto', depth=1)
    with pl.section_vector():
        for row in pl.range(64):
            q = qg.current()
            j = jg.current()
            dst = og.current()
            pl.load(q, qs, [row, 0])
            pl.load(j, jd, [row, 0])
            _output(q, j, dst)
            pl.store(o, dst, [b, start + row, hv, 0], order=[1, 3])


@pl.vector_function
def _state(old, update, tail, dst, row):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    zero = vf.full(0.0, p, dtype=F32)
    last = vf.load_align(tail, row, dist=pl.LoadDist.BRC_B32)
    decay = vf.exp_sub(last, zero, p)
    for col in pl.range(0, 128, 64):
        s = vf.load_align(old, [0, col])
        u = vf.load_align(update, [0, col])
        decayed = vf.mul(s, decay, p)
        new = vf.add(decayed, u, p)
        vf.store_align(dst, new, p, [0, col])


@pl.jit(arch='3510', auto_mutex=True)
def update_state(old: pl.Tensor[[128, 128], F32], update: pl.Tensor[[128, 128], F32],
                 G: pl.Tensor[[64, 128], F32], new: pl.Tensor[[128, 128], F32]):
    sg = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0, mutex_ids='auto', depth=1)
    ug = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x200, mutex_ids='auto', depth=1)
    tg = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x400, mutex_ids='auto', depth=1)
    dg = pl.make_tile_group(type=pl.TileType(shape=[1, 128], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x600, mutex_ids='auto', depth=1)
    with pl.section_vector():
        tail = tg.current()
        pl.load(tail, G, [63, 0])
        for row in pl.range(128):
            s = sg.current()
            u = ug.current()
            d = dg.current()
            pl.load(s, old, [row, 0])
            pl.load(u, update, [row, 0])
            _state(s, u, tail, d, row)
            pl.store(new, d, [row, 0])


@pl.vector_function
def _combine_score(base, c1, c2, c3, dst):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    a = vf.load_align(base, [0, 0])
    b = vf.load_align(c1, [0, 0])
    c = vf.load_align(c2, [0, 0])
    d = vf.load_align(c3, [0, 0])
    total = vf.add(a, b, p)
    total = vf.add(total, c, p)
    total = vf.add(total, d, p)
    vf.store_align(dst, total, p, [0, 0])


@pl.jit(arch='3510', auto_mutex=True)
def combine_score(base: pl.Tensor[[64, 64], F32], c1: pl.Tensor[[64, 64], F32],
                  c2: pl.Tensor[[64, 64], F32], c3: pl.Tensor[[64, 64], F32],
                  out: pl.Tensor[[64, 64], F32]):
    # Five disjoint 256-byte Vec rows, depth1: 1280 bytes live. Ordered
    # launches retain every GM input through final status synchronization.
    ag = pl.make_tile_group(type=pl.TileType(shape=[1, 64], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0, mutex_ids='auto', depth=1)
    bg = pl.make_tile_group(type=pl.TileType(shape=[1, 64], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x100, mutex_ids='auto', depth=1)
    cg = pl.make_tile_group(type=pl.TileType(shape=[1, 64], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x200, mutex_ids='auto', depth=1)
    dg = pl.make_tile_group(type=pl.TileType(shape=[1, 64], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x300, mutex_ids='auto', depth=1)
    og = pl.make_tile_group(type=pl.TileType(shape=[1, 64], dtype=F32, target_memory=pl.MemorySpace.Vec), addrs=0x400, mutex_ids='auto', depth=1)
    with pl.section_vector():
        for row in pl.range(64):
            a = ag.current()
            b = bg.current()
            c = cg.current()
            d = dg.current()
            dst = og.current()
            pl.load(a, base, [row, 0])
            pl.load(b, c1, [row, 0])
            pl.load(c, c2, [row, 0])
            pl.load(d, c3, [row, 0])
            _combine_score(a, b, c, d, dst)
            pl.store(out, dst, [row, 0])
