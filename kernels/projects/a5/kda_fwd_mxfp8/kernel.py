# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Conversion/Cube idioms adapted under CANN Open Software License Agreement 2.0.
# See README.md for provenance and source identities.
"""写法：原始 VF/SIMT + Cube 语法糖。Bounded A5 MXFP8 KDA stages.

One source mapping covers B=1/2, C=1/2/3, (H,HV)=(1,1)/(1,2)/(2,2)/(2,4),
K=V=128, chunk64, block1. Actual b/start/h/hv indexing is in the shared KDA
kernels. Physical SIMT Tensor axes are STATIC: the declared822 lowering needs
concrete strides. VF-only schedule axes stay dynamic. No binary reuse claim.

External E4M3FN carriers use logical K/V32 E8 scales126/127/128. VF decode
produces four64-lane planes, static SIMT restores byte-interleaved logical
order and applies the exact power-of-two scale. Native validation rejects
invalid scale codes before any decode/scale consumers; decoded NaNs and bounds use shared
native checks. No host tensor arithmetic or fallback.

F/J normalized FP32 -> FP16 RNE -> exact FP32 widen -> native E4M3FN ROUND_R
finite saturation PACK4_B32. Kminus is FP32-transposed before quantization.
The two K64 scale panels have physical [2,64,2] byte storage and share views
A[64,1,2], B[1,64,2]. Zero-offset default TLOAD has no order override. Both
panels accumulate in the same Acc with init=True/False. F/J keep these native
MX bases and add three shared paired-FP16 residual cross products each,
combined by the shared pure-VF FP32 score epilogue. V5 six other products use shared normalized operand pairs and four native
FP16 Cube dots each; state and all accumulation remain FP32.

Every launch is pure Vector/SIMT or Cube with GM/current-stream ordering,
single slot, block1; no cross-core events. Vec decode1280/scale_narrow3584/
encode320 bytes, shared maximum33024. MX Mat8448, Left4096, Right4096,
ScaleLeft128, ScaleRight128, Acc16384 bytes. Shared FP16 Mat16384,
Left8192, Right8192, Acc16384. SIMT registers/spills and complete resource
acceptance are unverified. Physical tiles remain64/128, no tails.

Range proof: |q/k|<=1/16, |v/h0|<=1/4, beta[0,1], g[-1/64,0]. Chunk gate
sum[-1,0] bounds balanced factors by exp(1/2), absolute factors by1. Score
inverse scale in{1/2,1,2} gives <=exp(1/2)/8 before FP16 conversion. Other transport sources are checked for FP32 finiteness and dynamically
normalized before FP16 RNE; both planes are checked. Results checked for
FP32 finite values. No arbitrary-domain error budget is asserted.

Native-passed low-bit base arithmetic is preserved. Bounded V5 public/native
execution and 192/192 independent R2 saved-output replay under frozen numerical
gates are recorded in README.md; final qualification remains pending.
This is not an all-value verification claim.
"""
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf

F32=pl.DT_FP32
F16=pl.DT_FP16
FP8=pl.DT_FP8E4M3FN
E8=pl.DT_FP8E8M0
U8=pl.DT_UINT8
I32=pl.DT_INT32


@pl.vector_function(mode='simt', max_threads=64)
def _check_scale_codes(codes, status):
    lane = pl.simt.linear_thread_idx()
    failed = status[lane]
    for i in pl.range(lane, codes.shape[0], 64):
        code = codes[i]
        if code < 126:
            if failed == 0:
                failed = pl.simt.cast(9, I32)
        if code > 128:
            if failed == 0:
                failed = pl.simt.cast(9, I32)
    status[lane] = failed


@pl.jit(arch='3510')
def check_scale_codes(codes: pl.Tensor[[pl.STATIC], U8],
                      status: pl.Tensor[[64], I32]):
    with pl.section_vector():
        _check_scale_codes[64](codes, status)


@pl.vector_function
def _decode(src, dst):
    p8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP8)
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
def decode_planes(raw: pl.Tensor[[pl.DYNAMIC, 256], FP8],
                  planes: pl.Tensor[[pl.DYNAMIC, 4, 64], F32]):
    sg = pl.make_tile_group(type=pl.TileType(shape=[1, 256], dtype=FP8,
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



@pl.vector_function(mode='simt', max_threads=64)
def _transpose(src, dst):
    for i in pl.range(pl.simt.linear_thread_idx(), src.shape[0] * src.shape[1], 64):
        dst[i % src.shape[1], i // src.shape[1]] = src[i // src.shape[1], i % src.shape[1]]



@pl.vector_function
def _scale_narrow(src, inv, normalized, half):
    p32=vf.create_mask(pattern=pl.MaskPattern.ALL,dtype=F32)
    for row in pl.range(2):
        for col in pl.range(0,128,64):
            x=vf.load_align(src,[row,col])
            r=vf.load_align(inv,[row,col])
            y=vf.mul(x,r,p32)
            h=vf.astype(y,p32,dtype=F16,layout=pl.CastLayout.ZERO,
                        round_mode=pl.VFRoundMode.CAST_RINT)
            vf.store_align(normalized,y,p32,[row,col])
            vf.store_align(half,h,p32,[row,col],dist=pl.StoreDist.PACK_B32)



@pl.jit(arch='3510',auto_mutex=True)
def scale_narrow(x:pl.Tensor[[pl.DYNAMIC,128],F32],
                 inv:pl.Tensor[[pl.DYNAMIC,128],F32],
                 normalized:pl.Tensor[[pl.DYNAMIC,128],F32],
                 half:pl.Tensor[[pl.DYNAMIC,128],F16]):
    xg=pl.make_tile_group(type=pl.TileType(shape=[2,128],dtype=F32,target_memory=pl.MemorySpace.Vec),addrs=0,mutex_ids='auto',depth=1)
    ig=pl.make_tile_group(type=pl.TileType(shape=[2,128],dtype=F32,target_memory=pl.MemorySpace.Vec),addrs=0x400,mutex_ids='auto',depth=1)
    ng=pl.make_tile_group(type=pl.TileType(shape=[2,128],dtype=F32,target_memory=pl.MemorySpace.Vec),addrs=0x800,mutex_ids='auto',depth=1)
    hg=pl.make_tile_group(type=pl.TileType(shape=[2,128],dtype=F16,target_memory=pl.MemorySpace.Vec),addrs=0xc00,mutex_ids='auto',depth=1)
    with pl.section_vector():
        for row in pl.range(0,x.shape[0],2):
            xt=xg.current()
            it=ig.current()
            nt=ng.current()
            ht=hg.current()
            pl.load(xt,x,[row,0])
            pl.load(it,inv,[row,0])
            _scale_narrow(xt,it,nt,ht)
            pl.store(normalized,nt,[row,0])
            pl.store(half,ht,[row,0])



@pl.vector_function(mode='simt', max_threads=64)
def _widen_half(src,dst):
    lane=pl.simt.linear_thread_idx()
    for row in pl.range(src.shape[0]):
        for col in pl.range(lane,128,64):
            dst[row,col]=pl.simt.cast(src[row,col],F32)



@pl.jit(arch='3510')
def widen_half_a(x:pl.Tensor[[64,128],F16],
               widened:pl.Tensor[[64,128],F32]):
    with pl.section_vector():
        _widen_half[64](x,widened)



@pl.vector_function
def _encode(src,dst):
    p32=vf.create_mask(pattern=pl.MaskPattern.ALL,dtype=F32)
    x=vf.load_align(src,[0,0])
    y=vf.astype(x,p32,dtype=FP8,layout=pl.CastLayout.ZERO,
                round_mode=pl.VFRoundMode.CAST_RINT,saturate=pl.SaturateMode.ON)
    vf.store_align(dst,y,p32,[0,0],dist=pl.StoreDist.PACK4_B32)



@pl.jit(arch='3510',auto_mutex=True)
def encode_f32(x:pl.Tensor[[pl.DYNAMIC,64],F32],
               codes:pl.Tensor[[pl.DYNAMIC,64],FP8],
               control:pl.Tensor[[6],pl.DT_INT64]):
    sg=pl.make_tile_group(type=pl.TileType(shape=[1,64],dtype=F32,target_memory=pl.MemorySpace.Vec),addrs=0,mutex_ids='auto',depth=1)
    dg=pl.make_tile_group(type=pl.TileType(shape=[1,64],dtype=FP8,target_memory=pl.MemorySpace.Vec),addrs=0x100,mutex_ids='auto',depth=1)
    with pl.section_vector():
        saved60=pl.get_ctrl_spr(60,60)
        pl.setval(control,0,saved60)
        pl.setval(control,1,pl.get_ctrl_spr(48,48))
        pl.set_ctrl_spr(60,60,0)
        pl.setval(control,2,pl.get_ctrl_spr(60,60))
        pl.setval(control,3,pl.get_ctrl_spr(48,48))
        for row in pl.range(x.shape[0]):
            src=sg.current()
            dst=dg.current()
            pl.load(src,x,[row,0])
            _encode(src,dst)
            pl.store(codes,dst,[row,0])
        pl.set_ctrl_spr(60,60,saved60)
        pl.setval(control,4,pl.get_ctrl_spr(60,60))
        pl.setval(control,5,pl.get_ctrl_spr(48,48))



def _cube_groups():
    a=pl.make_tile_group(type=pl.TileType(shape=[64,64],dtype=FP8,target_memory=pl.MemorySpace.Mat),addrs=0,mutex_ids='auto',depth=1)
    b=pl.make_tile_group(type=pl.TileType(shape=[64,64],dtype=FP8,target_memory=pl.MemorySpace.Mat),addrs=0x1000,mutex_ids='auto',depth=1)
    sa=pl.make_tile_group(type=pl.TileType(shape=[64,2],dtype=E8,target_memory=pl.MemorySpace.Mat,layout=pl.ZZ),addrs=0x2000,mutex_ids='auto',depth=1)
    sb=pl.make_tile_group(type=pl.TileType(shape=[2,64],dtype=E8,target_memory=pl.MemorySpace.Mat,layout=pl.NN),addrs=0x2080,mutex_ids='auto',depth=1)
    la=pl.make_tile_group(type=pl.TileType(shape=[64,64],dtype=FP8,target_memory=pl.MemorySpace.Left,compact=1),addrs=0,mutex_ids='auto',depth=1)
    lb=pl.make_tile_group(type=pl.TileType(shape=[64,64],dtype=FP8,target_memory=pl.MemorySpace.Right,compact=1),addrs=0,mutex_ids='auto',depth=1)
    pa=pl.make_tile_group(type=pl.TileType(shape=[64,2],dtype=E8,target_memory=pl.MemorySpace.ScaleLeft,compact=1),addrs=[0],mutex_ids='auto',depth=1)
    pb=pl.make_tile_group(type=pl.TileType(shape=[2,64],dtype=E8,target_memory=pl.MemorySpace.ScaleRight,compact=1),addrs=[0],mutex_ids='auto',depth=1)
    c=pl.make_tile_group(type=pl.TileType(shape=[64,64],dtype=F32,target_memory=pl.MemorySpace.Acc,compact=1),addrs=0,mutex_ids='auto',depth=1)
    return a,b,sa,sb,la,lb,pa,pb,c



@pl.vector_function(mode='simt', max_threads=64)
def _input_scale(decoded, scales, out):
    lane=pl.simt.linear_thread_idx()
    for i in pl.range(lane,decoded.shape[0],64):
        code=scales[i//128,i%128//32]
        factor=pl.simt.cast(1.0,F32)
        if code==126:
            factor=pl.simt.cast(0.5,F32)
        if code==128:
            factor=pl.simt.cast(2.0,F32)
        out[i]=decoded[i]*factor



@pl.jit(arch='3510')
def input_scale(decoded:pl.Tensor[[pl.STATIC],F32],
                   scales:pl.Tensor[[pl.STATIC,4],U8],out:pl.Tensor[[pl.STATIC],F32]):
    with pl.section_vector():
        _input_scale[64](decoded,scales,out)



@pl.jit(arch='3510')
def transpose_f32(src:pl.Tensor[[64,128],F32],dst:pl.Tensor[[128,64],F32]):
    with pl.section_vector():
        _transpose[64](src,dst)



@pl.vector_function(mode='simt',max_threads=64)
def _score_scales(sa,sb,ia,ib,phase):
    lane=pl.simt.linear_thread_idx()
    # Independent per-element inverse fields for left [64,128] and right
    # [128,64], never a transpose/reuse of external input scale planes.
    for i in pl.range(lane,8192,64):
        m=i//128
        k=i%128
        acode=126+(m+k//32+phase)%3
        av=pl.simt.cast(1.0,F32)
        if acode==126:
            av=pl.simt.cast(2.0,F32)
        if acode==128:
            av=pl.simt.cast(0.5,F32)
        ia[m,k]=av
        kr=i//64
        n=i%64
        bcode=126+(2*(kr//32)+n+2*phase)%3
        bv=pl.simt.cast(1.0,F32)
        if bcode==126:
            bv=pl.simt.cast(2.0,F32)
        if bcode==128:
            bv=pl.simt.cast(0.5,F32)
        ib[kr,n]=bv
    for i in pl.range(lane,256,64):
        panel=i//128
        row=(i%128)//2
        half=i%2
        group=2*panel+half
        sa[panel,row,half]=126+(row+group+phase)%3
        sb[panel,row,half]=126+(2*group+row+2*phase)%3



@pl.jit(arch='3510')
def score_scales(sa:pl.Tensor[[2,64,2],U8],sb:pl.Tensor[[2,64,2],U8],
                 ia:pl.Tensor[[64,128],F32],ib:pl.Tensor[[128,64],F32],
                 phase:pl.DT_INT32):
    with pl.section_vector():
        _score_scales[64](sa,sb,ia,ib,phase)



@pl.jit(arch='3510',auto_mutex=True)
def mx_score(a:pl.Tensor[[64,128],FP8],b:pl.Tensor[[128,64],FP8],
             sa0:pl.Tensor[[64,1,2],E8],sa1:pl.Tensor[[64,1,2],E8],
             sb0:pl.Tensor[[1,64,2],E8],sb1:pl.Tensor[[1,64,2],E8],
             out:pl.Tensor[[64,64],F32]):
    ag,bg,sag,sbg,la,lb,pa,pb,cg=_cube_groups()
    with pl.section_cube():
        acc=cg.current()
        aa=ag.current()
        bb=bg.current()
        sat=sag.current()
        sbt=sbg.current()
        pl.load(aa,a,[0,0])
        pl.load(bb,b,[0,0])
        # Native-validated A[M,1,2]/B[1,N,2] scale descriptors.
        pl.load(sat,sa0,[0,0,0])
        pl.load(sbt,sb0,[0,0,0])
        pl.gemm_mx(acc,aa,bb,sat,sbt,l0a=la,l0b=lb,scale_a=pa,scale_b=pb,init=True)
        aa=ag.current()
        bb=bg.current()
        sat=sag.current()
        sbt=sbg.current()
        pl.load(aa,a,[0,64])
        pl.load(bb,b,[64,0])
        pl.load(sat,sa1,[0,0,0])
        pl.load(sbt,sb1,[0,0,0])
        pl.gemm_mx(acc,aa,bb,sat,sbt,l0a=la,l0b=lb,scale_a=pa,scale_b=pb,init=False)
        pl.store(out,acc,[0,0])



@pl.vector_function(mode='simt', max_threads=64)
def _restore_score_scale(decoded, inverse, out):
    # Producer inverse is dense in the payload's actual orientation. All
    # allowed factors are exact powers of two; no division or axis remapping.
    for i in pl.range(pl.simt.linear_thread_idx(), 8192, 64):
        inv = inverse[i]
        factor = pl.simt.cast(1.0, F32)
        if inv == 2.0:
            factor = pl.simt.cast(0.5, F32)
        if inv == 0.5:
            factor = pl.simt.cast(2.0, F32)
        out[i] = decoded[i] * factor


@pl.jit(arch='3510')
def restore_score_scale(decoded: pl.Tensor[[8192], F32],
                        inverse: pl.Tensor[[8192], F32], out: pl.Tensor[[8192], F32]):
    with pl.section_vector():
        _restore_score_scale[64](decoded, inverse, out)
