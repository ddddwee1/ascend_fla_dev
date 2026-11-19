"""Independent CPU E4M3FN finite codec and bounded E8M0 scale contract.

Scalar bitfield and tie-even reference inherited unchanged from the verified
MX baseline; no kernel, PyPTO, Torch or accelerator import. See README.md.
E4M3FN codes127/255 decode to NaN; signed zero is preserved. Finite overflow
saturates. Only E8M0 codes126/127/128 (1/2,1,2) are in this bounded ABI.
"""
import bisect
import math
import struct

def decode(code):
    sign=-1.0 if code&128 else 1.0
    exponent=(code>>3)&15
    mantissa=code&7
    if exponent==15 and mantissa==7:
        return math.nan
    return sign*(mantissa*2.0**-9 if exponent==0 else (1+mantissa/8)*2.0**(exponent-7))


MAG=tuple(decode(i) for i in range(127))

def encode_finite(value):
    x=float(value)
    if not math.isfinite(x):
        raise ValueError('finite-only E4M3FN encoder contract')
    sign=128 if math.copysign(1.0,x)<0 else 0
    u=abs(x)
    upper=bisect.bisect_left(MAG,u)
    if upper==0:
        code=0
    elif upper>=127:
        code=126
    else:
        lo=upper-1
        code=min((lo,upper),key=lambda c:(abs(MAG[c]-u),c&1))
    return sign|code


def half_rne(x):
    return struct.unpack('<e',struct.pack('<e',x))[0]


def f32(x):
    return struct.unpack('<f',struct.pack('<f',x))[0]


def scale(code):
    if code not in (126,127,128):
        raise ValueError('bounded scale codes only')
    return {126:0.5,127:1.0,128:2.0}[code]
