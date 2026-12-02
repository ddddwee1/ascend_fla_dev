"""Independent scalar HiF8 codec for offline CPU references only.

The bitfield equations and scalar ROUND_A target selection are unchanged from
SHA256 6a7ebb002667d62e082bef9cf19aace4b86beda11707e278827619ae16c9b519.
That scalar and the vector encoder were checked on all 63,488 finite FP16
patterns (0 mismatches); evidence receipt SHA256
3513bbcff5116e0fc1d83a9cfd9fab468a332d45e1b7d762297ff7fba9605eee.
This reuses that proof, rather than re-running exhaustive codec calibration.
Equations originate in declared PyPTO822 ST _hif8_decode_bitstring; preserve
infinities rather than the upstream test table's Inf-to-NaN replacement.
"""
import math

def hf8_value(code):
    if not 0 <= code <= 255:
        raise ValueError(code)
    sign = -1.0 if code & 128 else 1.0
    u = code & 127
    m = u & 7
    if u < 8:
        if m == 0:
            return math.nan if code & 128 else 0.0
        return sign * 2.0 ** (m - 23)
    if u < 16:
        return sign * (1.0 + m / 8.0)
    if u < 32:
        return sign * (1.0 + m / 8.0) * 2.0 ** (-1 if u & 8 else 1)
    if u < 64:
        exponent = (2 + ((u >> 3) & 1)) * (-1 if u & 16 else 1)
        return sign * (1.0 + m / 8.0) * 2.0 ** exponent
    if u < 96:
        exponent = (4 + ((u >> 2) & 3)) * (-1 if u & 16 else 1)
        return sign * (1.0 + (u & 3) / 4.0) * 2.0 ** exponent
    if u == 111:
        return sign * math.inf
    exponent = (8 + ((u >> 1) & 7)) * (-1 if u & 16 else 1)
    return sign * (1.0 + (u & 1) / 2.0) * 2.0 ** exponent

HF8_TABLE = tuple(hf8_value(c) for c in range(256))
HF8_FINITE = tuple((v, c) for c, v in enumerate(HF8_TABLE) if math.isfinite(v))

def hf8_round_a_sat_finite(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError('finite-only encoder contract')
    return min(HF8_FINITE, key=lambda vc: (abs(vc[0] - x), -abs(vc[0])))[1]


class FiniteHF8:
    """FP32 -> FP16 nearest-even -> nearest finite HiF8 (ties away, SAT ON).

    This is a CPU oracle, never imported by device orchestration. No numerical
    acceptance budgets are implied. The finite FP16 domain is explicit.
    """
    def __init__(self):
        import torch
        pairs = sorted(HF8_FINITE)
        self.values = torch.tensor([x for x, _ in pairs], dtype=torch.float32)
        self.codes = torch.tensor([c for _, c in pairs], dtype=torch.uint8)
        self.table = torch.tensor(HF8_TABLE, dtype=torch.float32)

    def __call__(self, value):
        import torch
        if value.device.type != 'cpu':
            raise ValueError('CPU codec requires CPU tensors')
        half = value.half()
        x = half.float().contiguous()
        if not bool(torch.isfinite(x).all()):
            raise ValueError('finite FP16 consumer domain violated')
        upper = torch.searchsorted(self.values, x).clamp(0, self.values.numel()-1)
        lower = (upper-1).clamp(0, self.values.numel()-1)
        a, b = self.values[lower], self.values[upper]
        da, db = (x-a).abs(), (b-x).abs()
        choose_upper = (db < da) | ((db == da) & (b.abs() > a.abs()))
        payload = self.codes[torch.where(choose_upper, upper, lower)]
        return half, payload, self.table[payload.long()]


def decode(payload):
    import torch
    if payload.device.type != 'cpu' or payload.dtype != torch.uint8:
        raise ValueError('CPU decoder requires CPU uint8 carriers')
    return torch.tensor(HF8_TABLE, dtype=torch.float32)[payload.long()]
