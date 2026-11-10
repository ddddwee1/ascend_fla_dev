"""桥层（``ascend_fla.runtime.binding``）的 host 侧守卫。

这些测试**不需要 NPU**：它们盯的是 descriptor/executor 复用的那套簿记 ——
缓存键怎么算、什么情况下必须重建计划、淘汰时有没有把 handle 还回去。真机上的数值
与耗时验收在 ``benchmarks/verify_decode.py --check acc chain bridge`` 与
``docs/research/runtime_bridge_overhead.md``，不在这里。

为什么要单独守这一层：复用计划的缓存键**同时是唯一的校验**（命中就不再查 contiguous /
device）。键一旦少看一个维度，错的 descriptor 会被静默复用 —— 那正是 AGENTS.md §7
最不能接受的那类缺陷，而且除了这些断言之外没有别的东西会报警。
"""
from __future__ import annotations

import ctypes
import pathlib
import sys
import threading

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from ascend_fla.runtime import binding as B  # noqa: E402


class _FakeTensor:
    """够 ``AclnnOp`` 用的最小张量替身：形状 / stride / dtype / device / data_ptr。"""

    def __init__(self, shape, dtype="f32", device="npu:0", ptr=0x1000, stride=None):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self._ptr = ptr
        self._stride = tuple(stride) if stride is not None else self._packed(self.shape)

    @staticmethod
    def _packed(shape):
        out, acc = [], 1
        for n in reversed(shape):
            out.append(acc)
            acc *= n
        return tuple(reversed(out))

    def dim(self):
        return len(self.shape)

    def stride(self):
        return self._stride

    def is_contiguous(self):
        # 真张量的语义：stride 与打包 stride 一致才算连续。非连续 ⇒ stride 不同 ⇒
        # 复用计划的键不同 ⇒ 落冷路径 ⇒ 由 _make_acl_tensor 报错。这条链是测试要钉的。
        return self._stride == self._packed(self.shape)

    def data_ptr(self):
        return self._ptr

    def __repr__(self):  # pragma: no cover
        return f"_FakeTensor({self.shape}, {self.dtype}, {self.device}, {self._ptr:#x})"


class _FakeDevice(str):
    """``t.device.type`` 要能取到 ``"npu"``，同时自己还要能当 dict 键。"""

    @property
    def type(self):
        return self.split(":")[0]


NPU0 = _FakeDevice("npu:0")
NPU1 = _FakeDevice("npu:1")
CPU = _FakeDevice("cpu")


class _FakeLibs:
    """记账用的假 ACL：每个 C 调用记一次，handle / executor 自己发号。"""

    def __init__(self, reuse=True, repeatable_rc=0, setaddr_rc=0):
        self.reuse = reuse
        self.calls = {k: 0 for k in ("create", "destroy", "repeatable", "destroy_exec",
                                     "set_in", "set_out")}
        self.live_tensors = set()
        self.live_executors = set()
        self._next = 0x7000
        self._next_exec = 0x90000
        self._repeatable_rc = repeatable_rc
        self._setaddr_rc = setaddr_rc

    def _handle(self):
        self._next += 0x10
        return self._next

    def next_executor(self):
        """真的 GetWorkspaceSize 每次给一个新 executor —— 假的也必须，否则淘汰测试没意义。"""
        self._next_exec += 0x100
        return self._next_exec

    def create_tensor(self, *_a):
        self.calls["create"] += 1
        h = self._handle()
        self.live_tensors.add(h)
        return h

    def destroy_tensor(self, h):
        self.calls["destroy"] += 1
        self.live_tensors.discard(h.value if hasattr(h, "value") else h)
        return 0

    def set_repeatable(self, executor):
        self.calls["repeatable"] += 1
        if self._repeatable_rc == 0:
            self.live_executors.add(executor.value)
        return self._repeatable_rc

    def destroy_executor(self, executor):
        self.calls["destroy_exec"] += 1
        self.live_executors.discard(executor.value if hasattr(executor, "value") else executor)
        return 0

    def set_input_addr(self, _ex, _i, _t, _addr):
        self.calls["set_in"] += 1
        return self._setaddr_rc

    def set_output_addr(self, _ex, _i, _t, _addr):
        self.calls["set_out"] += 1
        return self._setaddr_rc


def _make_op(monkeypatch, libs, *, inputs=("a", "b"), outputs=("o",),
             scalars=("T",), ws_size=256):
    """不碰文件系统、不碰设备，造一个可调用的 ``AclnnOp``。"""
    monkeypatch.setattr(B, "acl_libs", lambda: libs)
    monkeypatch.setattr(B, "current_stream_ptr", lambda: 0x1234)
    monkeypatch.setattr(B, "ACL_DTYPE", {"f32": 0, "bf16": 27})

    op = B.AclnnOp.__new__(B.AclnnOp)
    op.op_name = "Fake"
    op.input_names = list(inputs)
    op.output_names = list(outputs)
    op.scalar_names = list(scalars)
    op.scalar_dtypes = ["i64"] * len(scalars)
    op._scalar_ctypes = [ctypes.c_int64] * len(scalars)
    op._ws_cache = {}
    op._reuse = libs.reuse
    op._plan_store = threading.local()
    op.getws_calls = 0
    op.run_calls = 0

    def get_ws(*args):
        op.getws_calls += 1
        ctypes.cast(args[-2], ctypes.POINTER(ctypes.c_uint64)).contents.value = ws_size
        ctypes.cast(args[-1], ctypes.POINTER(ctypes.c_void_p)).contents.value = libs.next_executor()
        return 0

    def run(*_args):
        op.run_calls += 1
        return 0

    op._get_ws = get_ws
    op._run = run
    op._workspace = lambda size, device: _FakeTensor((max(size, 1),), ptr=0x5000)
    return op


def _args(ptrs=(0x1000, 0x2000, 0x3000), shape=(2, 4), device=NPU0, dtypes=None, t=1,
          stride_a=None):
    dt = dtypes or ("f32", "f32", "f32")
    return (
        {"a": _FakeTensor(shape, dt[0], device, ptrs[0], stride=stride_a),
         "b": _FakeTensor(shape, dt[1], device, ptrs[1])},
        {"T": t},
        {"o": _FakeTensor(shape, dt[2], device, ptrs[2])},
    )


# --------------------------------------------------------------- 复用省掉了什么
def test_repeat_call_reuses_descriptors_and_workspace_query(monkeypatch):
    """同形状同标量连调 5 次：descriptor 建一次、workspace 查一次、发射 5 次。"""
    libs = _FakeLibs()
    op = _make_op(monkeypatch, libs)
    inputs, scalars, outputs = _args()
    for _ in range(5):
        op(inputs, scalars, outputs)
    assert libs.calls["create"] == 3, "三个张量只应各建一次 descriptor"
    assert libs.calls["destroy"] == 0, "计划还活着，不该销毁 descriptor"
    assert op.getws_calls == 1, "形状没变，GetWorkspaceSize 不该重查"
    assert libs.calls["repeatable"] == 1
    assert op.run_calls == 5


def test_unchanged_pointers_skip_the_address_setters(monkeypatch):
    """地址没变就不必推给 executor —— 省下来的是 ctypes 调用，不是正确性。"""
    libs = _FakeLibs()
    op = _make_op(monkeypatch, libs)
    inputs, scalars, outputs = _args()
    op(inputs, scalars, outputs)
    before = (libs.calls["set_in"], libs.calls["set_out"])
    op(inputs, scalars, outputs)
    assert (libs.calls["set_in"], libs.calls["set_out"]) == before

    outputs["o"]._ptr = 0x4000
    op(inputs, scalars, outputs)
    assert libs.calls["set_out"] == before[1] + 1, "换了输出地址必须推给 executor"
    assert libs.calls["set_in"] == before[0]


def test_moved_pointer_updates_the_right_slot(monkeypatch):
    """input 用 aclSetInputTensorAddr、output 用 aclSetOutputTensorAddr，不能串。"""
    libs = _FakeLibs()
    op = _make_op(monkeypatch, libs)
    inputs, scalars, outputs = _args()
    op(inputs, scalars, outputs)
    inputs["a"]._ptr = 0x1100
    inputs["b"]._ptr = 0x2200
    op(inputs, scalars, outputs)
    assert libs.calls["set_in"] == 2
    assert libs.calls["set_out"] == 0


# ----------------------------------------------------- 键必须覆盖全部会变的维度
@pytest.mark.parametrize("name,second", [
    ("形状", dict(shape=(4, 2))),
    ("dtype", dict(dtypes=("bf16", "f32", "f32"))),
    ("device", dict(device=NPU1)),
    ("标量", dict(t=2)),
])
def test_changing_any_keyed_dimension_rebuilds_the_plan(monkeypatch, name, second):
    """形状 / dtype / device / 标量 —— 任何一维变了都必须重查 workspace 并重建 descriptor。

    这四条是**逐个**写出来的，不是只扫一遍单轴：命中旧计划就等于拿着上一组形状算出来
    的 tiling 去跑新形状（AGENTS.md §6 的 "(C, HV) 要逐格扫" 同一道理）。
    """
    libs = _FakeLibs()
    op = _make_op(monkeypatch, libs)
    op(*_args())
    assert op.getws_calls == 1
    op(*_args(**second))
    assert op.getws_calls == 2, f"{name} 变了却复用了旧计划"
    assert libs.calls["create"] == 6
    assert libs.calls["repeatable"] == 2


def test_noncontiguous_same_shape_still_raises(monkeypatch):
    """同形状但非连续：键里有 stride，所以落冷路径，照旧报错 —— 不静默复用。"""
    libs = _FakeLibs()
    op = _make_op(monkeypatch, libs)
    op(*_args())
    assert op.getws_calls == 1
    live = set(libs.live_tensors)
    with pytest.raises(B.AclError, match="contiguous"):
        op(*_args(stride_a=(1, 2)))     # 同形状 (2,4)，打包 stride 应是 (4,1)
    assert libs.live_tensors == live, "报错路径不能泄漏，也不能动已有计划"


def test_partial_create_failure_does_not_leak(monkeypatch):
    """第二个张量才出问题时，第一个已建好的 descriptor 也要还回去。"""
    libs = _FakeLibs()
    op = _make_op(monkeypatch, libs)
    inputs, scalars, outputs = _args()
    inputs["b"]._stride = (1, 2)
    with pytest.raises(B.AclError, match="contiguous"):
        op(inputs, scalars, outputs)
    assert libs.calls["create"] == 1
    assert libs.live_tensors == set()


def test_non_npu_tensor_still_raises(monkeypatch):
    libs = _FakeLibs()
    op = _make_op(monkeypatch, libs)
    with pytest.raises(B.AclError, match="期望 NPU 张量"):
        op(*_args(device=CPU))


# ------------------------------------------------------------------- 资源簿记
def test_plan_eviction_returns_handles_and_executors(monkeypatch):
    """计划数有上限；淘汰时 executor 与 descriptor 都要还回去，不能泄漏。"""
    libs = _FakeLibs()
    op = _make_op(monkeypatch, libs)
    for i in range(B.MAX_LAUNCH_PLANS + 3):
        op(*_args(t=i + 1))
    assert op.getws_calls == B.MAX_LAUNCH_PLANS + 3
    assert libs.calls["destroy_exec"] == 3, "超出上限的 3 份计划应被淘汰"
    assert libs.calls["destroy"] == 9, "淘汰 3 份计划 = 还回 3×3 个 descriptor"
    assert len(libs.live_executors) == B.MAX_LAUNCH_PLANS
    assert len(libs.live_tensors) == 3 * B.MAX_LAUNCH_PLANS


def test_release_plans_frees_everything(monkeypatch):
    libs = _FakeLibs()
    op = _make_op(monkeypatch, libs)
    op(*_args())
    op(*_args(t=2))
    assert op.release_plans() == 2
    assert libs.live_tensors == set()
    assert libs.live_executors == set()
    assert op.release_plans() == 0


def test_plans_are_per_thread(monkeypatch):
    """一个 repeatable executor 不能被两个线程同时发射，所以计划是线程本地的。"""
    libs = _FakeLibs()
    op = _make_op(monkeypatch, libs)
    op(*_args())
    assert op.getws_calls == 1

    seen = {}

    def worker():
        op(*_args())
        seen["getws"] = op.getws_calls

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    assert seen["getws"] == 2, "另一个线程应当有自己的计划"
    assert libs.calls["create"] == 6


# ---------------------------------------------------------------------- 退路
def test_reuse_disabled_falls_back_to_rebuilding_each_call(monkeypatch):
    """``ASCEND_FLA_BRIDGE_REUSE=0`` / 缺符号时退回老路径：每次重建、每次查、不泄漏。"""
    libs = _FakeLibs(reuse=False)
    op = _make_op(monkeypatch, libs)
    inputs, scalars, outputs = _args()
    for _ in range(4):
        op(inputs, scalars, outputs)
    assert op.getws_calls == 4
    assert libs.calls["create"] == 12
    assert libs.calls["destroy"] == 12
    assert libs.calls["repeatable"] == 0
    assert libs.live_tensors == set()


def test_repeatable_failure_is_loud_and_leaves_no_handles(monkeypatch):
    """标不成 repeatable 就报错并说清退路 —— 不悄悄降级（AGENTS.md §7）。"""
    libs = _FakeLibs(repeatable_rc=161001)
    op = _make_op(monkeypatch, libs)
    with pytest.raises(B.AclError, match=B.REUSE_ENV):
        op(*_args())
    assert libs.live_tensors == set(), "失败路径也要把 descriptor 还回去"


def test_set_address_failure_is_loud(monkeypatch):
    libs = _FakeLibs(setaddr_rc=161002)
    op = _make_op(monkeypatch, libs)
    inputs, scalars, outputs = _args()
    op(inputs, scalars, outputs)
    inputs["a"]._ptr = 0x1100
    with pytest.raises(B.AclError, match="aclSetInputTensorAddr"):
        op(inputs, scalars, outputs)


@pytest.mark.parametrize("env,libs_reuse,expected", [
    (None, True, True),
    ("1", True, True),
    ("0", True, False),
    (None, False, False),
    ("1", False, False),
])
def test_reuse_switch(monkeypatch, env, libs_reuse, expected):
    """开关两头：库里没符号、或环境变量显式关掉，都必须退回老路径。"""
    monkeypatch.setattr(B, "acl_libs", lambda: _FakeLibs(reuse=libs_reuse))
    monkeypatch.delenv(B.REUSE_ENV, raising=False)
    if env is not None:
        monkeypatch.setenv(B.REUSE_ENV, env)
    assert B.reuse_enabled() is expected


# ----------------------------------------------------------- stream 指针的快路径
class _FakeNpu:
    """``torch.npu`` 的最小替身：current_stream / current_device。"""

    def __init__(self, public_ptr, device=0):
        self._public = public_ptr
        self._device = device
        self.current_stream_calls = 0

    def current_stream(self):
        self.current_stream_calls += 1
        return type("S", (), {"npu_stream": self._public})()

    def current_device(self):
        return self._device


def _patch_stream(monkeypatch, public_ptr, raw_ptr, missing=False):
    """装好 torch.npu 替身与 torch_npu 私有符号替身，并清掉解析状态。"""
    import types

    npu = _FakeNpu(public_ptr)
    monkeypatch.setattr(B.torch, "npu", npu, raising=False)
    module = types.ModuleType("torch_npu")
    module._C = types.SimpleNamespace()
    if not missing:
        module._C._npu_getCurrentRawStream = lambda index: raw_ptr
    monkeypatch.setitem(sys.modules, "torch_npu", module)
    monkeypatch.setattr(B, "_raw_stream", None)
    return npu


def test_stream_fast_path_used_when_it_agrees(monkeypatch):
    """私有裸指针与公开路径一致 → 启用，并且不再构造 Stream 对象。"""
    npu = _patch_stream(monkeypatch, public_ptr=0xABCD, raw_ptr=0xABCD)
    assert B.current_stream_ptr() == 0xABCD
    assert B.stream_fast_path() is True
    calls = npu.current_stream_calls          # 解析时核对过一次，之后不该再涨
    for _ in range(5):
        assert B.current_stream_ptr() == 0xABCD
    assert npu.current_stream_calls == calls


def test_stream_falls_back_when_values_disagree(monkeypatch):
    """不一致就退回公开路径 —— 私有符号不凭名字相信（而且要 warn，不能悄悄变慢）。"""
    _patch_stream(monkeypatch, public_ptr=0xABCD, raw_ptr=0x1234)
    with pytest.warns(RuntimeWarning, match="current_stream"):
        assert B.current_stream_ptr() == 0xABCD
    assert B.stream_fast_path() is False
    assert B.current_stream_ptr() == 0xABCD   # 后续调用不再重复 warn / 重复解析


def test_stream_falls_back_when_symbol_missing(monkeypatch):
    _patch_stream(monkeypatch, public_ptr=0x55, raw_ptr=None, missing=True)
    with pytest.warns(RuntimeWarning):
        assert B.current_stream_ptr() == 0x55
    assert B.stream_fast_path() is False


def test_stream_public_path_error_names_the_attribute(monkeypatch):
    class _NoPtr(_FakeNpu):
        def current_stream(self):
            return type("S", (), {"other": 1})()

    monkeypatch.setattr(B.torch, "npu", _NoPtr(0), raising=False)
    monkeypatch.setattr(B, "_raw_stream", False)
    with pytest.raises(B.AclError, match="npu_stream"):
        B.current_stream_ptr()


def test_missing_parameters_are_still_reported_first(monkeypatch):
    libs = _FakeLibs()
    op = _make_op(monkeypatch, libs)
    inputs, scalars, outputs = _args()
    del inputs["b"]
    with pytest.raises(B.AclError, match=r"缺少参数 \['b'\]"):
        op(inputs, scalars, outputs)
    assert libs.calls["create"] == 0
