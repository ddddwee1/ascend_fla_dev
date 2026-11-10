"""ctypes 绑定层：在本进程内调用 ascriptor 编译出的 CANN 自定义算子。

这是 runtime 桥的核心。ascriptor 自己的 aclnn launcher 走"写参数文件 → 跑独立
``test_aclnnop`` 进程 → 读回输出"，输出落在 CPU 上；本模块绕过 harness，直接把
torch NPU tensor 的 ``data_ptr()`` 交给 ``aclCreateTensor``，**零拷贝**。

关键事实（均在 Ascend950PR / CANN 9.1.0 上实测确认）：

* ``aclCreateTensor`` / ``aclDestroyTensor`` 在 **libnnopbase.so**，不在
  libascendcl.so —— 后者没有这个符号。
* aclnn 调用是两段式：
  ``aclnn<Op>GetWorkspaceSize(inputs…, scalars…, outputs…, &wsSize, &executor)``
  然后 ``aclnn<Op>(wsAddr, wsSize, executor, stream)``。参数顺序由 ascriptor 的
  ``HostSpec`` 决定（``spec.inputs + spec.scalars + spec.outputs``）。
* stream 指针取自 ``torch.npu.current_stream().npu_stream``。
* CANN 需要 ``ASCEND_CUSTOM_OPP_PATH`` 指向 vendor 树才能找到算子的 JSON 配置。
* **两段式调用里 descriptor 与 executor 都可以复用**：``GetWorkspaceSize`` 之后对
  executor 调 ``aclSetAclOpExecutorRepeatable``，之后每次只用
  ``aclSetInput/OutputTensorAddr`` 换 GM 地址。形状固定、循环调用的场景（decode）
  因此不必每步重建 8 个 aclTensor、重查一次 workspace —— 见 :class:`_LaunchPlan`，
  实测数字见 ``docs/research/runtime_bridge_overhead.md``。

torch_npu 的可用面比想象的窄：在内置算子包不覆盖的 SoC 上，``torch.zeros`` 这类
要走算子的 API 会失败，但 ``torch.empty`` / H2D / D2H / ``data_ptr`` / stream 都可用
—— 这正好够本模块用，计算全在自编译的 kernel 里。
"""
from __future__ import annotations

import ctypes
import os
import threading
import warnings
from typing import Any

import torch

__all__ = ["ACL_DTYPE", "MAX_LAUNCH_PLANS", "REUSE_ENV", "SCALAR_CTYPE", "AclnnOp",
           "acl_libs", "current_stream_ptr", "register_custom_opp_path", "reuse_enabled",
           "stream_fast_path"]

# 取自 CANN 9.1.0 的 acl/acl_base_rt.h（实测核对，不要凭记忆填）
ACL_DTYPE: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.float16: 1,
    torch.int8: 2,
    torch.int32: 3,
    torch.uint8: 4,
    torch.int16: 6,
    torch.int64: 9,
    torch.float64: 11,
    torch.bool: 12,
    torch.bfloat16: 27,
}
ACL_FORMAT_ND = 2

# ascriptor 标量 dtype → aclnn 接口的 ctypes 类型。
#
# ⚠️ 以生成的 aclnn_*.h 为准，不要照搬 ascriptor 的 SCALAR_C（那是 kernel 侧的
# C 类型）。CANN 的 aclnn 接口层会放宽 attr 类型：
#   整型 attr（i32/i64/…）-> int64_t
#   浮点 attr（f32/f16）   -> **double**，不是 float
# 按 c_float 传 4 字节会让被调方从 8 字节 double 槽里读到垃圾值。实测表现为
# scale 变成近 0，于是只有用到 scale 的输出归零、不用的输出照常正确 —— 很隐蔽。
SCALAR_CTYPE: dict[str, Any] = {
    "i32": ctypes.c_int64, "i64": ctypes.c_int64, "u32": ctypes.c_int64,
    "b1": ctypes.c_int64, "i8": ctypes.c_int64, "u8": ctypes.c_int64,
    "i16": ctypes.c_int64, "u16": ctypes.c_int64,
    "f32": ctypes.c_double, "f16": ctypes.c_double,
}

_lock = threading.Lock()
_libs: _AclLibs | None = None


class AclError(RuntimeError):
    """aclnn 调用返回了非零状态，或符号/库缺失。"""


class _AclLibs:
    """懒加载的 ACL 库句柄。进程内只加载一次。"""

    def __init__(self) -> None:
        # libascendcl 先加载：它带 runtime 符号，libnnopbase 依赖其中一部分
        ctypes.CDLL("libascendcl.so", mode=ctypes.RTLD_GLOBAL)
        self.nnop = ctypes.CDLL("libnnopbase.so", mode=ctypes.RTLD_GLOBAL)

        self.create_tensor = self.nnop.aclCreateTensor
        self.create_tensor.restype = ctypes.c_void_p
        self.create_tensor.argtypes = [
            ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_int,     # viewDims, num, dtype
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int,      # stride, offset, format
            ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_void_p,  # storageDims, num, data
        ]
        self.destroy_tensor = self.nnop.aclDestroyTensor
        self.destroy_tensor.argtypes = [ctypes.c_void_p]
        self.destroy_tensor.restype = ctypes.c_int
        self.reuse = self._bind_reuse()

    def _bind_reuse(self) -> bool:
        """绑定 "可复用 executor" 那一组符号；缺任何一个就返回 False。

        签名逐字取自 CANN 9.1.0 的 ``include/aclnn/acl_meta.h``（真机上读的头文件，
        不是凭记忆）::

            aclnnStatus aclSetAclOpExecutorRepeatable(aclOpExecutor *executor);
            aclnnStatus aclSetInputTensorAddr(aclOpExecutor *, const size_t index,
                                              aclTensor *, void *addr);
            aclnnStatus aclSetOutputTensorAddr(aclOpExecutor *, const size_t index,
                                               aclTensor *, void *addr);
            aclnnStatus aclDestroyAclOpExecutor(aclOpExecutor *executor);
        """
        try:
            self.set_repeatable = self.nnop.aclSetAclOpExecutorRepeatable
            self.set_input_addr = self.nnop.aclSetInputTensorAddr
            self.set_output_addr = self.nnop.aclSetOutputTensorAddr
            self.destroy_executor = self.nnop.aclDestroyAclOpExecutor
        except AttributeError:
            return False
        for fn in (self.set_repeatable, self.destroy_executor):
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.c_int
        for fn in (self.set_input_addr, self.set_output_addr):
            fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
            fn.restype = ctypes.c_int
        return True


def acl_libs() -> _AclLibs:
    global _libs
    with _lock:
        if _libs is None:
            _libs = _AclLibs()
        return _libs


# 本进程是否已经真正执行过一次 aclnn 算子。见 register_custom_opp_path。
_aclnn_called = False


def register_custom_opp_path(vendor_dir: str | os.PathLike) -> None:
    """把 vendor 树加进 ``ASCEND_CUSTOM_OPP_PATH``，让 CANN 找得到算子配置。

    已存在的路径保持在前。**算子名不同的**自定义算子包可以共存（冒号分隔）；
    同名算子的多份 build 不能 —— 见 :func:`_claim_op_name`。

    ⚠️ **CANN 只在首次算子解析时读这个环境变量。** 之后追加的路径它看不见，表现为
    ``aclnn…GetWorkspaceSize 失败 rc=161001``，而 plog 里的真实原因是
    "SoC version ascend950 verification failed … 算子包未安装" —— 极易误判成编译产物
    有问题（实测构建产物完好、``binary_info_config.json`` 也在）。所以这里在首次调用
    之后拒绝注册新路径，而不是让它静默失效。

    实践上的含义：**一个进程要用到的全部 kernel，都要在第一次执行之前编译完。**
    前向带缓存的入口 :func:`~ascend_fla.ops.kda.chunk.chunk_kda_fwd_with_caches` 因此
    会先把反向链编译好 —— 要缓存的唯一理由就是接着跑反向。
    """
    path = str(vendor_dir)
    current = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
    entries = [e for e in current.split(":") if e]
    if path in entries:
        return
    if _aclnn_called:
        raise AclError(
            f"已经执行过 aclnn 算子，不能再注册新的 vendor 树：\n  {path}\n"
            "CANN 只在首次算子解析时读 ASCEND_CUSTOM_OPP_PATH，之后追加的它看不见，"
            "调用时会以 rc=161001 失败（plog 里会说成\"算子包未安装\"，容易误判成编译问题）。"
            "请把本进程要用到的 kernel 都在第一次执行之前编译好 —— "
            "例如先调 ascend_fla.ops.kda.prepare()。"
        )
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = ":".join([*entries, path])


# op 名 → 本进程已认领它的 vendor 树。见 _claim_op_name 的说明。
_op_name_owner: dict[str, str] = {}


def _claim_op_name(op_name: str, vendor_dir: str) -> None:
    """一个进程内，一个算子名只能由一份 build 提供 —— 否则报错。

    ``ASCEND_CUSTOM_OPP_PATH`` 是冒号分隔的搜索路径，CANN 按 **算子名** 在里面查，
    第一个命中的 vendor 树胜出；而这个解析只在进程内发生一次。于是同一个算子名的
    第二份 build 会被静默忽略 —— 调用它拿到的是第一份的二进制。

    这不是理论风险，是实测踩到的：同进程内扫 ``block_dim=1,2,3,4`` 时四次都执行了
    block_dim=1 的二进制，四个耗时完全相同（4.908/4.917/4.922/4.934ms），而各自
    独立进程测得 1 与 4 相差 3.9 倍。当时差点据此写下"block_dim 无效"的错误结论。

    比性能更要紧的是正确性：若两份 build 的差别不止 block_dim（例如把不同的标量
    绑定特化进了代码），静默执行错的那份就是静默出错的答案。所以这里直接报错，
    让调用方改成一份 build 一个进程。
    """
    owner = _op_name_owner.setdefault(op_name, vendor_dir)
    if owner != vendor_dir:
        raise AclError(
            f"算子名 {op_name} 在本进程里已由另一份 build 提供：\n"
            f"  已认领: {owner}\n"
            f"  本次请求: {vendor_dir}\n"
            "CANN 按算子名在 ASCEND_CUSTOM_OPP_PATH 里查，第一个命中的胜出，"
            "所以第二份 build 会被静默忽略 —— 拿到的是第一份的二进制。"
            "扫 block_dim 或标量绑定时请一份 build 一个进程"
            "（benchmarks/bench_kda_ascriptor.py 的 --block-dim 多值会自动这么做）。"
        )


def _public_stream_ptr() -> int:
    """公开路径：``torch.npu.current_stream().npu_stream``。语义权威，但每次构造对象。"""
    stream = torch.npu.current_stream()
    ptr = getattr(stream, "npu_stream", None)
    if ptr is None:
        raise AclError(
            "取不到 aclrtStream 指针：torch.npu.current_stream() 没有 .npu_stream；"
            f"可用属性 {[a for a in dir(stream) if not a.startswith('_')]}"
        )
    return int(ptr)


#: 裸 stream 取法的解析状态：``None`` 还没解析、``False`` 不可用（走公开路径）、
#: 否则是那个可调用对象。见 :func:`current_stream_ptr`。
_raw_stream: Any = None


def _resolve_raw_stream() -> Any:
    """找 torch_npu 的裸 stream 取法，**并与公开路径核对过值才启用**。

    ``torch.npu.current_stream()`` 每次都要构造一个 Python ``Stream`` 对象 —— 真机实测
    7.65µs/次，在 decode 整次 47µs 里占 16.5%（见
    ``docs/research/runtime_bridge_overhead.md`` 的阶段表）。而桥每次调用只需要那个
    ``aclrtStream`` 裸指针。

    ``torch_npu._C._npu_getCurrentRawStream(device)`` 直接返回它，不构造对象。这是**私有
    符号**，所以这里不凭名字相信它：解析时用公开路径取一次、两个值相等才启用，不等就
    永久退回公开路径并 warn 一次（语义完全一致，只是慢 —— 不是能力降级）。
    """
    global _raw_stream
    try:
        import torch_npu

        getter = torch_npu._C._npu_getCurrentRawStream
        index = torch.npu.current_device()
        if int(getter(index)) == _public_stream_ptr():
            _raw_stream = getter
        else:
            _raw_stream = False
    except Exception:  # noqa: BLE001  任何原因拿不到就走公开路径，这里不该抛
        _raw_stream = False
    if _raw_stream is False:
        warnings.warn(
            "torch_npu 的裸 stream 取法不可用或与公开路径不一致，桥退回 "
            "torch.npu.current_stream()（语义相同，每次调用多约 7µs host 开销）。",
            RuntimeWarning, stacklevel=3,
        )
    return _raw_stream


def stream_fast_path() -> bool | None:
    """桥当前用的是哪条 stream 取法：``True`` 裸指针、``False`` 公开 API、``None`` 还没解析。

    给验收脚本读的 —— 退回公开路径虽然不影响结果，但会让耗时数字对不上，要看得见。
    """
    return None if _raw_stream is None else _raw_stream is not False


def current_stream_ptr() -> int:
    """当前 NPU stream 的 aclrtStream 指针。见 :func:`_resolve_raw_stream`。"""
    getter = _raw_stream
    if getter is None:
        getter = _resolve_raw_stream()
    if getter is not False:
        return getter(torch.npu.current_device())
    return _public_stream_ptr()


def _make_acl_tensor(libs: _AclLibs, t: torch.Tensor) -> int:
    """一个 torch NPU tensor → 一个 aclTensor handle。``data_ptr`` 直接交出去，零拷贝。"""
    if not t.is_contiguous():
        raise AclError(f"aclTensor 要求 contiguous 输入，收到 stride={t.stride()}")
    if t.dtype not in ACL_DTYPE:
        raise AclError(f"dtype {t.dtype} 没有对应的 aclDataType；已知 {list(ACL_DTYPE)}")
    ndim = t.dim()
    dims = (ctypes.c_int64 * ndim)(*t.shape)
    strides = (ctypes.c_int64 * ndim)(*t.stride())
    handle = libs.create_tensor(
        dims, ndim, ACL_DTYPE[t.dtype], strides, 0, ACL_FORMAT_ND,
        dims, ndim, ctypes.c_void_p(t.data_ptr()),
    )
    if not handle:
        raise AclError(f"aclCreateTensor 返回空（shape={tuple(t.shape)} dtype={t.dtype}）")
    return handle


class _AclTensors:
    """一批 aclTensor 的生命周期管理 —— 退出时逐个 destroy，不泄漏。"""

    def __init__(self, tensors: list[torch.Tensor]) -> None:
        self._tensors = tensors
        self._handles: list[int] = []

    def __enter__(self) -> list[int]:
        libs = acl_libs()
        for t in self._tensors:
            try:
                self._handles.append(_make_acl_tensor(libs, t))
            except AclError:
                self.__exit__(None, None, None)
                raise
        return self._handles

    def __exit__(self, *exc: object) -> None:
        libs = acl_libs()
        for h in self._handles:
            libs.destroy_tensor(ctypes.c_void_p(h))
        self._handles.clear()


#: 关掉 descriptor/executor 复用（见 :class:`_LaunchPlan`）。``"0"`` 退回每次重建的老路径。
#: 只在 :class:`AclnnOp` 构造时读一次 —— 放在每次调用的热路径上读环境变量本身就要
#: 几百纳秒，而这条优化省下来的正是这个量级的几十倍（AGENTS.md §6 铁律三）。
REUSE_ENV = "ASCEND_FLA_BRIDGE_REUSE"

#: 一个算子最多留几份计划。超了按插入序淘汰最旧的（destroy executor + descriptor）。
#: 每份计划只占 host 内存（n 个 aclTensor + 1 个 aclOpExecutor），不占设备显存。
MAX_LAUNCH_PLANS = 8


def reuse_enabled() -> bool:
    """复用总开关：库里有那组符号，且环境变量没把它显式关掉。

    :class:`AclnnOp` 构造时读一次 —— 每次调用都 ``os.environ.get`` 要几百纳秒，
    而这条优化省的正是同一个量级的几十倍（AGENTS.md §6 铁律三）。
    """
    return acl_libs().reuse and os.environ.get(REUSE_ENV, "1") != "0"


class _LaunchPlan:
    """一个 (形状, stride, dtype, device, 标量值) 组合的可复用启动计划。

    **为什么需要它。** decode 在循环里对同一个算子反复调同一组形状，每次只有
    ``data_ptr`` 变。老路径每次都重建全部 aclTensor descriptor 并重查
    ``aclnnXxxGetWorkspaceSize``（它会连带构造一个新的 ``aclOpExecutor``，host 侧
    tiling 就在这一步）——两件事的输入都没变，结果必然相同。

    **CANN 正好为这件事留了接口**（``acl_meta.h``，不是我们自己发明的绕行）：
    ``GetWorkspaceSize`` 之后对 executor 调一次 ``aclSetAclOpExecutorRepeatable``，
    它就不再被 ``aclnnXxx`` 回收；之后每次只用 ``aclSetInput/OutputTensorAddr``
    换地址，再直接 ``aclnnXxx``。

    **这不改算术。** 换的只是 GM 地址，tiling / block_dim / 标量全部来自同一次
    ``GetWorkspaceSize``，所以输出必须逐位相同 —— 这是验收判据，不是期望。

    **键里为什么连 stride 和 device 一起放。** 它既是缓存键也是**唯一的校验**：
    命中就意味着形状、stride、dtype、device 与当初通过校验的那次完全一致，所以热路径
    不需要再查一遍 contiguous / device。反过来，形状相同但 stride 不同（非连续视图）
    会算出不同的键，于是落到冷路径、由 :func:`_make_acl_tensor` 照旧报错 ——
    不会静默拿着错的 descriptor 跑（AGENTS.md §7）。
    """

    __slots__ = ("handles", "c_handles", "executor", "ws_size", "addrs")

    def __init__(self, handles: list[int], executor: int, ws_size: int,
                 addrs: list[int]) -> None:
        self.handles = handles
        self.c_handles = [ctypes.c_void_p(h) for h in handles]
        self.executor = executor
        self.ws_size = ws_size
        self.addrs = addrs

    def destroy(self, libs: _AclLibs) -> None:
        libs.destroy_executor(ctypes.c_void_p(self.executor))
        for h in self.handles:
            libs.destroy_tensor(ctypes.c_void_p(h))
        self.handles.clear()
        self.c_handles.clear()


class AclnnOp:
    """一个已编译的 CANN 自定义算子，可在进程内直接调用。

    由 :func:`ascend_fla.runtime.compile.compile_kernel` 构造，不要手工实例化。

    Args:
        op_name: aclnn 算子名（ascriptor ``HostSpec.op``，即 kernel 名的 CamelCase）。
        opapi_lib: ``libcust_opapi.so`` 的路径。
        vendor_dir: vendor 树根，会注册进 ``ASCEND_CUSTOM_OPP_PATH``。
        input_names / scalar_names / output_names: 参数顺序，来自 HostSpec。
    """

    def __init__(
        self,
        op_name: str,
        opapi_lib: str | os.PathLike,
        vendor_dir: str | os.PathLike,
        input_names: list[str],
        scalar_names: list[str],
        output_names: list[str],
        scalar_dtypes: list[str] | None = None,
    ) -> None:
        self.op_name = op_name
        self.input_names = list(input_names)
        self.scalar_names = list(scalar_names)
        self.output_names = list(output_names)
        # ascriptor 的标量 dtype（i32/f32/…）。aclnn 接口层把整型统一成 int64_t，
        # 浮点则是 float —— 全当 int64 传会把 scale 这类参数写坏。
        self.scalar_dtypes = list(scalar_dtypes or ["i64"] * len(self.scalar_names))
        if len(self.scalar_dtypes) != len(self.scalar_names):
            raise AclError(f"{op_name}: scalar_dtypes 与 scalar_names 长度不一致")
        self._scalar_ctypes = [SCALAR_CTYPE[d] for d in self.scalar_dtypes]
        _claim_op_name(op_name, str(vendor_dir))
        register_custom_opp_path(vendor_dir)

        self._lib = ctypes.CDLL(str(opapi_lib), mode=ctypes.RTLD_GLOBAL)
        try:
            self._get_ws = getattr(self._lib, f"aclnn{op_name}GetWorkspaceSize")
            self._run = getattr(self._lib, f"aclnn{op_name}")
        except AttributeError as e:
            raise AclError(f"{opapi_lib} 里没有 aclnn{op_name} 相关符号") from e

        n_tensors = len(self.input_names) + len(self.output_names)
        self._get_ws.restype = ctypes.c_int
        self._get_ws.argtypes = (
            [ctypes.c_void_p] * len(self.input_names)
            + list(self._scalar_ctypes)
            + [ctypes.c_void_p] * len(self.output_names)
            + [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_void_p)]
        )
        self._run.restype = ctypes.c_int
        self._run.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p]
        self._n_tensors = n_tensors
        # workspace 按 device 复用：16MB 级别的分配不该每次调用都做一次
        self._ws_cache: dict[tuple[int, int], torch.Tensor] = {}
        # descriptor/executor 复用。计划**按线程**存：一个 repeatable executor 不能
        # 被两个线程同时发射（第二个线程改地址时第一个可能正在用），线程本地化既避开
        # 这件事，也省掉热路径上的加解锁。见 _LaunchPlan。
        self._reuse = reuse_enabled()
        self._plan_store = threading.local()

    def _workspace(self, size: int, device: torch.device) -> torch.Tensor:
        key = (device.index or 0, 0)
        buf = self._ws_cache.get(key)
        if buf is None or buf.numel() < size:
            buf = torch.empty(max(size, 1), dtype=torch.uint8, device=device)
            self._ws_cache[key] = buf
        return buf

    def _scalar_values(self, scalars: dict[str, float]) -> tuple:
        """标量的**归一化值**（int / float）。既喂给 ctypes，也进复用计划的键。

        键里放归一化后的值而不是原对象，是故意的：``int`` / ``float`` 按值相等，而
        别的对象（比如 0 维 tensor）按 id 哈希 —— 那样同一个对象被改了值、键却没变，
        就会拿着上一组标量算出来的 tiling 跑新值，而且一声不响。
        """
        return tuple(float(scalars[n]) if ct is ctypes.c_double else int(scalars[n])
                     for n, ct in zip(self.scalar_names, self._scalar_ctypes))

    def _scalar_args(self, values: tuple) -> list:
        """归一化值 → aclnn 接口层的 ctypes 值。整型 int64，浮点 **double**（见模块文档）。"""
        return [ct(v) for ct, v in zip(self._scalar_ctypes, values)]

    def _plans(self) -> dict:
        plans = getattr(self._plan_store, "plans", None)
        if plans is None:
            plans = self._plan_store.plans = {}
        return plans

    def _build_plan(self, key: tuple, ordered: list[torch.Tensor],
                    scalar_vals: list, device: torch.device) -> _LaunchPlan:
        """冷路径：建 descriptor、查 workspace、把 executor 标成可复用并留下。"""
        libs = acl_libs()
        handles: list[int] = []
        try:
            for t in ordered:
                handles.append(_make_acl_tensor(libs, t))
        except AclError:
            # 中途失败不能把已建的 descriptor 丢在那儿 —— 调用方可能会改了形状再试。
            for h in handles:
                libs.destroy_tensor(ctypes.c_void_p(h))
            raise
        n_in = len(self.input_names)
        ws_size = ctypes.c_uint64(0)
        executor = ctypes.c_void_p()
        rc = self._get_ws(*[ctypes.c_void_p(h) for h in handles[:n_in]], *scalar_vals,
                          *[ctypes.c_void_p(h) for h in handles[n_in:]],
                          ctypes.byref(ws_size), ctypes.byref(executor))
        if rc != 0:
            for h in handles:
                libs.destroy_tensor(ctypes.c_void_p(h))
            raise AclError(f"aclnn{self.op_name}GetWorkspaceSize 失败 rc={rc}")
        rc = libs.set_repeatable(executor)
        if rc != 0:
            for h in handles:
                libs.destroy_tensor(ctypes.c_void_p(h))
            raise AclError(
                f"aclSetAclOpExecutorRepeatable 失败 rc={rc}（算子 {self.op_name}）。"
                f"这台机器上 executor 复用不可用；设 {REUSE_ENV}=0 退回每次重建 "
                f"descriptor 的老路径（会慢，但功能一致）。"
            )
        plans = self._plans()
        while len(plans) >= MAX_LAUNCH_PLANS:
            plans.pop(next(iter(plans))).destroy(libs)
        plan = _LaunchPlan(handles, executor.value, ws_size.value,
                           [t.data_ptr() for t in ordered])
        plans[key] = plan
        return plan

    def _launch(self, plan: _LaunchPlan, ordered: list[torch.Tensor],
                device: torch.device) -> None:
        """热路径：只把变了的 data_ptr 推给 executor，然后发射。"""
        libs = acl_libs()
        addrs = plan.addrs
        n_in = len(self.input_names)
        for i, t in enumerate(ordered):
            ptr = t.data_ptr()
            if ptr == addrs[i]:
                continue
            setter = libs.set_input_addr if i < n_in else libs.set_output_addr
            rc = setter(plan.executor, i if i < n_in else i - n_in,
                        plan.c_handles[i], ctypes.c_void_p(ptr))
            if rc != 0:
                raise AclError(
                    f"{self.op_name}: aclSet{'Input' if i < n_in else 'Output'}TensorAddr "
                    f"失败 rc={rc}（第 {i} 个张量）"
                )
            addrs[i] = ptr
        ws = self._workspace(plan.ws_size, device)
        rc = self._run(ctypes.c_void_p(ws.data_ptr()), plan.ws_size, plan.executor,
                       ctypes.c_void_p(current_stream_ptr()))
        if rc != 0:
            raise AclError(f"aclnn{self.op_name} 执行失败 rc={rc}")

    def __call__(
        self,
        inputs: dict[str, torch.Tensor],
        scalars: dict[str, float],
        outputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """在当前 stream 上执行算子。``outputs`` 原地写入并返回。

        调用方负责分配 ``outputs``（用 ``torch.empty(device="npu")``）。本函数不做
        同步 —— 取值或计时前自己 ``torch.npu.synchronize()``。
        """
        missing = [n for n in self.input_names if n not in inputs]
        missing += [n for n in self.output_names if n not in outputs]
        missing += [n for n in self.scalar_names if n not in scalars]
        if missing:
            raise AclError(f"{self.op_name}: 缺少参数 {missing}")

        global _aclnn_called
        _aclnn_called = True

        ordered = [inputs[n] for n in self.input_names] + [outputs[n] for n in self.output_names]
        device = ordered[0].device

        if self._reuse:
            # 键同时充当校验：命中 ⇒ 形状/stride/dtype/device/标量与建计划那次完全一致。
            values = self._scalar_values(scalars)
            key = (tuple((t.shape, t.stride(), t.dtype, t.device) for t in ordered), values)
            plan = self._plans().get(key)
            if plan is None:
                for t in ordered:
                    if t.device.type != "npu":
                        raise AclError(f"{self.op_name}: 期望 NPU 张量，收到 device={t.device}")
                plan = self._build_plan(key, ordered, self._scalar_args(values), device)
            self._launch(plan, ordered, device)
            return outputs

        for t in ordered:
            if t.device.type != "npu":
                raise AclError(f"{self.op_name}: 期望 NPU 张量，收到 device={t.device}")

        with _AclTensors(ordered) as handles:
            in_handles = [ctypes.c_void_p(h) for h in handles[: len(self.input_names)]]
            out_handles = [ctypes.c_void_p(h) for h in handles[len(self.input_names):]]
            scalar_vals = self._scalar_args(self._scalar_values(scalars))

            ws_size = ctypes.c_uint64(0)
            executor = ctypes.c_void_p()
            rc = self._get_ws(*in_handles, *scalar_vals, *out_handles,
                              ctypes.byref(ws_size), ctypes.byref(executor))
            if rc != 0:
                raise AclError(f"aclnn{self.op_name}GetWorkspaceSize 失败 rc={rc}")

            ws = self._workspace(ws_size.value, device)
            rc = self._run(ctypes.c_void_p(ws.data_ptr()), ws_size.value, executor,
                           ctypes.c_void_p(current_stream_ptr()))
            if rc != 0:
                raise AclError(f"aclnn{self.op_name} 执行失败 rc={rc}")
        return outputs

    def release_plans(self) -> int:
        """销毁本线程留下的 descriptor/executor 计划，返回销毁了几份。

        正常使用不需要调 —— 计划总数上限是 :data:`MAX_LAUNCH_PLANS`，只占 host 内存。
        测试要观察"换形状会重建计划"这件事时用它清场。
        """
        plans = self._plans()
        libs = acl_libs()
        count = len(plans)
        for plan in plans.values():
            plan.destroy(libs)
        plans.clear()
        return count

    def __repr__(self) -> str:  # pragma: no cover
        return (f"AclnnOp({self.op_name}, inputs={self.input_names}, "
                f"scalars={self.scalar_names}, outputs={self.output_names}, "
                f"reuse={self._reuse})")
