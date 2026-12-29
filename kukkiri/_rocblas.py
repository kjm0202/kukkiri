"""Experimental signed INT8 TN matmul for the ROCm 10.2 wheels."""
from __future__ import annotations

import ctypes as c
import os
import sys
import threading
import weakref

import torch

# rocblas/internal/rocblas-types.h
_NONE, _TRANSPOSE = 111, 112
_I8, _I32 = 160, 162
_STANDARD = 0
_LOCAL = threading.local()


def _check(status, fn, args):
    if status:
        raise RuntimeError(f"{fn.__name__} returned rocBLAS status {status}")
    return status


def _bind(lib, name, *types):
    fn = getattr(lib, name)
    fn.argtypes = types
    fn.restype = c.c_int
    fn.errcheck = _check
    return fn


class _Gemm:
    def __init__(self, stream):
        # Resolve symbols only from the runtime PyTorch has already loaded.
        p, i = c.c_void_p, c.c_int
        if sys.platform == "linux":
            lib = c.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)
        else:
            get_module = c.WinDLL("kernel32").GetModuleHandleW
            get_module.argtypes, get_module.restype = [c.c_wchar_p], p
            module = get_module("rocblas.dll")
            if not module:
                raise RuntimeError("PyTorch has not loaded rocblas.dll")
            lib = c.CDLL("rocblas.dll", handle=module)
        self.lib = lib
        self.gemm = _bind(lib, "rocblas_gemm_ex", p, i, i, i, i, i, p, p, i, i,
                          p, i, i, p, p, i, i, p, i, i, i, i, i, c.c_uint)
        destroy = _bind(lib, "rocblas_destroy_handle", p)
        self.handle = p()
        _bind(lib, "rocblas_create_handle", c.POINTER(p))(c.byref(self.handle))
        weakref.finalize(self, destroy, self.handle)
        _bind(lib, "rocblas_set_stream", p, p)(self.handle, stream)
        self.one, self.zero = c.pointer(i(1)), c.pointer(i(0))

    def __call__(self, a, weight):
        m, k = a.shape
        n = weight.shape[0]
        y = torch.empty((m, n), device=a.device, dtype=torch.int32)
        # Column-major C = W^T @ A. Both input tensors are row-major with K contiguous.
        self.gemm(self.handle, _TRANSPOSE, _NONE, n, m, k, self.one,
                  weight.data_ptr(), _I8, k, a.data_ptr(), _I8, k, self.zero,
                  y.data_ptr(), _I32, n, y.data_ptr(), _I32, n, _I32, _STANDARD, 0, 0)
        return y


def int_mm(a: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute a @ weight.T on the calling thread's current HIP stream."""
    if (a.ndim != 2 or weight.ndim != 2 or a.shape[1] != weight.shape[1]
            or a.dtype != torch.int8 or weight.dtype != torch.int8
            or not a.is_cuda or a.device != weight.device or not torch.version.hip
            or not a.is_contiguous() or not weight.is_contiguous()
            or min(*a.shape, weight.shape[0]) <= 0 or max(*a.shape, weight.shape[0]) >= 2**31):
        raise ValueError("Expected nonempty contiguous int8 [M,K] and [N,K] on one HIP device")
    with torch.cuda.device(a.device):
        stream = torch.cuda.current_stream(a.device).cuda_stream
        key = (a.device.index, stream)
        if not hasattr(_LOCAL, "handles"):
            _LOCAL.handles = {}
        if key not in _LOCAL.handles:
            _LOCAL.handles[key] = _Gemm(stream)
        return _LOCAL.handles[key](a, weight)


def available(device: torch.device) -> bool:
    """Check both signed arithmetic and the transposed layout before loading LTX."""
    a = (torch.arange(32 * 64).reshape(32, 64) % 251 - 125).to(torch.int8)
    w = (torch.arange(48 * 64).reshape(48, 64) % 241 - 120).to(torch.int8)
    try:
        product = int_mm(a.to(device), w.to(device))
        return torch.equal(product.cpu(), a.int() @ w.int().t())
    except torch.OutOfMemoryError:
        raise
    except (AttributeError, OSError, RuntimeError):
        return False
