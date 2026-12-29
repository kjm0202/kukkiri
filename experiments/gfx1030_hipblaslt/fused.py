"""Experimental gfx1030 HIPRTC kernels for finite BF16 LTX inference on Windows ROCm 10.2."""

import ctypes as c
import os
from functools import cache
from pathlib import Path

import torch


def _check(status, fn, args):
    if status:
        raise RuntimeError(f"{fn.__name__} returned status {status}")
    return status


def _bind(lib, name, *types):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = types, c.c_int
    fn.errcheck = _check
    return fn


@cache
def _compile():
    # Use the compiler and builtins shipped alongside the loaded PyTorch runtime.
    folder = Path(torch.__file__).resolve().parents[1] / "_rocm_sdk_core" / "bin"
    with os.add_dll_directory(str(folder)):
        rtc = c.CDLL(str(folder / "hiprtc0717.dll"))
        p, string, size = c.c_void_p, c.c_char_p, c.c_size_t
        program = p()
        source = Path(__file__).with_suffix(".hip").read_bytes()
        create = _bind(rtc, "hiprtcCreateProgram", c.POINTER(p), string, string, c.c_int, p, p)
        create(c.byref(program), source, b"fused.hip", 0, None, None)
        try:
            options = (string * 2)(b"--gpu-architecture=gfx1030", b"-O3")
            try:
                _bind(rtc, "hiprtcCompileProgram", p, c.c_int, p)(program, len(options), options)
            except RuntimeError as exc:
                length = size()
                _bind(rtc, "hiprtcGetProgramLogSize", p, p)(program, c.byref(length))
                log = c.create_string_buffer(length.value)
                _bind(rtc, "hiprtcGetProgramLog", p, p)(program, log)
                raise RuntimeError(log.value.decode(errors="replace")) from exc
            length = size()
            _bind(rtc, "hiprtcGetCodeSize", p, p)(program, c.byref(length))
            code = c.create_string_buffer(length.value)
            _bind(rtc, "hiprtcGetCode", p, p)(program, code)
            return code
        finally:
            _bind(rtc, "hiprtcDestroyProgram", c.POINTER(p))(c.byref(program))


@cache
def _kernels(device):
    if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx1030":
        raise RuntimeError("The fused kernels require gfx1030")
    p, u = c.c_void_p, c.c_uint
    get_module = c.WinDLL("kernel32").GetModuleHandleW
    get_module.argtypes, get_module.restype = [c.c_wchar_p], p
    handle = get_module("amdhip64_7.dll")
    if not handle:
        raise RuntimeError("PyTorch has not loaded amdhip64_7.dll")
    hip = c.CDLL("amdhip64_7.dll", handle=handle)
    module, quant, dequant, bf16 = p(), p(), p(), p()
    _bind(hip, "hipModuleLoadData", p, p)(c.byref(module), _compile())
    get = _bind(hip, "hipModuleGetFunction", p, p, c.c_char_p)
    get(c.byref(quant), module, b"quant")
    get(c.byref(dequant), module, b"dequant")
    get(c.byref(bf16), module, b"dequant_bf16")
    launch = _bind(hip, "hipModuleLaunchKernel", p, u, u, u, u, u, u, u, p, p, p)
    return launch, quant, dequant, bf16


def prepare():
    """Compile and load once for the current gfx1030 device before timing."""
    _kernels(torch.cuda.current_device())


def _run(kernel, grid_x, grid_y, width, *tensors):
    device = tensors[0].device.index
    with torch.cuda.device(device):
        kernels = _kernels(device)
        stream = torch.cuda.current_stream(device).cuda_stream
        # hipModuleLaunchKernel takes the host address of each kernel argument.
        args = [c.c_void_p(t.data_ptr() if t is not None else None) for t in tensors] + [c.c_int(width)]
        params = (c.c_void_p * len(args))(*(c.addressof(a) for a in args))
        kernels[0](kernels[kernel], grid_x, grid_y, 1, 256, 1, 1, 0, stream, params, None)


def _matrix(x, dtype):
    if (
        x.dtype != dtype
        or not x.is_cuda
        or not x.is_contiguous()
        or x.ndim != 2
        or not 0 < x.numel() <= 2**31 - 256
        or x.shape[0] > 65535
    ):
        raise ValueError(f"Expected contiguous HIP {dtype} matrix with 1..65535 rows and 32-bit indexing")
    return x.shape


def quantize(rows):
    """Quantize finite BF16 rows to signed INT8 and FP32 scales on the current stream."""
    m, k = _matrix(rows, torch.bfloat16)
    q = torch.empty_like(rows, dtype=torch.int8)
    s = torch.empty((m, 1), device=rows.device, dtype=torch.float32)
    _run(1, m, 1, k, rows, q, s)
    return q, s


def dequantize(y, s, weight_scale, *, bf16=False, bias=None):
    """Restore FP32 activations, optionally finish BF16 cast and bias in the same kernel."""
    m, n = _matrix(y, torch.int32)
    for t, shape in ((s, (m, 1)), (weight_scale, (n,))):
        if t.device != y.device or t.dtype != torch.float32 or t.shape != shape or not t.is_contiguous():
            raise ValueError(f"Expected contiguous FP32 scale of shape {shape} on {y.device}")
    if bias is not None and (
        not bf16
        or bias.device != y.device
        or bias.dtype != torch.bfloat16
        or bias.shape != (n,)
        or not bias.is_contiguous()
    ):
        raise ValueError("Fused bias requires a contiguous BF16 vector and BF16 output")
    if bf16:
        out = torch.empty_like(y, dtype=torch.bfloat16)
        _run(3, (n + 255) // 256, m, n, y, s, weight_scale, bias, out)
        return out
    out = torch.empty_like(y, dtype=torch.float32)
    _run(2, (n + 255) // 256, m, n, y, s, weight_scale, out)
    return out
