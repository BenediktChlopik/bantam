#!/usr/bin/env python3
"""Shrink the part of a model that stays on the GPU: Q8_0 trunk tensors -> Q6_K, optionally a smaller output head.
The routed experts, the token embedding and all other tensors are copied byte-exact. Metadata (incl. split.*) is kept.
Q8_0 -> Q6_K cost 0.001 KLD on UD-IQ3_XXS (docs/lab-notebook.md §5.9). A smaller head has not been evaluated.
usage: requant_trunk.py IN.gguf OUT.gguf [--head Q4_K]
Needs numpy and the built engine (llama.cpp/build/bin/libggml-base.so, or set GGML_BASE_LIB).
"""
import argparse, ctypes, os, re, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "llama.cpp", "gguf-py"))
import numpy as np  # noqa: E402
import gguf  # noqa: E402
from gguf import GGMLQuantizationType as T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--head", choices=["Q4_K", "Q5_K", "Q6_K"], help="type of output.weight, if smaller than now")
a = ap.parse_args()

lib = ctypes.CDLL(os.environ.get("GGML_BASE_LIB", os.path.join(here, "..", "llama.cpp", "build", "bin", "libggml-base.so")))
lib.ggml_quantize_chunk.restype = ctypes.c_size_t
lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]


class Traits(ctypes.Structure):
    _fields_ = [("type_name", ctypes.c_char_p), ("blck_size", ctypes.c_int64), ("blck_size_interleave", ctypes.c_int64),
                ("type_size", ctypes.c_size_t), ("is_quantized", ctypes.c_bool), ("to_float", ctypes.c_void_p), ("from_float_ref", ctypes.c_void_p)]


lib.ggml_get_type_traits.restype = ctypes.POINTER(Traits)
lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
lib.ggml_type_name.restype = ctypes.c_char_p
lib.ggml_type_name.argtypes = [ctypes.c_int]


def bpw(t):
    block, size = gguf.GGML_QUANT_SIZES[t]
    return size * 8 / block


HEAD = {"Q4_K": T.Q4_K, "Q5_K": T.Q5_K, "Q6_K": T.Q6_K}


def target(t):
    if len([d for d in t.shape if d > 1]) != 2 or int(t.shape[0]) % 256 != 0 or re.search(r"_exps\.|token_embd|norm", t.name):
        return None
    if t.name == "output.weight":
        new = HEAD.get(a.head)
        return new if new is not None and gguf.GGML_QUANT_SIZES[t.tensor_type][0] > 1 and bpw(new) < bpw(t.tensor_type) else None
    return T.Q6_K if t.tensor_type == T.Q8_0 else None


def convert(t, new):
    n_per_row = int(t.shape[0]); n_rows = int(np.prod(t.shape[1:]))
    tr = lib.ggml_get_type_traits(int(t.tensor_type)).contents
    assert lib.ggml_type_name(int(t.tensor_type)).decode() == tr.type_name.decode() and tr.type_size == gguf.GGML_QUANT_SIZES[t.tensor_type][1]
    to_float = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)(tr.to_float)
    src = np.ascontiguousarray(t.data)
    f = np.empty(n_per_row * n_rows, np.float32)
    to_float(src.ctypes.data, f.ctypes.data, f.size)
    assert np.isfinite(f).all(), t.name
    block, size = gguf.GGML_QUANT_SIZES[new]
    row = n_per_row // block * size
    out = np.empty((*[int(d) for d in reversed(t.shape[1:])], row), np.uint8)
    assert lib.ggml_quantize_chunk(int(new), f.ctypes.data, out.ctypes.data, 0, n_rows, n_per_row, None) == out.nbytes
    return out


r = gguf.GGUFReader(a.src)
w = gguf.GGUFWriter(a.dst, arch=r.fields[gguf.Keys.General.ARCHITECTURE].contents(), endianess=r.endianess)
for fd in r.fields.values():
    if fd.name == gguf.Keys.General.ARCHITECTURE or fd.name.startswith("GGUF."):
        continue
    vt = fd.types[0]
    if vt == gguf.GGUFValueType.ARRAY and len(fd.contents()) == 0:
        print(f"note: dropped the empty metadata array {fd.name}")  # gguf-py cannot write it
        continue
    w.add_key_value(fd.name, fd.contents(), vt, sub_type=fd.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
new = {}
before = after = 0
for t in r.tensors:
    n = target(t)
    if n is None:
        w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
        continue
    new[t.name] = n
    block, size = gguf.GGML_QUANT_SIZES[n]
    shape = (*[int(d) for d in reversed(t.shape[1:])], int(t.shape[0]) // block * size)
    w.add_tensor_info(t.name, shape, np.dtype(np.uint8), int(np.prod(shape)), n)
    before += int(t.n_bytes); after += int(np.prod(shape))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for t in r.tensors:
    w.write_tensor_data(convert(t, new[t.name]) if t.name in new else t.data, tensor_endianess=r.endianess)
w.close()
print(f"{a.dst}: {len(new)} tensors requantized, {before / 2**20:.0f} -> {after / 2**20:.0f} MiB on the GPU")
