#!/usr/bin/env python3
"""Check a requant_trunk.py result: same tensors and metadata, unchanged tensors byte-exact, experts never touched.
usage: check_requant.py IN.gguf OUT.gguf"""
import os, sys
from collections import Counter
sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "gguf-py")))
import numpy as np, gguf  # noqa: E402
a, b = (gguf.GGUFReader(p) for p in sys.argv[1:3])
empty = {f.name for f in a.fields.values() if f.types[0] == gguf.GGUFValueType.ARRAY and len(f.contents()) == 0}
assert set(a.fields) - empty == set(b.fields) and len(a.tensors) == len(b.tensors)
changed, worst = Counter(), 0.0
for x, y in zip(a.tensors, b.tensors):
    assert x.name == y.name and list(x.shape) == list(y.shape)
    if x.tensor_type == y.tensor_type:
        assert np.array_equal(x.data, y.data), x.name
        continue
    assert "_exps" not in x.name and "token_embd" not in x.name
    fx, fy = (gguf.quants.dequantize(t.data, t.tensor_type) for t in (x, y))
    worst = max(worst, float(np.sqrt(np.mean((fx - fy) ** 2) / np.mean(fx ** 2))))
    changed[f"{x.tensor_type.name}->{y.tensor_type.name}"] += 1
assert changed, "nothing was requantized"
assert worst < 0.15, worst
print(f"ok   requant: {dict(changed)}, worst relative error {worst:.3f}, all other tensors byte-exact")
