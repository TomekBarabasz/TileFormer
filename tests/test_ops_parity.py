"""Każda operacja wybranego backendu względem referencji w PyTorch.

    uv run pytest tests/test_ops_parity.py -k rms_norm --backend cutile

Dla backendu "torch" test porównuje referencję z nią samą (zawsze przechodzi);
sens ma dopiero dla backendu z własnymi kernelami. Kształty są celowo
"nierówne" (nie potęgi dwójki), żeby złapać błędy na brzegach kafli.
"""
import pytest
import torch

from tileformer.ops import TorchOps, get_backend

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPES = [torch.bfloat16, torch.float32] if DEVICE == "cuda" else [torch.float32]
TOL = {torch.float32: 1e-4, torch.bfloat16: 3e-2}

ref = TorchOps()


@pytest.fixture(scope="module")
def ops(backend_name):
    return get_backend(backend_name)


def rnd(*shape, dtype):
    return torch.randn(*shape, device=DEVICE, dtype=torch.float32).to(dtype)


def close(a, b, dtype):
    assert a.shape == b.shape and a.dtype == b.dtype
    scale = max(1.0, float(b.float().abs().max()))
    assert float((a.float() - b.float()).abs().max()) <= TOL[dtype] * scale


@pytest.mark.parametrize("dtype", DTYPES)
def test_add(ops, dtype):
    a, b = rnd(37, 1024, dtype=dtype), rnd(37, 1024, dtype=dtype)
    close(ops.add(a, b), ref.add(a, b), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_silu_mul(ops, dtype):
    a, b = rnd(37, 3072, dtype=dtype), rnd(37, 3072, dtype=dtype)
    close(ops.silu_mul(a, b), ref.silu_mul(a, b), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(37, 1024), (37, 16, 128)])
def test_rms_norm(ops, dtype, shape):
    x, w = rnd(*shape, dtype=dtype), rnd(shape[-1], dtype=dtype)
    close(ops.rms_norm(x, w, 1e-6), ref.rms_norm(x, w, 1e-6), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_rope(ops, dtype):
    x = rnd(37, 16, 128, dtype=dtype)
    ang = torch.rand(37, 64, device=DEVICE) * 6.28
    cos, sin = ang.cos().to(dtype), ang.sin().to(dtype)
    close(ops.rope(x, cos, sin), ref.rope(x, cos, sin), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_embedding(ops, dtype):
    table = rnd(5000, 1024, dtype=dtype)
    ids = torch.randint(0, 5000, (37,), device=DEVICE)
    close(ops.embedding(table, ids), ref.embedding(table, ids), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,d_in,d_out", [(1, 1024, 2048), (37, 1024, 3072), (5, 3072, 1024)])
def test_linear(ops, dtype, n, d_in, d_out):
    x, w = rnd(n, d_in, dtype=dtype), rnd(d_out, d_in, dtype=dtype) * d_in ** -0.5
    close(ops.linear(x, w), ref.linear(x, w), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", ["prefill", "chunk", "decode"])
def test_attention(ops, dtype, case):
    n_slots, Hq, Hkv, D, ctx = 4, 16, 8, 128, 96
    kc, vc = rnd(n_slots, Hkv, ctx, D, dtype=dtype), rnd(n_slots, Hkv, ctx, D, dtype=dtype)
    if case == "prefill":
        q, slots, pos = rnd(1, 37, Hq, D, dtype=dtype), [2], [0]
    elif case == "chunk":
        q, slots, pos = rnd(1, 13, Hq, D, dtype=dtype), [1], [40]
    else:
        q, slots, pos = rnd(3, 1, Hq, D, dtype=dtype), [3, 0, 2], [7, 80, 33]
    slots, pos = torch.tensor(slots, device=DEVICE), torch.tensor(pos, device=DEVICE)
    close(ops.attention(q, kc, vc, slots, pos), ref.attention(q, kc, vc, slots, pos), dtype)
