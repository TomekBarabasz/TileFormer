"""Cały model względem transformers (te same wagi)."""
from tileformer.verify import verify


def test_matches_reference(model_dir, backend_name):
    r = verify(model_dir, backend=backend_name, dtype="fp32", verbose=False)
    tol = 2e-4 * max(1.0, r["ref_logit_scale"])
    assert r["template_thinking_False"] and r["template_thinking_True"]
    assert r["tokens_match"]
    for key in ("prefill_max_diff", "decode_max_diff", "chunked_prefill_max_diff", "batch_decode_max_diff"):
        assert r[key] < tol, (key, r[key], tol)
