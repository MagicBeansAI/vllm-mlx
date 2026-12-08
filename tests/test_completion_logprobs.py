"""First-token top-N logprobs on /v1/completions (MagicBeansAI patch)."""

import math

import pytest

mx = pytest.importorskip("mlx.core")

from vllm_mlx.api.models import CompletionChoice, CompletionRequest
from vllm_mlx.server import _FirstTokenLogprobs


class _Tok:
    def decode(self, ids):
        return "".join(f"<{i}>" for i in ids)


def test_request_accepts_logprobs_within_bounds():
    assert CompletionRequest(model="m", prompt="p", logprobs=20).logprobs == 20
    assert CompletionRequest(model="m", prompt="p").logprobs is None
    with pytest.raises(Exception):
        CompletionRequest(model="m", prompt="p", logprobs=0)


def test_capture_records_first_call_only_and_leaves_logits_unchanged():
    capture = _FirstTokenLogprobs(3)
    first = mx.array([[0.0, 3.0, 1.0, 2.0]])
    out = capture(mx.array([], dtype=mx.uint32), first)
    assert out is first
    capture(mx.array([1]), mx.array([[9.0, 0.0, 0.0, 0.0]]))  # a later step is ignored
    result = capture.result(_Tok())
    assert result["top_token_ids"] == [[1, 3, 2]]
    norm = math.log(sum(math.exp(v) for v in (0.0, 3.0, 1.0, 2.0)))
    for got, logit in zip(result["top_token_logprobs"][0], (3.0, 2.0, 1.0)):
        assert got == pytest.approx(logit - norm, abs=1e-5)
    assert list(result["top_logprobs"][0]) == ["<1>", "<3>", "<2>"]


def test_no_call_means_no_logprobs():
    assert _FirstTokenLogprobs(5).result(_Tok()) is None
    assert CompletionChoice(text="x").logprobs is None
