"""Short requests skip ahead between chunks of a long chunked prefill
(MagicBeansAI patch): --chunked-prefill-inline-tokens."""

import threading

import pytest

pytest.importorskip("mlx.core")


def _fake_gen():
    """A minimal MLLMBatchGenerator, as test_mllm_continuous_batching builds it."""
    from vllm_mlx.mllm_batch_generator import MLLMBatchGenerator, MLLMBatchStats

    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    gen._stats = MLLMBatchStats()
    gen._pending_error_responses = []
    gen._aborted_request_ids = set()
    gen._prefill_progress = {}
    gen._prefix_checkpoint_lock = threading.Lock()
    gen._request_prefix_checkpoints = {}
    gen.active_batch = None
    gen.stop_tokens = set()
    gen.unprocessed_requests = []
    gen._think_suffix_len = 0
    gen.max_kv_size = 0
    gen._next = lambda: []
    return gen


def test_inline_limit_defaults_to_the_chunk_budget():
    from vllm_mlx.mllm_batch_generator import install_chunked_prefill_mllm

    gen = _fake_gen()
    install_chunked_prefill_mllm(gen, budget=256)
    assert gen._chunked_prefill_budget == 256
    assert gen._chunked_prefill_inline_tokens == 256


def test_inline_limit_can_exceed_the_chunk_budget():
    from vllm_mlx.mllm_batch_generator import install_chunked_prefill_mllm

    gen = _fake_gen()
    install_chunked_prefill_mllm(gen, budget=256, inline_tokens=2048)
    assert gen._chunked_prefill_budget == 256
    assert gen._chunked_prefill_inline_tokens == 2048


def test_configs_and_cli_carry_the_inline_limit():
    from vllm_mlx.cli import create_parser
    from vllm_mlx.mllm_scheduler import MLLMSchedulerConfig
    from vllm_mlx.scheduler import SchedulerConfig

    assert SchedulerConfig().chunked_prefill_inline_tokens == 0
    assert MLLMSchedulerConfig(chunked_prefill_inline_tokens=2048).chunked_prefill_inline_tokens == 2048
    args = create_parser().parse_args(
        ["serve", "m", "--chunked-prefill-tokens", "256", "--chunked-prefill-inline-tokens", "2048"]
    )
    assert (args.chunked_prefill_tokens, args.chunked_prefill_inline_tokens) == (256, 2048)
    assert create_parser().parse_args(["serve", "m"]).chunked_prefill_inline_tokens == 0
