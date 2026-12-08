"""Short prompts skip ahead of a long prefill on the native mlx-lm
BatchGenerator (MagicBeansAI patch, text path)."""

from collections import deque
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx_lm.generate")


class _Batch(list):
    def extend(self, other):
        super().extend(other)


def _seq(uid, n):
    return (uid, [list(range(n))], 1, None, [], None, [], None)


def _fake_gen(monkeypatch, calls):
    import mlx_lm.generate as g  # noqa: F401  (module import; patched below)
    import importlib

    module = importlib.import_module("mlx_lm.generate")
    monkeypatch.setattr(
        module.PromptProcessingBatch, "empty", classmethod(lambda cls, *a, **k: _Batch())
    )
    gen = SimpleNamespace(
        model=None,
        sampler=None,
        prefill_step_size=256,
        _prompt_batch=_Batch(["long"]),
        _currently_processing=[[["chat"], 256, 2224]],  # 1968 tokens left
        _unprocessed_sequences=deque(),
    )

    def native_next():
        calls.append(
            {
                "prompt_batch": list(gen._prompt_batch),
                "waiting": [s[0] for s in gen._unprocessed_sequences],
                "step": gen.prefill_step_size,
            }
        )
        if gen._unprocessed_sequences and gen._prompt_batch == []:
            # read the short prompts in one chunk
            while gen._unprocessed_sequences:
                gen._prompt_batch.append(gen._unprocessed_sequences.popleft()[0])
                gen._currently_processing.append([["x"], 0, 1])
        elif gen._prompt_batch and gen._prompt_batch != ["long"]:
            # move them to generation
            gen._prompt_batch.clear()
            gen._currently_processing.clear()
        return ([], [f"gen-{len(calls)}"])

    gen._next = native_next
    return gen


def test_short_prompts_skip_ahead_and_the_long_batch_is_restored(monkeypatch):
    from vllm_mlx.scheduler import _install_native_skip_ahead

    calls = []
    gen = _fake_gen(monkeypatch, calls)
    _install_native_skip_ahead(gen, inline_tokens=2048)
    gen._unprocessed_sequences.extend([_seq("decision", 280), _seq("other-chat", 5000)])

    prompts, generated = gen._next()

    assert calls[0]["prompt_batch"] == [] and calls[0]["waiting"] == ["decision"]
    assert calls[0]["step"] == 2048
    assert gen._prompt_batch == ["long"]
    assert gen._currently_processing == [[["chat"], 256, 2224]]
    assert [s[0] for s in gen._unprocessed_sequences] == ["other-chat"]
    assert gen.prefill_step_size == 256
    assert generated == ["gen-1", "gen-2", "gen-3"]  # read, move, emit


def test_at_most_every_other_step_skips_ahead(monkeypatch):
    from vllm_mlx.scheduler import _install_native_skip_ahead

    calls = []
    gen = _fake_gen(monkeypatch, calls)
    _install_native_skip_ahead(gen, inline_tokens=2048)
    gen._unprocessed_sequences.append(_seq("d1", 200))
    gen._next()
    n = len(calls)
    gen._unprocessed_sequences.append(_seq("d2", 200))
    gen._next()  # the long prefill gets this step
    assert len(calls) == n + 1 and calls[-1]["prompt_batch"] == ["long"]
    gen._next()  # and the next one skips ahead again
    assert calls[n + 1]["waiting"] == ["d2"] and calls[n + 1]["prompt_batch"] == []


def test_no_long_prefill_means_no_skip_ahead(monkeypatch):
    from vllm_mlx.scheduler import _install_native_skip_ahead

    calls = []
    gen = _fake_gen(monkeypatch, calls)
    gen._currently_processing = [[["chat"], 1900, 2224]]  # 324 left: under 200 + one 256 chunk
    _install_native_skip_ahead(gen, inline_tokens=2048)
    gen._unprocessed_sequences.append(_seq("d1", 200))
    gen._next()
    assert len(calls) == 1 and calls[0]["prompt_batch"] == ["long"]
