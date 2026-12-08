"""A batch with logits processors merged with one without must stay iterable
(MagicBeansAI patch for mlx-lm's batch extend)."""

import pytest

pytest.importorskip("mlx_lm.generate")


class _Fake:
    def __init__(self, uids, processors):
        self.uids = uids
        self.logits_processors = processors


def _mlx_lm_style_extend(self, batch):
    """mlx-lm's behaviour: pad the side without processors with None."""
    mine = self.logits_processors if any(self.logits_processors) else [None] * len(self.uids)
    theirs = batch.logits_processors if any(batch.logits_processors) else [None] * len(batch.uids)
    self.uids = self.uids + batch.uids
    self.logits_processors = mine + theirs


def test_merge_replaces_none_slots_with_empty_lists(monkeypatch):
    import importlib

    g = importlib.import_module("mlx_lm.generate")

    import vllm_mlx.patches.mlx_lm_logits_processors as patch

    monkeypatch.setattr(g.GenerationBatch, "extend", _mlx_lm_style_extend)
    monkeypatch.setattr(g.PromptProcessingBatch, "extend", _mlx_lm_style_extend)
    monkeypatch.setattr(patch, "_PATCHED", False)
    assert patch.patch_mlx_lm_logits_processor_merge()

    chat, decision = _Fake([1], []), _Fake([2], [[lambda tokens, logits: logits]])
    g.GenerationBatch.extend(chat, decision)
    assert chat.logits_processors[0] == []
    assert len(chat.logits_processors[1]) == 1
    for slot in chat.logits_processors:  # what GenerationBatch._step does
        for _ in slot:
            pass

    plain, other = _Fake([1], []), _Fake([2], [])
    g.PromptProcessingBatch.extend(plain, other)
    assert plain.logits_processors == [None, None]  # untouched: _step skips when none have any


def test_patch_is_idempotent():
    import vllm_mlx.patches.mlx_lm_logits_processors as patch

    assert patch.patch_mlx_lm_logits_processor_merge()
    assert patch.patch_mlx_lm_logits_processor_merge()
