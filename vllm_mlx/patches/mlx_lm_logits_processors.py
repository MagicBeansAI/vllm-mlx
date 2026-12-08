# SPDX-License-Identifier: Apache-2.0
"""Keep mlx-lm's per-sequence logits processors iterable after a batch merge.

mlx-lm's batch ``extend`` fills the side that has no processors with ``None``
when it merges with a batch that has some. ``GenerationBatch._step`` then runs
``for processor in self.logits_processors[e]`` for every sequence once any
sequence has processors, and fails on the ``None`` slot. The engine loop
catches the error and retries every step, so a request with a logits
processor (JSON-constrained output, first-token logprobs) running beside one
without hangs both until they time out. This replaces ``None`` slots with
empty lists after every merge.
"""

_PATCHED = False


def _normalized(processors):
    if processors and any(processors):
        return [p or [] for p in processors]
    return processors


def patch_mlx_lm_logits_processor_merge() -> bool:
    """Patch PromptProcessingBatch/GenerationBatch.extend once. Returns True
    when the patch is (now) active."""
    global _PATCHED
    if _PATCHED:
        return True
    try:
        import importlib

        # The module, not mlx_lm.generate the function (mlx_lm re-exports it).
        mlx_generate = importlib.import_module("mlx_lm.generate")
    except Exception:  # mlx-lm missing or a layout this patch does not know
        return False
    patched = False
    for name in ("PromptProcessingBatch", "GenerationBatch"):
        cls = getattr(mlx_generate, name, None)
        original = getattr(cls, "extend", None) if cls is not None else None
        if original is None or getattr(original, "_vllm_mlx_normalized", False):
            continue

        def extend(self, batch, _original=original):
            result = _original(self, batch)
            self.logits_processors = _normalized(getattr(self, "logits_processors", None))
            return result

        extend._vllm_mlx_normalized = True
        cls.extend = extend
        patched = True
    _PATCHED = patched
    return patched
