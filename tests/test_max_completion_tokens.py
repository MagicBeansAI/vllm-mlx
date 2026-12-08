"""max_completion_tokens (OpenAI's current name) caps a chat request like max_tokens."""

from vllm_mlx.api.models import ChatCompletionRequest

MESSAGES = [{"role": "user", "content": "hi"}]


def test_max_completion_tokens_sets_max_tokens():
    request = ChatCompletionRequest(model="m", messages=MESSAGES, max_completion_tokens=7)
    assert request.max_tokens == 7


def test_max_tokens_wins_when_both_are_set():
    request = ChatCompletionRequest(
        model="m", messages=MESSAGES, max_tokens=3, max_completion_tokens=7
    )
    assert request.max_tokens == 3


def test_neither_leaves_the_server_default():
    assert ChatCompletionRequest(model="m", messages=MESSAGES).max_tokens is None
