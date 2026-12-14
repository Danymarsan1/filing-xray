"""SubQ Savant call configuration: documented limits, retries and truncation handling."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx
from openai import APIStatusError
import pytest

from filing_xray.analyzer import SAVANT_CONTEXT_WINDOW, stream_chat_completion


def _ev(content=None, finish=None, usage=None):
    return SimpleNamespace(
        usage=usage,
        choices=[SimpleNamespace(finish_reason=finish, delta=SimpleNamespace(content=content))],
    )


class _Client:
    """Fake OpenAI client: each create() pops the next scripted outcome."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.script.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


MSG = [{"role": "user", "content": "ping"}]


def _status_error(code: int) -> APIStatusError:
    req = httpx.Request("POST", "https://api.subq.ai/v1/chat/completions")
    return APIStatusError("err", response=httpx.Response(code, request=req), body=None)


def test_documented_request_shape() -> None:
    c = _Client([[_ev('{"a": 1}', "stop")]])
    stream_chat_completion(c, "subq-savant-1.4", MSG, sleep=lambda s: None)
    kw = c.calls[0]
    assert "temperature" not in kw and "max_completion_tokens" not in kw
    assert kw["max_tokens"] > 16000
    assert kw["reasoning_effort"] in {"low", "high", "max"}
    assert kw["stream"] is True and kw["stream_options"] == {"include_usage": True}


def test_incomplete_stream_is_retried() -> None:
    c = _Client([[_ev('{"a": ')], [_ev('{"a": 1}', "stop")]])
    raw, _, _ = stream_chat_completion(c, "subq-savant-1.4", MSG, sleep=lambda s: None)
    assert raw == '{"a": 1}' and len(c.calls) == 2


def test_truncated_output_retries_with_larger_budget() -> None:
    c = _Client([[_ev('{"a": [1, 2', "length")], [_ev('{"a": [1, 2]}', "stop")]])
    raw, _, _ = stream_chat_completion(c, "subq-savant-1.4", MSG, sleep=lambda s: None)
    assert raw == '{"a": [1, 2]}'
    assert c.calls[1]["max_tokens"] == 65536


def test_truncated_output_at_max_budget_fails_loudly() -> None:
    c = _Client([[_ev('{"a": [1', "length")]])
    with pytest.raises(RuntimeError, match="finish_reason=length"):
        stream_chat_completion(c, "subq-savant-1.4", MSG, max_tokens=65536, sleep=lambda s: None)


@pytest.mark.parametrize("code", [429, 502, 504, 529])
def test_retryable_status_codes_back_off_and_retry(code: int) -> None:
    sleeps = []
    c = _Client([_status_error(code), [_ev("ok", "stop")]])
    raw, _, _ = stream_chat_completion(c, "subq-savant-1.4", MSG, sleep=sleeps.append)
    assert raw == "ok" and len(sleeps) == 1 and sleeps[0] >= 5


def test_client_errors_are_not_retried() -> None:
    c = _Client([_status_error(400)])
    with pytest.raises(APIStatusError):
        stream_chat_completion(c, "subq-savant-1.4", MSG, sleep=lambda s: None)
    assert len(c.calls) == 1


def test_oversized_prompt_is_rejected_before_sending() -> None:
    big = [{"role": "user", "content": "x" * int(SAVANT_CONTEXT_WINDOW * 4.72)}]
    c = _Client([])
    with pytest.raises(ValueError, match="window"):
        stream_chat_completion(c, "subq-savant-1.4", big, sleep=lambda s: None)
    assert c.calls == []
