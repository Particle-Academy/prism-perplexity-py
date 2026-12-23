"""An answer of an unexpected shape is read as empty or raises ``PerplexityError``.

It never leaves the package as an error of the standard library or of Python itself.
"""

from __future__ import annotations

import io
import urllib.request
import urllib.response
from collections.abc import Callable
from email.message import Message
from typing import Any

import pytest
from test_redirect_location_forms import readme_transport

from prism_perplexity import (
    AgentClient,
    HttpClient,
    HttpResponse,
    PerplexityError,
    embeddings,
    search,
    urllib_transport,
)

AGENT_CALLS: dict[str, Callable[[HttpClient], Any]] = {
    "create": lambda http: AgentClient(http).create("q"),
    "retrieve": lambda http: AgentClient(http).retrieve("run"),
    "cancel": lambda http: AgentClient(http).cancel("run"),
    "wait": lambda http: AgentClient(http, sleeper=lambda _: None).wait("run", max_attempts=1),
}
CALLS: dict[str, Callable[[HttpClient], Any]] = {
    "search": lambda http: search(http, "q"),
    "embeddings": lambda http: embeddings(http, "m", ["a"]),
    **AGENT_CALLS,
}
NESTED = b'{"results": ' + b"[" * 100_000 + b"]" * 100_000 + b"}"


@pytest.fixture
def nested_answer(monkeypatch: pytest.MonkeyPatch) -> Callable[[int], None]:
    """urllib gets this answer in place of a connection; everything after it is its own."""

    def answer_with(status: int) -> None:
        def http_open(_: Any, request: urllib.request.Request) -> urllib.response.addinfourl:
            answer = urllib.response.addinfourl(
                io.BytesIO(NESTED), Message(), request.full_url, status
            )
            answer.msg = "Answer"  # type: ignore[attr-defined]
            return answer

        monkeypatch.setattr(urllib.request.HTTPHandler, "http_open", http_open)

    return answer_with


@pytest.mark.parametrize("status", [200, 400, 500])
@pytest.mark.parametrize("call", CALLS)
def test_a_deeply_nested_answer_is_unreadable(
    call: str, status: int, nested_answer: Callable[[int], None]
) -> None:
    nested_answer(status)

    with pytest.raises(PerplexityError) as caught:
        CALLS[call](urllib_transport("key", "http://127.0.0.1:9"))

    assert caught.value.code == "unreadable_response"
    assert caught.value.status == status


@pytest.mark.parametrize("status", [200, 400, 500])
def test_a_deeply_nested_answer_is_unreadable_with_the_readme_transport(
    status: int, nested_answer: Callable[[int], None]
) -> None:
    nested_answer(status)
    code = readme_transport()
    opener = urllib.request.build_opener(code["NoRedirect"]())

    with pytest.raises(PerplexityError) as caught:
        search(code["own_transport"]("key", opener, base_url="http://127.0.0.1:9"), "q")

    assert caught.value.code == "unreadable_response"
    assert caught.value.status == status


@pytest.mark.parametrize(
    "status", [None, "200", [200], 200.0], ids=["none", "text", "list", "fraction"]
)
@pytest.mark.parametrize("call", AGENT_CALLS)
def test_an_agent_answer_without_a_whole_number_status_is_an_error(call: str, status: Any) -> None:
    with pytest.raises(PerplexityError) as caught:
        AGENT_CALLS[call](lambda _: HttpResponse(status, {"id": "run", "status": "completed"}))

    assert caught.value.code == "provider_error"
    assert caught.value.provider_type == "agent_request_error"
    assert caught.value.status == status


@pytest.mark.parametrize(
    "output", [True, 5, "text", {"content": []}], ids=["true", "number", "text", "object"]
)
@pytest.mark.parametrize("call", AGENT_CALLS)
def test_an_output_that_is_not_a_list_is_read_as_empty(call: str, output: Any) -> None:
    body = {"id": "run", "status": "completed", "output": output}

    response = AGENT_CALLS[call](lambda _: HttpResponse(200, body))

    assert response.output == []
    assert response.annotations == []
    assert response.text() == ""


@pytest.mark.parametrize(
    "content", [True, 5, "text", {"text": "x"}], ids=["true", "number", "text", "object"]
)
def test_text_skips_a_content_that_is_not_a_list(content: Any) -> None:
    output = [{"content": content}, {"content": [{"text": "kept"}]}]
    body = {"id": "run", "status": "completed", "output": output}

    assert AgentClient(lambda _: HttpResponse(200, body)).retrieve("run").text() == "kept"


@pytest.mark.parametrize("call", AGENT_CALLS)
def test_a_failed_run_is_returned_with_its_error(call: str) -> None:
    body = {"id": "run", "status": "failed", "error": {"message": "backend down", "type": "t"}}

    response = AGENT_CALLS[call](lambda _: HttpResponse(200, body))

    assert response.error is not None
    assert (response.error.message, response.error.type) == ("backend down", "t")
