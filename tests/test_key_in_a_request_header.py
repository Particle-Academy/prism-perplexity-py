"""The API key as its request header carries it: its ends are cut, and what a header cannot carry is refused.

A key read from a file often ends in a newline, which is cut. Anything else a
header cannot carry is refused before a request is sent. The error names the
setting, and neither it nor anything it holds repeats the key.

These cases run the real transport, through the functions an application calls,
against a loopback server. Assertions read only what the server received and
the error an app gets.
"""

from __future__ import annotations

import json
import traceback
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any

import pytest

from prism_perplexity import (
    AgentClient,
    HttpClient,
    PerplexityError,
    embeddings,
    search,
    urllib_transport,
)

KEY = "dummy-value"
SENTENCE = (
    "The Perplexity API key contains a character that can't be sent in a request header. "
    "The request was not sent."
)


class Server:
    """Records the ``Authorization`` header of every request, and answers each with an error."""

    def __init__(self) -> None:
        self.keys: list[str | None] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                outer.keys.append(self.headers.get("Authorization"))
                payload = json.dumps({"error": {"message": "fixture", "type": "fixture"}}).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = _answer
            do_POST = _answer

            def log_message(self, format: str, *args: object) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[Server]:
    monkeypatch.setenv("NO_PROXY", "*")
    running = Server()
    yield running
    running.close()


def error_for(server: Server, key: str, call: Callable[[HttpClient], Any]) -> PerplexityError:
    """The error an app gets: every reply is a failure, so there always is one."""
    with pytest.raises(PerplexityError) as raised:
        call(urllib_transport(key, server.url, timeout=5))
    return raised.value


def ask(http: HttpClient) -> Any:
    return search(http, "q")


CALLS: dict[str, Callable[[HttpClient], Any]] = {
    "search": ask,
    "embeddings": lambda http: embeddings(http, "m", ["a"]),
    "agent-create": lambda http: AgentClient(http).create("a"),
    "agent-retrieve": lambda http: AgentClient(http).retrieve("run_1"),
    "agent-cancel": lambda http: AgentClient(http).cancel("run_1"),
}

REFUSED = {
    "newline-inside": f"{KEY}\n{KEY}",
    "return-inside": f"{KEY}\r{KEY}",
    "folded": f"{KEY}\r\n {KEY}",
    "null": f"{KEY}\x00",
    "control-after-the-end-was-cut": f"{KEY}\x1f \r\n",
    "vertical-tab-at-the-end": f"{KEY}\x0b",
    "delete": f"{KEY}\x7f",
    "bell-inside": f"{KEY}\x07{KEY}",
    "newline-then-space": f"{KEY}\n {KEY}",
    "zero-width-space": f"{KEY}\u200b",
    "surrogate": f"{KEY}\ud800",
}


@pytest.mark.parametrize("key", REFUSED.values(), ids=REFUSED)
def test_a_character_a_header_cannot_carry_is_refused_before_sending(
    server: Server, key: str
) -> None:
    error = error_for(server, key, ask)

    assert server.keys == []
    assert (error.code, str(error)) == ("invalid_request_header", SENTENCE)
    assert (error.status, error.provider_type) == (None, None)
    assert (error.__cause__, error.__context__) == (None, None)
    shown = [str(error), repr(error), repr(error.args), repr(vars(error))]
    # A traceback quotes source lines, never this value.
    shown.extend(traceback.format_exception(error))
    assert not [text for text in shown if KEY in text]

    # The same server and call, with a key a header can carry.
    assert error_for(server, KEY, ask).code == "provider_error"
    assert server.keys == [f"Bearer {KEY}"]


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_every_call_is_checked(server: Server, call: Callable[[HttpClient], Any]) -> None:
    assert error_for(server, f"{KEY}\n{KEY}", call).code == "invalid_request_header"
    assert server.keys == []
    assert error_for(server, f"{KEY}\n", call).code != "invalid_request_header"
    assert server.keys == [f"Bearer {KEY}"]


def test_a_transport_refuses_each_request_it_is_given(server: Server) -> None:
    http = urllib_transport(f"{KEY}\n{KEY}", server.url, timeout=5)
    for _ in range(2):
        with pytest.raises(PerplexityError) as raised:
            search(http, "q")
        assert raised.value.code == "invalid_request_header"
    assert server.keys == []


@pytest.mark.parametrize(
    "ends", [("", "\n"), ("", "\r\n"), ("", "\r"), (" \t", " \t\r\n"), ("\n", "")]
)
def test_white_space_at_its_ends_is_not_sent(server: Server, ends: tuple[str, str]) -> None:
    assert error_for(server, ends[0] + KEY + ends[1], ask).code == "provider_error"
    assert server.keys == [f"Bearer {KEY}"]


def test_what_a_header_can_carry_is_sent_as_it_is(server: Server) -> None:
    printable = "".join(map(chr, range(0x21, 0x7F)))
    key = f"{printable} \t{printable}"
    assert error_for(server, key, ask).code == "provider_error"
    assert server.keys == [f"Bearer {key}"]


@pytest.mark.parametrize("char", ["\x80", "\x85", "\u00a0", "\u00e9", "\u00ff"], ids=ascii)
def test_a_latin_1_character_is_sent_as_it_is(server: Server, char: str) -> None:
    key = f"{KEY}{char}{KEY}{char}"
    assert error_for(server, key, ask).code == "provider_error"
    assert server.keys == [f"Bearer {key}"]


def test_a_key_of_only_white_space_is_refused(server: Server) -> None:
    with pytest.raises(PerplexityError) as raised:
        search(urllib_transport(" \t\r\n", base_url=server.url, timeout=5.0), "prism")

    assert server.keys == []
    assert raised.value.code == "invalid_request_header"
    assert raised.value.message == (
        "The Perplexity API key is empty after white space was cut. The request was not sent."
    )


def test_an_empty_key_is_sent_as_it_was(server: Server) -> None:
    with pytest.raises(PerplexityError) as raised:
        search(urllib_transport("", base_url=server.url, timeout=5.0), "prism")

    assert raised.value.message == "fixture"  # the server's own answer
    assert [str(key).strip() for key in server.keys] == ["Bearer"]
