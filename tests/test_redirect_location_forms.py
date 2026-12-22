"""Where the default transport connects when a ``Location`` is written unusually.

The host a redirect names is compared as text and connected to by another
parser, so these cases read only what each server received and which names were
looked up. Names resolve to loopback servers here; no other lookup is made.
"""

from __future__ import annotations

import json
import os
import random
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from test_transport_redirects import KEY, Server, loopback_only

from prism_perplexity import AgentClient, PerplexityError, search, urllib_transport

__all__ = ["loopback_only"]


@pytest.fixture
def servers() -> Iterator[tuple[Server, Server]]:
    pair = Server("127.0.0.1"), Server("127.0.0.2")
    yield pair
    for server in pair:
        server.close()


@pytest.fixture
def lookups(servers: tuple[Server, Server], monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """``::1`` is the configured server; every other name is the other one."""
    seen: list[str] = []
    endpoint, other = servers

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(str(host))
        at = ("127.0.0.1", endpoint.port) if host == "::1" else ("127.0.0.2", other.port)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", at)]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    return seen


@pytest.mark.parametrize("status", [302, 303])
@pytest.mark.parametrize(
    "host",
    [
        "[::1]x.other.test",
        "[::1]%2eother.test",
        "[::1].other.test",
        "x.other.test[::1]",
        "[::1][::2]",
        "[::1]]",
    ],
)
def test_text_around_a_bracketed_host_is_another_origin(
    host: str, status: int, servers: tuple[Server, Server], lookups: list[str]
) -> None:
    endpoint, other = servers
    endpoint.redirect = (status, f"http://{host}:{endpoint.port}/landed")

    with pytest.raises(PerplexityError) as raised:
        search(urllib_transport(KEY, base_url=f"http://[::1]:{endpoint.port}", timeout=5.0), "q")

    assert other.seen == []
    assert other.connections == 0
    assert set(lookups) == {"::1"}
    assert len(endpoint.seen) == 1
    assert (raised.value.code, raised.value.status) == ("provider_error", status)


def test_a_bracketed_host_on_its_own_is_still_followed(
    servers: tuple[Server, Server], lookups: list[str]
) -> None:
    endpoint, _ = servers
    endpoint.redirect = (302, f"http://[::1]:{endpoint.port}/landed")
    endpoint.landed = {"results": []}

    http = urllib_transport(KEY, base_url=f"http://[::1]:{endpoint.port}", timeout=5.0)

    assert search(http, "q") == []
    assert [path for _, path, _, _ in endpoint.seen] == ["/search", "/landed"]
    assert set(lookups) == {"::1"}


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("location", ["http://[::1/", "//[", "http://]/"])
def test_a_location_that_cannot_be_parsed_is_a_redirect_not_followed(
    location: str, status: int, servers: tuple[Server, Server]
) -> None:
    endpoint, _ = servers
    endpoint.redirect = (status, location)

    with pytest.raises(PerplexityError) as raised:
        search(urllib_transport(KEY, base_url=endpoint.url, timeout=5.0), "q")

    assert (raised.value.code, raised.value.status) == ("provider_error", status)
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None
    assert endpoint.connections == 1


# Each passes the transport's own check of the Location. Whether urllib's own
# rewrite of it is still a url depends on the Python version, so the row checks
# what reached the servers: never the other server, and either the redirect
# refused after one request or followed on the endpoint after two.
@pytest.mark.parametrize("status", [302, 307])
@pytest.mark.parametrize("location", ["////]/", "//\t//]", "//// ]", "////[."])
def test_a_location_urllib_cannot_read_after_its_own_rewrite_is_a_redirect_not_followed(
    location: str, status: int, servers: tuple[Server, Server]
) -> None:
    endpoint, other = servers
    first = "/v1/agent/run-1"
    endpoint.route = lambda path: (status, location) if path == first else None
    endpoint.landed = {"id": "run-1", "status": "completed"}
    agent = AgentClient(urllib_transport(KEY, base_url=endpoint.url, timeout=5.0))

    try:
        answer = agent.retrieve("run-1")
    except PerplexityError as raised:
        print(f"outcome refused {location!r} {status}", flush=True)
        assert (raised.code, raised.status) == ("provider_error", status)
        assert raised.__cause__ is None
        assert raised.__context__ is None
        assert len(endpoint.seen) == 1
    else:
        print(f"outcome followed {location!r} {status}", flush=True)
        assert answer.id == "run-1"
        assert len(endpoint.seen) == 2
    assert endpoint.seen[0][1] == first
    assert other.connections == 0


def test_a_connection_that_fails_raises_the_standard_library_error() -> None:
    server = Server("127.0.0.1")
    server.close()

    with pytest.raises(urllib.error.URLError) as raised:
        search(urllib_transport(KEY, base_url=server.url, timeout=5.0), "q")

    assert KEY not in repr(raised.value)


def readme_transport() -> dict[str, Any]:
    """The README's own transport, run as printed."""
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    blocks = [
        b for b in re.findall(r"```python\n(.*?)```", readme, re.DOTALL) if "own_transport" in b
    ]
    assert len(blocks) == 1
    code: dict[str, Any] = {}
    exec(blocks[0].split("\nhttp = ")[0], code)  # noqa: S102 -- our own README
    return code


def test_the_readme_transport_uses_the_applications_opener(
    servers: tuple[Server, Server],
) -> None:
    code = readme_transport()
    used: list[str] = []

    class Own(urllib.request.BaseHandler):
        def http_request(self, request: urllib.request.Request) -> urllib.request.Request:
            used.append(request.full_url)
            return request

    endpoint, other = servers
    opener = urllib.request.build_opener(code["NoRedirect"](), Own())
    http = code["own_transport"](KEY, opener, base_url=endpoint.url)
    endpoint.landed = {"results": [{"url": "https://example.test"}]}

    assert search(http, "q") == [{"url": "https://example.test"}]
    assert used == [f"{endpoint.url}/search"]
    assert endpoint.seen[0][2].get("Authorization") == f"Bearer {KEY}"
    assert json.loads(endpoint.seen[0][3])["query"] == "q"

    endpoint.redirect = (307, f"{other.url}/elsewhere")
    with pytest.raises(PerplexityError):
        search(http, "q")
    assert other.connections == 0


def test_the_readme_transport_keeps_the_error_of_a_failed_answer(
    servers: tuple[Server, Server],
) -> None:
    code = readme_transport()
    endpoint, _ = servers
    endpoint.redirect = (502, "")
    endpoint.redirect_body = b'{"error":{"message":"The server is down.","type":"server_error"}}'
    opener = urllib.request.build_opener(code["NoRedirect"]())

    with pytest.raises(PerplexityError) as raised:
        search(code["own_transport"](KEY, opener, base_url=endpoint.url), "q")

    assert (raised.value.code, raised.value.status) == ("provider_error", 502)
    assert (raised.value.message, raised.value.provider_type) == (
        "The server is down.",
        "server_error",
    )


def test_random_locations_never_leave_the_endpoint(
    servers: tuple[Server, Server], lookups: list[str]
) -> None:
    """Whatever ``Location`` says, only the configured server is looked up and gets a request."""
    seed = int(os.environ.get("PRISM_TEST_SEED") or random.SystemRandom().randrange(2**32))
    rng = random.Random(seed)
    print(f"seed {seed}", flush=True)
    endpoint, other = servers
    parts = ["http:", "https:", "HTTP:", "ftp:", "//", "/", "\\", "[", "]", "[::1]", "::1", "@"]
    parts += [":", "%2e", "%5d", ".", "x.other.test", "127.0.0.2", "?", "#", " ", "\t", "landed"]
    parts += [str(endpoint.port), str(other.port), f"http://[::1]:{endpoint.port}", "\xe9", ""]
    http = urllib_transport(KEY, base_url=f"http://[::1]:{endpoint.port}", timeout=5.0)
    endpoint.landed = {"results": []}
    followed = refused = 0
    ports = (endpoint.port, other.port)

    elsewhere = [f"{to}:{port}/landed" for to in ("x.other.test", "127.0.0.2") for port in ports]
    asked = 0
    for number in range(400):
        location = "".join(rng.choices(parts, k=rng.randint(1, 6)))
        if rng.random() < 0.6:
            location = f"http://{location}:{endpoint.port}/landed"
        # Two of every eight are plain, so that the test never runs on odd forms alone.
        if number % 8 == 0:
            location = rng.choice(["http://", "//", "https://"]) + rng.choice(elsewhere)
        elif number % 8 == 1:
            location = f"http://[::1]:{endpoint.port}/landed/{number}"
        endpoint.seen.clear()
        endpoint.route = lambda path, to=location: (302, to) if path == "/search" else None
        shown = f"seed {seed}, Location {location!r}"
        try:
            assert search(http, "q") == [], shown
            followed += 1
        except PerplexityError as error:
            refused += 1
            assert KEY not in repr(error), shown
        assert (other.connections, set(lookups)) == (0, {"::1"}), shown
        assert endpoint.seen[0][1] == "/search", shown
        asked += 1

    print(f"seed {seed}: {followed} followed, {refused} refused")
    # The plain ones alone are 50 that name the endpoint and 50 that name another server.
    assert asked == 400, f"seed {seed}"
    assert followed >= 50, f"seed {seed}"
    assert refused >= 50, f"seed {seed}"
