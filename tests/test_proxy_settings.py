"""The default transport uses the proxy settings of the environment.

The proxy is a loopback server. Assertions read what it, and the endpoint,
received.
"""

from __future__ import annotations

import urllib.error
from collections.abc import Iterator

import pytest
from test_transport_redirects import KEY, Server, loopback_only

from prism_perplexity import search, urllib_transport

__all__ = ["loopback_only"]


@pytest.fixture
def proxy(monkeypatch: pytest.MonkeyPatch) -> Iterator[Server]:
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    server = Server("127.0.0.1")
    server.landed = {"results": []}
    yield server
    server.close()


@pytest.mark.parametrize("when", ["before the transport", "after the transport"])
def test_http_proxy_is_used(when: str, proxy: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    if when == "before the transport":
        monkeypatch.setenv("HTTP_PROXY", proxy.url)
    http = urllib_transport(KEY, base_url="http://endpoint.test", timeout=5.0)
    monkeypatch.setenv("HTTP_PROXY", proxy.url)

    assert search(http, "q") == []
    assert [path for _, path, _, _ in proxy.seen] == ["http://endpoint.test/search"]


@pytest.mark.parametrize("when", ["before the transport", "after the transport"])
def test_https_proxy_is_asked_for_a_tunnel_and_gets_no_key(
    when: str, proxy: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    if when == "before the transport":
        monkeypatch.setenv("HTTPS_PROXY", proxy.url)
    http = urllib_transport(KEY, base_url="https://endpoint.test", timeout=5.0)
    monkeypatch.setenv("HTTPS_PROXY", proxy.url)

    with pytest.raises(urllib.error.URLError):  # this proxy opens no tunnel
        search(http, "q")

    assert proxy.connections == 1
    assert proxy.seen == []


def test_no_proxy_goes_to_the_endpoint(proxy: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    endpoint = Server("127.0.0.1")
    endpoint.landed = {"results": []}
    monkeypatch.setenv("HTTP_PROXY", proxy.url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")

    try:
        assert search(urllib_transport(KEY, base_url=endpoint.url, timeout=5.0), "q") == []
    finally:
        endpoint.close()

    assert len(endpoint.seen) == 1
    assert proxy.connections == 0


def test_a_redirect_through_a_proxy_stays_on_the_endpoint(
    proxy: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HTTP_PROXY", proxy.url)
    proxy.redirect = (302, "http://other.test/landed")

    with pytest.raises(Exception, match="redirect that was not followed"):
        search(urllib_transport(KEY, base_url="http://endpoint.test", timeout=5.0), "q")

    assert [path for _, path, _, _ in proxy.seen] == ["http://endpoint.test/search"]
