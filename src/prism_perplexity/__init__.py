"""Perplexity's search, embeddings and Agent API -- the parts Prism core does not carry."""

from __future__ import annotations

import json as _json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

__all__ = [
    "AgentClient",
    "AgentError",
    "AgentResponse",
    "AgentStatus",
    "EmbeddingsResponse",
    "ErrorCode",
    "HttpRequest",
    "HttpResponse",
    "PerplexityError",
    "embeddings",
    "search",
    "urllib_transport",
]


class ErrorCode(str, Enum):
    """The stable identity of a failure.

    The reference throws Prism's ``PrismException`` with an English message and
    a provider-supplied error type. A class name does not survive a port and a
    sentence is not a contract, so the code is what a consumer branches on --
    the same decision as ``prism-ai`` and ``prism-ai-harness``.
    """

    #: The endpoint did not return a JSON object at all.
    UNREADABLE_RESPONSE = "unreadable_response"
    #: The endpoint returned JSON that carried an error, or a redirect that was
    #: not followed.
    PROVIDER_ERROR = "provider_error"
    #: The response is missing something this client requires to proceed.
    INVALID_RESPONSE = "invalid_response"
    #: A background run did not finish before the attempts ran out.
    AGENT_WAIT_TIMED_OUT = "agent_wait_timed_out"
    #: An argument this client refuses to send.
    INVALID_ARGUMENT = "invalid_argument"
    #: The API key holds a character a request header cannot carry, or only white space.
    INVALID_REQUEST_HEADER = "invalid_request_header"


class PerplexityError(Exception):
    def __init__(
        self,
        code: ErrorCode | str,
        message: str,
        provider_type: str | None = None,
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code: str = code.value if isinstance(code, ErrorCode) else code
        self.message = message
        #: The provider's own error type, when it gave one.
        self.provider_type = provider_type
        self.status = status

    def __repr__(self) -> str:
        return f"PerplexityError(code={self.code!r}, message={self.message!r})"


def _as_dict(value: Any) -> dict[str, Any]:
    """A dict, or an empty one. mypy does not narrow the inline conditional
    form, and the inline form is also where a `None` slips through unnoticed.
    """
    return value if isinstance(value, dict) else {}


def _as_str(value: Any, fallback: str) -> str:
    return value if isinstance(value, str) else fallback


def _as_optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


# -- transport ---------------------------------------------------------------


@dataclass(frozen=True)
class HttpRequest:
    method: str
    #: Relative to the base url the transport was built with.
    path: str
    body: dict[str, Any] | None = None


@dataclass(frozen=True)
class HttpResponse:
    status: int
    #: The decoded body, or None when it was not JSON or nested too deeply to read.
    json: Any = None


#: How this package reaches Perplexity.
#:
#: AN INTERFACE, not a dependency. The reference takes Laravel's
#: ``PendingRequest`` because it is already there; here the seam keeps the
#: package at zero dependencies and lets a consumer bring their own client,
#: retry policy and way of holding an API key. It is also what makes every test
#: run without a network.
HttpClient = Callable[[HttpRequest], HttpResponse]


_DEFAULT_PORTS = {"http": 80, "https": 443}

#: A bracketed host with nothing around it but a port. Some Python versions this
#: package supports ignore text on either side of the brackets in ``urlsplit``
#: and name only what is inside them, while the connection uses all of it.
_BRACKETED = re.compile(r"\[[^\[\]]*\](:[0-9]*)?")


def _origin(url: str) -> tuple[str, str, int | None] | None:
    """Scheme, host and effective port; ``None`` for a url that has none."""
    try:
        parts = urllib.parse.urlsplit(url)
        scheme = parts.scheme.lower()
        port = parts.port if parts.port is not None else _DEFAULT_PORTS.get(scheme)
    except ValueError:
        return None
    if not parts.hostname:
        return None
    authority = parts.netloc.rpartition("@")[2]
    if ("[" in authority or "]" in authority) and not _BRACKETED.fullmatch(authority):
        return None
    return scheme, parts.hostname, port


class _SameOriginRedirect(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only while it stays on the request's own origin.

    urllib re-sends every header a request was built with to wherever
    ``Location`` points, ``Authorization`` included. Rather than strip a list of
    header names, a redirect to another scheme, host or port is not followed at
    all: the redirect itself comes back as the response. Each hop is compared
    with the one before it, so a chain never leaves the origin it started on.

    A ``Location`` carrying a user name or password is not followed either: it
    is the server choosing as whom to connect, and urllib would read it as part
    of the host name.

    A 307 or 308 is followed only on a GET, also on Python 3.10, which has no
    handler for a 308. On a POST it is not followed, so the body is never sent
    a second time. Any other redirect is rewritten as urllib does (a 303,
    or a 301/302 on a POST, becomes a GET without a body).

    At most ``max_hops`` redirects are followed per call. urllib's own limits
    count DISTINCT urls (``max_redirections``) and repeats of one url
    (``max_repeats``), so a chain cycling through a few urls would otherwise be
    followed up to four times per url. The count travels on the request chain
    itself, so calls sharing one opener, sequentially or from other threads,
    never share a budget.
    """

    max_hops = 10

    def http_error_302(self, req: Any, fp: Any, code: int, msg: str, headers: Any) -> Any:
        location = headers.get("location") or headers.get("uri") or ""
        try:
            urllib.parse.urlsplit(urllib.parse.urljoin(req.full_url, location))
        except ValueError:
            return None  # not a url, so there is nothing to follow
        try:
            return super().http_error_302(req, fp, code, msg, headers)
        except ValueError:
            return None  # urllib's own rewrite of the Location is not a url either

    # The other statuses are aliases in urllib too; Python 3.10 has none for 308.
    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Any:
        hops = getattr(req, "_prism_redirect_hops", 0)
        if not isinstance(hops, int) or hops >= self.max_hops:
            return None
        current = _origin(req.full_url)
        if current is None or _origin(newurl) != current:
            return None
        if "@" in urllib.parse.urlsplit(newurl).netloc:
            return None
        new: Any
        if code in (307, 308):
            if req.get_method() != "GET":
                return None
            new = urllib.request.Request(
                newurl,
                data=req.data,
                headers=dict(req.headers),
                origin_req_host=req.origin_req_host,
                unverifiable=True,
                method=req.get_method(),
            )
        else:
            new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            new._prism_redirect_hops = hops + 1
        return new


def _key_for_header(api_key: str) -> str:
    """The key as its request header carries it, without white space at its ends.

    Checked before the request is built: the HTTP stack's own refusal quotes
    the value. The error names the setting only.
    """
    key = f"{api_key}".strip(" \t\r\n")
    if api_key and not key:
        raise PerplexityError(
            ErrorCode.INVALID_REQUEST_HEADER,
            "The Perplexity API key is empty after white space was cut. The request was not sent.",
        )
    # Past U+00FF there is no byte for it in a header.
    if any((char < " " and char != "\t") or char == "\x7f" or char > "\xff" for char in key):
        raise PerplexityError(
            ErrorCode.INVALID_REQUEST_HEADER,
            "The Perplexity API key contains a character that can't be sent in a request "
            "header. The request was not sent.",
        )
    return key


def urllib_transport(
    api_key: str, base_url: str = "https://api.perplexity.ai", timeout: float = 30.0
) -> HttpClient:
    """A transport over the standard library, for a caller who does not want to write one.

    A redirect is followed only while scheme, host and port stay the same, and
    only to a ``Location`` with no user name or password. Any other redirect is
    not followed, and the call raises ``provider_error`` with the redirect's
    status. A 307 or 308 is followed only on a GET; on a POST it is refused the
    same way. At most ten redirects are followed per call; the eleventh is
    refused the same way.

    Spaces, tabs and line breaks at the ends of ``api_key`` are cut. A key with
    an ASCII control character other than a tab, with a character outside Latin-1,
    or with nothing but white space raises ``invalid_request_header`` when a request is made, and
    nothing is sent.
    """
    root = base_url.rstrip("/")

    def send(request: HttpRequest) -> HttpResponse:
        data = None if request.body is None else _json.dumps(request.body).encode("utf-8")
        req = urllib.request.Request(
            f"{root}{request.path}",
            data=data,
            method=request.method,
            headers={
                "Authorization": f"Bearer {_key_for_header(api_key)}",
                "Content-Type": "application/json",
            },
        )

        # Built per call, because it reads the proxy settings of the environment
        # once, and an application may set them after it made the transport.
        opener = urllib.request.build_opener(_SameOriginRedirect())

        try:
            with opener.open(req, timeout=timeout) as response:
                status = int(response.status)
                raw = response.read()
        except urllib.error.HTTPError as error:  # an error body is still a body
            status = int(error.code)
            raw = error.read()

        # A redirect that reaches here was not followed. Its body is not an
        # answer to the request, so it is never handed to the caller as one.
        if 300 <= status < 400:
            raise PerplexityError(
                ErrorCode.PROVIDER_ERROR,
                "The endpoint answered with a redirect that was not followed.",
                status=status,
            )

        # A body that is not JSON, or is nested too deeply to read, is reported
        # as None rather than raised here, so the caller can raise
        # `unreadable_response` WITH the status attached -- far more use than a
        # parse error with no context.
        try:
            return HttpResponse(status=status, json=_json.loads(raw))
        except (ValueError, RecursionError):
            return HttpResponse(status=status, json=None)

    return send


# -- search ------------------------------------------------------------------


def search(
    http: HttpClient, query: str | Sequence[str], options: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Perplexity's Search API -- web results, NO MODEL.

    Returns the sources a grounded answer would have been built from, without
    paying for the answer. Useful when the application wants to do its own
    synthesis, or to show a user where information came from before spending
    tokens summarising it.

    Results come back as plain dicts rather than wrapped in a value type,
    matching the reference and for its reason: Perplexity documents this
    payload as open-ended, and a wrapper naming only today's fields would
    quietly drop tomorrow's.
    """
    body = _compact(
        {**(options or {}), "query": list(query) if not isinstance(query, str) else query}
    )
    data, _ = _read_json(
        http,
        HttpRequest("POST", "/search", body),
        "The search endpoint did not return a JSON object.",
        "search_error",
    )

    results = data.get("results")

    # No results is a legitimate answer to a search, not a failure -- the same
    # rule the Agent API sets for a completed run with no sources.
    return [row for row in results if isinstance(row, dict)] if isinstance(results, list) else []


# -- embeddings --------------------------------------------------------------


@dataclass(frozen=True)
class EmbeddingsResponse:
    embeddings: list[list[float]]
    usage: dict[str, Any] = field(default_factory=dict)
    model: str | None = None


def embeddings(
    http: HttpClient,
    model: str,
    inputs: Sequence[str],
    contextualized: bool = False,
    document_context: str | None = None,
) -> EmbeddingsResponse:
    """Two endpoints, and the difference matters.

    ``/embeddings`` treats each input independently. ``/contextualized-embeddings``
    treats the inputs as chunks of ONE document and embeds each in light of the
    others, which is what you want when a document has been split for retrieval
    and you do not want every chunk to read as though it arrived without
    context.

    Prism's embeddings abstraction is text-in, vector-out and has no concept of
    "these belong together", so the second is reached deliberately rather than
    pretended to be the same call.
    """
    # Taken before the request, so that the answer is checked against what was
    # sent even if the caller, or a client, changes its list meanwhile.
    sent = list(inputs)
    count = len(sent)
    data, status = _read_json(
        http,
        HttpRequest(
            "POST",
            "/contextualized-embeddings" if contextualized else "/embeddings",
            _compact(
                {
                    "model": model,
                    "inputs": sent,
                    "document_context": document_context,
                }
            ),
        ),
        "The embeddings endpoint did not return a JSON object.",
        "embeddings_error",
    )

    return EmbeddingsResponse(
        embeddings=_vectors_by_index(data.get("data"), count, status),
        usage=_as_dict(data.get("usage")),
        model=_as_optional_str(data.get("model")),
    )


def _vectors_by_index(data: Any, count: int, status: int) -> list[list[float]]:
    """One vector per input, in input order.

    Matched by each result's own ``index``, never by arrival: a vector given to
    the wrong input looks like any other vector, so nothing later would notice.
    """

    def refuse(message: str) -> PerplexityError:
        return PerplexityError(ErrorCode.INVALID_RESPONSE, message, status=status)

    if not isinstance(data, list) or len(data) != count:
        raise refuse("The embeddings response does not hold exactly one result for each input.")

    by_index: dict[int, Any] = {}
    for row in data:
        index: Any = _as_dict(row).get("index")
        whole = _is_number(index) and index == int(index)
        if not whole or not 0 <= index < count or index in by_index:
            raise refuse(
                "The embeddings response does not number its results from 0, "
                "each number exactly once."
            )
        by_index[int(index)] = row.get("embedding")

    vectors = [by_index[index] for index in range(count)]
    for vector in vectors:
        if not isinstance(vector, list) or not all(_is_number(value) for value in vector):
            raise refuse(
                "The embeddings response holds a vector that is not a list of numbers. "
                "Encoded vectors are not supported."
            )
    if any(not vector or len(vector) != len(vectors[0]) for vector in vectors):
        raise refuse(
            "The embeddings response holds an empty vector, or vectors of different lengths."
        )
    return vectors


def _is_number(value: Any) -> bool:
    """A number a float can hold; ``True`` is an ``int`` in Python and is none here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an int beyond any float
        return False


# -- the Agent API -----------------------------------------------------------


class AgentStatus(str, Enum):
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    INCOMPLETE = "incomplete"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"

    def is_terminal(self) -> bool:
        return self in _TERMINAL


_TERMINAL = frozenset(
    {AgentStatus.COMPLETED, AgentStatus.FAILED, AgentStatus.INCOMPLETE, AgentStatus.CANCELLED}
)


@dataclass(frozen=True)
class AgentError:
    message: str
    code: str | None = None
    type: str | None = None


@dataclass(frozen=True)
class AgentResponse:
    id: str
    status: AgentStatus
    model: str | None
    output: list[dict[str, Any]]
    annotations: list[dict[str, Any]]
    usage: dict[str, Any]
    error: AgentError | None
    created_at: int | None
    raw: dict[str, Any]

    def is_terminal(self) -> bool:
        return self.status.is_terminal()

    def is_successful(self) -> bool:
        return self.status is AgentStatus.COMPLETED

    def incomplete_reason(self) -> str | None:
        """Why the run stopped early, such as max_output_tokens; None when not provided."""
        return _as_optional_str(_as_dict(self.raw.get("incomplete_details")).get("reason"))

    def text(self) -> str:
        """Every text part of the output, joined."""
        parts: list[str] = []

        for item in self.output:
            for part in _as_list(item.get("content")):
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    parts.append(part["text"])

        return "\n".join(parts)


Sleeper = Callable[[float], None]


class AgentClient:
    """The long-running Agent API: start a run, poll it, cancel it.

    ``background: True`` by default, matching the reference -- a research run
    can take minutes, and a request held open that long is one a proxy will cut.
    """

    def __init__(self, http: HttpClient, sleeper: Sleeper | None = None) -> None:
        self._http = http
        #: Injected so `wait()` is testable without real time passing.
        self._sleep = sleeper if sleeper is not None else time.sleep

    def create(
        self, input: str | Sequence[dict[str, Any]], options: dict[str, Any] | None = None
    ) -> AgentResponse:
        body = dict(options or {})
        body["input"] = input if isinstance(input, str) else list(input)
        body.setdefault("background", True)

        return self._map(HttpRequest("POST", "/v1/agent", body))

    def retrieve(self, run_id: str) -> AgentResponse:
        return self._map(HttpRequest("GET", f"/v1/agent/{urllib.parse.quote(run_id, safe='')}"))

    def cancel(self, run_id: str) -> AgentResponse:
        return self._map(
            HttpRequest("POST", f"/v1/agent/{urllib.parse.quote(run_id, safe='')}/cancel"),
            cancellation_id=run_id,
        )

    def wait(
        self, run_id: str, max_attempts: int = 300, interval_seconds: float = 1.0
    ) -> AgentResponse:
        """Poll until the run reaches a terminal state.

        RAISES on timeout rather than returning the last non-terminal response:
        a caller handed back a ``queued`` would have to check the status again
        to know the wait failed, and the ones who forget treat an unfinished run
        as an empty answer.

        THE CEILING IS FIVE MINUTES BECAUSE ONE MINUTE FIRES ON THE NORMAL CASE.
        It was 60 attempts, and the reference package measured a *routine*
        deep-research call at 57-59 seconds (particle-academy/prism-perplexity#2)
        -- so a caller following this package's own README example, which takes
        the default, was within two seconds of AGENT_WAIT_TIMED_OUT on a call
        that was working perfectly. The endpoint's entire purpose is to run for
        minutes; a default that assumes otherwise reports a failure that did not
        happen, which is worse than waiting.

        Still a default rather than a fixed value: a caller who wants to give up
        sooner passes a smaller ``max_attempts``, and one polling a slower model
        passes a larger one.
        """
        if max_attempts < 1 or interval_seconds < 0:
            raise PerplexityError(
                ErrorCode.INVALID_ARGUMENT,
                "max_attempts must be at least 1 and interval_seconds cannot be negative.",
            )

        for attempt in range(1, max_attempts + 1):
            response = self.retrieve(run_id)

            if response.is_terminal():
                return response

            # No sleep after the LAST attempt: waiting out an interval only to
            # raise makes every timeout one interval slower than it needs to be.
            if attempt < max_attempts:
                self._sleep(interval_seconds)

        raise PerplexityError(
            ErrorCode.AGENT_WAIT_TIMED_OUT,
            f"The Perplexity agent run [{run_id}] did not finish within {max_attempts} attempt(s).",
        )

    def _map(self, request: HttpRequest, *, cancellation_id: str | None = None) -> AgentResponse:
        response = self._http(request)
        data = response.json

        if not isinstance(data, dict):
            raise PerplexityError(
                ErrorCode.UNREADABLE_RESPONSE,
                "The Agent API did not return a JSON object.",
                status=response.status,
            )

        # A transport of the application's own may leave the status out; that is an error too.
        # An `error` in an answer with a 2xx status is not: a failed run carries one.
        if not (isinstance(response.status, int) and 200 <= response.status < 300):
            failure = _as_dict(data.get("error"))
            raise PerplexityError(
                ErrorCode.PROVIDER_ERROR,
                _as_str(failure.get("message"), "Unknown Agent API error."),
                _as_str(failure.get("type"), "agent_request_error"),
                response.status,
            )

        # Cancel is an acknowledgement, not a full snapshot. Only an absent
        # response_id permits the legacy id fallback; malformed values still fail.
        run_id = (
            data.get("response_id")
            if cancellation_id is not None and "response_id" in data
            else data.get("id")
        )
        status: AgentStatus | None
        try:
            status = AgentStatus(data.get("status"))
        except ValueError:
            status = None

        if not isinstance(run_id, str) or not run_id or status is None:
            raise PerplexityError(
                ErrorCode.INVALID_RESPONSE,
                "The Agent API response is missing a recognized status or response id.",
                status=response.status,
            )

        if cancellation_id is not None and run_id != cancellation_id:
            raise PerplexityError(
                ErrorCode.INVALID_RESPONSE,
                "The cancellation acknowledgement identifies a different run. Cancellation state is uncertain. "
                "Use retrieve() with the requested ID to check its state.",
                status=response.status,
            )

        output = [item for item in _as_list(data.get("output")) if isinstance(item, dict)]
        annotations = [
            annotation
            for item in output
            for part in _as_list(item.get("content"))
            if isinstance(part, dict)
            for annotation in _as_list(part.get("annotations"))
            if isinstance(annotation, dict)
        ]

        raw_error = _as_dict(data.get("error"))
        error: AgentError | None = (
            AgentError(
                message=raw_error["message"],
                code=_as_optional_str(raw_error.get("code")),
                type=_as_optional_str(raw_error.get("type")),
            )
            if isinstance(raw_error.get("message"), str)
            else None
        )

        return AgentResponse(
            id=run_id,
            status=status,
            model=_as_optional_str(data.get("model")),
            output=output,
            annotations=annotations,
            usage=_as_dict(data.get("usage")),
            error=error,
            created_at=data.get("created_at") if isinstance(data.get("created_at"), int) else None,
            raw=data,
        )


# -- shared ------------------------------------------------------------------


def _read_json(
    http: HttpClient, request: HttpRequest, unreadable: str, fallback_type: str
) -> tuple[dict[str, Any], int]:
    response = http(request)
    data, status = response.json, response.status

    if not isinstance(data, dict):
        raise PerplexityError(ErrorCode.UNREADABLE_RESPONSE, unreadable, status=status)

    # A transport of the application's own may leave the status out; that is an error too.
    succeeded = isinstance(status, int) and 200 <= status < 300

    if not succeeded or data.get("error") is not None:
        error = _as_dict(data.get("error"))
        raise PerplexityError(
            ErrorCode.PROVIDER_ERROR,
            _as_str(error.get("message"), "Unknown error"),
            _as_str(error.get("type"), fallback_type),
            status,
        )

    return data, status


def _compact(body: dict[str, Any]) -> dict[str, Any]:
    """Drop None and empty-list values.

    Matches the reference's ``array_filter``, and for a real reason: Perplexity
    rejects some fields sent as null that it accepts as absent, so an "unset"
    option must not travel as an explicit null.
    """
    return {key: value for key, value in body.items() if value is not None and value != []}
