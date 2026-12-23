# Prism Perplexity for Python

Perplexity's Search API and Agent API: the parts of Perplexity that Prism core
does not carry. The Python port of
[`particle-academy/prism-perplexity`](https://github.com/Particle-Academy/prism-perplexity).
It also has an `embeddings()` call, which does not yet support the answer form
Perplexity documents: see [Known limits](#known-limits).

Zero runtime dependencies. Python 3.10+.

```
pip install prism-ai-perplexity
```

```python
import os

from prism_perplexity import AgentClient, search, urllib_transport

http = urllib_transport(os.environ["PERPLEXITY_API_KEY"])

for result in search(http, "what changed in the MCP 2026-07-28 revision"):
    print(result["title"], result["url"])

agent = AgentClient(http)
run = agent.create("Summarise this week's changes to the OpenAI Responses API.")
done = agent.wait(run.id)

print(done.text())
```

`urllib_transport(api_key, base_url, timeout)` uses the standard library. Any
callable that takes an `HttpRequest` (`method`, `path`, `body`) and returns an
`HttpResponse` (`status`, `json`) works in its place, so tests need no network.

`urllib_transport()` follows a redirect only while scheme, host and port stay
the same, and never to a `Location` carrying a user name or password; any other
redirect raises `PerplexityError` with code `provider_error` and the redirect's
status. A same-origin redirect re-sends `Authorization`. A 307 or 308 is
followed only on a GET; on a POST it raises `provider_error` too. A 301, 302 or
303 on a POST is followed as a GET without a body, as `urllib` does, and the
answer you get is that GET's answer. At most ten redirects are followed per call, counted as
hops (a chain that cycles through the same urls counts every visit), and the
same url at most four times; the next redirect raises `provider_error` with its
status. A redirect from http to https on the same host is not followed either:
enter the https address.

`HTTP_PROXY`, `HTTPS_PROXY` and `NO_PROXY` apply. An opener set with
`urllib.request.install_opener()` does not: to use your own opener, for example
for a proxy or certificates of your own, pass your own transport. Your transport
also takes over the checks. It must not follow a redirect to another scheme, host
or port, because that can send your key there. The standard library's error for a
key it cannot send repeats the key.

```python
import json
import urllib.error
import urllib.request

from prism_perplexity import HttpRequest, HttpResponse, search


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """The standard library would send the API key on to wherever a redirect points."""

    def redirect_request(self, *args):
        return None


def own_transport(api_key, opener, base_url="https://api.perplexity.ai"):
    def send(request: HttpRequest) -> HttpResponse:
        sent = urllib.request.Request(
            base_url + request.path,
            data=None if request.body is None else json.dumps(request.body).encode(),
            method=request.method,
            headers={
                "Authorization": f"Bearer {api_key.strip()}",
                "Content-Type": "application/json",
            },
        )
        try:
            with opener.open(sent, timeout=30) as response:
                status, raw = response.status, response.read()
        except urllib.error.HTTPError as error:
            status, raw = error.code, error.read()
        try:
            return HttpResponse(status, json.loads(raw))
        except (ValueError, RecursionError):
            return HttpResponse(status)

    return send


http = own_transport(key, urllib.request.build_opener(NoRedirect(), your_handler))
```

Spaces, tabs and line breaks at the ends of the key are cut. A key with an ASCII
control character other than a tab, with a character outside Latin-1, or with nothing
but white space raises `PerplexityError` with code `invalid_request_header`: no request
is sent, and the error does not repeat the key. Passed on as they are: the provider's
own message and error type, and an error raised by your own transport. An empty key
is not refused: the request is sent without one.

## Search

`search(http, query, options)` returns web results with no model call: the
sources, without paying for an answer. `query` can be a string or a list of
strings. Results are plain dicts, because Perplexity documents the payload as
open-ended. A successful answer that holds no list of results also gives an empty
list, so you can't tell it from a search that found nothing.

## Embeddings

`embeddings(http, model, inputs, contextualized=False)` calls `/embeddings`,
which embeds each input on its own. With `contextualized=True` it calls
`/contextualized-embeddings`, which treats the inputs as chunks of one document
and embeds each with the others in view. Read [Known limits](#known-limits) first.

## Agent API

`AgentClient` starts a long-running run, polls it and cancels it.

- `create(input, options)` starts a run in the background by default, so no
  request is held open for minutes.
- `retrieve(run_id)` gets a snapshot; `cancel(run_id)` acknowledges a request.
  `cancelling` is neither terminal nor successful.
- `wait(run_id, max_attempts=300, interval_seconds=1.0)` polls until the run
  finishes, and raises `agent_wait_timed_out` if it does not. Five minutes,
  because the reference measured a *routine* deep-research call at 57-59
  seconds — a one-minute ceiling reports a failure that did not happen.
- `AgentResponse.text()` joins the text parts of the output.
  `is_successful()` is true only for a completed run.
- `incomplete_reason()` returns the string `incomplete_details.reason`, including
  an empty string, or `None` when absent or malformed.

A cancellation acknowledgement's `response_id` (or legacy `id`, only when
`response_id` is absent) must match the requested ID exactly. A malformed or
mismatched acknowledgement raises `invalid_response`; cancellation state is
uncertain, so call `retrieve(run_id)` to check it. The client does not retry
cancellation automatically. `create()` and `retrieve()` still use their own
`id` field, and `raw` retains the provider body.

## Errors

A failure this package detects is a `PerplexityError` with a stable `code`:
`unreadable_response`, `provider_error`, `invalid_response`,
`agent_wait_timed_out`, `invalid_argument`, `invalid_request_header`. Match on
the code, not the message. A JSON object with a status outside 200 to 299, or
from your own transport without a whole-number `status`, is always a failure:
`provider_error`, with that `status`. An answer that is not a JSON object, or is
nested too deeply to read, raises `unreadable_response`. With `urllib_transport()`,
a connection that fails raises the standard library's own exception, for example
`urllib.error.URLError` or `TimeoutError`.

## Known limits

**`embeddings()` does not support the answer form Perplexity documents.**
Perplexity documents each vector as base64 text. This package accepts only a list
of numbers, so such an answer raises `PerplexityError` with code
`invalid_response`. Perplexity also documents the request field as `input`; this
package sends `inputs`.

A successful answer must also hold exactly one result for each input, each result
its own `index`, counted from 0, and the vectors must all have the same length
and not be empty. Otherwise the call raises `invalid_response`. The vectors come
back in the order of your inputs.

## Parity

prism-parity's `perplexity-agent-response` corpus compares how Agent API
responses are read. This port and the TypeScript port agree on all forty-five
cases; the original seventeen rows are unchanged. The
PHP reference differs on most of them:

- an empty `usage` is a list in PHP and a dict here;
- a JSON array body is `invalid_response` in PHP and `unreadable_response` here;
- a numeric-string `created_at` becomes a number in PHP and `None` here;
- a refusal carries no machine-readable code in PHP.

Status handling, polling and citations agree in all three.

## License

MIT. See [LICENSE](LICENSE).
