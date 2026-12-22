"""How ``search`` and ``embeddings`` read an answer.

The rows are the same file the TypeScript package runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from prism_perplexity import HttpRequest, HttpResponse, PerplexityError, embeddings, search

ROWS: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent / "fixtures" / "response-rows.json").read_text(encoding="utf-8")
)


def outcome(row: dict[str, Any]) -> dict[str, Any]:
    try:
        # The raw answer, so that this language decodes it itself.
        decoded = json.loads(row["body"])
    except ValueError:
        decoded = None  # not JSON: a transport reports None

    def http(_: HttpRequest) -> HttpResponse:
        return HttpResponse(row["status"], decoded)

    try:
        if row["call"] == "search":
            return {"results": search(http, "q")}
        return {"embeddings": embeddings(http, "m", row["inputs"]).embeddings}
    except PerplexityError as error:
        return {
            "error": {
                "code": error.code,
                "message": str(error),
                "providerType": error.provider_type,
                "status": error.status,
            }
        }


@pytest.mark.parametrize("row", ROWS, ids=[row["name"] for row in ROWS])
def test_the_shared_response_rows(row: dict[str, Any]) -> None:
    assert outcome(row) == row["expect"]


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity"])
@pytest.mark.parametrize("place", ["index", "vector"])
def test_words_python_reads_as_numbers_are_not_numbers(place: str, number: str) -> None:
    # json.loads accepts these; JSON does not have them.
    index, value = (number, "1") if place == "index" else ("0", number)
    decoded = json.loads(f'{{"data": [{{"index": {index}, "embedding": [{value}]}}]}}')

    with pytest.raises(PerplexityError) as caught:
        embeddings(lambda _: HttpResponse(200, decoded), "m", ["a"])

    assert caught.value.code == "invalid_response"
    assert caught.value.status == 200


@pytest.mark.parametrize("change", ["one more", "none left"])
@pytest.mark.parametrize("whose", ["the application's", "the request's"])
def test_an_answer_is_checked_against_the_inputs_that_were_sent(whose: str, change: str) -> None:
    inputs = ["a"]
    sent: list[list[str]] = []

    def http(request: HttpRequest) -> HttpResponse:
        assert request.body is not None
        sent.append(list(request.body["inputs"]))
        # The list changes while the request is on its way.
        changed = inputs if whose == "the application's" else request.body["inputs"]
        if change == "one more":
            changed.append("b")
        else:
            changed.clear()
        return HttpResponse(200, {"data": [{"index": 0, "embedding": [1, 2]}]})

    assert embeddings(http, "m", inputs).embeddings == [[1, 2]]
    assert sent == [["a"]]
