from typing import TYPE_CHECKING, cast

import anyio
import asyncclick as click
import pytest

from salmon.common.strings import numeric_id
from salmon.trackers import validate_request
from salmon.uploader import request_checker
from salmon.uploader.request_checker import _prompt_for_request_id, print_request_results

if TYPE_CHECKING:
    from salmon.trackers.base import BaseGazelleApi


class FakeSite:
    site_string = "RED"
    base_url = "https://tracker.test"

    def request_url(self, request_id: int) -> str:
        return f"{self.base_url}/requests.php?action=view&id={request_id}"


SITE = cast("BaseGazelleApi", cast("object", FakeSite()))


@pytest.mark.parametrize(
    ("given", "expected"), [(" 1234 ", "1234"), ("https://tracker.test/requests.php?action=view&id=99", "99")]
)
def test_a_request_is_an_id_or_this_trackers_request_url(given: str, expected: str) -> None:
    request_id = validate_request(SITE, given)
    assert request_id == expected


@pytest.mark.parametrize(
    "given",
    [
        "not-a-request",
        "https://other.test/requests.php?action=view&id=99",
        "https://tracker.test/requests.php?action=view",
        "4²",
    ],
    ids=["text", "another-tracker", "no-id", "not-ascii"],
)
def test_anything_else_is_refused(given: str) -> None:
    with pytest.raises(click.BadParameter, match="requires a request"):
        validate_request(SITE, given)


def test_another_scripts_digit_is_refused_as_before() -> None:
    with pytest.raises(click.BadParameter, match="requires a request"):
        validate_request(SITE, "٣")


def _request(request_id: int, **fields) -> dict:
    return {
        "requestId": request_id,
        "artists": [[{"name": "Artist"}]],
        "title": "Title",
        "year": 2020,
        "releaseType": "Album",
        "bitrateList": ["Lossless"],
        "formatList": ["FLAC"],
        "mediaList": ["WEB"],
        **fields,
    }


@pytest.mark.parametrize(
    ("queries", "match", "extra"),
    [
        (["aphelion one: a gathering of slow beats & experimental soundscapes"], "aphelion one", ["aphelion one"]),
        (["aphelion one (a gathering of slow beats)"], "aphelion one", ["aphelion one"]),
        (["artist album: part one", "guest album: part one"], None, ["artist album"]),
        (["artist album: part one"], "artist album: part one", []),
        (["artist album: part one", "artist album"], None, []),
        (["album: part one", "artist 12:34", "artist album", "...: part one"], None, []),
    ],
)
def test_request_subtitle_fallback(monkeypatch, capsys, queries, match, extra) -> None:
    calls = []

    async def api_call(action, params):
        assert action == "requests"
        calls.append(params["search"])
        row = _request(39317, categoryName="Music", title="Aphelion One (A Gathering Of Slow Beats)")
        return {"results": [row] if params["search"] == match else []}

    async def decline(*args, **kwargs):
        return "n"

    monkeypatch.setattr(SITE, "api_call", api_call, raising=False)
    monkeypatch.setattr(request_checker.interaction, "prompt", decline)
    original = queries.copy()
    assert anyio.run(request_checker.check_requests, SITE, queries) is None
    assert queries == original
    assert calls == original + extra
    output = capsys.readouterr().out
    assert " / ".join(calls) in output
    assert (SITE.request_url(39317) in output) == (match is not None)


def test_a_malformed_request_keeps_its_number_on_one_line(capsys) -> None:
    no_title = _request(2)
    del no_title["title"]

    print_request_results(SITE, [_request(1), no_title, _request(3, artists=[])], "s")

    out = capsys.readouterr().out
    assert " 01 >> " in out
    assert " 02 >> This request could not be read | https://tracker.test/requests.php?action=view&id=2\n" in out
    assert " 03 >> This request could not be read | https://tracker.test/requests.php?action=view&id=3\n" in out


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        ("https://tracker.test/requests.php?action=view", "That URL names no request"),
        ("maybe", "is not a request"),
        ("4²", "is not a request"),
    ],
    ids=["no-id", "text", "superscript"],
)
def test_an_answer_naming_no_request_says_so_and_asks_again(monkeypatch, capsys, answer: str, said: str) -> None:
    answers = [answer, "n"]

    async def fake_prompt(*_args, **_kwargs) -> str:
        return answers.pop(0)

    monkeypatch.setattr(request_checker.click, "prompt", fake_prompt)

    picked = anyio.run(_prompt_for_request_id, SITE, [])
    out = capsys.readouterr().out
    assert picked is None
    assert answers == []
    assert said in out


@pytest.mark.parametrize("request_id", ["", "abc", None])
def test_picking_a_request_whose_id_is_no_number_asks_again(monkeypatch, capsys, request_id) -> None:
    answers = ["1", "n"]

    async def fake_prompt(*_args, **_kwargs) -> str:
        return answers.pop(0)

    monkeypatch.setattr(request_checker.click, "prompt", fake_prompt)
    unreadable = _request(request_id)
    del unreadable["title"]

    print_request_results(SITE, [unreadable], "s")
    picked = anyio.run(_prompt_for_request_id, SITE, [unreadable])
    out = capsys.readouterr().out

    assert picked is None
    assert answers == []
    assert " 01 >> This request could not be read\n" in out
    assert "Result 1 has no request ID" in out


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("9" * 5000, None, id="5000 digits"),
        pytest.param(10**5000, None, id="a 5000 digit int"),
        (7, 7),
        ("07", 7),
        ("", None),
        ("abc", None),
        ("4²", None),
        (-5, None),
        (True, None),
        (None, None),
    ],
)
def test_numeric_id_takes_an_int_or_ascii_digits(value, expected) -> None:
    assert numeric_id(value) == expected


def test_numeric_id_refuses_another_scripts_digit_as_before() -> None:
    assert numeric_id("٣") is None
