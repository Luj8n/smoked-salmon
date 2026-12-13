from types import SimpleNamespace

import anyio
import pytest
from helpers.album_files import write_flac

from salmon.tagger.pre_data import construct_rls_data, create_track_list, parse_artists
from salmon.tagger.tagfile import TagFile


@pytest.mark.parametrize("numbers", [("1", "1"), (None, "1"), ("2", None), ("01", "1"), ("１", "1")])
def test_colliding_track_numbers_never_drop_a_local_file(numbers):
    tags = {
        f"{index}.flac": SimpleNamespace(
            artist=["Artist"],
            title=f"Song {index}",
            tracknumber=number,
            discnumber="1",
            tracktotal=None,
            disctotal=None,
            replay_gain=None,
            peak=None,
            isrc=f"ISRC{index}",
        )
        for index, number in enumerate(numbers)
    }

    tracks = create_track_list(tags, False)["1"]

    assert {t["title"] for t in tracks.values()} == {"Song 0", "Song 1"}
    assert len({int(n) for n in tracks}) == 2
    if all(numbers):
        assert all(not t["numbered"] for t in tracks.values())
    else:
        tagged_index = next(i for i, n in enumerate(numbers) if n)
        tagged = next(t for t in tracks.values() if t["title"] == f"Song {tagged_index}")
        assert tagged["numbered"] is True
        assert tagged["track#"] == numbers[tagged_index]


def test_feat_keeps_the_disambiguation_bracket_balanced() -> None:
    # Tag of Discogs release 2520452, track 4-11
    assert parse_artists("Shawfire feat. Ultra (27) & Tullisa") == [
        ("Ultra", "guest"),
        ("Tullisa", "guest"),
        ("Shawfire", "main"),
    ]


def test_numbered_suffix_is_stripped_from_main_artists() -> None:
    assert parse_artists("Selena (5) & Other (12)") == [("Selena", "main"), ("Other", "main")]


def test_numbered_suffix_is_stripped_inside_a_joined_credit() -> None:
    # Tag of Discogs release 2520452, track 1-16: " vs. " does not split artists
    assert parse_artists("Selena (5) vs. X-Men") == [("Selena vs. X-Men", "main")]


def test_numbered_suffix_is_stripped_from_guest_in_brackets() -> None:
    assert parse_artists("Lead (feat. Guest (3))") == [("Guest", "guest"), ("Lead", "main")]


def test_bracketed_feat_forms_still_work() -> None:
    assert parse_artists("Artist (feat. Guest)") == [("Guest", "guest"), ("Artist", "main")]
    assert parse_artists("Artist [ft. Guest]") == [("Guest", "guest"), ("Artist", "main")]
    assert parse_artists("Artist (feat. One & Two) & Other") == [
        ("One", "guest"),
        ("Two", "guest"),
        ("Artist", "main"),
        ("Other", "main"),
    ]


def test_plain_feat_form_still_works() -> None:
    assert parse_artists("Artist feat. One & Two") == [("One", "guest"), ("Two", "guest"), ("Artist", "main")]


def test_non_numeric_bracket_is_kept() -> None:
    assert parse_artists("Artist (UK)") == [("Artist (UK)", "main")]
    assert parse_artists("Artist (UK) feat. Guest (US)") == [("Guest (US)", "guest"), ("Artist (UK)", "main")]


def test_list_of_artists_is_parsed_per_item() -> None:
    assert parse_artists(["Selena (5)", "X-Men"]) == [("Selena", "main"), ("X-Men", "main")]


@pytest.mark.parametrize(
    "tag",
    [
        "Dree Low (remixed by Owen)",
        "Dree Low remixed by Owen",
        "Dree Low (remixed Owen)",
        "Dree Low (remix Owen)",
        "Dree Low (Remixed By Owen)",
        "Dree Low (Remixed by Owen)",
        "Dree Low (remixed By Owen)",
        "Dree Low (remix by Owen)",
        "Dree Low (Remix by Owen)",
    ],
)
def test_a_remix_credit_names_the_remixer(tag) -> None:
    assert parse_artists(tag) == [("Owen", "remixer"), ("Dree Low", "main")]


def test_a_name_with_remix_in_it_stays_one_artist() -> None:
    assert parse_artists("The Remix Project") == [("The Remix Project", "main")]


@pytest.mark.parametrize(("label", "expected"), [("  Acrophase Records ", "Acrophase Records"), (" \t", None)])
def test_file_labels_are_trimmed_before_search_without_changing_the_file(tmp_path, label, expected):
    path = write_flac(tmp_path / "01.flac", label=label, artist="okaywill", title="All My Love", tracknumber="1")
    tags = {path.name: TagFile(str(path))}
    audio = {path.name: {"precision": 16, "duration": 120}}

    metadata = anyio.run(construct_rls_data, tags, audio, "WEB", None)

    assert metadata["label"] == expected
    assert TagFile(str(path)).label == label
