"""An in-run conversion of a hybrid album, reused on a second tracker."""

import shutil
import subprocess
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import anyio
import pytest
from mutagen.flac import FLAC, Picture

from salmon import cfg
from salmon.converter.conversions import conversion_of
from salmon.tagger.audio_info import gather_audio_info
from salmon.uploader import conversion_choice, conversion_upload, tracker_run


@pytest.mark.skipif(shutil.which("sox") is None, reason="exercises the actual SoX conversion")
def test_two_trackers_get_the_complete_deluxe_downconversion(monkeypatch, tmp_path):
    album = tmp_path / "Fixture (2024) [WEB 24bit FLAC]"
    album.mkdir()
    for name, bits, rate in [("01.flac", 16, 44100), ("02.flac", 24, 96000)]:
        file = album / name
        subprocess.run(["sox", "-n", "-r", str(rate), "-b", str(bits), str(file), "trim", "0", "0.1"], check=True)
        audio = FLAC(file)
        audio["artists"] = ["Fixture Band", "Fixture Guest"]
        image = Picture()
        image.type, image.mime, image.data = 3, "image/jpeg", b"fixture art"
        audio.add_picture(image)
        audio.save()
    track_data = gather_audio_info(str(album))
    edition = {
        "encoding": "24bit Lossless",
        "format": "FLAC",
        "scene": False,
        "year": "2024",
        "edition_title": "Deluxe",
    }
    options = conversion_choice.get_downconversion_options(edition, track_data)
    tasks = conversion_choice.wanted_conversions(options, conversions=("16bit",))
    assert [t["name"] for t in tasks] == ["16bit 44.1 / 48.0 kHz"]
    descriptions = []

    async def upload(site, folder, group, metadata, _cover, tracks, hybrid, *args, override_description, **kwargs):
        assert metadata == {**edition, "encoding": "Lossless"}
        assert group == site.group and hybrid
        assert {f: (t["precision"], t["sample rate"]) for f, t in tracks.items()} == {
            "01.flac": (16, 44100),
            "02.flac": (16, 48000),
        }
        out = Path(folder)
        assert (album / "01.flac").read_bytes() == (out / "01.flac").read_bytes()
        converted = FLAC(out / "02.flac")
        assert (
            converted["artists"] == ["Fixture Band", "Fixture Guest"] and converted.pictures[0].data == b"fixture art"
        )
        descriptions.append(override_description)
        return 1, group, "", None, "https://example.test/uploaded"

    async def check_folder(*args, **kwargs):
        pass

    monkeypatch.setattr(cfg.directory, "download_directory", str(tmp_path))
    monkeypatch.setattr(conversion_upload, "upload_and_report", upload)
    monkeypatch.setattr(conversion_upload, "check_folder_structure", check_folder)
    for group in [12, 34]:
        url = f"https://tracker-{group}.test/torrents.php?torrentid={group + 1}"
        anyio.run(
            partial(
                conversion_upload.execute_downconversion_tasks,
                tasks,
                str(album),
                Mock(group=group),
                group,
                edition,
                None,
                track_data,
                True,
                False,
                None,
                None,
                None,
                None,
                None,
                Mock(),
                "WEB",
                url,
                max_path_length=180,
            )
        )
        description = descriptions[-1]
        assert f"[b]Source:[/b] {url}" in description
        assert "Encode Specifics: 16 bit 44.1 / 48.0 kHz" in description
        assert description.count("sox input.flac") == 1 and "rate -v -L 48000 dither" in description
        assert "1 track was copied unchanged at 16 bit / 44.1 kHz." in description
    assert len(descriptions) == 2
    record = conversion_of(str(tmp_path / "Fixture (2024) [WEB FLAC]"))
    for group, description in zip([12, 34], descriptions, strict=True):
        url = f"https://tracker-{group}.test/torrents.php?torrentid={group + 1}"
        later_note = tracker_run.converted_from_note(record, url)
        assert later_note == description.split("\n", 1)[1].split("[hr]", 1)[0]
