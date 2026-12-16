"""Portable, offline CIFAR archive regression cases."""

import io
import tarfile
from pathlib import Path

import pytest

from src.data.cifar10 import BATCH_FILES, FOLDER, extract_batches


def make_archive(path: Path, prefix: str, files: tuple[str, ...]) -> Path:
    archive = path / "cifar.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in (*files, "readme.html", "../../outside"):
            member = tarfile.TarInfo(prefix + name)
            data = name.encode()
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    return archive


@pytest.mark.parametrize("prefix", [FOLDER + "/", "./" + FOLDER + "/", FOLDER + "\\"])
def test_extract_without_path_lookup(tmp_path, monkeypatch, prefix):
    archive = make_archive(tmp_path, prefix, tuple(reversed(BATCH_FILES)))

    def missing_lookup(self, name):
        raise KeyError(name)

    monkeypatch.setattr(tarfile.TarFile, "getmember", missing_lookup)
    folder = extract_batches(archive, tmp_path)
    assert sorted(p.name for p in folder.iterdir()) == sorted(BATCH_FILES)
    for name in BATCH_FILES:
        assert (folder / name).read_bytes() == name.encode()
    assert not (tmp_path / "outside").exists()


def test_incomplete_archive_preserves_existing_files(tmp_path):
    archive = make_archive(tmp_path, FOLDER + "/", BATCH_FILES[1:])
    folder = tmp_path / FOLDER
    folder.mkdir()
    existing = folder / BATCH_FILES[-1]
    existing.write_bytes(b"old")
    with pytest.raises(ValueError, match=BATCH_FILES[0]):
        extract_batches(archive, tmp_path)
    assert existing.read_bytes() == b"old"
