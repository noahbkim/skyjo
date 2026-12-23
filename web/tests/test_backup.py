import gzip
import sqlite3
from contextlib import closing
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest

from web.deploy import backup


def test_snapshot_restores_committed_wal_and_preserves_existing_archive(tmp_path):
    source = tmp_path / "live.sqlite3"
    archive = tmp_path / "backup.gz"
    with closing(sqlite3.connect(source)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE scores(score INTEGER)")
        writer.execute("INSERT INTO scores VALUES (14)")
        writer.commit()
        writer.execute("INSERT INTO scores VALUES (19)")
        backup.backup(source, None, archive)
        writer.commit()
        with pytest.raises(FileExistsError):
            backup.backup(source, None, archive)
    restored = tmp_path / "restored.sqlite3"
    restored.write_bytes(gzip.decompress(archive.read_bytes()))
    with closing(sqlite3.connect(restored)) as reader:
        assert reader.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert reader.execute("SELECT score FROM scores").fetchall() == [(14,)]


def test_cloud_retry_preserves_the_first_daily_object(tmp_path, monkeypatch):
    archive = tmp_path / "snapshot.gz"
    archive.write_bytes(b"example")
    connection = Mock()
    connection.getresponse.return_value.status = 412
    monkeypatch.setattr(backup, "vm_token", lambda: "example")
    monkeypatch.setattr(
        backup.http.client, "HTTPSConnection", lambda *args, **kwargs: connection
    )
    backup.upload(archive, "daily-backups", "skyjo/2026/12/04/game.sqlite3.gz")
    method, path = connection.request.call_args.args
    assert method == "POST"
    assert urlsplit(path).path == "/upload/storage/v1/b/daily-backups/o"
    assert parse_qs(urlsplit(path).query) == {
        "uploadType": ["media"],
        "name": ["skyjo/2026/12/04/game.sqlite3.gz"],
        "ifGenerationMatch": ["0"],
    }
    connection.getresponse.return_value.status = 403
    with pytest.raises(RuntimeError, match="HTTP 403"):
        backup.upload(archive, "daily-backups", "skyjo/2026/12/04/game.sqlite3.gz")
