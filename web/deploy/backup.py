"""Status: scheduled. Purpose: Save one consistent SQLite snapshot per UTC day.
Promote when: A second service needs the same backup workflow.
"""

from __future__ import annotations

import argparse
import gzip
import http.client
import json
import os
import shutil
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import quote, urlencode


def snapshot(database: Path, workspace: Path) -> Path:
    raw = workspace / "game.sqlite3"
    with (
        closing(
            sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
        ) as source,
        closing(sqlite3.connect(raw)) as backup,
    ):
        source.backup(backup, pages=256)
        if backup.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("SQLite snapshot failed its integrity check")
    archive = workspace / "game.sqlite3.gz"
    with raw.open("rb") as source, gzip.open(archive, "wb", compresslevel=3) as output:
        shutil.copyfileobj(source, output)
    return archive


def vm_token() -> str:
    with closing(
        http.client.HTTPConnection("metadata.google.internal", timeout=10)
    ) as connection:
        connection.request(
            "GET",
            "/computeMetadata/v1/instance/service-accounts/default/token",
            headers={"Metadata-Flavor": "Google"},
        )
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"VM metadata returned HTTP {response.status}")
        return json.load(response)["access_token"]


def upload(archive: Path, bucket: str, name: str) -> None:
    query = urlencode({"uploadType": "media", "name": name, "ifGenerationMatch": 0})
    path = f"/upload/storage/v1/b/{quote(bucket, safe='')}/o?{query}"
    headers = {
        "Authorization": f"Bearer {vm_token()}",
        "Content-Type": "application/gzip",
        "Content-Length": str(archive.stat().st_size),
    }
    with closing(
        http.client.HTTPSConnection("storage.googleapis.com", timeout=120)
    ) as connection:
        with archive.open("rb") as body:
            connection.request("POST", path, body=body, headers=headers)
        response = connection.getresponse()
        if response.status == 412:
            print(f"Daily backup already exists at gs://{bucket}/{name}")
        elif 200 <= response.status < 300:
            print(f"Saved gs://{bucket}/{name} ({archive.stat().st_size} bytes)")
        else:
            raise RuntimeError(
                f"Cloud Storage returned HTTP {response.status}: {response.reason}"
            )


def backup(
    database: Path, bucket: str | None, local_output: Path | None = None
) -> None:
    if local_output is None and not bucket:
        raise ValueError("Set SKYJO_BACKUP_BUCKET or supply --local-output")
    day = time.strftime("%Y/%m/%d", time.gmtime())
    with tempfile.TemporaryDirectory(
        dir=local_output.parent if local_output else None
    ) as tmp:
        archive = snapshot(database, Path(tmp))
        if local_output:
            archive.chmod(0o600)
            os.link(archive, local_output)
        else:
            upload(archive, bucket, f"skyjo/{day}/game.sqlite3.gz")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(os.getenv("SKYJO_DB", "/var/lib/skyjo/game.sqlite3")),
    )
    parser.add_argument(
        "--local-output",
        type=Path,
        help="Write a new local .gz file instead of uploading",
    )
    args = parser.parse_args()
    backup(args.db, os.getenv("SKYJO_BACKUP_BUCKET"), args.local_output)


if __name__ == "__main__":
    main()
