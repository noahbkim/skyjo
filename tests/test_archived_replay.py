import hashlib
import io
import json
import shutil
import subprocess
import tarfile

import pytest

from skyjo.experiments import archived_replay as replay
from skyjo.experiments.runs import file_digest


@pytest.fixture
def archive(tmp_path, monkeypatch):
    if shutil.which("zstd") is None:
        pytest.skip("zstd is required to restore an archived replay")
    files = {
        "manifest.json": b'{"dataset_id":"tiny"}',
        "targets/policy.npy": b"example",
    }
    raw = io.BytesIO()
    records = {}
    with tarfile.open(fileobj=raw, mode="w") as tar:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
            records[name] = {
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
    archive = tmp_path / replay.ARCHIVE
    archive.parent.mkdir(parents=True)
    subprocess.run(["zstd", "-q", "-o", str(archive)], input=raw.getvalue(), check=True)
    receipt = archive.with_suffix(".zst.verification.json")
    receipt.write_text(
        json.dumps(
            {
                "archive_sha256": file_digest(archive),
                "source": str(tmp_path / "old-run/data/replay"),
                "source_bytes": sum(map(len, files.values())),
                "members": records,
            }
        )
    )
    boundary = tmp_path / replay.BOUNDARY
    boundary.parent.mkdir(parents=True)
    boundary.write_text(
        json.dumps(
            {
                "replay_manifest_sha256": records["manifest.json"]["sha256"],
                "replay_positions": 1,
                "replay_games": 1,
                "replay_dataset_id": "tiny",
                "completion_event": {
                    "metrics": {
                        "generation/training_positions": 10,
                        "time/training_seconds": 1.5,
                    }
                },
            }
        )
    )
    monkeypatch.setattr(replay, "RECEIPT_SHA256", file_digest(receipt))
    monkeypatch.setattr(replay, "BOUNDARY_SHA256", file_digest(boundary))
    return archive, receipt


def test_inspect_and_stage_for_one_import(tmp_path, archive):
    source, _ = archive
    output = tmp_path / "study"
    plan = replay.inspect_cp26(tmp_path)
    assert plan["dataset_id"] == "tiny" and not output.exists()
    with replay.staged_cp26(tmp_path, output) as bank:
        assert bank.is_relative_to(output)
        assert (bank / "targets/policy.npy").read_bytes() == b"example"
    assert not bank.exists()
    with (
        pytest.raises(RuntimeError, match="learner failed"),
        replay.staged_cp26(tmp_path, output),
    ):
        raise RuntimeError("learner failed")
    assert not bank.exists()
    assert file_digest(source) == plan["archive_sha256"]


def test_keeps_preexisting_directory(tmp_path, archive):
    output = tmp_path / "study"
    protected = output / "inputs/cp26-replay"
    protected.mkdir(parents=True)
    (protected / "note").write_text("keep")
    with pytest.raises(FileExistsError), replay.staged_cp26(tmp_path, output):
        pytest.fail("A pre-existing restore cannot be used as a temporary file")
    assert (protected / "note").read_text() == "keep"


@pytest.mark.parametrize("corruption", ["container", "member"])
def test_failed_restore_publishes_no_bank(tmp_path, archive, monkeypatch, corruption):
    source, receipt = archive
    if corruption == "container":
        with source.open("ab") as stream:
            stream.write(b"unexpected bytes")
    else:
        record = json.loads(receipt.read_text())
        record["members"]["targets/policy.npy"]["sha256"] = "0" * 64
        receipt.write_text(json.dumps(record))
        monkeypatch.setattr(replay, "RECEIPT_SHA256", file_digest(receipt))
    output = tmp_path / "study"
    with (
        pytest.raises(ValueError, match="digest mismatch|member mismatch"),
        replay.staged_cp26(tmp_path, output),
    ):
        pytest.fail("Corrupted data was offered to the learner")
    assert not (output / "inputs/cp26-replay").exists()
