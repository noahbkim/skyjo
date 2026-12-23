"""Inspect and restore the frozen CP26 training replay into a study directory."""

import hashlib
import json
import shutil
import subprocess
import tarfile
from contextlib import contextmanager
from pathlib import Path

from skyjo.experiments.runs import file_digest

ARCHIVE = Path(
    ".runs/scaled-repair-20261115/preservation/checkpoint26-replay-20261124.tar.zst"
)
RECEIPT_SHA256 = "e6f74881ccbd2f69663fd99b01cb96ddba8aa43616cdab14eeadac24b0178408"
BOUNDARY = Path(".runs/native-cp26-strength-20261123/verified-boundary.json")
BOUNDARY_SHA256 = "7a0cbb14f7c5f0f472bc06e9b248776b5d7405a5da6ed0db6c934ef65ed17d6c"


def _pinned_json(path: Path, digest: str) -> dict:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Replay receipt digest mismatch: {path}")
    return json.loads(raw)


def _archive_inputs(repository: Path) -> tuple[Path, dict, dict]:
    archive = (repository / ARCHIVE).resolve()
    receipt = _pinned_json(
        archive.with_suffix(".zst.verification.json"), RECEIPT_SHA256
    )
    boundary = _pinned_json(repository / BOUNDARY, BOUNDARY_SHA256)
    if (
        receipt["members"]["manifest.json"]["sha256"]
        != boundary["replay_manifest_sha256"]
    ):
        raise ValueError("Archived replay manifest differs from the CP26 boundary")
    if file_digest(archive) != receipt["archive_sha256"]:
        raise ValueError(f"Compressed replay digest mismatch: {archive}")
    return archive, receipt, boundary


def inspect_cp26(repository: Path) -> dict:
    """Read the pinned receipts and compressed bytes without unpacking the bank."""
    archive, receipt, boundary = _archive_inputs(repository)
    return {
        "archive": str(archive),
        "archive_sha256": receipt["archive_sha256"],
        "source_bytes": receipt["source_bytes"],
        "dataset_id": boundary["replay_dataset_id"],
        "position_count": boundary["replay_positions"],
        "game_count": boundary["replay_games"],
        "manifest_sha256": boundary["replay_manifest_sha256"],
        "generation_training_positions": boundary["completion_event"]["metrics"][
            "generation/training_positions"
        ],
        "training_seconds": boundary["completion_event"]["metrics"][
            "time/training_seconds"
        ],
    }


def _extract(archive: Path, directory: Path, members: dict):
    # Stream directly to the final-sized files. A decompressed tar would need a
    # second 8.4 GiB on disk. Only regular files listed by the receipt are read.
    seen = set()
    with subprocess.Popen(
        ["zstd", "-dc", "--", str(archive)], stdout=subprocess.PIPE
    ) as decoder:
        try:
            with tarfile.open(
                fileobj=decoder.stdout, mode="r|", bufsize=1024**2
            ) as tar:
                for item in tar:
                    record = members.get(item.name)
                    name = Path(item.name)
                    if (
                        record is None
                        or item.name in seen
                        or not item.isfile()
                        or item.size != record["size"]
                        or name.is_absolute()
                        or ".." in name.parts
                    ):
                        raise ValueError(
                            f"Unexpected replay archive member: {item.name}"
                        )
                    target = directory / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    digest = hashlib.sha256()
                    with tar.extractfile(item) as source, target.open("xb") as output:
                        while chunk := source.read(1024**2):
                            output.write(chunk)
                            digest.update(chunk)
                    if digest.hexdigest() != record["sha256"]:
                        raise ValueError(
                            f"Restored replay member mismatch: {item.name}"
                        )
                    seen.add(item.name)
            # tarfile stops at the end marker. Drain final block padding before wait.
            while decoder.stdout.read(1024**2):
                pass
            if decoder.wait():
                raise ValueError(f"Could not decompress replay archive: {archive}")
        finally:
            if decoder.poll() is None:
                decoder.kill()
    if seen != members.keys():
        raise ValueError("Restored replay is missing archive members")


@contextmanager
def staged_cp26(repository: Path, output: Path):
    """Expose a verified private replay for the duration of the learner's import."""
    archive, receipt, _ = _archive_inputs(repository)
    output = output.resolve()
    inputs = output / "inputs"
    destination = inputs / "cp26-replay"
    original_run = Path(receipt["source"]).resolve().parents[1]
    if (
        inputs.is_symlink()
        or destination.is_symlink()
        or any(
            destination.is_relative_to(protected)
            for protected in (archive.parent, original_run)
        )
    ):
        raise ValueError("Restore into the study's own inputs directory")
    inputs.mkdir(parents=True, exist_ok=True)
    required = receipt["source_bytes"] + 1024**3
    if shutil.disk_usage(inputs).free < required:
        raise OSError(f"CP26 replay restore requires {required} free bytes in {inputs}")
    destination.mkdir(mode=0o700)  # Exclusive ownership before entering cleanup.
    try:
        _extract(archive, destination, receipt["members"])
        yield destination
    finally:
        shutil.rmtree(destination)
