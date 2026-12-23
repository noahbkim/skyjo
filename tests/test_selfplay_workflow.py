"""A real local generator, learner, and second student sharing one snapshot."""

import json
import subprocess
import sys
import time
from pathlib import Path

from skyjo.experiments import contestants, continuous_fit, selfplay_bank
from skyjo.learning import train

ROOT = Path(__file__).resolve().parents[1]


def test_workers_keep_playing_during_fit_and_pick_up_the_publication(
    tmp_path, monkeypatch
):
    config = ROOT / "configs/smoke.toml"
    teacher = ROOT / "native_backend/inputs/checkpoint.pth"
    bank, output = tmp_path / "games", tmp_path / "learner"
    with (tmp_path / "generator.log").open("w+") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "run_selfplay.py"),
                "generate",
                str(bank),
                "--config",
                str(config),
                "--checkpoint",
                str(teacher),
                "--follow",
                str(output / "published.json"),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )

        def await_shards(predicate):
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and process.poll() is None:
                shards = selfplay_bank.contiguous(bank)
                if predicate(shards):
                    return shards
                time.sleep(0.05)
            raise AssertionError((tmp_path / "generator.log").read_text())

        try:
            await_shards(bool)
            # Keep the first optimizer update in flight until another real game commits.
            # This synchronizes the two processes regardless of machine speed.
            step = train.train_step

            def wait_for_game(*args, **kwargs):
                before = len(selfplay_bank.contiguous(bank))
                await_shards(lambda shards: len(shards) > before)
                return step(*args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(train, "train_step", wait_for_game)
                publication = continuous_fit.fit(
                    config, output, bank=bank, every_games=1, steps=1, max_fits=1
                )
            shards = await_shards(
                lambda rows: any(
                    row["checkpoint_sha256"] == publication["sha256"] for row in rows
                )
            )
            assert publication["consumed_games"] == 1
            assert shards[0]["checkpoint_sha256"] == shards[1]["checkpoint_sha256"]
            assert shards[0]["checkpoint_sha256"] != publication["sha256"]
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        assert process.returncode == 0, (tmp_path / "generator.log").read_text()

    rich_recipe = tmp_path / "rich.json"
    rich_recipe.write_text(
        json.dumps(
            {
                "extends": str(config),
                "model": {"name": "equivariant_rich_board_v1"},
            }
        )
    )
    rich_output = tmp_path / "rich"
    rich = continuous_fit.fit(
        rich_recipe, rich_output, snapshot=Path(publication["snapshot"]), steps=2
    )
    assert rich["snapshot_fingerprint"] == publication["snapshot_fingerprint"]
    assert (publication["optimizer_steps"], rich["optimizer_steps"]) == (1, 2)
    small_actor = contestants.load_model(output / publication["checkpoint"])
    rich_actor = contestants.load_model(rich_output / rich["checkpoint"])
    assert small_actor.architecture_name != rich_actor.architecture_name
