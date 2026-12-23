import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest
from helpers import NaiveQuickFinishPlayer

from skyjo.experiments import continuous_generation as generation
from skyjo.experiments import runs, selfplay_bank
from skyjo.learning import checkpoint, models
from skyjo.simulation.jobs import GeneratedGame, derive_game_seed
from skyjo.simulation.play import play_game


def recipe(tmp_path, workers=1):
    path = tmp_path / "recipe.json"
    path.write_text(
        json.dumps(
            {
                "execution": {"workers": workers, "threads_per_worker": 1},
                "selfplay": {"games_per_task": 1},
                "search": {"iterations": 1},
                "auxiliary_objectives": {"round_doubled": 0.1},
            }
        )
    )
    return path


def test_completed_bank_uses_actor_architecture_and_independent_bank_labels(tmp_path):
    path = tmp_path / "actor.pth"
    settings = {
        "embedding_dimensions": 4,
        "global_state_embedding_dimensions": 8,
        "num_heads": 1,
    }
    actor = models.build(settings, players=2, device="cpu")
    checkpoint.save_checkpoint(
        path,
        model=actor,
        optimizer=None,
        configuration={"players": 2, "model": settings},
    )
    parent = recipe(tmp_path)
    cfg = tmp_path / "archived-continuation.json"
    cfg.write_text(
        json.dumps(
            {
                "extends": parent.name,
                "execution": {"device": "cuda:127"},
                "initial_checkpoint": "retired-learner.pth",
                "replay": {
                    "initial_dataset": "archived-replay",
                    "dataset_id": "old-id",
                },
                "derived": {"legacy": True},
            }
        )
    )
    bank = tmp_path / "bank"
    first = generation.generate(bank, cfg, path, games=1)
    assert first["games"] == 1
    assert first["positions"] > 0
    (shard,) = selfplay_bank.contiguous(bank)
    assert set(shard["target_names"]) == {"policy", "value", "round_doubled"}
    assert shard["checkpoint_sha256"] == runs.file_digest(path)
    again = generation.generate(bank, cfg, path, games=1)
    assert again["positions"] == first["positions"]
    assert selfplay_bank.contiguous(bank) == [shard]


def test_restart_keeps_unfinished_task_actor_and_reuses_out_of_order_work(
    tmp_path, monkeypatch
):
    bank, cfg = tmp_path / "bank", recipe(tmp_path, workers=2)
    old, new = tmp_path / "original.pth", tmp_path / "new.pth"
    old.write_bytes(b"old")
    new.write_bytes(b"new")
    old_sha, new_sha = runs.file_digest(old), runs.file_digest(new)
    publication = tmp_path / "published.json"
    second_done = Event()
    attempts = []
    failures_remaining = 2
    sample = play_game(
        [NaiveQuickFinishPlayer()] * 2,
        environment_rng=np.random.default_rng(11),
        action_rng=np.random.default_rng(12),
    )

    def produce(bank, assignment, config):
        nonlocal failures_remaining
        start = assignment["start"]
        attempts.append((start, assignment["checkpoint_sha256"]))
        assert (
            json.loads((bank / "assignments" / f"{start:012d}.json").read_text())
            == assignment
        )
        if start == 0 and failures_remaining:
            assert second_done.wait(5)
            failures_remaining -= 1
            raise OSError("transient worker error")
        game = GeneratedGame(start, derive_game_seed(config["seed"], start), sample)
        selfplay_bank.write_shard(
            bank,
            assignment,
            [game],
            run_seed=config["seed"],
            auxiliary_objectives=config["auxiliary_objectives"],
            auxiliary_targets=config["auxiliary_targets"],
        )
        if start == 1:
            second_done.set()

    monkeypatch.setattr(
        generation, "_pool", lambda workers, threads: ThreadPoolExecutor(workers)
    )
    monkeypatch.setattr(generation, "_produce", produce)
    with pytest.raises(OSError, match="transient worker"):
        generation.generate(bank, cfg, old, games=2, follow=publication, max_retries=0)
    assert selfplay_bank.contiguous(bank) == []
    publication.write_text(json.dumps({"checkpoint": new.name, "sha256": new_sha}))
    old.unlink()
    summary = generation.generate(bank, cfg, old, games=3, follow=publication)
    assert (summary["state"], summary["games"]) == ("completed", 3)
    assert attempts.count((0, old_sha)) == 3
    assert attempts.count((1, old_sha)) == 1
    assert attempts.count((2, new_sha)) == 1
    assert [s["checkpoint_sha256"] for s in selfplay_bank.contiguous(bank)] == [
        old_sha,
        old_sha,
        new_sha,
    ]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"search": {"iterations": 0}}, "search.iterations"),
        ({"selfplay": {"games_per_task": 0}}, "selfplay.games_per_task"),
        ({"execution": {"workers": 0}}, "execution.workers"),
    ],
)
def test_actor_validates_generation_fields_in_inherited_recipe(
    tmp_path, overrides, message
):
    parent = recipe(tmp_path)
    cfg = tmp_path / "child.json"
    cfg.write_text(json.dumps({"extends": parent.name, **overrides}))
    with pytest.raises(ValueError, match=message):
        generation.generate(tmp_path / "bank", cfg, tmp_path / "actor.pth", games=0)


def test_resume_restores_boundary_by_digest_and_checks_original_if_it_returns(tmp_path):
    bank, actor, boundary = (
        tmp_path / "bank",
        tmp_path / "main.pth",
        tmp_path / "boundary.pth",
    )
    actor.write_bytes(b"actor")
    boundary.write_bytes(b"boundary")
    cfg = tmp_path / "search.json"
    cfg.write_text(json.dumps({"search": {"boundary_value_checkpoint": boundary.name}}))
    generation.generate(bank, cfg, actor, games=0)
    recorded = (bank / "bank.json").read_bytes()
    digest = runs.file_digest(boundary)
    assert json.loads(recorded)["config"]["search"]["boundary_value_checkpoint"] == str(
        boundary.resolve()
    )
    assert json.loads(recorded)["config"]["boundary_sha256"] == digest

    boundary.unlink()
    assert generation.generate(bank, cfg, actor, games=0)["state"] == "completed"
    assert (bank / "bank.json").read_bytes() == recorded
    assert (bank / "actors" / f"{digest}.pth").read_bytes() == b"boundary"
    boundary.write_bytes(b"different model")
    with pytest.raises(ValueError, match="recorded SHA-256"):
        generation.generate(bank, cfg, actor, games=0)


def test_reopen_legacy_bank_keeps_implicit_single_settlement(tmp_path):
    bank = tmp_path / "bank"
    cfg = recipe(tmp_path)
    actor = tmp_path / "actor.pth"
    actor.write_bytes(b"fixed actor")
    generation.generate(bank, cfg, actor, games=0)
    path = bank / "bank.json"
    legacy = json.loads(path.read_bytes())
    assert legacy["config"]["search"].pop("settlement_samples_per_visit") == 1
    path.write_text(json.dumps(legacy))
    frozen = path.read_bytes()
    assert generation.generate(bank, cfg, actor, games=0)["state"] == "completed"
    assert path.read_bytes() == frozen
    supplied = json.loads(cfg.read_bytes())
    supplied["search"]["settlement_samples_per_visit"] = 10
    cfg.write_text(json.dumps(supplied))
    with pytest.raises(ValueError, match="Bank configuration"):
        generation.generate(bank, cfg, actor, games=0)
