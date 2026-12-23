"""Status: manual
Purpose: Score a two-player checkpoint on the frozen exact endgame validation set.
"""

import gzip
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from experiments.endgame_validation.metrics import summarize
from skyjo.experiments.selfplay_bank import immutable_json
from skyjo.simulation.recording import state_from_dict

DATASET = Path(__file__).resolve().parents[2] / "data/validation/exact-endgames-v1"
V1_SHA256 = "1d6fffcbb5e240a9819f30f25c77caa2df3f4263159c983741004507761a6508"
SEARCH_SEED = 20261208
REPEATS = 4


def load_panel(directory):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    encoded = gzip.decompress((directory / manifest["positions_file"]).read_bytes())
    if (
        manifest["format"] != "skyjo-exact-endgames-v1"
        or hashlib.sha256(encoded).hexdigest() != V1_SHA256
        or manifest["sha256_uncompressed"] != V1_SHA256
    ):
        raise ValueError("Dataset differs from the frozen v1 positions")
    cases = [json.loads(line) for line in encoded.splitlines()]
    if len(cases) != manifest["positions"]:
        raise ValueError("Incomplete validation set")
    return cases


def searched_moves(cases, states, evaluate, config):
    from native_backend.poc.search import action_policy, make_batch
    from native_backend.poc.state import pack

    choices = [[] for _ in cases]
    # The original arena used the three-argument native API. Opting into a
    # score head uses the newer API and the sample count in the search config.
    boundary_args = (evaluate.boundary,) if config.boundary_checkpoint else ()
    tasks = [
        (i, j)
        for i, c in enumerate(cases)
        if c["choice_matters"]
        for j in range(REPEATS)
    ]
    for start in range(0, len(tasks), 24):
        batch = tasks[start : start + 24]
        trees = make_batch(len(batch), config.search, config.iterations)
        for slot, (i, repeat) in enumerate(batch):
            c = cases[i]
            seed = [
                SEARCH_SEED,
                c["deal_seed"],
                c["round_index"],
                c["entry_index"],
                repeat,
            ]
            trees.set(
                slot, pack(states[i]), np.random.default_rng(seed), *boundary_args
            )
        while len(trees.done()) < len(batch):
            inputs = trees.advance()
            if len(inputs[0]):
                trees.submit(*evaluate(*inputs))
        for slot, (i, _) in enumerate(batch):
            result = trees.result(slot)
            if result["visits"].sum() != config.iterations:
                raise ValueError("Incomplete search")
            choices[i].append(int(np.argmax(action_policy(result, config.temperature))))
    return choices


def grade(cases, states, model, config, *, timing=None):
    from skyjo.learning.batches import states_to_batch

    start_search = time.perf_counter()
    moves = searched_moves(cases, states, model, config)
    if timing is not None:
        timing["search_seconds"] = time.perf_counter() - start_search
        timing["search_decisions"] = sum(map(len, moves))
    raw_inference_seconds = 0.0
    rows = []
    for start in range(0, len(states), 64):
        batch = states_to_batch(states[start : start + 64])
        start_inference = time.perf_counter()
        values, policies = model(
            batch.spatial_inputs, batch.non_spatial_inputs, batch.action_masks
        )
        raw_inference_seconds += time.perf_counter() - start_inference
        for j, (v, policy) in enumerate(zip(values, policies, strict=True)):
            i = start + j
            c = cases[i]
            legal = np.array(c["legal_actions"])
            if not np.array_equal(legal, np.flatnonzero(batch.action_masks[j])):
                raise ValueError(f"Legal mask mismatch at {c['id']}")
            counts = np.asarray(c["outcome_counts"], dtype=np.int64)
            units = 2 * counts[:, 0] + counts[:, 1]
            credit = units / (2 * c["assignments_per_action"])
            regret = dict(zip(legal, 100 * (credit.max() - credit), strict=True))
            raw = int(legal[np.argmax(policy[legal])])
            sampled = moves[i]
            if c["choice_matters"] != bool(np.ptp(units)) or len(sampled) != (
                REPEATS if c["choice_matters"] else 0
            ):
                raise ValueError(f"Invalid decision coverage at {c['id']}")
            losses = [regret[a] for a in sampled] or [
                0.0
            ]  # Every move ties on a flat board.
            rows.append(
                {
                    "id": c["id"],
                    "phase": c["phase"],
                    "deal_seed": c["deal_seed"],
                    "choice_matters": c["choice_matters"],
                    "raw_action": raw,
                    "raw_value": float(v[0]),
                    "raw_regret_pp": float(regret[raw]),
                    "raw_optimal_fraction": float(regret[raw] == 0),
                    "search_actions": sampled,
                    "search_regret_pp": float(np.mean(losses)),
                    "search_optimal_fraction": float(np.mean(np.equal(losses, 0))),
                }
            )
    if timing is not None:
        timing["raw_inference_seconds"] = raw_inference_seconds
        timing["raw_decisions"] = len(rows)
    return rows


def score(
    checkpoint: Path,
    output: Path,
    dataset: Path = DATASET,
    *,
    visits: Annotated[
        int | None,
        typer.Option(min=1, help="Search visits per decision (default 512)."),
    ] = None,
    boundary_checkpoint: Path | None = None,
    settlement_samples_per_visit: int = 1,
):
    """Score a checkpoint on frozen v1 positions with optional boundary treatment."""
    import torch

    from native_backend.poc.backend import native
    from native_backend.poc.inference import Inference
    from skyjo.experiments.contestants import ContestantConfig, load_model

    checkpoint, output = Path(checkpoint), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if (
        type(settlement_samples_per_visit) is not int
        or settlement_samples_per_visit < 1
    ):
        raise ValueError("settlement_samples_per_visit must be a positive integer")
    if settlement_samples_per_visit > 1 and boundary_checkpoint is None:
        raise ValueError("Multiple settlement samples require a boundary checkpoint")
    torch.set_num_threads(1)
    cases = load_panel(Path(dataset))
    states = [state_from_dict(c["state"], 2) for c in cases]
    settings = json.loads(Path(__file__).with_name("search.json").read_bytes())
    if visits is not None:
        settings["iterations"] = visits
    inference_options = {}
    if boundary_checkpoint is not None:
        boundary_checkpoint = Path(boundary_checkpoint).resolve()
        settings["boundary_value_checkpoint"] = str(boundary_checkpoint)
        settings["settlement_samples_per_visit"] = settlement_samples_per_visit
        inference_options["boundary_checkpoint"] = boundary_checkpoint
    config = ContestantConfig.from_search_settings(settings)
    inference = Inference(load_model(checkpoint), backend="native", **inference_options)
    timing = {}
    rows = grade(cases, states, inference, config, timing=timing)
    result = {
        "dataset_sha256": V1_SHA256,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "native_sha256": hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        "search": asdict(config),
        "search_seed": SEARCH_SEED,
        "search_repeats": REPEATS,
        "timing": timing,
        "bootstrap_deals": 10000,
        "bootstrap_seed": 20261208,
        "summary": summarize(rows),
        "rows": rows,
    }
    if boundary_checkpoint is not None:
        result["boundary_checkpoint_sha256"] = hashlib.sha256(
            boundary_checkpoint.read_bytes()
        ).hexdigest()
    immutable_json(output, result)
    for phase in ("placement", "draw_or_take"):
        group = result["summary"][phase]["consequential"]
        metric = group["search_regret_pp"]
        lower, upper = metric["ci95"]
        print(
            f"{phase} ({group['positions']} consequential positions) "
            f"lost {metric['mean']:.3f} pp mean credit with search "
            f"(95% interval {lower:.3f} to {upper:.3f})"
        )
    return result["summary"]


if __name__ == "__main__":
    typer.run(score)
