"""Status: manual. Purpose: Build the ranked CP13 opponent from its trusted checkpoint.
Promote when: Additional ranked opponents need a shared release pipeline.
"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from web.skyjo_web.native_runtime import (
    CHECKPOINT_SHA256,
    OPPONENT_ID,
    load_opponent,
)


def export_opponent(output: Path, checkpoint: Path | None = None) -> None:
    """Export the CPU weights and reference batch, verifying them before publication."""
    import torch

    from native_backend.poc.model_export import model_parameters
    from skyjo.engine import game
    from skyjo.experiments.contestants import load_model
    from skyjo.learning.batches import states_to_batch
    from skyjo.ui.app import DEFAULT_PRESET
    from skyjo.ui.config import load_preset

    seat = load_preset(DEFAULT_PRESET).seats[1]
    checkpoint = Path(checkpoint or seat.checkpoint)
    with checkpoint.open("rb") as stream:
        # The bundled file retains the original weights without the optimizer.
        if hashlib.file_digest(stream, "sha256").hexdigest() not in {
            CHECKPOINT_SHA256,
            "63b3a40c19aca9d3c6f0eb017e4415d1b2adec58b034ae33157de9367aa23443",
        }:
            raise ValueError("Expected the released 204k CP13 checkpoint")
        stream.seek(0)
        model = load_model(stream)
    weights, *constructor = model_parameters(model)
    # Preserve the deployed v1 identity and replay format. This field was
    # introduced after release and only its default matches the original search.
    search = asdict(seat.search)
    if search.pop("settlement_samples_per_visit") != 1:
        raise ValueError("CP13 v1 requires a single settlement per visit")
    manifest = {
        "opponent_id": OPPONENT_ID,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "constructor": constructor,
        "visits": seat.iterations,
        "temperature": seat.temperature,
        "search": search,
    }
    rng = np.random.default_rng(54)
    state = game.start_round(game.new(players=2, rng=rng), rng=rng)
    states = [state]
    for _ in range(8):
        action = int(rng.choice(np.flatnonzero(game.actions(state))))
        state = game.apply_action(state, action, rng=rng)
        states.append(state)
    batch = states_to_batch(states)
    arrays = batch.spatial_inputs, batch.non_spatial_inputs, batch.action_masks
    with torch.inference_mode():
        reference = model(*(torch.from_numpy(a) for a in arrays))
        probabilities = torch.softmax(reference.policy_logits, -1).numpy()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                manifest=json.dumps(manifest),
                spatial=arrays[0],
                nonspatial=arrays[1],
                masks=arrays[2],
                values=reference.value.numpy(),
                policies=probabilities,
                **{f"weight.{name}": array for name, array in weights.items()},
            )
        load_opponent(temporary)
        temporary.chmod(0o644)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    import typer

    typer.run(export_opponent)
