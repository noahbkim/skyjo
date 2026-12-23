"""Heuristic concept checks for training diagnostics.

Values describe the current round. They never enter the replay targets.
"""

import dataclasses

import numpy as np
import torch

from skyjo.engine import game as sj
from skyjo.learning import batches, checkpoint, losses, skynet


def _opening(
    first: tuple[int, int], second: tuple[int, int], top: int, *, stacked=False
) -> sj.Skyjo:
    """Reveal each player's two cards in turn, in one column or across the top row."""
    state = sj.new(players=2, top=top)
    for index, (row, col) in enumerate([(0, 0), (1, 0) if stacked else (0, 1)]):
        for cards in (first, second):
            state = sj.reveal_second_card(sj.preordain(state, cards[index]), row, col)
    return sj.begin(state)


def _flip_pair(
    state: sj.Skyjo, row: int, col: int, first: int, second: int
) -> sj.Skyjo:
    """Both players reveal the same square on their respective boards."""
    for card in (first, second):
        state = sj.flip(sj.preordain(state, card), row, col)
    return state


def _last_card(*, winning: bool) -> sj.Skyjo:
    fives = (sj.CARD_P5, sj.CARD_P5)
    state = _opening(fives, fives, sj.CARD_0 if winning else sj.CARD_P12)
    for index in range(2, 11):
        row, col = divmod(index, sj.COLUMN_COUNT)
        low = sj.CARD_N2 + row
        high = (sj.CARD_P10 if winning else sj.CARD_P9) + row
        first, second = (low, high) if winning else (high, low)
        state = _flip_pair(state, row, col, first, second)
    return state


def create_almost_clear_position(top_card: int = sj.CARD_P11) -> sj.Skyjo:
    state = _opening((sj.CARD_P10, sj.CARD_P11), (sj.CARD_P11, sj.CARD_P12), top_card)
    return _flip_pair(state, 1, 0, sj.CARD_P10, sj.CARD_P11)


def create_negative_clear_position() -> sj.Skyjo:
    state = _opening(
        (sj.CARD_N2, sj.CARD_N2), (sj.CARD_N1, sj.CARD_N1), sj.CARD_N2, stacked=True
    )
    return _flip_pair(state, 0, 1, sj.CARD_P8, sj.CARD_P9)


def create_potential_clear_equal_position(top_card: int = sj.CARD_P10) -> sj.Skyjo:
    """Start self-play with a matching pair in each player's first column."""
    state = _opening(
        (sj.CARD_P10, sj.CARD_P10), (sj.CARD_P9, sj.CARD_P9), top_card, stacked=True
    )
    for row, col, first, second in (
        (0, 1, sj.CARD_P5, sj.CARD_P6),
        (0, 2, sj.CARD_N2, sj.CARD_N1),
        (0, 3, sj.CARD_P8, sj.CARD_P7),
        (1, 1, sj.CARD_N1, sj.CARD_0),
        (1, 2, sj.CARD_P4, sj.CARD_N1),
        (2, 1, sj.CARD_N1, sj.CARD_P3),
        (2, 2, sj.CARD_P2, sj.CARD_P1),
        (2, 0, sj.CARD_P5, sj.CARD_P5),
    ):
        state = _flip_pair(state, row, col, first, second)
    return state


def create_random_potential_clear_position(rng: np.random.Generator) -> sj.Skyjo:
    return create_potential_clear_equal_position(int(rng.integers(0, sj.CARD_SIZE)))


def _target(value: float, action: int | slice) -> dict[str, np.ndarray]:
    policy = np.zeros(sj.MASK_SIZE, dtype=np.float32)
    policy[action] = 1
    policy /= policy.sum()
    return {"value": np.array([value, 1 - value], dtype=np.float32), "policy": policy}


def _examples():
    winning = _last_card(winning=True)
    early = _opening((sj.CARD_P12, sj.CARD_P11), (sj.CARD_P5, sj.CARD_P5), sj.CARD_P8)
    clear = create_almost_clear_position(sj.CARD_P10)
    almost = create_almost_clear_position()
    negative = create_negative_clear_position()
    return [
        ("almost surely winning position", winning, _target(1, sj.MASK_TAKE)),
        (
            "almost surely winning after take",
            sj.apply_action(winning, sj.MASK_TAKE),
            _target(1, sj.MASK_REPLACE + 11),
        ),
        (
            "almost surely losing position",
            _last_card(winning=False),
            _target(0, sj.MASK_DRAW),
        ),
        (
            "early flip position",
            sj.draw(sj.preordain(early, sj.CARD_P10)),
            _target(0.3, slice(sj.MASK_FLIP + 2, sj.MASK_FLIP + 12)),
        ),
        ("obvious clear position", clear, _target(0.7, sj.MASK_TAKE)),
        (
            "obvious clear take position",
            sj.apply_action(clear, sj.MASK_TAKE),
            _target(0.7, sj.MASK_REPLACE + 8),
        ),
        ("almost clear position", almost, _target(0.55, sj.MASK_DRAW)),
        (
            "leave clear option open",
            sj.draw(sj.preordain(almost, sj.CARD_P1)),
            _target(0.6, sj.MASK_REPLACE + 1),
        ),
        ("negative clear position", negative, _target(0.6, sj.MASK_TAKE)),
        (
            "negative clear take position",
            sj.apply_action(negative, sj.MASK_TAKE),
            _target(0.6, sj.MASK_REPLACE + 1),
        ),
    ]


VALIDATION_EXAMPLES = _examples()


@dataclasses.dataclass(frozen=True)
class ConceptReport:
    examples: list[dict]

    def summary(self) -> dict[str, float | int]:
        return {
            "example_count": len(self.examples),
            "target_action_matches": sum(
                e["target_action_match"] for e in self.examples
            ),
            "mean_target_probability": float(
                np.mean([e["target_probability"] for e in self.examples])
            ),
            "heuristic_value_mse": float(
                np.mean([e["value_loss"] for e in self.examples])
            ),
            "policy_loss": float(np.mean([e["policy_loss"] for e in self.examples])),
        }


@torch.inference_mode()
def evaluate_concepts(model: skynet.SkyNet) -> ConceptReport:
    """Inspect heuristic positions without perturbing training mode or RNG streams."""
    rng = checkpoint.capture_rng_state()
    modes = [(module, module.training) for module in model.modules()]
    examples = []
    try:
        model.eval()
        for description, state, targets in VALIDATION_EXAMPLES:
            inputs = batches.to_tensors(
                batches.states_to_batch([state]), device=model.device
            )
            output = model(
                inputs.spatial_inputs, inputs.non_spatial_inputs, inputs.action_masks
            )
            policy = output.policy_logits[0].softmax(-1).detach().cpu().numpy()
            value = output.value[0].detach().cpu().numpy()
            tensor_targets = {
                name: torch.as_tensor(array[None, :], device=model.device)
                for name, array in targets.items()
            }
            value_loss, policy_loss = losses.policy_value_losses(output, tensor_targets)
            action = int(policy.argmax())
            examples.append(
                {
                    "name": description,
                    "value": value.tolist(),
                    "policy": policy.tolist(),
                    "value_target": targets["value"].tolist(),
                    "policy_target": targets["policy"].tolist(),
                    "preferred_action": action,
                    "preferred_action_name": sj.get_action_name(action),
                    "target_probability": float(policy[targets["policy"] > 0].sum()),
                    "target_action_match": bool(targets["policy"][action] > 0),
                    "value_loss": value_loss.item(),
                    "policy_loss": policy_loss.item(),
                }
            )
        return ConceptReport(examples)
    finally:
        for module, training in modes:
            module.training = training
        checkpoint.restore_rng_state(rng)
