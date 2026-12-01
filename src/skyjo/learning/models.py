"""Named model construction shared by training and checkpoint readers."""

import torch

from skyjo.learning import observations, skynet

_ARCHITECTURES = {
    skynet.EQUIVARIANT_ARCHITECTURE_NAME: (skynet.EquivariantSkyNet, 16, 32),
    skynet.RICH_EQUIVARIANT_ARCHITECTURE_NAME: (skynet.RichEquivariantSkyNet, 32, 64),
    skynet.RICH_BOARD_EQUIVARIANT_ARCHITECTURE_NAME: (
        skynet.RichBoardEquivariantSkyNet,
        32,
        64,
    ),
}


def _equivariant_settings(settings, name):
    _, width, global_width = _ARCHITECTURES[name]
    defaults = {
        "embedding_dimensions": width,
        "global_state_embedding_dimensions": global_width,
        "num_heads": 2,
    }
    unknown = settings.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"Unknown model settings: {sorted(unknown)}")
    result = defaults | settings
    for key, value in result.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"model.{key} must be a positive integer")
    for key in ("embedding_dimensions", "global_state_embedding_dimensions"):
        if result[key] % result["num_heads"]:
            raise ValueError(f"model.{key} must be divisible by num_heads")
    return result


def resolve(settings):
    settings = dict(settings)
    name = settings.pop("name", skynet.EQUIVARIANT_ARCHITECTURE_NAME)
    policy_normalization = settings.pop("policy_normalization", "groups")
    if policy_normalization not in ("groups", "actions"):
        raise ValueError("model.policy_normalization must be groups or actions")
    value_initialization = settings.pop("value_initialization", "random")
    if value_initialization not in ("random", "neutral"):
        raise ValueError("model.value_initialization must be random or neutral")
    if name not in _ARCHITECTURES:
        raise ValueError(f"Unsupported model architecture: {name}")
    return {
        "name": name,
        **_equivariant_settings(settings, name),
        "policy_normalization": policy_normalization,
        "value_initialization": value_initialization,
    }


def build(settings, *, players, device, auxiliary_objectives=None):
    kwargs = resolve(settings)
    model_class, _, _ = _ARCHITECTURES[kwargs.pop("name")]
    value_initialization = kwargs.pop("value_initialization")
    model = model_class(
        spatial_input_shape=observations.spatial_input_shape(players),
        non_spatial_input_shape=observations.get_non_spatial_input_shape(players),
        value_output_shape=(players,),
        policy_output_shape=observations.action_mask_shape(),
        device=torch.device(device),
        auxiliary_objectives=auxiliary_objectives,
        **kwargs,
    )
    if value_initialization == "neutral":
        # Initialize after every layer is constructed: other parameters and RNG
        # consumption match random initialization. Loading a checkpoint replaces
        # these tensors normally; this setting never changes the forward pass.
        torch.nn.init.zeros_(model.value_tail.mlp[0].weight)
        torch.nn.init.zeros_(model.value_tail.mlp[0].bias)
    return model
