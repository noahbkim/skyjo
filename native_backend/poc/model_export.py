"""Checked export of the optional, architecture-specific CPU evaluator.

The native evaluator owns a weight snapshot. Rebuild it when weights change.
Only policy/value computation is exported; training auxiliary heads remain in
PyTorch and may be added without writing native kernels.
"""

import torch

from skyjo.learning import skynet

from .compatibility import require_reference_contract


def _core_modules(model):
    return {
        name: module
        for name, module in model.named_modules()
        if name != "auxiliary_heads" and not name.startswith("auxiliary_heads.")
    }


def _module_signature(module):
    # extra_repr covers standard layer options (not just parameter shapes).
    # Public scalar attributes also cover custom-block control such as mlp_ratio.
    options = {
        name: value
        for name, value in vars(module).items()
        if not name.startswith("_")
        and isinstance(value, (bool, int, float, str, tuple))
    }
    return type(module), module.extra_repr(), options


def model_parameters(model):
    """Return the checked NumPy weights and arguments for the native constructor."""
    require_reference_contract("model")
    supported = (
        skynet.EquivariantSkyNet,
        skynet.RichEquivariantSkyNet,
        skynet.RichBoardEquivariantSkyNet,
    )
    if type(model) not in supported:
        raise ValueError(
            "Unsupported specialized model; choose backend='torch' to keep native search"
        )
    shapes = {
        "spatial_input_shape": (2, 3, 4, 17),
        "non_spatial_input_shape": (69,),
        "value_output_shape": (2,),
        "policy_output_shape": (28,),
    }
    for name, expected in shapes.items():
        if getattr(model, name) != expected:
            raise ValueError(f"Native model requires {name}={expected}")

    # Build a canonical module tree without consuming training/sampling RNGs.
    # The source contract above prevents a changed constructor from redefining
    # what counts as canonical before its C++ counterpart has been reviewed.
    with torch.random.fork_rng(devices=[]):
        expected = type(model)(
            **shapes,
            device=torch.device("cpu"),
            embedding_dimensions=model.embedding_dimensions,
            global_state_embedding_dimensions=model.global_state_embedding_dimensions,
            num_heads=model.num_heads,
            policy_normalization=model.policy_normalization,
            auxiliary_objectives={},
        ).eval()
    actual_modules, expected_modules = _core_modules(model), _core_modules(expected)
    if actual_modules.keys() != expected_modules.keys():
        raise ValueError(
            "Native model module structure changed; choose backend='torch'"
        )
    for name, module in actual_modules.items():
        if (
            "forward" in vars(module)
            or module._forward_hooks
            or module._forward_pre_hooks
            or _module_signature(module) != _module_signature(expected_modules[name])
        ):
            raise ValueError(
                f"Native model computation changed at {name or '<root>'}; choose backend='torch'"
            )

    weights = {}
    for name, tensor in model.state_dict().items():
        if name.startswith("auxiliary_heads."):
            continue
        if tensor.device.type != "cpu" or tensor.dtype != torch.float32:
            raise ValueError(f"Native export requires CPU float32 weights: {name}")
        weights[name] = tensor.detach().contiguous().numpy()
    return (
        weights,
        model.embedding_dimensions,
        model.global_state_embedding_dimensions,
        model.num_heads,
        isinstance(model, skynet.RichEquivariantSkyNet),
        isinstance(model, skynet.RichBoardEquivariantSkyNet),
        model.policy_normalization == "groups",
    )


def export_model(model):
    from .backend import native

    return native.Model(*model_parameters(model))
