"""Status: experimental. Purpose: Profile frozen self-play. Promote after review."""

import cProfile
import json
import pstats
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "reference/src"))
import numpy as np
import torch
from skyjo.experiments.contestants import ContestantConfig, load_model
from skyjo.experiments.generation import play_games_locally
from skyjo.search.configuration import SearchConfig


def profile():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    checkpoint = Path(__file__).parent / "inputs/checkpoint.pth"
    model = load_model(checkpoint)
    settings = {
        "embedding_dimensions": model.embedding_dimensions,
        "global_state_embedding_dimensions": model.global_state_embedding_dimensions,
        "num_heads": model.num_heads,
        "policy_normalization": model.policy_normalization,
    }
    config = ContestantConfig(
        iterations=128,
        temperature=0.25,
        search=SearchConfig(
            dirichlet_epsilon=0.25,
            c_puct=1.0,
            fpu_reduction=0.0,
            target_strategy="visits",
            group_root_noise=False,
        ),
    )
    kwargs = {
        "model_state_dict": model.state_dict(),
        "model_settings": settings,
        "model_player_config": config,
        "players": 2,
        "number_of_games": 4,
        "run_seed": 20261122,
        "first_game_index": 0,
        "auxiliary_objectives": model.auxiliary_objectives,
        "concurrent_games": 4,
    }
    start = time.perf_counter()
    cpu = time.process_time()
    profiler = cProfile.Profile()
    profiler.enable()
    games = play_games_locally(**kwargs)
    profiler.disable()
    result = {
        "wall_seconds": time.perf_counter() - start,
        "cpu_seconds": time.process_time() - cpu,
        "games": len(games),
        "positions": sum(len(r.history) - 1 for g in games for r in g.result.rounds),
        "parameters": sum(p.numel() for p in model.parameters()),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "settings": settings,
    }
    out = Path(__file__).parent / "results"
    (out / "baseline-profile.json").write_text(json.dumps(result, indent=2) + "\n")
    profiler.dump_stats(str(out / "baseline.prof"))
    with (out / "baseline-profile.txt").open("w") as f:
        pstats.Stats(profiler, stream=f).strip_dirs().sort_stats("cumtime").print_stats(
            55
        )
        pstats.Stats(profiler, stream=f).strip_dirs().sort_stats("tottime").print_stats(
            35
        )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    profile()
