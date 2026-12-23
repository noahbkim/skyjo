# Experiment index

For “have we tried this?”, pick a question or search by checkpoint, intervention, or metric. The entries cover selected studies from October 2026 onward. Each gives the finding or study state and a source. A checkpoint number is specific to its training run.

| Question | What we have learned | Find the study |
| --- | --- | --- |
| Which models learned more for the compute? | A 204k warm start beat the original 99k CP37 in a time-calibrated match. The equal-experience endpoint was less decisive. | [Training, capacity, and replay](training.md) |
| Do extra prediction targets help win games? | Round-score and doubling supervision helped the small model early. Five extra objectives left the winner unresolved at the end of the larger CP13 continuation. | [Auxiliary objectives and game data](auxiliaries.md) |
| Do better round-end estimates change play? | Averaging 100 reveals halved baseline CP15’s regret on exact final placements. On endings that could continue, a score head changed some moves and its win-credit advantage over the original search remained unresolved. | [Round endings and value](round-endings.md) |
| What does more search buy, and what makes it faster? | On exact endgames, CP26 and the 1M student both improved through 8,192 visits. In full games, deeper search helped CP37. CP13's 2,048-vs-512 comparison remained unresolved. CP26 earned 50.88% win credit at 8,192 vs 512 visits [48.00, 53.66]. | [Search, behavior, and throughput](search.md) |

From the repo root, `rg -in -g '!README.md' 'settlement sweep' docs/experiment-index/` returns the matching entry with its evidence links. For an unlisted idea, search report filenames first with `rg --files --no-ignore --max-depth 4 .runs -g '*.md' | rg -i 'keyword'`. The historical handoff headings cover older investigations.

Win credit includes half a win for a tie. Bracketed win-credit intervals are paired 95% intervals for the evaluated players.

The findings are part of the repository. Evidence links under `.runs/` refer to private files on the research machine and will not open in a fresh checkout. For public evidence and methods, see [topic reviews](../experiments.md#findings). For historical context, see the [research overview](../../.runs/research-notes/2026-11-24-research-overview.md). For the latest recorded progress, use the [status command](../experiments.md#common-experiment-tasks). [How to record a finding](../experiments.md#recording-a-finding)
