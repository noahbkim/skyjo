# Interactive games and recordings

`skyjo.ui` is a Textual frontend over `simulation.session.GameSession`. The
session owns environment and action-selection RNGs and advances one engine
decision at a time. Each configured model seat has its own search RNG. Existing
batch simulation APIs and training replay datasets retain their contracts.

## Play against CP13

Run `uv run --locked --no-dev skyjo play` from the repository root and
select **Play**. Direct invocation with `python -m skyjo.ui` also works.
The second seat uses the bundled December 3 warm-start CP13
checkpoint and searches 512 iterations per decision with zero temperature and
no root noise. Choose **Below** or **Right** for the opening reveal. On a short
terminal, scroll inside the board pane to reach those buttons.

The preset selects **Prefer native C++** for CPU search and inference. On first
play, the app builds the extension and caches it for subsequent games. On macOS
the build uses the Xcode Command Line Tools and Accelerate. On Linux it needs a
C++17 compiler and BLAS development headers and libraries. If the native build
is unavailable, the app shows a notice and plays the same CP13 weights and
search settings using Python and PyTorch. [Native setup](../native_backend/README.md)

CP13 earned 56.9% win credit against the 99,484-parameter CP37 reference over
384 full games (paired 95% interval 51.9%–61.8%). Each seed was played from
both seats, with half credit for ties. CP13 scored 50.0% against the earlier
204k CP11 over another 384 games, so their relative strength is still unresolved.
The bundled file contains the inference weights from the 204,156-parameter
CP13 source checkpoint with SHA-256
`d3f7fd483552df4be8f5672b66ca2d287dd6457aa04195e391845a0ee95a77f3`.

To change the opponent, expand the second seat on the setup screen or pass a
matchup with `--preset`. For example, `--preset configs/interactive.toml`
selects the random opponent.

## Table controls

In **Play**, the AI starts thinking as soon as its turn begins. Each decision
takes effect as soon as it is ready, including the placement after drawing or
taking a card. On your turn, click a legal move or use `d`/`t` to draw/take,
`f`/`r` to flip/replace, then `1`–`9` or `a`–`c` for a slot.

Use **Left** and **Right** to review moves or `[` and `]` to jump between
rounds. The live game continues while you review. Your view stays on the
selected position when the AI adds a move. Press `l` or select **Live** to
follow the table again and play your next turn.

Press **U** or click **Undo** at the live table to take back the most recent human
decision, including any opponent moves that followed it. You can then choose a
different move. Repeating the same choices reproduces the same cards and model
replies. Press **U** again to go back another decision, even across rounds.
If you were reviewing earlier positions, press **L** to return live first.
The autosave updates to the restored position.

**Space** pauses or resumes the live game, even from an earlier position. If
you pause during a search, its result waits for you. At the paused live table,
**Right** shows the next AI proposal if it still needs computing. Press
**Right** again once the proposal is ready to apply it. Resuming applies a
ready proposal and continues the game.

**Watch** starts a game between automated seats. The speed selector sets how
often the table applies a ready move. You can review history while the players
continue. A saved recording opens paused. Use **Left** and **Right** to step
through snapshots or **Space** for timed playback at the selected speed.

Live games autosave under `.runs/interactive/`. **Escape** returns to setup
and `q` quits.

## Player diagnostics

Probability-only players continue to implement `get_action_probabilities(state)`.
For diagnostics, implement the optional `DiagnosticPlayer` protocol:

```python
from skyjo.simulation.decisions import DiagnosticSection, PlayerDecision


def get_decision(self, state, *, diagnostics=True):
    probabilities, evaluation = self.evaluate_once(state)
    sections = (
        (
            DiagnosticSection(
                "Evaluation",
                text="Values describe the state before the selected action.",
                metrics={"Confidence": evaluation.confidence},
                columns=("Candidate", "Score"),
                rows=tuple(evaluation.candidates),
            ),
        )
        if diagnostics
        else ()
    )
    return PlayerDecision(probabilities, sections)
```

Probabilities must be finite, nonnegative, normalized, and supported on legal
actions. Diagnostic values are JSON scalars (strings, numbers, booleans, null),
table rows match their columns, and numbers must be finite. Players supply data,
not Textual widgets. The app renders text literally. Diagnostics must come from
the actual decision evaluation, without additional searches or RNG consumption.
Committed decisions are copied so subsequent player calls cannot alter history.
Sections may include `row_actions`, a tuple aligned with table rows: legal action
indices identify individual action rows, while `None` identifies group summaries.
Indices must be integers in the engine action range. Omit this metadata or leave
it empty for ordinary tables. The renderer marks the exact committed action;
pending proposals have no selected action until the session samples a move.

After an AI move, the live table shows that move's diagnostics. The heading
identifies the player and the position searched. In history, each position
shows its own decision.

**Initial model predictions** shows each seat's forecast before search.
CP13 predicts full-game win probability, raw round points before doubling, and
the probability of doubling. Win probability includes shared credit for tied
games. Checkpoints with a charged-score head also show expected points after
penalties. Older recordings display the forecasts they saved.

**Win probabilities after search** shows how the search evaluates each seat.
**Search actions** highlights the move played and shows its selection probability,
visit count, estimated win probability and original model prior. Group rows
combine equivalent actions. Indented rows show the individual moves. Visits and
search values belong to the group. An unevaluated group displays `—` for its
search value.

Expand **Search debug details** at the bottom for the effective priors used
during search, visit shares, training probabilities and any replica standard
errors. This section also contains the exploration strategy, temperature and
iteration count. Native search records tree size and any restarts for deck
recycling. [Search strategies](search-strategies.md)

Policy players show model prior alongside their greedy selection distribution.
Group-normalized checkpoints select the symmetry group with greatest total
probability, then its representative action. Historical per-action checkpoints
retain individual-action argmax. The diagnostic text identifies which is used.
Probability-only and human decisions use a simple action/probability table.
Diagnostic tables fit the pane width. When the columns do not fit side by side,
they continue underneath with the seat or action label repeated. Widening the
terminal brings the columns back together. Numeric values retain nine significant
digits. Live games and saved recordings use the same layout.

At every terminal width, boards sit above full-width diagnostics in a two-column
grid. The board pane fits its content up to half the available content height,
then scrolls to reach additional seats and human controls. Diagnostics take the
remaining height.

The highlighted card distinguishes the available discard, a drawn card, and a
card taken from the discard. The draw-pile count excludes hidden board cards from
the engine's unseen pool; both the unseen total and hidden count are also shown.
If that pool has fewer cards than the hidden boards, the draw-pile display bottoms
out at zero; gameplay continues to follow the engine's existing recycling rules.

## Recording version 2

The public API is `simulation.recording.save(recording, path)` / `load(path)`,
with `to_dict` / `from_dict` for converters. The format has no Torch or Textual
dependency. JSON writes replace files atomically and reject nonfinite values.

Top-level fields:

| Field | Meaning |
| --- | --- |
| `format`, `version` | `skyjo.game-recording`, `2` |
| `created_at` | UTC ISO timestamp |
| `players` | Fixed seat order; name, kind, settings, and checkpoint paths/digests when applicable |
| `seed` | Session seed |
| `complete` | Whether the final frame ends the full game |
| `frames` | Chronological full-state snapshots |

Each frame contains `round_number` (one-based), `event` (`decision`, `round_end`,
or `game_end`), and the complete engine `state`: `game`, padded `table`, `deck`,
`players`, `turn`, `pending_card`, and `countdown`. Arrays are nested integer
lists. State remains in the engine's current-player orientation; rendering
converts to fixed seats. Card indices retain the engine's encoding, not printed
card values. Hidden cards are unknown until sampled by the engine.

A committed decision frame contains its actual `action` (engine mask index),
`probabilities` (28 entries), optional `training_policy` (28 entries), and optional
`diagnostics` sections. The action is sampled from `probabilities`; a separate
training policy supplies the learning target. When absent, learning uses the
action distribution. Both distributions must be normalized over legal actions,
but the chosen action may have zero probability in the training target. These
describe the frame's pre-action state. The next frame stores the observed resulting state.
An unfinished recording ends with an uncommitted decision snapshot, whose action
and probabilities are null. Diagnostics default to an empty list.
Optional diagnostic `row_actions` metadata is supported in both recording versions;
recordings without it continue to load and render their original sections.

Round/game-end frames have null actions and probabilities, explicit fixed-seat
`round_scores` and `cumulative_scores`, and `winners` (zero-based seat indices)
only at game end. A nonfinal round-end frame is followed by the next round's
initial decision snapshot. Initial dealing is already reflected in that snapshot.

Loading validates version, state dimensions/invariants, action legality,
probabilities, diagnostics, round ordering, and outcome consistency. Playback
reads snapshots; it does not verify stochastic transitions by resimulation.
Version-1 recordings remain readable, with no separate training policy. Unknown
versions fail explicitly. Model files are not required for playback.
Recordings are for inspection, not exact RNG continuation or game branching.

## Presets and execution

Each **Play** or **Watch** starts with a fresh random seed when the setup seed
field is blank. The table header and recording show the seed used. To repeat a
deal, enter that number in setup. In a preset, omit `seed` for random games or
set a nonnegative integer such as `seed = 0` for a fixed deal.

Version-1 matchup TOML contains 2–8 `[[seats]]` tables. Each seat uses
`name`, `kind` (`human`, `random`, `policy`, `search`), optional `checkpoint`,
`iterations`, `temperature`, `boundary_checkpoint`, `backend`, and
`[seats.search]` with the existing `SearchConfig` fields. The app resolves
checkpoint paths relative to the loaded preset and writes absolute paths when
saving a preset. The contestant factory validates model and search settings.

For search seats, `backend = "python"` runs the Python tree and PyTorch model.
This is the default for presets that omit the field. The bundled CP13 preset
sets `backend = "auto"` to prefer the native backend. Set `backend = "native"`
to require the compiled backend. Native search supports compatible two-player
models and sampled-chance PUCT with one search tree. Both backends can use
a bundled score model or an explicit `boundary_checkpoint` for round endings.
Select Python for other search strategies or larger tables. A live recording
stores the backend that actually played in the seat's `backend` field.

`uniform_group_priors = true` replaces the policy prior with equal probability
for every effective search group at every decision node. Model value estimates
remain in use. **Search actions** shows the original **Model prior**. Expand
**Search debug details** for the effective **Search prior** and the prior mode.
Use `dirichlet_epsilon = 0` for strictly uniform search priors; configured root
noise is otherwise mixed in as usual. If symmetry merging is disabled or falls
back for recycling safety, each legal action forms its own singleton group.

Checkpoint loading, native preparation and player evaluation run in Textual
thread workers. A live session evaluates one decision at a time against the
latest game state. Moving the history cursor changes only the displayed frame.
Leaving the table invalidates its callbacks if a worker is still finishing.
Player failures or invalid game data pause the live game and display the error.
If autosave cannot write its file, play continues in memory. Use **Save As**
to keep a copy in a writable folder.
Saves include every committed move through the live position, including moves
played while you reviewed an earlier frame.

Historical imports, experiment hooks, alternative-model analysis, and resuming
recordings are intentionally left for later work against this format.
