# AI Treasure Hunter | Q-learning and Value Iteration

From the repository root, run `python -m gui`. Where PowerShell scripts are enabled, `.\run-gui.ps1` also works. See [installation](../README.md#installation) for dependencies.

## Q-learning

Choose **Q-Learning** and select **Constant Epsilon** or **Epsilon Decay**. Decay starts at 1.0, multiplies by 0.997 after each episode and stops at 0.05 by default. The GUI multiplier ranges from 0.900 to 1.000. The minimum cannot exceed the initial rate. **Epsilon** charts the actual episode rates. Switching schedules recalls the previous initial rate for each mode.


1. Select a map and hover over the settings for explanations. Map names describe the existing map IDs. Train Agent starts a fresh Q-table. Changes to training settings invalidate the old results. Reset keeps your settings.
2. In Paths, the four most recent completed episodes appear at each 50-episode update. The brightest trail is the newest. Green means small treasure, gold means big and red means timeout. Hide trails removes this overlay.
3. Heatmap counts the initial state once per episode and every state returned by `step()`, including repeated positions and terminal states. Brightness scales with the square root of the visit ratio, `sqrt(visits / peak visits)`. Hover over any non-wall tile to inspect the exact count and Q-values in the left panel.
4. Policy shows all actions tied for the maximum using full precision. Displayed numbers are rounded. Hollow dots mark states without action updates, including states reached only on the last allowed move. With alpha zero all states remain untrained. Terminal states have no actions.
5. The reward chart shows raw episode totals and the trailing 50-episode mean. Discovery shows percentages over the trailing 100 episodes. Rolling statistics start at the first complete window. The upper counters cover the whole run.
6. Evaluate Agent returns to Paths and draws the greedy evaluation in cyan. The bottom card shows totals for the full evaluation while the playback counter follows the robot. Speed changes only playback. Evaluation preserves the existing random tie-breaking, so repeated evaluations can differ.

## Value Iteration

Select **Value Iteration**, adjust gamma and the trap penalty, then click **Solve Map**. Gamma must be below 1. The GUI caps it at 0.99. The solver uses the environment's transitions and returns the number of sweeps, the start value and the state values. **Values** replaces the visit heatmap. Hover over a cell for its state value and action values. **Policy** shows all best moves. **Evaluate Policy** follows the first best move in the order up, right, down, left.

Both evaluation cards show the full reward sum and the discounted return from the start cell. Episodes that time out show **None** for treasure.

F11 toggles fullscreen. Escape returns to windowed mode or closes the window if already windowed.

## Implementation and checks

The solver worker returns a completed value table and action values. The training worker owns the `Training` instance during training and publishes copied snapshots. Only the most recent four paths are retained per snapshot. The main thread drains pending updates, draws the newest one and calls the step-limited `evaluate()` method when you select **Evaluate Agent** after training. All Pygame operations run on the main thread. The console and experiments leave the optional `on_episode` callback unset.

Run `python -m tests.check_gui` from the repository root. The checks use the SDL dummy display, compare all maps against seeded reference runs, and regenerate these Map 03 screenshots with seed 42, 500 episodes, alpha 0.23, gamma 0.96, epsilon 0.35 and trap penalty -17.

Run `python -m unittest tests.test_algorithms` for schedule, gamma range and solver integration checks.

[Training paths](../docs/screenshots/paths.png) | [Heatmap](../docs/screenshots/heatmap.png) | [Policy and inspector](../docs/screenshots/policy.png) | [Evaluation](../docs/screenshots/dashboard.png)

[← Back to the main project README](../README.md)
