# AI Treasure Hunter | Q-learning simulator

From the repository root, run `python -m gui`. Where PowerShell scripts are enabled, `.\run-gui.ps1` also works. See [installation](../README.md#installation) for dependencies.

## Demonstration

1. Select a map and hover over the settings for explanations. Map names describe the existing map IDs. Train Agent starts a fresh Q-table. Changes to training settings invalidate the old results. Reset keeps your settings.
2. In Paths, the four most recent completed episodes appear at each 50-episode update. The brightest trail is the newest. Green means small treasure, gold means big and red means timeout. Hide trails removes this overlay.
3. Heatmap counts the initial state once per episode and every state returned by `step()`, including repeated positions and terminal states. Brightness scales with the square root of the visit ratio, `sqrt(visits / peak visits)`. Hover over any non-wall tile to inspect the exact count and Q-values in the left panel.
4. Policy shows all actions tied for the maximum using full precision. Displayed numbers are rounded. Hollow dots mark states without action updates, including states reached only on the last allowed move. With alpha zero all states remain untrained. Terminal states have no actions.
5. The reward chart shows raw episode totals and the trailing 50-episode mean. Discovery shows percentages over the trailing 100 episodes. Rolling statistics start at the first complete window. The upper counters cover the whole run.
6. Evaluate Agent returns to Paths and draws the greedy evaluation in cyan. The bottom card shows totals for the full evaluation while the playback counter follows the robot. Speed changes only playback. Evaluation preserves the existing random tie-breaking, so repeated evaluations can differ.

F11 toggles fullscreen. Escape returns to windowed mode or closes the window if already windowed.

## Implementation and checks

The training worker owns the `Training` instance during training and publishes copied snapshots. Only the most recent four paths are retained per snapshot. The main thread drains pending updates, draws the newest one and calls the step-limited `evaluate()` method when you select **Evaluate Agent** after training. All Pygame operations run on the main thread. The console and experiments leave the optional `on_episode` callback unset.

Run `python -m tests.check_gui` from the repository root. The checks use the SDL dummy display, compare all maps against seeded reference runs, and regenerate these Map 03 screenshots with seed 42, 500 episodes, alpha 0.23, gamma 0.96, epsilon 0.35 and trap penalty -17.

[Training paths](../docs/screenshots/paths.png) | [Heatmap](../docs/screenshots/heatmap.png) | [Policy and inspector](../docs/screenshots/policy.png) | [Evaluation](../docs/screenshots/dashboard.png)

[← Back to the main project README](../README.md)
