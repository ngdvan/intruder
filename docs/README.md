# City Plaza (live web game)

Serve this directory with `python -m http.server 18761 --bind 127.0.0.1 --directory docs` from the repository root. Open http://127.0.0.1:18761/ (append `?autotest` for a scripted smoke game). WebGL 2 and internet access for Pyodide and NumPy are required.

The game uses the export's model/ and py/, plus sound.js and play.css (base CSS). The scene is cached after loading. A separate animated crowd pass keeps runners visible over stations. The camera projects the ground to the cell grid used by pointer input. No private practice view is available here.

## Asset sources

All GLBs and their matching texture maps are Kenney CC0 assets from [shorepine/kenney](https://github.com/shorepine/kenney/tree/3694c6879e487c108f55677be7dd2ca75b07cc3b/3d). Subdirectory names match the upstream packs.

- City Commercial and City Roads provide buildings, parasols, lights, streets and paving.
- Fantasy Town, Nature and Coaster provide the fountain, market stalls, sculpture, foliage, hedges and benches.
- Car provides the taxi and van. Mini Characters provides the animated pedestrians.
- Three.js 0.180.0 and GLTFLoader are bundled in three.js under the included MIT license.

There is no build step. Check play, pause, movement, pulses, tracking, accusations and restart after changes to the exported web game.

## Detective controls

Select a name or open Notebook from a runner's menu. The three suspicion levels and personal notes are local to the case. Right-click a runner for a high suspicion mark. Pin up to three names and compare station visits in observed ticks. Predictions resolve on the next entry, including a return after leaving. No mission credit is known during play.

Rewind pauses the simulation. Scrub the last 15 ticks, then choose Live to return to the current position. Press Play to resume. The final shot requires confirmation. After termination the report shows the actual route, credit ticks and investigation history. Replay shows the entire case. The timeline is indexed by frames, starting with the spawn frame. An action at tick t produces frame t+1.

The local record awards 40 XP for catching the Hider or 20 for preventing escape at the deadline, plus 15 for a first-shot catch. Correct predictions add 5 each, up to 15 per case. Ranks advance at 100, 350 and 800 XP. Daily case uses the UTC date as a seed and four NPCs. Its first completion each day counts. The record lives in browser local storage.

## Rule variant

The game loads rules.json and plaza_game.py alongside the exported Python package. A final miss terminates before movement as OUT_OF_GUESSES, with the same loss payoff as an escape. This variant does not affect the exported base simulator, training, or benchmark. Run `python -m pytest -q test_plaza.py` here to test the variant with the current export.

