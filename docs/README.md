# City Plaza (live web game)

Run `python -m anomaly.cli playtest` in anomaly/ (serves this directory on http://127.0.0.1:8765/ and saves playtest logs), or serve it statically with `python -m http.server 18761 --bind 127.0.0.1 --directory docs` from the repository root and open http://127.0.0.1:18761/ (append `?autotest` or `?role=hider&autotest` for a scripted smoke game). WebGL 2 and internet access for Pyodide and NumPy are required.

The game uses the export's model/ and py/, plus sound.js and play.css (base CSS). The scene is cached after loading. A separate animated crowd pass keeps runners visible over stations. The camera projects the ground to the cell grid used by pointer input. No private practice view is available here.

## Asset sources

City Plaza and Castle Courtyard use [Rectangular Paving](https://polyhaven.com/a/rectangular_paving) and [Cobblestone 02](https://polyhaven.com/a/cobblestone_02) from Poly Haven (CC0). The 1K diffuse textures are stored in assets/polyhaven/.

All GLBs and their matching texture maps are Kenney CC0 assets from [shorepine/kenney](https://github.com/shorepine/kenney/tree/3694c6879e487c108f55677be7dd2ca75b07cc3b/3d). Subdirectory names match the upstream packs.

- City Commercial and City Roads provide buildings, parasols, lights, streets and paving.
- Fantasy Town, Nature and Coaster provide the fountain, market stalls, sculpture, foliage, hedges and benches.
- Car provides the taxi and van. Mini Characters provides the animated pedestrians.
- Map themes (human playtest only, never used for training): Pirate and Watercraft (Pirate Harbor), Holiday (Winter Market), Graveyard (Haunted Graveyard), Castle with Fantasy Town (Castle Courtyard), and Space (Moon Base). Only the models each theme lists in plaza.js were downloaded, with their texture maps. Same upstream commit as above.
- Three.js 0.180.0 and GLTFLoader are bundled in three.js under the included MIT license.

There is no build step. Check play, pause, movement, pulses, tracking, accusations and restart after changes to the exported web game.

## Camera controls

Each case opens on the entire plaza in landscape. The display rotates the grid a quarter turn counterclockwise, keeping simulation coordinates and logs unchanged. On phones, turn sideways to use the full window with controls on the right. Turn back to restore the regular layout. Full requests native fullscreen and landscape orientation where supported.

Scroll the mouse wheel or pinch with two fingers to zoom from 1x to 4x. Drag the plaza to pan. Tap the top-right minimap to inspect an area at 2x from the full view, or drag it to pan while zoomed in. Mint outlines the visible area, amber squares mark stations and white dots show runners. Selecting a runner follows them in yellow. In Hider mode your runner is highlighted. Manual panning suspends following. Focus the minimap and use arrow keys to pan or Enter to resume following.

## Detective controls

Tap a runner to see their footprints or select them for Accuse or Push. Tap the ground to aim a push pulse. Right-click a runner to toggle a suspicion mark. Actions apply on the next tick. Keyboard controls are A for Accuse, P for Push, T for Track, L for Pull, Space for play or pause and F for full screen.

Rewind pauses the simulation. Scrub the last 15 ticks, then choose Live to return to the current position. Press Play to resume. The final shot requires confirmation. After termination the report shows the actual route, credit ticks and investigation history. Replay shows the entire case. The timeline is indexed by frames, starting with the spawn frame. An action at tick t produces frame t+1.

The local record awards 40 XP for catching the Hider or 20 for preventing escape at the deadline, plus 15 for a first-shot catch. Ranks advance at 100, 350 and 800 XP. Daily case uses the UTC date as a seed and four NPCs. Its first completion each day counts. The record lives in browser local storage.

## Map themes (visual only)

Choose Map in the settings card, or open `?map=city|harbor|winter|haunted|castle|space`. Every new case switches maps and alternates day and night. The 12-case cycle shows each theme in both lighting modes. Manual changes set the starting point for the next case. The browser remembers the next scene across reloads. A map URL opens that theme in daylight. Every theme dresses the same exported grid: the walls, the six station cells, spawns, rules and the trained Hider do not change. Only models, ground colours, lighting and station names differ. The station letters A–F keep their cells in every theme, for example the Fountain cell becomes the Watchtower in Pirate Harbor. Themes are for human playtests and play no part in training or evaluation.

## Crowd animation (visual only)

While playing, each move is animated over the whole tick interval, so runners walk without stop-and-go. Turning, the walk/idle blend and the walk cycle (driven by distance walked) are smoothed. Two runners within 2 cells of each other for two ticks in a row greet and chat with speech bubbles. If both stand still, they face each other, wave, then nod or shake their heads. All of this is computed in the page from the public positions of the recorded frames. It never calls the simulator or uses an RNG, so it does not change the game and says nothing about who the Hider is.

## Rule variant

The game loads rules.json and plaza_game.py alongside the exported Python package. A final miss terminates before movement as OUT_OF_GUESSES, with the same loss payoff as an escape. plaza_game.py turns it on through the simulator flag `detector.last_miss_ends` (off in every training/benchmark config except `configs/mobile_plaza.yaml`, which trains the AI Detector under the same rule). Run `python -m pytest -q test_plaza.py` here to test the variant with the current export.

## Playing the Hider

Choose Hider in the role menu (or open `?role=hider`). You control one runner (gold ring, "YOU"); the mission card shows your three stations in order, and the next one is highlighted on the map. Tap a cell to walk there (shortest path, one step per tick), or use the arrows / WASD, QEZC for diagonals and S or the Stay button to wait. Stand on a station for 3 ticks to credit it, then survive 5 more ticks to escape. The trained AI Detector (model/detector.npz) acts on public observations only, the same ones a human Detector sees. You win by escaping or when the Detector's last guess misses; if the clock runs out before you escape, the Detector wins.

## Optional movement sharing

See [Worker setup and dataset export](../collection/README.md). When configured, **Share gameplay to improve AI agents** applies from the next case. Only the separate opt-in movement dataset is eligible for future agent improvement. No earlier logs are uploaded. The local playtest server operates independently.

## Local playtest logs

Each case is recorded by playlog.js (schema `anomaly.playlog/1`): setup (seed, crowd, rules, models, geometry), every tick (your action, the AI action, public positions, events, and in Hider mode your own mission state), UI inputs with timestamps, and the result with the revelation. The browser keeps the last 40 cases in local storage (Settings → Download logs as .jsonl, or Clear). Started with `python -m anomaly.cli playtest`, the page also posts each case to the local server, which writes `anomaly/runs/playtests/logs/` and a replay under `replays/` for the web/ viewer. A case left mid-game is saved as abandoned. `python -m anomaly.cli playtests [files.jsonl]` prints a table and writes summary.csv. Enter a tester name in Settings to tag cases. Logs are for observing human play only.
