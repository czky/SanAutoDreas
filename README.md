# SanAutoDreas

**A self-driving car for single-player GTA San Andreas that sees only what you see.**

[![tests](https://github.com/czky/SanAutoDreas/actions/workflows/tests.yml/badge.svg)](https://github.com/czky/SanAutoDreas/actions/workflows/tests.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab)
![Windows](https://img.shields.io/badge/platform-Windows-0078d4)
[![MIT](https://img.shields.io/badge/licence-MIT-35d07f)](LICENSE)

[![The car drives from Los Santos to San Fierro, with the live map beside it](docs/images/ls-to-sf-preview.webp)](docs/videos/ls-to-sf.mp4)

Pick a destination on a web map. The program finds itself by reading the small radar on the screen, plans a
racing line with a brake point for every corner, and drives there by pressing keys. No mods, no injected code,
and no neural network to train.

- **13 km in 6:45.** Five routes through three cities, flat out, at up to 209 km/h. [See them all](#the-runs).
- **Knows where it is on the road to about half a metre** at full speed, from a picture 160 pixels wide.
- **Brakes like a racing driver:** as late as the car allows, easing off towards the apex.
- **Testbench in the browser:** try ideas without starting the game, or drive hundreds of routes in seconds.

## The runs

Filmed in the game with an Infernus in the `max` style, without traffic. Each video shows the real drive beside
the live plan: red is braking, green is accelerating, numbers are corner speeds in km/h.

| Route | Distance | Time | Average | Top speed | Damage |
|---|---|---|---|---|---|
| [Los Santos to San Fierro](#los-santos-to-san-fierro) | 5.88 km | **2:58.1** | 119 km/h | 205 km/h | 0.8% (a scrape) |
| [Los Santos to Las Venturas](#los-santos-to-las-venturas) | 3.23 km | **1:45.6** | 110 km/h | 209 km/h | none |
| [Las Venturas Strip](#las-venturas-strip) | 1.82 km | **0:55.0** | 119 km/h | 178 km/h | none |
| [Downtown Los Santos](#downtown-los-santos) | 0.94 km | **0:35.2** | 96 km/h | 170 km/h | none |
| [San Fierro hills](#san-fierro-hills) | 0.94 km | **0:31.5** | 108 km/h | 178 km/h | none |

### Los Santos to San Fierro

The long one: beach front, coast road, forest and a tunnel, from one city to the next.

<table>
<tr>
<td width="50%"><a href="docs/videos/ls-to-sf.mp4"><img src="docs/images/ls-to-sf-preview.webp" alt="Los Santos to San Fierro: the drive in the game beside the live map" width="100%"></a></td>
<td width="50%"><a href="docs/images/ls-to-sf-map.jpg"><img src="docs/images/ls-to-sf-map.jpg" alt="Los Santos to San Fierro in the web app: route, brake points and speed" width="100%"></a></td>
</tr>
<tr>
<td align="center"><a href="docs/videos/ls-to-sf.mp4">Watch the full run (2:58)</a></td>
<td align="center">The plan in the web app</td>
</tr>
</table>

| Time | Planned | Average | Top | Sharp corners | Off line, max | Damage |
|---|---|---|---|---|---|---|
| **2:58.1** | 2:38.5 | 119&nbsp;km/h | 205&nbsp;km/h | 13 | 4.2&nbsp;m | 0.8% (a scrape) |

### Los Santos to Las Venturas

Motorway north across the bridge, then nine quick corners through the city.

<table>
<tr>
<td width="50%"><a href="docs/videos/ls-lv-motorway.mp4"><img src="docs/images/ls-lv-motorway-preview.webp" alt="Los Santos to Las Venturas: the drive in the game beside the live map" width="100%"></a></td>
<td width="50%"><a href="docs/images/ls-lv-motorway-map.jpg"><img src="docs/images/ls-lv-motorway-map.jpg" alt="Los Santos to Las Venturas in the web app: route, brake points and speed" width="100%"></a></td>
</tr>
<tr>
<td align="center"><a href="docs/videos/ls-lv-motorway.mp4">Watch the full run (1:45)</a></td>
<td align="center">The plan in the web app</td>
</tr>
</table>

| Time | Planned | Average | Top | Sharp corners | Off line, max | Damage |
|---|---|---|---|---|---|---|
| **1:45.6** | 1:35.1 | 110&nbsp;km/h | 209&nbsp;km/h | 9 | 3.1&nbsp;m | none |

### Las Venturas Strip

The length of the Strip, flat out between the casinos, with a tight finish.

<table>
<tr>
<td width="50%"><a href="docs/videos/lv-strip.mp4"><img src="docs/images/lv-strip-preview.webp" alt="Las Venturas Strip: the drive in the game beside the live map" width="100%"></a></td>
<td width="50%"><a href="docs/images/lv-strip-map.jpg"><img src="docs/images/lv-strip-map.jpg" alt="Las Venturas Strip in the web app: route, brake points and speed" width="100%"></a></td>
</tr>
<tr>
<td align="center"><a href="docs/videos/lv-strip.mp4">Watch the full run (0:55)</a></td>
<td align="center">The plan in the web app</td>
</tr>
</table>

| Time | Planned | Average | Top | Sharp corners | Off line, max | Damage |
|---|---|---|---|---|---|---|
| **0:55.0** | 0:48.8 | 119&nbsp;km/h | 178&nbsp;km/h | 2 | 2.8&nbsp;m | none |

### Downtown Los Santos

City blocks with right-angle corners, and a fast kink in between taken at about 130 km/h.

<table>
<tr>
<td width="50%"><a href="docs/videos/ls-downtown.mp4"><img src="docs/images/ls-downtown-preview.webp" alt="Downtown Los Santos: the drive in the game beside the live map" width="100%"></a></td>
<td width="50%"><a href="docs/images/ls-downtown-map.jpg"><img src="docs/images/ls-downtown-map.jpg" alt="Downtown Los Santos in the web app: route, brake points and speed" width="100%"></a></td>
</tr>
<tr>
<td align="center"><a href="docs/videos/ls-downtown.mp4">Watch the full run (0:35)</a></td>
<td align="center">The plan in the web app</td>
</tr>
</table>

| Time | Planned | Average | Top | Sharp corners | Off line, max | Damage |
|---|---|---|---|---|---|---|
| **0:35.2** | 0:31.3 | 96&nbsp;km/h | 170&nbsp;km/h | 3 | 2.7&nbsp;m | none |

### San Fierro hills

Up and down steep streets, through a tunnel, and along the seafront.

<table>
<tr>
<td width="50%"><a href="docs/videos/sf-hills.mp4"><img src="docs/images/sf-hills-preview.webp" alt="San Fierro hills: the drive in the game beside the live map" width="100%"></a></td>
<td width="50%"><a href="docs/images/sf-hills-map.jpg"><img src="docs/images/sf-hills-map.jpg" alt="San Fierro hills in the web app: route, brake points and speed" width="100%"></a></td>
</tr>
<tr>
<td align="center"><a href="docs/videos/sf-hills.mp4">Watch the full run (0:31)</a></td>
<td align="center">The plan in the web app</td>
</tr>
</table>

| Time | Planned | Average | Top | Sharp corners | Off line, max | Damage |
|---|---|---|---|---|---|---|
| **0:31.5** | 0:27.9 | 108&nbsp;km/h | 178&nbsp;km/h | 2 | 4.6&nbsp;m | none |

The long route touches something at the same place near San Fierro each time it is driven this fast. In the
simulator about one random route in ten goes more than 4.5 m wide in `max`, so expect contact on roads that
have not been tried. The `fast` style is calmer: Los Santos to Las Venturas takes it 2:41.

## How it works

```mermaid
flowchart LR
  A[Screen] --> B[Read the radar]
  B --> C[Position and heading]
  D[Road graph and ground map] --> E[Routes, racing line, brake points]
  C --> F[Pilot]
  E --> F
  F --> G[Key presses]
```

1. **Where am I?** The radar is cut out of the picture and turned by the little "N" on its rim. It is then
   matched against the whole map. If an icon covers the N, the rotation is found from the map picture itself. The
   readings are then blended with what the pressed keys should have made the car do, sliding included.
2. **Where to?** Several routes are searched on the game's road graph. Each is worked out down to the last
   brake point, and the fastest wins. In `max`, the line uses the whole width of the real road, as found in the
   game's collision files, and keeps away from lamp posts and kerbs.
3. **How fast?** Every bend has a speed the tyres allow. Going backwards from it gives the latest point to brake.
   Slopes count, as do hilltops, where the car gets light, and the zones in which the game thickens the air.
   Rain takes a quarter of the grip: the car notices from how it answers the keys, and plans its speeds again.
4. **Drive.** Keys are all or nothing, so 20 times a second about a hundred key sequences are tried on a model of
   the car. The one that stays closest to the line at the planned speed is pressed.
5. **Trouble?** Short radar losses are bridged, long ones end with the handbrake. When stuck it backs up, goes
   around what is in the way, or takes another road.

The limits are measured, not guessed. `calibrate` throws a car about on a runway and fits a tyre model to it. For
the Infernus that gives 23 m/s² of cornering, 26 m/s² of braking, and wheels that lock: it cannot brake and turn at
the same time, so it does most of its braking before the bend.

## Quick start

You need Windows, Python 3.12 or newer, two displays (the game only offers its windowed mode with a second one
attached) and your own copy of the original 1.0 US version of the game.

```powershell
git clone https://github.com/czky/SanAutoDreas.git
cd SanAutoDreas
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy config.example.toml config.toml
```

Set `dir` under `[game]` in `config.toml` to your game folder. Then build the map from your game files, once:

```powershell
python -m drivebot setup
```

Try it without the game:

```powershell
python -m drivebot testbench
```

Or in the game:

```powershell
python -m drivebot launch
python -m drivebot car infernus
python -m drivebot drive
```

Open `http://127.0.0.1:8765/`, click a destination, press **Drive there** and click the game window. Keys are only
sent while the game is in front. If you switch away, the game pauses, and the drive goes on when you come back.

## Commands

All start with `python -m drivebot`.

| Command | What it does |
|---|---|
| `setup` | Builds the maps from your game files; takes about a minute |
| `launch` | Starts the game in a window and loads save slot 1 |
| `drive` | Web map with driving |
| `watch` | The same map with live position only; never presses a key |
| `testbench` | Drives a simulated car live in the browser |
| `sim` | Drives many routes with a simulated car and scores them |
| `tune` | Searches for the fastest safe settings for your car |
| `car NAME` | Has the game park a car, such as `infernus`, and gets in |
| `calibrate NAME` | Measures the current car and saves it as a profile |
| `benchmark` | Drives the routes in the game and scores them, each lap in an undamaged car; `--record` films them |

## Make it yours

Everything is in `config.toml`. [config.example.toml](config.example.toml) lists every setting with its default,
and misspelled ones are reported.

- **Style:** `calm`, `normal`, `fast`, `race` or `max`. The last one has no limits of its own and uses all the car
  has, so calibrate first. Any value under `[drive]` overrides the style.
- **Car:** get into one, run `calibrate mycar`, and set `car = "mycar"`. Profiles are small files in [cars/](cars).
- **Routes:** add your own to [benchmarks/routes.toml](benchmarks/routes.toml).
- **Everything else:** side of the road, racing line, how late to brake, keys, window, monitor, port.

## Testing without the game

The simulator runs the same planner and pilot as the game, with a car built from the measured profile. In the
runs above it was 1 to 9 seconds faster than the real thing.

```powershell
python -m drivebot sim --random 300 --style fast
python -m drivebot sim --random 60 --trouble
python -m drivebot sim sf-hills --vision
```

- `--random N` drives N random routes anywhere on the map; `--seed` picks a different set.
- `--spread` makes the car differ from its profile, as a real one does (15% by default).
- `--trouble` adds walls, blocked roads and moments without radar.
- `--rain` makes the roads wet. `benchmark` takes it too; without it, the weather is held dry to keep times comparable.
- `--vision` draws the radar every tick and reads it back. Slower, so use one short route.

A run fails if the car strays more than 4.5 m from its line, or with `--trouble` if it does not arrive. Each
failure is saved as a picture in `build/sim/`. There are slopes but no kerbs, so confirm with `benchmark`.

Unit tests, of which those that need the game's files skip themselves without them:

```powershell
python -m unittest discover -t . -s tests
```

## Limits

- **It is blind to everything but the radar.** It does not see cars, people or walls, and notices them only by
  running into them. Traffic is off by default.
- **Backing up** and going around obstacles is tested in the simulator. In the game it has not been needed yet.
- **Single-player only.** It checks the running game and refuses to start if a multiplayer client or an anti-cheat
  is loaded. Most servers ban automation, and support for them is out of scope.
- **It needs its time slice.** Keys are chosen 20 times a second. If other programs keep the computer too busy, it
  notices and drives slower.
- **Game memory** is read and written by the test tools, to place the car, turn traffic off and score a run. The
  driving itself never uses it.

## Code

| Part | Role |
|---|---|
| `minimap.py`, `tracker.py` | Radar picture to position and heading |
| `estimate.py` | Blending the readings with the car's own motion |
| `radar.py`, `paths.py` | Map, sprites and road graph from the game's files |
| `gamemap.py`, `ground.py` | The ground from the game's collision files: height, road, obstacles |
| `route.py`, `racing.py`, `planner.py` | Route search, racing line, choosing the fastest plan |
| `tyres.py` | How a car moves: one model for planning, driving, estimating and the simulator |
| `driver.py`, `foresight.py` | Speed plan, and choosing the keys by looking ahead |
| `pilot.py` | What to do each tick, and recovery from trouble |
| `drive.py`, `server.py`, `web/` | The live loop and the web map |
| `guard.py` | The single-player check |
| `harness/` | Simulator, testbench, benchmark, filming, calibration, tuning |
| `scripts/` | Collecting and scoring radar samples, shrinking videos |

All in the [drivebot](drivebot) package except the scripts.

## Licence

The code is under the [MIT licence](LICENSE). This is a fan project, not affiliated with Rockstar Games or Take-Two
Interactive. The game is not included; the videos and pictures of it are shown for illustration, and the game and
its artwork belong to their owners.
