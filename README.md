# drivebot

Drives a car through single-player **GTA San Andreas** using only what is on the screen.
Pick a destination on a web map; it finds itself from the in-game radar, plans a route on the
game's road network and drives there with ordinary key presses. No mods, no injected code, and
no machine learning to train.

- **Sees** the radar: matches it against the full map to get position and heading.
- **Plans** on the game's own road graph: lanes, one-way streets, a time cost for sharp turns.
- **Drives** like a racing driver: a racing line inside its lane, brake points worked out backwards from
  every apex, less braking while turning in, throttle as the bend opens. All of it is drawn on the map.
- **Copes:** bridges short radar losses and stops on long ones; when stuck it backs up, goes around what is
  in the way, or takes another road.
- **Tests itself** without the game, in the browser or over hundreds of random routes in seconds.

Measured in the game, in a calibrated Infernus without traffic:

| Route | Style | Length | Time | Average | Top speed |
|---|---|---|---|---|---|
| Downtown Los Santos | fast | 965 m | 53 s | 64 km/h | 86 km/h |
| Downtown Los Santos | max | 965 m | 35 s | 96 km/h | 170 km/h |
| San Fierro hills | fast | 966 m | 52 s | 66 km/h | 84 km/h |
| San Fierro hills | max | 966 m | 30 s | 113 km/h | 179 km/h |
| Las Venturas Strip | max | 1,843 m | 54 s | 119 km/h | 178 km/h |
| Los Santos to Las Venturas | fast | 3,273 m | 161 s | 73 km/h | 130 km/h |
| Los Santos to Las Venturas | max | 3,273 m | 106 s | 109 km/h | 209 km/h |

None of these runs damaged the car. In the simulator, about one random route in ten still goes more than 4.5 m
wide in `max`, so expect contact on roads that have not been tried.

## Limits

- **It is blind to everything but the radar.** It does not see cars, people or walls, and notices them
  only by running into them. Traffic is off by default.
- Backing up and going around obstacles is tested in the simulator. In the game it has not been needed yet.
- **Single-player only.** It checks the running game and refuses to start if a multiplayer client or an
  anti-cheat is loaded. Most servers ban automation, and support for them is out of scope.
- Windows, the original 1.0 US `gta_sa.exe`, and two displays (the game only offers its
  windowed mode when a second display is attached).

## Setup

You need your own copy of the game. Nothing from it is in this repository.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy config.example.toml config.toml
```

Set `dir` under `[game]` in `config.toml` to your game folder, then build the map from your game files:

```powershell
.\.venv\Scripts\python.exe -m drivebot setup
```

## Use

| Command | What it does |
|---|---|
| `python -m drivebot launch` | Starts the game in a window and loads save slot 1 |
| `python -m drivebot drive` | Web map with driving, at `http://127.0.0.1:8765/` |
| `python -m drivebot watch` | The same map with live position only; never presses a key |
| `python -m drivebot testbench` | Live testbench in the browser, without the game |
| `python -m drivebot sim` | Drives many routes without the game and scores them |
| `python -m drivebot tune` | Searches for the fastest safe settings for your car, without the game |
| `python -m drivebot benchmark` | The same routes in the real game |
| `python -m drivebot car infernus` | Has the game park a car of that name and gets in |
| `python -m drivebot calibrate NAME` | Measures the current car's steering, acceleration, brakes, grip and top speed |

Get into a car, run `drive`, click a destination, press **Drive there** and click the game window.
Keys are only sent while the game is in front. If you switch away, the game pauses and the drive
continues when you come back.

## Customise

Everything is in `config.toml`; [config.example.toml](config.example.toml) lists every setting with its
default. Misspelled settings are reported, not ignored.

- **Style:** `style = "calm"`, `"normal"`, `"fast"`, `"race"` or `"max"`. `max` has
  no limits of its own and uses everything the car profile allows, so calibrate first. Any value under `[drive]` overrides the style.
- **Car:** sit in a car, run `calibrate mycar`, then set `car = "mycar"`. Profiles are small files in `cars/`.
- **Side of the road:** a negative `lane_offset` drives on the left.
- **Keys, window, monitor, port:** `[keys]`, `[game]`, `[web]`.
- **Routes:** add your own to [benchmarks/routes.toml](benchmarks/routes.toml).

## Testbench

Try a change without the game first. `testbench` opens the map with a simulated car: watch the brake points,
change style or car, speed up time, put blocks on the road or switch the radar off. `sim` runs the same
driving code over many routes:

```powershell
.\.venv\Scripts\python.exe -m drivebot sim
.\.venv\Scripts\python.exe -m drivebot sim --random 300 --style fast
.\.venv\Scripts\python.exe -m drivebot sim sf-hills --vision
```

- `--random N` drives N random routes anywhere on the map; `--seed` picks a different set.
- `--spread` makes the car differ from its profile, as a real one does (15% by default).
- `--trouble` adds walls, blocked roads and moments without radar.
- `--vision` draws the radar every tick and reads it back with the real localizer. Slower, so use one short route.
- A run fails if the car leaves its line by more than 4.5 m, or with `--trouble` if it does not arrive. Each failure is saved as a picture in `build/sim/`.

The simulator has no slopes or kerbs, so confirm with `benchmark` in the real game. That reuses a
running game: it starts it, loads the save or finds a car only if needed, and otherwise moves and repairs
the car in place. Game memory is used there to set up and score a run, never to drive.

Unit tests (those that need the game's files skip themselves without them):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -t . -s tests
```

## How it works

| File | Role |
|---|---|
| `minimap.py`, `tracker.py` | Radar picture to position and heading |
| `radar.py`, `paths.py` | Map, sprites and road graph from the game's files |
| `route.py`, `planner.py` | Route search and the racing line; picks the fastest of several complete plans |
| `driver.py` | Racing plan, steering, pedals, key pulses |
| `pilot.py` | What to do each tick, and recovery from trouble |
| `drive.py`, `server.py`, `web/` | The live loop and the web map |
| `guard.py` | The single-player check |
| `harness/` | Simulator, browser testbench, in-game benchmark, calibration |
| `scripts/` | Collecting and scoring radar samples |

## Licence

[MIT](LICENSE). Not affiliated with Rockstar Games or Take-Two. The radar crops in `tests/fixtures` are
screenshots used for testing.
