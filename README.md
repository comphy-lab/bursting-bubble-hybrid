# Hybrid method for bursting bubbles

A bubble at a free surface bursts, its cavity collapses, the neck closes on the axis and a jet rises.
Close to the closure the length scales become too small for one fixed method. Here a Basilisk
simulation (volume of fluid, adaptive mesh) follows the collapse. A finite-element code with a moving
sharp interface, built on [pyoomph](https://github.com/comphy-lab/pyoomph), takes over near the neck,
cuts it at a chosen radius and follows the jet. Both parts are axisymmetric, with liquid and gas and
without gravity.

Units: lengths in bubble radii R, velocities in V = (σ/(ρR))^½, times in R/V, pressures in σ/R.
Oh = μ/(ρσR)^½ is the Ohnesorge number of the liquid, r_n the neck radius, r_j the radius of the jet
base. The gas has 1e-3 of the density and 0.02 of the viscosity of the liquid.

**If you come from the paper on singular Worthington jets:** the recipe of every run is under
[Run again what is behind a figure](#run-again-what-is-behind-a-figure). The figures, their data and the record of which run
drew which curve are in [singular-bursting-bubbles-paper-figures](https://github.com/comphy-lab/singular-bursting-bubbles-paper-figures).
The runs with Basilisk alone are in the folder `papers/basilisk-drivers` of [Bursting-Bubble](https://github.com/comphy-lab/Bursting-Bubble).

**The finite-element part needs one more repository:** the library
[singular-jets-gravity](https://github.com/comphy-lab/singular-jets-gravity), see [Install](#install).
The Basilisk part is complete.

## The method in steps

1. **State at t = 0.** A serial Basilisk run turns the shape in `basilisk/DataFiles` into a volume fraction and stores it.
2. **First stage** (`basilisk/first-stage.c`). Collapse with a set number of cells per radius of curvature of the interface. The finest level allowed is set anew at given times.
3. **Second stage** (`basilisk/approach.c`, `hy.h`, `hyout.h`). Restart when the neck is about 0.023 wide, with a mesh centred on the neck. States are stored at fixed neck radii.
4. **Handover** (`fem/run_handover.py`). The state at r_n = 0.0144 becomes a finite-element state: the interface is rebuilt from the volume fractions, the velocity is transferred and made divergence-free by one very short implicit step.
5. **Neck.** The finite-element code follows the closing neck and stores states at the radii asked for.
6. **Cut and jet.** The neck is cut at one of these radii. The gas between two round caps becomes liquid, the pocket below stays as gas, and the jet is followed to the wanted r_j.

Two variants use the same code. The surface tension can be changed at the cut (`--sigma`). A gas-free
mode (`fem/run_bursting.py`) has a free surface at zero pressure and needs no Basilisk state.

## Contents

| Path | Content |
| --- | --- |
| `basilisk/` | the two stages, their headers and the shape at t = 0 |
| `fem/run_handover.py` | neck, cut and jet from a Basilisk state or a stored neck |
| `fem/run_bursting.py` | gas-free mode, from t = 0 or a stored state |
| `fem/bursting_fem/` | the solver package both runners share |
| `examples/` | parameter files of one run: Oh = 0.025, 20 cells per radius of curvature |
| `runs/` | input files and commands of every run behind a figure |
| `tools/collapse.py` | prints the commands of one collapse: every leg, when to stop, which state to take |
| `tools/rerun.py` | runs again a neck or a jet of `runs/commands.csv`, with the tag and the options it had |
| `tools/state.py` | finds the stored state nearest to a neck radius, a radius of the jet base, or a time |
| `tools/check.py` | checks a clone and says what is missing |
| `tools/neck.py` | neck radius and height in a Basilisk state |
| `tools/compare_code.py` | compares the executable code of two files or folders |
| `tests/test_merge.py` | software tests without a simulation |
| `pins.lock`, `uv.lock` | versions the runs were made with; the lock file `uv` installs from |
| `sources.csv`, `versions.csv` | the tagged versions: sha256 of every file; commits and figures |

## Install

[uv](https://docs.astral.sh/uv/), and the Python of the runs, 3.13.14:

    uv python install 3.13.14
    uv sync --python 3.13.14

The build of pyoomph downloads the current releases of CLN and GiNaC, so these two are not pinned. On 1 January 2027 they were
CLN 1.3.8 and GiNaC 1.8.10, and the installation passed `tools/check.py`. The CLN release of our runs was not recorded.

The library is not installed. Check it out at this commit, in `libs/`:

    git clone https://github.com/comphy-lab/singular-jets-gravity libs/singular-jets-gravity
    git -C libs/singular-jets-gravity checkout 1b273dc990952be0a32e7f67853bec6374c73cb3

A checkout elsewhere is found through `GRAVITY_COLLAPSE_SRC`, set to its `src` folder.

Basilisk: `qcc` from [comphy-lab/basilisk-C](https://github.com/comphy-lab/basilisk-C) and an MPI compiler. The runs used two releases:
v2026-05-21 with GCC 11.2.0, and v2026-07-20 with GCC 15.2.0 and 13.3.0 (the collapses `0.030-15` and `0.028-20`).
The solver sources of the two releases are identical; the compiler `qcc` is not, so equal digits are not guaranteed.

Then see what is missing:

    uv run python tools/check.py --build

## Run

One thread is enough for a finite-element run: `export OMP_NUM_THREADS=1`. Every run needs its own new
folder.

### 1. State at t = 0

    cd basilisk
    qcc -D_DEFAULT_SOURCE=1 -O2 -disable-dimensions -Isrc-local first-stage.c -o first-stage-serial -lm

In a new folder: a copy of `DataFiles`, `examples/first-stage.params` as `case.params`, and no file `restart`. Run
`first-stage-serial case.params`. It stores the state at t = 0 as `restart`; stop it then. All published collapses start from
this one state (sha256 `f6ce373b...`), whatever their Oh and mesh. With the parameter file of another collapse the finest level at
t = 0 can differ, and so does the state. `distance.h`, which builds the
shape, does not work with MPI, so this step is serial.

### 2. First stage

    CC99='mpicc -std=gnu99' qcc -D_DEFAULT_SOURCE=1 -D_MPI=1 -O2 -disable-dimensions -Isrc-local first-stage.c -o first-stage -lm

In a new folder: `examples/first-stage.params` as `case.params`, the state at t = 0 as `restart`, and
the drill state

    echo "0 0 0 0" > drillstate

The drill state holds four latches of the mesh rule: jet formed, rule armed, tip pinched off, jet base
seen off the axis. All are zero at t = 0. The code rewrites the file with every state it stores.

    mpirun -np 32 ./first-stage case.params

`examples/legs.txt` sets the finest level at given times. Each line is a time, a level and a factor on the
interval between stored states. Set `tmax` in `case.params` to the time: the run then stops there by itself, and nothing else changes. Then set `MAXlevel`,
`drillMaxlevelFocus` and `drillMaxlevelBelow` to the level and `drillRelaxLevel` to 13, export the
factor as `TSNAPFAC`, and start again from the last `restart`. `NODETMP` names a folder on
local storage for the checked copy of each stored state; the default is the run folder.

Stop when a stored state has a neck of about 0.023:

    uv run python tools/neck.py intermediate/snapshot-*       # time, r_n and z_n of each
    uv run python tools/state.py . --r-n 0.0234               # the one nearest to this neck

### 3. Second stage

    CC99='mpicc -std=gnu99' qcc -D_DEFAULT_SOURCE=1 -D_MPI=1 -O2 -Wall -disable-dimensions -Isrc-local approach.c -o approach -lm

In a new folder: `examples/second-stage.params` as `case.params`, the chosen state as `restart`, and
`examples/hybrid.params` with `hyRn0` and `hyZn0` from `tools/neck.py`. Then

    echo "0 0 0 1" > drillstate
    mkdir dumps
    mpirun -np 32 ./approach case.params

The state for the finite-element code is `dumps/rn0.01440-t...`. A file `STOP` ends the run cleanly;
the stored runs were stopped once `dumps/rn0.00510-t...` was there.

### 4. Neck

    uv run python fem/run_handover.py dumps/rn0.01440-tTIME --out runs/neck --pocket none \
        --before 0.000172,0.000155 --gas 1 --oh 0.025 --gas-viscosity 0.8333333333333334

`--before` lists the neck radii at which to store a state (`neck-r0.000155.npz`). `--gas-viscosity` is
Oh/0.03: it keeps the viscosity ratio of the two fluids at 0.02. Without it the gas keeps the
viscosity it has at Oh = 0.03.

### 5. Cut and jet

    uv run python fem/run_handover.py runs/neck/neck-r0.000155.npz --fem-state --cut 0.000155 --pocket full \
        --cut-extend --gas 1 --oh 0.025 --gas-viscosity 0.8333333333333334 --r-j-end 1.7e-3 --out runs/jet

- `--sigma S` changes the surface tension from the cut on (1: unchanged, 0: none).
- `--land 1e-3,2e-3` meets these values of r_j with a step and stores them.
- `--resume runs/jet/states/NAME.dump` continues a jet; give every other argument as before.
- `--cut-thread` with `--pocket none` cuts a gas thread that has no neck.

Each run writes `transfer.json` (what was transferred, with budgets), `collapse.txt` (one row per
step), `events.jsonl`, profiles, fields and restart states.

### Gas-free mode

    uv run python fem/run_bursting.py fem/cases/bursting_oh0p03.json --out runs/gas-free --check
    uv run python fem/run_bursting.py fem/cases/bursting_oh0p03.json --out runs/gas-free

`--check` stops after the checks of the input. `--restart-from STATE.dump` continues a stored state,
with `--sigma` and `--viscosity-factor` if they are to change there. `--help` lists every option.

## Run again what is behind a figure

`runs/` names every run, its version, its options and its start: the recipe. Running it needs computing resources. A collapse in
Basilisk takes hours to days on 24 to 96 cores; a neck or a jet takes one thread, for most jets 1 to 16 hours.

**Start states.** They are not stored here, and no step needs a stored file: each stage starts from a state that the stage before it
writes. Make the state at t = 0 (step 1), run the first stage to a neck of about 0.023, the second to 0.0144, then the neck, then
the jet. Without gas the program builds the start itself.

**From one stage to the next, go by radius.** A file name such as `final_0001.dump` depends on when a run was stopped. Our names are in the tables as a
record only. `tools/state.py FOLDER --r-n 0.0236` (or `--r-j`, `--t`) prints the stored state of your run nearest to that point, and refuses one that is more than 5 % off.
`tools/rerun.py` uses it when `--start` is a folder. It takes no Basilisk state after closure for a neck. If your run went past the neck between two stored states, or closed first, it
says from which state to go back.

| Stage | Stop | State for the next stage |
| --- | --- | --- |
| first, each leg | at the time in `runs/legs.csv` | the last `restart` |
| first, last leg | as soon as a neck that narrow is stored (radius there, 0.022 to 0.025), not at a time | the snapshot nearest to it, before closure |
| second | neck 0.0051 | the one at r_n = 0.0144 |
| neck | the last radius of `--before` | the one named by the cut |
| jet | `--r-j-end` | nearest to the r_j at which ours went on |

**A collapse.** This prints every command, leg by leg, with the stop, the number of processes and the choice of the state; it starts nothing:

    uv run python tools/collapse.py 0.030-20

**A neck or a jet.** One command. It checks the tag out, takes the options from `runs/commands.csv`, picks the state and starts the program of that tag:

    uv run python tools/rerun.py neck-0.03-20-all --start out/0.030-20/second --out neck
    uv run python tools/rerun.py jet-0.03-20-6e-05 --start neck --out jet        # all nine parts, run as two
    uv run python tools/rerun.py jet-0.03-20-0.000492-sigma0.5 --start neck --out jet-half        # surface tension halved at the cut
    uv run python tools/rerun.py nogas-collapse --out collapse                   # without gas, from t = 0: needs no state
    uv run python tools/rerun.py nogas-neck --start collapse --out nogas-neck
    uv run python tools/rerun.py nogas-sigma4 --start nogas-neck --out sigma4

Without `--out` it says what the run needs and starts nothing. Our jets were carried on in up to 18 parts. Most parts only went further
with the same options; `rerun.py` runs those as one. A single part, `jet-0.03-20-6e-05.7`, can be run as well (`--help`). Keep each folder as the run left it, because
a state needs the mesh and the records beside it.

**Tried:** every program builds; the state at t = 0 comes out equal; the first steps of a first stage, a second stage, necks and jets with and without gas agree with ours. **Not tried:** any run to its end, the chain from one stage to the next as a whole, and the jets with gas and changed surface tension at 20 cells (`jet-0.03-20-*-sigma*`).

## Versions behind the figures

Every version a figure used is kept under a tag, as it ran. Comments, docstrings and two help texts
were reworded where they held private notes; the rest of the code is the same. `sources.csv` gives
the sha256 of each file before and after. `tools/compare_code.py` is the comparison that was used. Figure
numbers are those of the draft of 1 January 2027.

| Tag | What it is | Figures |
| --- | --- | --- |
| `gasfree-collapse` | Gas-free finite-element solver: collapse from t = 0 to a closing neck | Figs. D1, D2, D3, E1; Table D1 |
| `gasfree-closing-v2` | Gas-free solver: closing neck, cut at 5e-4 and jet | Figs. D1, D2, D3; Table D1 |
| `gasfree-closing-v4` | Gas-free solver: smaller cuts and coarser meshes | Figs. D1, E1 |
| `gasfree-tension-v1` | Gas-free solver: surface tension kept or switched off after the cut | Figs. D1, D2, D3; Table D1 |
| `gasfree-tension-v2` | Gas-free solver: reduced surface tension after the cut | Fig. D2 |
| `gasfree-tension-v3` | Gas-free solver: raised surface tension, states stored at given times | Figs. D2, D3; Table D1 |
| `gasfree-tension-v4` | Gas-free solver: viscosity changed at a restart | Fig. D2 |
| `hybrid-dd2ab10` | Hybrid solver, commit dd2ab10 of 25 December 2026 | none |
| `hybrid-2baef1b` | Hybrid solver, commit 2baef1b of 26 December 2026 | none |
| `hybrid-26d54b5` | Hybrid solver, commit 26d54b5 of 26 December 2026 | none |
| `hybrid-8b70748` | Hybrid solver, commit 8b70748 of 26 December 2026 | none |
| `hybrid-746290b` | Hybrid solver, commit 746290b of 26 December 2026 | Figs. 4, 6, A2; Table B1 |
| `hybrid-25058b9` | Hybrid solver, commit 25058b9 of 26 December 2026 | Figs. 4, 6, A2; Table B1 |
| `hybrid-397d214` | Hybrid solver, commit 397d214 of 26 December 2026 | Figs. 4, 5, 6, A1, A2, A3, B1, D1, D3, E1; Tables A1, B1 |
| `hybrid-fdf99c5` | Hybrid solver, commit fdf99c5 of 27 December 2026 | Figs. 6, A2; Table B1 |
| `twofluid-tension-v1` | Two-fluid jet with surface tension changed at the cut | none |
| `twofluid-tension-v2` | As v1, with a restart state at given wall-clock intervals | none |
| `twofluid-tension-v3` | As v2, with the step limit at the pocket's neck for the tension of the run | none |
| `twofluid-tension-v4` | As v3, with a lower limit of the element size that grows with the jet | none |
| `twofluid-tension-v5` | As v2, without the capillary step limit | none |
| `basilisk-oh0.030-5cells` | Basilisk driver of the collapse at Oh 0.030 with 5 cells per radius of curvature | Figs. 4, A1, A3 |
| `basilisk-first-stage-v1` | Basilisk, first stage: collapse from t = 0, with checked saved states | none |
| `basilisk-first-stage-v2` | Basilisk, first stage: as v1, with an adjustable first interval between saved states | Figs. 4, 5, 6, A1, A2, A3, B1, D1, D3, E1; Tables A1, B1 |
| `basilisk-approach` | Basilisk, second stage: collapse up to the state the finite-element code starts from | none |
| `basilisk-approach-v2` | Basilisk, second stage, as it ran: as basilisk-approach, with at most 8 sweeps of the viscous solver at the start of a step | Figs. 4, 5, 6, A1, A2, A3, B1, D1, D3, E1; Tables A1, B1 |

`basilisk-approach` is kept as published but is not what ran: it lacks the limit of 8 sweeps of the viscous solver at the start of a step. The equations and
the tolerance are the same. The runs that used this stage used `basilisk-approach-v2`, and `main` has the limit too.

The library singular-jets-gravity is the same for all of them. The `hybrid-*` and `twofluid-*` tags, and commit 5a67a08 of `main`,
import one function from a commit of singular-geometry-collapse that is not published. That function is in `fem/nodeshift.py`,
unchanged, and nothing else of the library is needed. `tools/rerun.py` supplies it; to run such a version by hand, copy the file to
`singular_geometry/twofluid_newton.py` in a folder on `PYTHONPATH`.

`basilisk-oh0.030-5cells` holds the driver alone. It is the same code as `papers/basilisk-drivers/driver-3.c` of
[Bursting-Bubble](https://github.com/comphy-lab/Bursting-Bubble), and needs two headers from there: `src-local/adapt_wavelet_limited.h`, and
`papers/basilisk-drivers/params-2.h` under the name `params.h`. The README of that folder gives the whole command.

The tags `hybrid-dd2ab10`, `hybrid-2baef1b`, `hybrid-26d54b5` and `twofluid-tension-v1` to `-v3` and `-v5` made jets with changed surface tension from a collapse with 5 cells.
They stood in Figs. 5 and D3 of earlier drafts and are in no figure now. The jets that replaced them have 20 cells and ran with `main` at commit 5a67a08. The commands of the older ones
are in `runs/commands.csv` of commit b088ef6.

This table holds where a tag's own `VERSION.md` or commit message names other figures: those follow an older numbering.
Which run drew which curve is recorded in `records.csv` of
[the repository of the figures](https://github.com/comphy-lab/singular-bursting-bubbles-paper-figures). The figures named here and in `runs/commands.csv` are made from it, and its `tools/check.py` compares them.

### What `main` changes

`main` is `hybrid-fdf99c5` (the version `hybrid-397d214` plus `--cut-thread`) with these parts merged in
by hand:

- from `twofluid-tension-v1` to `-v3`: `--sigma-step`, `--land`, `--state-wall-s`, `--pocket-step-sigma`;
- from `gasfree-tension-v4`: the gas-free runner with `--sigma`, `--snapshot-tau`, `--viscosity-factor`;
- new: `--max-steps` in `run_handover.py`, the search for the library, `fem/nodeshift.py` in place of a second library, and the
  pyoomph pin read from this repository.

The numerics of both modes are kept where they differed. The capillary step limit of the gas-free mode
does not follow the surface tension; that of the hybrid does above 1. The second, narrower attempt to
join a gas fold near the axis is on in the hybrid and off in the gas-free mode.

Left in their tags only: `--floor-line` (`twofluid-tension-v4`, a failed test), `--no-capillary-step`
(`twofluid-tension-v5`, a check), `--no-cut-taper` (`gasfree-collapse`), and the older cut rules of `gasfree-collapse` and
`gasfree-closing-v2`. A jet whose state was written with one of the first two is refused by `--resume`; continue it with its tag.

Compared with `twofluid-tension-v1` to `-v3`, `main` also has these parts of `hybrid-fdf99c5`:

- the closed end of a gas pocket accepts an old top that crosses itself;
- after a refused later cut, the wait of ten steps survives a restart;
- on the first mesh, which is thrown away, a node may lie up to one element outside the stored state when its velocity is interpolated;
- the output also has the axial speed 25 neck radii above and below the neck, and the terms of the stress balance at its wall.

The first two can change a run in which the pocket breaks up or a later cut is refused. The short comparisons below stop before that.

`basilisk/first-stage.c` differs from the runs in one place: every process now decides to stop when the kinetic energy
passes its limits or, with `drillStopAtTipPinch=1`, when the tip pinches. Before, only the first one did, and a run with MPI then hung.

## Origin of the Basilisk files

`approach.c`, `first-stage.c`, `params.h` and `Bo0.0000.dat` come from
[Bursting-Bubble](https://github.com/comphy-lab/Bursting-Bubble) at commit 9534af4, which is not on its
branch `main`. `adapt_wavelet_limited.h` is the file on that `main` (ae5f4bf), with one comment reworded.
`adapt_wavelet_band.h` adds a lower limit of the level to it. Both follow an idea and a first version
by C. Pairetti (Basilisk sandbox). `hy.h` and `hyout.h` were written for this method.

## What can be repeated

- With Basilisk alone: steps 1 to 3.
- With the library as well: every step, and the gas-free mode.
- The saved states and the output of our runs are not in this repository. The recipe makes them.

## Known gaps

- `main` has passed `tools/check.py`. It has also repeated the first 12 to 21 steps of four stored runs: a neck, a jet, a jet with
  the surface tension changed at the cut, and a jet without gas. Interface position, speeds, volume and kinetic energy agree
  to 2e-7 or better, the first two runs to 1e-11. No run has been repeated in full. For a result behind a figure, use the tag.
- Basilisk versions: proved for the second stage and for all programs built with v2026-07-20, by building the same program again. For the first
  stage of the other collapses the source and the version are on record, but the program itself was not checked again.
- The jets with gas and changed surface tension: the code, its commit, the options and the start states are recorded, but no repeat of one was made.
- The legs of the first stage are started by hand, or by a job script made from `tools/collapse.py`.
- The number of processes changes the last digits of a Basilisk run. A repeat is not expected to be equal digit for digit.

## Licence

GPL-3.0, see `LICENSE`. pyoomph, Basilisk and Bursting-Bubble are under the same licence.

## Credits

- `basilisk/src-local/adapt_wavelet_limited.h` follows C. Pairetti's
  [file of the same name](https://basilisk.fr/sandbox/pairetti/bag_mode/adapt_wavelet_limited.h) in the
  Basilisk sandbox: the largest level depends on the position. The change was applied again to Basilisk's own
  `adapt_wavelet` as it stood on 2 July 2026. The original names no licence of its own.
- `basilisk/src-local/adapt_wavelet_band.h` is the same file with a smallest level that is enforced, added here.
- [Basilisk](https://basilisk.fr) is by S. Popinet and collaborators, GPL-3.0.
- [pyoomph](https://github.com/pyoomph/pyoomph) is by C. Diddens, D. Rocha and M. de Wildt, GPL-3.0. The version used is
  commit f912ac1 of [comphy-lab/pyoomph](https://github.com/comphy-lab/pyoomph).
