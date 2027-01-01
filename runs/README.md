# The runs behind the figures

What was given to each program, for every run of this code that a figure or table of the paper uses.
Figure numbers are those of the draft of 1 January 2027. The saved states are not here. Each stage
writes the states that the next one starts from, so a run is made from t = 0 on; "Start states" in the main README gives the order.

## Collapses: `collapses.csv`, `legs.csv` and `collapses/`

`collapses.csv` has one row per collapse; the name gives Oh and the cells per radius of curvature. The folder of that name holds

- `leg1.params`, `leg2.params`, ...: `case.params` of the first stage, one file per leg;
- `second-stage.params` and `hybrid.params`: the two input files of the second stage.

`legs.csv` has one row per leg and one for the second stage: the start, the stop (`until`), the factor `TSNAPFAC`, the MPI processes that were
booked ("not recorded" where we do not know), and the versions of Basilisk and GCC. `tools/collapse.py NAME` prints the commands made from it.

- A leg ends at the time in `until`. The `tmax` in our files is later, because a job script stopped the legs; `collapse.py` sets `tmax` to the time.
- The last leg ends when a neck as narrow as `until` is stored, whatever the time: `tools/state.py --wait` watches for it. `near_t` is when ours was there, as a record. The second stage starts from the stored state nearest to that neck.
- `0.030-15` changed the compiler and the number of processes at t = 0.48265625 (leg `1a` to `1b`), and its parameters only later, at t = 0.48359375 (leg `2`).
- In `collapses.csv`, `second_stage_from` and `frame` are the times of our two states: the start of the second stage, and r_n = 0.0144 for the finite-element code.
- Another number of processes gives other last digits.
- Names with `L17` or `L16` are Basilisk runs to a small neck at that finest level. They and `0.050-10` start from a stored state of an older run
  in [Bursting-Bubble](https://github.com/comphy-lab/Bursting-Bubble), folder `papers/basilisk-drivers`; only the second stage is here.
- All first stages start from the same state at t = 0, sha256 `f6ce373b...`. Step 1 of the main README, with `examples/first-stage.params`, made the same file again, byte for byte.
  With `leg1.params` of a collapse that has another `MAXlevel` one gets another state.
- `CaseNo` only numbers a run and was set to 1000 everywhere.

## Necks and jets: `commands.csv`

One row per finite-element run, or per part of a run that was carried on. The name of a jet is `jet-Oh-cells-cut`, and `.1`, `.2` are its parts.

- `code`: the tag to check out. `main 5a67a08` is a commit of `main`: it made the jets with gas and changed surface tension, and carried on the one with the same cut, 4.92e-4, and the surface tension kept.
- `start`: the state it read, or the run that stored it. `pick`: the radius (or time) by which to take that state from your own run.
- `stop`: for a part that ran past the start of the next one, or was stopped by our clock: where to stop it. Empty: it stops by its own options.
- `start_file`, `start_t`, `start_r_j`: name, time and radius of the jet base of our state, as a record.
- `options`: every other option. `figures`: where the run is drawn, or is a part of what is drawn.

`tools/rerun.py NAME` runs a row again, and a jet named without its part runs all its parts. Four parts (of `jet-0.03-20-6e-05` and `jet-0.03-10-6e-05`) start before the jet
base is there and have no radius to pick by: run these two jets whole.

`tools/rerun.py --check` reads every row with the option parser of its own version, and checks every start, every rule that picks it, every leg and its files. `SHA256SUMS` lists the files of
this folder: a change that still makes sense, such as another number in a file name, shows only there.

Written out, the command is

    run_handover.py START OPTIONS --out FOLDER        # tags hybrid-* and twofluid-*, and main
    run_bursting.py CASE --restart-from START OPTIONS --out FOLDER        # tags gasfree-*

A state of the finite-element code is not one file: beside `states/NAME.dump` it needs its `.json`, and one folder up the mesh it names in `_gmsh/`; a jet that is
carried on also needs `transfer.json` and `events.jsonl`.

`record` says where the options were read: the input record the run wrote itself, its log, or the launch list. For nine gas-free jets (surface
tension 0.125, 0.1768, 0.3536, 0.7071, 1.414, 2.828 and 5.657, and the two `nogas-*-surfaces`) the options are recorded and the tag is inferred: they use `--snapshot-tau`, which is new in it. That they ran with one thread,
with pyoomph f912ac1 and with singular-jets-gravity 1b273dc is inferred from a run of the same set. One jet with gas wrote its options but not
its versions, `jet-0.045-10-6e-05`: the tag and pyoomph are recorded in the log and script of the jobs, the commit
of singular-jets-gravity is inferred. For these ten the Python packages in `pins.lock` are inferred too. The compiler is not known for the one with gas; GCC 13.2 is
inferred for the nine without. For `nogas-jet-5e-5`, a check that is not drawn, the options are inferred too.

## Jets with gas and changed surface tension: Figs. 5 and D3

All start from one collapse, `0.030-20`. At the cut, and not before, the surface tension changes to S times its value.

| Cut | Neck | S | Runs |
|---|---|---|---|
| 4.92e-4 | `neck-0.03-20-large` | 0, 0.125, 0.1768, 0.25, 0.3536, 0.5, 0.7071 | `jet-0.03-20-0.000492-sigmaS`, parts `.1` and `.2` |
| 4.92e-4 | the same | 1 | `jet-0.03-20-0.000492`, parts `.1` (tag `hybrid-397d214`) and `.2` |
| 4.92e-4 | the same | 1.414, 2, 2.828, 4, 5.657, 8 | `jet-0.03-20-0.000492-sigmaS`, one run |
| 1.83e-4 | `neck-0.03-20-all` | 0 | `jet-0.03-20-0.000183-sigma0`, parts `.1` and `.2` |
| 1.83e-4 | the same | 1 | `jet-0.03-20-0.000183`, parts `.1` to `.4` (tag `hybrid-397d214`) |

So `-sigma0.2` is part 2 of the jet with S = 0, and `-sigma0.25.1` is part 1 of the one with S = 0.25.

- **Why two parts below S = 1.** Near the cut the time step keeps the capillary limit of the surface tension before the cut. From r_j = 0.0010 on, the limit at the neck of the gas pocket follows S (`--pocket-step-sigma`), which lets the step grow.
- **S = 0.125.** Our first try stopped in part 1, before the jet base was there, because the interface folded beside the axis. Its part 2 stopped at once. The same commands gave a sound jet the second time, and only that one is listed and drawn. If yours stops there, run it again.
- **S = 0 at the larger cut.** It was set to end at r_j = 0.0348. We stopped it by decision at 0.0300806, because the figures need it only to 0.03. That is no failure. You can stop there too.
- **Recorded:** the commit 5a67a08 (checked at each start, without local changes), every option, Python 3.13.14, the packages in `pins.lock`, GCC 15.2.0, two threads. pyoomph is recorded as the package installed, commit f912ac1. The code of singular-jets-gravity is equal to commit 1b273dc, file by file.
- **Start states:** `states.csv` has the name, size and sha256 of each of ours. They show which state it was. The states themselves are not public, and yours will have other bytes.
- **Left out of `options`:** the limit of the running time of our jobs, which none reached, and `--state-wall-s 1500`, which stores a state every 25 minutes.
- **Running time**, both parts together: 1 to 7 hours at the larger cut, 24 for S = 0 to where we stopped it, and 14 for S = 0 at the smaller cut.
- **Not known:** whether a repeat gives the same jet to the end. With two threads, two runs of the same command differ in the last digits after some steps.

From these runs to the rows of the figures: `reduction/tension_set.py` in [the repository of the figures](https://github.com/comphy-lab/singular-bursting-bubbles-paper-figures).
