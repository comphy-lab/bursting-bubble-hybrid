# The runs behind the figures

What was given to each program, for every run of this code that a figure or table of the paper uses.
Figure numbers are those of the draft of 1 January 2027. The saved states are not here. Each stage
writes the states that the next one starts from, so a run is made from t = 0 on; "Start states" in the main README gives the order.

## Collapses: `collapses.csv` and `collapses/`

One row per collapse; the name gives Oh and the cells per radius of curvature. The folder of that name holds

- `leg1.params`, `leg2.params`, ...: `case.params` of the first stage, one file per leg;
- `second-stage.params` and `hybrid.params`: the two input files of the second stage.

To follow a collapse, start leg 1 from the state at t = 0 with `drillstate` `0 0 0 0`. Stop at the first time in `stop_times`, continue from the
last `restart` with the next file, and set `TSNAPFAC` to the first factor in `factors` from there on; and so on. The second stage
starts from the snapshot in `second_stage_from`. `frame` is the time of the state at r_n = 0.0144 that went to the
finite-element code. `processes` are the MPI processes that were booked; another number gives other last digits.

- Names with `L17` or `L16` are Basilisk runs to a small neck at that finest level. They and `0.050-10` start from a stored state of an older run
  in [Bursting-Bubble](https://github.com/comphy-lab/Bursting-Bubble), folder `papers/basilisk-drivers`; only the second stage is here.
- All first stages start from the same state at t = 0, sha256 `f6ce373b...`. Step 1 of the main README, with `examples/first-stage.params`, made the same file again, byte for byte.
  With `leg1.params` of a collapse that has another `MAXlevel` one gets another state.
- `CaseNo` only numbers a run and was set to 1000 everywhere.

## Necks and jets: `commands.csv`

One row per finite-element run, or per part of a run that was carried on. The name of a jet is `jet-Oh-cells-cut`, and `.1`, `.2` are its parts.

- `code`: the tag to check out. `main d70f018` is a commit of `main`: the jet at Oh 0.030 with 20 cells and the largest cut, 4.92e-4, was carried on with it.
- `start`: the state it read, or the run that stored it. `start_file`: the name of that file; `start_t`, `start_r_j`: its time and radius of the jet base. For five parts of
  jets with changed surface tension the file is not recorded, only its r_j: take the state that your run stored nearest to that r_j.
- `options`: every other option. `figures`: where the run is drawn, or is a part of what is drawn.

`tools/rerun.py NAME` runs a row again; `tools/rerun.py --all` checks that every row has its version, its options in that version and its start.
Written out, the command is

    run_handover.py START OPTIONS --out FOLDER        # tags hybrid-* and twofluid-*, and main
    run_bursting.py CASE --restart-from START OPTIONS --out FOLDER        # tags gasfree-*

A state of the finite-element code is not one file: beside `states/NAME.dump` it needs its `.json`, and one folder up the mesh it names in `_gmsh/`; a jet that is
carried on also needs `transfer.json` and `events.jsonl`.

`record` says where the options were read: the input record the run wrote itself, its log, or the launch list. For seven gas-free jets (surface
tension 0.125 to 5.657) the options are recorded and the tag is inferred: they use `--snapshot-tau`, which is new in it. That they ran with one thread,
with pyoomph f912ac1 and with singular-jets-gravity 1b273dc is inferred from a run of the same set. Two jets with gas wrote their options but not
their versions, `jet-sigma1-first` (Oh 0.030, cut 5e-4) and `jet-0.045-10-6e-05`: the tag and pyoomph are recorded in the log and script of the jobs, the commit
of singular-jets-gravity is inferred. For these nine the Python packages in `pins.lock` are inferred too. The compiler is not known for the two with gas; GCC 13.2 is
inferred for the seven without. For `nogas-jet-5e-5`, a check that is not drawn, the options are inferred too.
