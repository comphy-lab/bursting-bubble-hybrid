# The runs behind the figures

What was given to each program, for every run of this code that a figure or table of the paper uses.
Figure numbers are those of the draft of 1 January 2027. The stored states are not here: they are too large.
Without them a run has to be started from t = 0.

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
- All first stages start from the same state at t = 0, sha256 `f6ce373b...`. Step 1 of the main README made the same file again, byte for byte.
- `CaseNo` only numbers a run and was set to 1000 everywhere.

## Necks and jets: `commands.csv`

One row per finite-element run, or per part of a run that was carried on. `code` is the tag to check out, `start` the
state it read, `options` every other option. Where the start is another row, that run stored it. The command is

    run_handover.py START OPTIONS --out FOLDER        # tags hybrid-* and twofluid-*, and main
    run_bursting.py CASE --restart-from START OPTIONS --out FOLDER        # tags gasfree-*

`record` says where the options were read: the input record the run wrote itself, its log, or the launch list. For seven gas-free jets (surface
tension 0.125 to 5.657) the options are recorded and the tag is inferred.
`main d70f018` is a commit of `main`: the jet at Oh 0.030 with 20 cells and the largest cut, 4.92e-4, was carried on with it.
