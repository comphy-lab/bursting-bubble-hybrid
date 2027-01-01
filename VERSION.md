# basilisk-approach-v2

Basilisk, second stage: collapse up to the state the finite-element code starts from.

Used for: every hybrid jet that starts from a stored state of this stage. The README on `main` lists the figures.

The tag `basilisk-approach` holds this code without one line in `basilisk/approach/hyout.h`: here the viscous solver starts each step with at most
8 sweeps per cycle. Equations and tolerance are the same. The runs had this line.

This is a version kept as it ran. Some comments and help texts were reworded for this repository; the code is the same.
The branch `main` holds the maintained version, the README and `sources.csv`, which gives the sha256 of every file before and after.
