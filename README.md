# Chi-square test and residuals: table size and sample size

Code for the simulation study "The Chi-Square Test and Residuals in Contingency Tables: Effects of Table Size and Sample Size."

Run with Python 3.13, NumPy 2.5, SciPy 1.18, pandas, and matplotlib. Seeds are fixed in the scripts. The last argument of the simulation scripts is the number of processes.

```
python3 theory_checks.py out/theory
python3 exp1_gate.py 1500 out/exp1 2
python3 exp2_map.py 200 99 out/exp2_map.csv 2
python3 theta_check.py 150 99 out/theta_check.csv 2
python3 calib_check.py 150 out/calib_check.csv 2
python3 analysis.py out
python3 make_figures.py out figures
```

`theory_checks.py` includes the 4,000-table check in Section 2.2 (`result2_drift.csv`). `exp2_map.py` also computes a few methods that are not reported in the paper.

For the mobility table, export the data from R with `write.csv(as.data.frame(occupationalStatus), "occupationalStatus.csv")` and run `python3 illustration_mobility.py occupationalStatus.csv out/illustration`.

`PROTOCOL.md` is the protocol fixed before the main runs. Its third part, on column-proportion tests, is not reported in the paper.

License: MIT
