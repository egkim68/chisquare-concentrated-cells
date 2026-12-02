# Chi-square test and residuals: table size and sample size

Code for the simulation study "The Chi-Square Test and Residuals in Contingency Tables: Effects of Table Size and Sample Size."

## Requirements

Python 3.13 with NumPy 2.5, SciPy 1.18, pandas, and matplotlib. Seeds are fixed in the scripts, so the results can be reproduced exactly.

## Files

| File | Content |
|---|---|
| `theory_checks.py` | Numerical checks, including the 4,000-table check of unperturbed cells |
| `exp1_gate.py` | Experiment 1: chi-square test versus the cell test |
| `exp2_map.py` | Experiment 2: which cells are flagged (also computes a few methods not reported in the paper) |
| `theta_check.py` | Experiment 2 repeated with theta = 1.5 and 3 |
| `calib_check.py` | Monte Carlo cutoff with 99 versus 999 simulated tables |
| `illustration_mobility.py` | Occupational mobility example |
| `analysis.py` | Summary tables and hypothesis tests H1-H6 |
| `make_figures.py` | Figures 1 and 2 |
| `PROTOCOL.md` | Protocol fixed before the main runs (the parts on column-proportion tests, Result 4, Experiment 3, H7, and H8, are not reported in the paper) |

## Running

The last argument of the simulation scripts is the number of processes.

```
python3 theory_checks.py out/theory
python3 exp1_gate.py 1500 out/exp1 2
python3 exp2_map.py 200 99 out/exp2_map.csv 2
python3 theta_check.py 150 99 out/theta_check.csv 2
python3 calib_check.py 150 out/calib_check.csv 2
python3 analysis.py out
python3 make_figures.py out figures
```

For the mobility example, export the data from R with

```
write.csv(as.data.frame(occupationalStatus), "occupationalStatus.csv")
```

and run `python3 illustration_mobility.py occupationalStatus.csv out/illustration`.

## License

MIT
