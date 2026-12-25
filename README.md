# SGD-KEW

Code for the paper "Near-Optimal Regret for Multi-Channel Autobidding under Budget and ROI Constraints".

SGD-KEW runs kernel exponential weights on each channel, updates the dual variables by SGD, and switches to a safe budget when a constraint may bind. The code calls this method `kewlin`. This repository contains the source code only.

## Requirements

Python 3.9 or later, with NumPy, SciPy and Matplotlib.

```
pip install -r requirements.txt
```

The scripts use one numerical thread per worker. Set `--workers` to fit the available CPU cores.

## Quick check

From the `code` directory:

```
python -I test_instances.py
python -I verify_theory.py
python -I demo.py
```

`test_instances.py` checks the conversion functions and the water-filling optimum. `verify_theory.py` checks the constructions in the lower-bound theorems and the grid proposition. `demo.py` runs SGD-KEW and SGD-UCB for 3000 periods on the Kink instance and prints regret divided by OPT.

## Reproduce the paper

From the `code` directory:

```
bash reproduce.sh
```

The script runs the seven test families, the estimator ablation, the sensitivity checks and the channel-scaling runs on Sparse and Dense. It then writes the tables and figures. Main runs write `results/main_*.jsonl`. Figures and table fragments are written to `paper/figures/`. Completed runs are skipped, so the script can be restarted.

A full run from scratch takes many hours on a desktop CPU. To run one family only, for example:

```
python -I run_experiments.py --stage main --family kink --methods "ucb,ucbfine,kewlin,fkm" --T 1000,3000,10000 --run_seeds 1 --workers 4
```

## Layout

```
code/algorithms.py          SGD-KEW, SGD-UCB and SGD-FKM
code/instances.py           Kink, lower-bound and theory instances
code/budget_scenarios.py    Sparse, ROI and Dense markets
code/run_experiments.py     main runs
code/channel_scaling.py     Figure 3, Sparse and Dense with 2 to 32 channels
code/reproduce.sh           commands for every table and figure
```

All methods share the dual updates and the stopping rule. Testing uses seeds 9200 to 9209 on the ten-channel families.
