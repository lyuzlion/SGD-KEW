# Reproduce the experiments, tables and figures.
# Run from the code/ directory:  bash reproduce.sh
# SGD-KEW is the method `kewlin`.
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY="python -I"
R=run_experiments.py

# The runner resumes by default and skips runs already in the output file. Add --fresh to overwrite.

# 1. main experiments
$PY $R --stage main --family kink      --methods ucb,ucbfine,kewlin,fkm --T 1000,3000,10000,30000,100000,300000,1000000
$PY $R --stage main --family kinkshift --methods ucb,ucbfine,kewlin,fkm --T 1000,3000,10000,30000,100000,300000 --inst_seeds 16 --run_seeds 2
$PY $R --stage main --family kinkadv   --methods ucb,kewlin --T 1000,3000,10000,30000,100000,300000,1000000 --inst_seeds 1 --run_seeds 10
$PY $R --stage main --family lb        --methods ucb,kewlin,fkm --T 1000,3000,10000,30000,100000,300000 --inst_seeds 2 --run_seeds 10
for f in sparse roi dense; do
  $PY $R --stage main --family $f --methods ucb,ucbfine,kewlin,fkm --T 1000,3000,10000,30000,100000,200000 --inst_seeds 10 --run_seeds 2
done

# 3. dual parameters of Theorem 3.1
$PY $R --stage main --family kink   --methods ucbth,kewth,kewlin --dual theory --tag _theory --T 1000,3000,10000,30000,100000,300000 --run_seeds 1
$PY $R --stage main --family sparse --methods ucbth,kewth,kewlin --dual theory --tag _theory --T 1000,3000,10000,30000,100000 --inst_seeds 5 --run_seeds 1
for f in roi dense; do
  $PY $R --stage main --family $f --methods ucbth,kewth,kewlin --dual theory --tag _theory --T 10000,100000 --inst_seeds 3 --run_seeds 1
done

# 4. controlled estimator ablation (same normalized loss, whole loss importance weighted)
$PY $R --stage main --family kink   --methods kewiw,kewbase --T 1000,3000,10000,30000,100000,300000 --run_seeds 1 --tag _ablation2
$PY $R --stage main --family sparse --methods kewiw,kewbase --T 3000,10000,30000,100000 --inst_seeds 5 --run_seeds 1 --tag _ablation2

# 5. checks, statistics, tables and figures
$PY verify_theory.py
$PY check_markets.py
$PY grid_error.py
$PY verify_experiments.py
$PY sensitivity.py
$PY stats.py
$PY appendix_tables.py
$PY slack_table.py
$PY make_figures.py
# channel scaling on Sparse and Dense (Figure 3)
$PY channel_scaling.py
