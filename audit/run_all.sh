#!/usr/bin/env bash
# Every final run of docs/aime/PLAN.md, in order. Run it once, after the plan is merged.
#   bash audit/run_all.sh              the final runs (PBC and the real heart hospitals)
#   bash audit/run_all.sh rehearsal    the same steps on invented patients
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python} -W ignore -m"
C=pbc; R=heart; FLAG=""
if [ "${1:-}" = "rehearsal" ]; then C=synthetic; R=synthetic; FLAG="--rehearsal"; fi
# the settings must have been chosen before, on invented patients
test -f audit/dp_settings.json || { echo "run: python -m audit.utility --tune"; exit 1; }
test -f audit/dp_settings_logreg.json || { echo "run: python -m audit.utility --tune --arch logreg"; exit 1; }

for arm in fedavg fedavg12 dp_inf null; do $PY audit.run_audit --cohort $C --arm $arm; done
for e in 1 3 8; do
  $PY audit.run_audit --cohort $C --arm dp --eps $e
  $PY audit.run_audit --cohort $C --arm dp_open --eps $e
done
$PY audit.analyse ${C}_fedavg ${C}_fedavg12 ${C}_dp_inf ${C}_null \
    ${C}_dp_eps{1,3,8} ${C}_dp_open_eps{1,3,8}
$PY audit.drop --cohort $C
$PY audit.partner --cohort $C
$PY audit.run_audit --cohort $C --arm fedavg --fit-frac 0.25 --pool-frac 1
$PY audit.run_audit --cohort $C --arm fedavg --fit-frac 0.25 --pool-frac 0.5
$PY audit.analyse --decompose ${C}_fedavg_fit0.25_pool1 ${C}_fedavg_fit0.25_pool0.5
$PY audit.utility --cohort $C
$PY audit.baselines --cohort $C
$PY audit.rarity --cohort $R
$PY audit.rarity --cohort $R --arm null
if [ "$C" = pbc ]; then
  for arm in fedavg null; do $PY audit.run_audit --cohort heart --arm $arm; done
  $PY audit.run_audit --cohort heart --arm dp --eps 3
  $PY audit.analyse heart_fedavg heart_null heart_dp_eps3
  $PY audit.baselines --cohort heart
fi
# beside the five tests: federated logistic regression, with its own settings and files
for arm in fedavg fedavg12 dp_inf null; do $PY audit.run_audit --cohort $C --arm $arm --arch logreg; done
$PY audit.run_audit --cohort $C --arm dp --eps 3 --arch logreg
$PY audit.analyse ${C}_{fedavg,fedavg12,dp_inf,null,dp_eps3}_logreg
$PY audit.utility --cohort $C --arch logreg --eps 3
$PY audit.second_model --cohort $C
$PY audit.primary $FLAG
