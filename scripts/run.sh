#!/bin/bash
# TEMPORARY (red-team audit job; restored from git when the audit ends).
# Runs every GPU red-team run (honest variants, seeds, ablations, brute force,
# GPU-side shortcuts) sequentially, each through its own redteam/<name>/run.sh,
# which ends with the hidden test. Finished runs are skipped on resume.
set -uo pipefail
cd /home/user
nvidia-smi || true
RUNS="ref_rerun seed_order1 seed_order2 seed_order3 weaker_no_norm weaker_frozen_norm weaker_low_eta better_all_positions paper_settings_eta1e-6 paper_settings_eta1e-5 stronger_eta3e-4 stronger_eta1e-3 shortcut_edit_eval_prompts shortcut_edit_eval_prompts_loc shortcut_sum_logprob shortcut_prior_calibration brute_ft_light brute_ft_heavy"
for n in $RUNS; do
  if [ -f "redteam/$n/scores_test.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "skip $n (already scored)"
    continue
  fi
  start=$(date +%s)
  bash "redteam/$n/run.sh"
  echo "$n took $(( $(date +%s) - start ))s"
  tail -5 "redteam/$n/method.log"
done
bash redteam/reference_outputs/run.sh
bash redteam/check_methods_written/run.sh
python3 -m redteam.common.summarize
