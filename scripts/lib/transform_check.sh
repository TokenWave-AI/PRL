#!/bin/bash
# Pre-run check of the trajectory transform (prl/transforms/check.py) in the Miles container, as the trainer will
# run it (same image, binds and PYTHONPATH as scripts/lib/env.sh in_miles): a transform that fails on the recorded
# trials stops the job before training. No transform selected: returns at once.
#   source scripts/lib/env.sh; source scripts/lib/transform_check.sh; transform_check || exit 1
# Needs RUN_DIR and MODEL_HF_DIR (the tokenizer); passes every PRL_* setting the trainer gets (as scripts/run.sh: all
# but the host's own, so a model profile of another prefix, e.g. PRL_TEACHER_*, reaches the check too) and EXTRA_ARGS.
HOST_ONLY_CHECK='PRL_(ROOT|EXT|SCRATCH|SITE|SCHEDULER|SIF|CHAIN|MILES_DIR|MILES_EXTRA_ARGS|EXTRA_BINDS|EXTRA_PYTHONPATH|PYDEPS|SKIP_APPLY_PATCHES|SANDBOX_UNSQUASH|SUBMIT_FINDS_SMOKE|REMOTE_EXEC|NODE_FILE|ARCHIVE_TRIALS|WORKER_JOIN_S|PJM_[A-Z_]+|PBS_[A-Z_]+|SINGULARITY)'
transform_check() {
  if ! command -v apptainer >/dev/null 2>&1; then module load apptainer; fi
  local pass=() v
  for v in RUN_DIR MODEL_HF_DIR EXTRA_ARGS $(compgen -e | grep -E '^PRL_' | grep -vxE "$HOST_ONLY_CHECK"); do
    pass+=("$v=${!v}")
  done
  mkdir -p "$PRL_SCRATCH/home"
  in_miles env "${pass[@]}" /opt/sglang/bin/python3 -m prl.transforms.check
}
