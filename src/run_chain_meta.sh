#!/usr/bin/env bash
# Meta-learner zoo chain: probes first, then full 5-fold runs for the families
# that look viable. Logs every leg into logs/<name>.out (skill: detached runs
# must be pollable).
set -u
cd /root/autodl-tmp/s6e10
PY=/root/miniconda3/envs/kaggle/bin/python

run() {  # run <name> <args...>
  local name="$1"; shift
  echo "[chain] $(date -u +%H:%M:%S) start $name" >> logs/_chain_meta.out
  "$PY" src/meta_learner.py --name "$name" "$@" >> "logs/$name.out" 2>&1
  echo "[chain] $(date -u +%H:%M:%S) done  $name" >> logs/_chain_meta.out
}

case "${1:-all}" in
  cat_probe)
    run catmeta29_p0 --learner cat --only-folds 0 --seeds 7
    ;;
  gandalf_probe)
    run metagandalf31_p0 --learner gandalf --extra repleaf_wide gandalf_full --only-folds 0 --seeds 7
    ;;
  cat_full)
    run catmeta29 --learner cat --seeds 7 42
    run catmeta31 --learner cat --extra repleaf_wide gandalf_full --seeds 7 42
    ;;
  gandalf_full)
    run metagandalf31 --learner gandalf --extra repleaf_wide gandalf_full --seeds 7 42
    ;;
  repleaf_full)
    run metarepleaf31 --learner repleaf --extra repleaf_wide gandalf_full --seeds 7 42
    run metarepleaf29 --learner repleaf --seeds 7
    ;;
  extra_full)
    run metaet31 --learner et --extra repleaf_wide gandalf_full --seeds 7
    run metalgbmdart31 --learner lgbm_dart --extra repleaf_wide gandalf_full --seeds 7 42
    ;;
  diverse_full)
    run metalgbmdart31_s4 --learner lgbm_dart --extra repleaf_wide gandalf_full --seeds 7 42 202 777
    run metalgbmdeep31 --learner lgbm_deep --extra repleaf_wide gandalf_full --seeds 7 42
    run metaet31 --learner et --extra repleaf_wide gandalf_full --seeds 7
    run metalgbm31_s4 --learner lgbm --seeds 7 42 202 777
    ;;
  *) echo "unknown leg: ${1:-}" >&2; exit 2 ;;
esac
