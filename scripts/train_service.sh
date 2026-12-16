#!/usr/bin/env bash
# Long-running, resumable training entrypoint (the systemd ExecStart target).
#
# Every start resumes from the newest checkpoint in the run directory, so a
# reboot, a crash or a manual restart costs at most one checkpoint interval.
# Environment overrides:
#   NBOT_RUN          run name (default ppo-gru-hier-long)
#   NBOT_TOTAL_STEPS  cumulative step target across restarts (default 300M)
#   NBOT_DEVICE       cuda or cpu (default cuda)
set -euo pipefail
cd "$(dirname "$0")/.."

RUN="${NBOT_RUN:-ppo-gru-hier-long}"
TOTAL_STEPS="${NBOT_TOTAL_STEPS:-300000000}"
DEVICE="${NBOT_DEVICE:-cuda}"
CKPT="checkpoints/$RUN"
mkdir -p "$CKPT" "runs/$RUN"

RESUME=()
if compgen -G "$CKPT/*.pt" >/dev/null; then
    LATEST="$(ls -t "$CKPT"/*.pt | head -1)"
    RESUME=(--resume "$LATEST")
    echo "resuming $RUN from $LATEST"
else
    echo "starting a fresh run $RUN"
fi

exec .venv/bin/python -u -m training.train \
    --total-steps "$TOTAL_STEPS" \
    --n-envs 32 --rollout 128 --device "$DEVICE" \
    --run-name "$RUN" "${RESUME[@]}" \
    --recurrent --hierarchical --n-options 8 --option-length 16 --option-emb 32 \
    --high-coef 0.5 \
    --exploration 0.05 --noop-penalty 0.01 --shaping 50 --gamma 0.999 \
    --eval-every 250 --eval-episodes 15 --eval-max-steps 1000000 \
    --checkpoint-every 10
