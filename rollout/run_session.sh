#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  preflight|smoke|baseline|full) ;;
  *) echo "Usage: $0 preflight|smoke|baseline|full [--dry-run]" >&2; exit 2 ;;
esac
if [[ "$1" == preflight || "${2:-}" == --dry-run ]]; then
  exec "${PYTHON:-python}" -m rollout.session_supervisor "$@"
fi
[[ $# == 1 && -f "${ROLLOUT_AUTH:-}" ]] || { echo "Missing session authorization" >&2; exit 2; }
if [[ -z "${TMUX:-}" ]]; then
  exec tmux -L "act-$$" new-session -d -s act-rollout bash rollout/run_session.sh "$1"
fi
source scripts/sim_env.sh
exec python -m rollout.session_supervisor "$1"
