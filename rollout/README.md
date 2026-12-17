# ACT v1 public evaluation

Use the team checkout on the approved simulator machine. Keep the original
evaluation file and default policy interface. The limits in config.json are
ceilings only. No allocation, service credentials or cloud permissions are
included in this directory.

## Before provisioning

Confirm the course organization, remaining shared balance, exclusive window,
TA launchable ID, exact hardware, disk size, price and authorized stop deadline.
Check the team inventory again immediately before submitting one launch.
On an ambiguous response reconcile inventory by unique name and immutable ID.
Never retry blindly. Leave existing machines alone.

Start accounting at the provisioning request. Include setup and reserve at
least five minutes for cleanup. Bind the external timer to the organization,
immutable instance ID, startup timestamp, session ID and approved deadline.
Verify alerts and stop confirmation with the operator before disconnecting.
Keep control-plane credentials off the VM. Stopped disks may still be billed.

## Checkpoints

After approval, in the general environment download to a fresh writable
directory. The course loader may strip training-only keys in config.json.
Keep the pinned revision and original weight hashes with the run.

```bash
hf download malocs15/act_cutlery_v1 --revision cbe826a4818a1963311c89499e3d724f7c074acc --local-dir checkpoints/act_cutlery_v1
```

The root model is step 100000. Intermediate folders use six-digit step
numbers. Each requires its own weights, policy configuration, preprocessor
and postprocessor JSON and normalization tensors. No demonstration videos
are required for inference.

## Reporting

Keep seed 45 for illustrative smoke evidence, 43 and 44 for screening, and
42 for final trials. Each final comparison needs 50 complete trials per
checkpoint with the original 40-second timeout. Preserve JSONL unchanged.
Report counts and Wilson intervals separately for each seed and checkpoint.
Record any capture gaps. A last pre-action frame may precede success.

Use the general environment and a verified store from the verification
teammate for the official comparison. Supply the original log of each final run.

```bash
uv run python scripts/store.py compare --store "$VERIFIED_STORE" \
  --spec specs/cutlery_arrangement/object_pose.ttl --rollout-log "$FINAL_LOG"
```

Document whether the store contains 74 training episodes or all 87 demos.
The tracked figures alone cannot reproduce this comparison. If every trial
is covered, report outside-coverage performance as unavailable. The separate
demo audit assumes a stationary plate. Use measured moving plate coordinates
for rollout diagnostics and the official log alone for outcomes.

## Local checks and analysis

Run from the repository root in the CPU environment. The preview prints examples
and never imports Isaac Sim. Preflight expects an available local checkpoint tree.

```bash
PYTHON=/opt/cutlery-venv/bin/python bash rollout/run_session.sh full --dry-run
PYTHON=/opt/cutlery-venv/bin/python bash rollout/run_session.sh preflight
/opt/cutlery-venv/bin/python -m rollout.report "$SESSION_DIR" --audit "$AUDIT_CSV"
```

Omit the optional audit argument if the original 87-row audit is unavailable.
For restored evidence verify `sha256sum -c checksums.sha256` from the session
directory before analysis. The report checks the original JSONL against the
console score and writes comparison, per-episode and grouped CSV files plus
plots into analysis/. Lighting groups are in thousands of intensity units or
kelvin. Nearest-demo distance is Euclidean over both utensils' starting XY.
The pre-termination knife flag is diagnostic only. Paired counts are produced
only for matching final conditions. The official store comparison remains
separate. A missing trajectory blocks smoke validation, while scored runs
retain their official results and report gaps.

## Remote supervisor contract

The following interface requires separate cloud approval and an independently
tested watchdog. No watchdog or secrets are bundled with this checkout.
Use `bash rollout/run_session.sh smoke`, `baseline` or `full` in the approved
VM. Each invocation is a complete session with its own ID and completion
callback. Baseline and full include smoke. A new detached tmux server starts
when outside tmux. Inside tmux the supervisor runs in the current pane.
Use the original course command without capture to reproduce uninstrumented
rollouts. For manual noVNC evidence omit headless on an illustrative run only.

Set ROLLOUT_AUTH to an operator-owned JSON path outside the checkout containing
mode, session_id, organization_id, instance_id, instance_started_at,
provisioned_at and deadline (UTC Unix seconds), hourly, compute_budget,
persistent_dir and guard_client. Account for storage and other costs before
allocating the compute portion. The persistent parent directory must exist.
The guard client is a separately provisioned executable taking an action
(`verify` or `complete`) and session ID. It must authenticate to the independent
service, return JSON with matching organization_id, instance_id,
instance_started_at, session_id, deadline, and status `armed` or `accepted`.
Only return armed for a live exclusive reservation with proven stop access,
timer and alerts. The service must recheck identity before stopping, retry,
poll until STOPPED, alert on failure and invalidate completed timers. Accepted
only acknowledges the request. If local startup fails, the external timer
remains responsible for shutdown. Do not leave a session unattended until a
live shutdown test passes.

The backup worker requires RESULT_REPO set to the approved owner's private
cutlery-rollout-results dataset and RESULT_TOKEN provided via a secure
session-specific injection mechanism. A GitHub secret does not automatically
reach Brev. Never pass a Brev control-plane key to the VM. No repository is
created by this code. Evidence transfers use an allowlist, with a separate
score.log extract so raw simulator output stays on the VM. The worker checks
Git blob IDs or LFS SHA-256 against the returned commit. The local .confirmed
file records the last verified inventory. A failure ends further trials and
triggers a bounded cleanup attempt. Preserve that VM's disk for recovery.
