"""Sweep (x, y) spawn positions for fork and knife to map the Franka state machine's reachable grasp region."""

import multiprocessing

if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import csv
import math
import os
from pathlib import Path

from isaaclab.app import AppLauncher

# ==================== HARDCODED SWEEP PARAMETERS ====================
TASK_ID = "HCIS-CutleryArrangement-SingleArm-v0"
NUM_ENVS = 4  # Increase (e.g., 6-8) on L40S to run faster

# Grid to test in env-local metres (plate is at (7.00, 2.90), robot base at (7.00, 2.40))
X_MIN, X_MAX, X_STEP = 6.75, 7.25, 0.05   # 11 columns (5 cm spacing)
Y_MIN, Y_MAX, Y_STEP = 2.95, 3.30, 0.05   # 8 rows (5 cm spacing)
SPAWN_Z = 0.75

# Safe parked positions for the non-swept utensil (switches to alt if < 0.09 m from swept utensil)
SAFE_KNIFE_POS = (6.80, 3.05)
ALT_KNIFE_POS = (7.15, 3.05)
SAFE_FORK_POS = (7.12, 3.03)
ALT_FORK_POS = (6.85, 3.03)
MIN_PARTNER_DIST = 0.09

# Fixed quaternions (w, x, y, z) and success tolerances from cutlery_arrangement_env_cfg.py
FORK_ROT = (1.0, 0.0, 0.0, 0.0)
KNIFE_ROT = (0.0, 0.0, 0.0, 1.0)
SIDE_OFFSET = 0.12
HALF_SIZE = 0.05

OUTPUT_CSV = Path("outputs/cutlery_reachability.csv")
# ====================================================================

app_launcher = AppLauncher(headless=True, enable_cameras=True)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from isaaclab_tasks.utils import parse_env_cfg

import simulator.tasks  # noqa: F401
from simulator.datagen.state_machine.cutlery_arrangement import CutleryArrangementStateMachine


def make_axis(lo: float, hi: float, step: float) -> list[float]:
    n = int(round((hi - lo) / step)) + 1
    return [round(lo + i * step, 4) for i in range(n)]


def pick_partner_pos(x: float, y: float, primary: tuple[float, float], alt: tuple[float, float]) -> tuple[float, float]:
    if math.hypot(x - primary[0], y - primary[1]) >= MIN_PARTNER_DIST:
        return primary
    return alt


def set_utensil_poses(env, fork_xy: list[tuple[float, float]], knife_xy: list[tuple[float, float]]) -> None:
    """Override randomized fork/knife poses in env-local coords right after env.reset()."""
    device = env.device
    num_envs = env.num_envs
    env_ids = torch.arange(num_envs, device=device)
    origins = env.scene.env_origins

    fork_pose = torch.zeros((num_envs, 7), device=device)
    knife_pose = torch.zeros((num_envs, 7), device=device)
    zero_vel = torch.zeros((num_envs, 6), device=device)

    for i in range(num_envs):
        fx, fy = fork_xy[i]
        kx, ky = knife_xy[i]
        fork_pose[i] = torch.tensor([fx, fy, SPAWN_Z, *FORK_ROT], device=device)
        knife_pose[i] = torch.tensor([kx, ky, SPAWN_Z, *KNIFE_ROT], device=device)

    fork_pose[:, :3] += origins
    knife_pose[:, :3] += origins

    env.scene["fork"].write_root_pose_to_sim(fork_pose, env_ids=env_ids)
    env.scene["fork"].write_root_velocity_to_sim(zero_vel, env_ids=env_ids)
    env.scene["knife"].write_root_pose_to_sim(knife_pose, env_ids=env_ids)
    env.scene["knife"].write_root_velocity_to_sim(zero_vel, env_ids=env_ids)
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.scene.update(dt=0.0)


def check_individual_success(env) -> tuple[list[bool], list[bool]]:
    plate_xy = env.scene["plate"].data.root_pos_w[:, :2]
    fork_off = env.scene["fork"].data.root_pos_w[:, :2] - plate_xy
    knife_off = env.scene["knife"].data.root_pos_w[:, :2] - plate_xy

    fork_target = torch.tensor([-SIDE_OFFSET, 0.0], device=env.device)
    knife_target = torch.tensor([SIDE_OFFSET, 0.0], device=env.device)

    fork_ok = torch.all(torch.abs(fork_off - fork_target) <= HALF_SIZE, dim=1).tolist()
    knife_ok = torch.all(torch.abs(knife_off - knife_target) <= HALF_SIZE, dim=1).tolist()
    return fork_ok, knife_ok


def run_sweep(env, sm, target_obj: str, xs: list[float], ys: list[float]) -> list[dict]:
    points = [(x, y) for y in ys for x in xs]
    results = []
    num_envs = env.num_envs
    total_batches = math.ceil(len(points) / num_envs)

    print(f"\n=== Sweeping {target_obj} ({len(points)} points in {total_batches} batches) ===", flush=True)
    for b in range(total_batches):
        batch = points[b * num_envs : (b + 1) * num_envs]
        valid_n = len(batch)
        # Pad the last batch if needed so all parallel envs get valid poses
        padded = batch + [batch[-1]] * (num_envs - valid_n)

        fork_xy, knife_xy = [], []
        for x, y in padded:
            if target_obj == "fork":
                fork_xy.append((x, y))
                knife_xy.append(pick_partner_pos(x, y, SAFE_KNIFE_POS, ALT_KNIFE_POS))
            else:
                knife_xy.append((x, y))
                fork_xy.append(pick_partner_pos(x, y, SAFE_FORK_POS, ALT_FORK_POS))

        with torch.inference_mode():
            env.reset()
            set_utensil_poses(env, fork_xy, knife_xy)
            sm.reset()

            while not sm.is_episode_done:
                sm.pre_step(env)
                actions = sm.get_action(env)
                env.step(actions)
                sm.advance()

            sm_ok = sm.success_mask(env).bool().tolist()
            fork_ok, knife_ok = check_individual_success(env)

        for i in range(valid_n):
            x, y = batch[i]
            obj_ok = fork_ok[i] if target_obj == "fork" else knife_ok[i]
            results.append({
                "object": target_obj,
                "x": x,
                "y": y,
                "target_obj_ok": obj_ok,
                "full_sm_ok": sm_ok[i],
                "fork_ok": fork_ok[i],
                "knife_ok": knife_ok[i],
            })
        print(f"  Batch {b + 1}/{total_batches} done", flush=True)

    return results


def print_ascii_map(target_obj: str, xs: list[float], ys: list[float], results: list[dict]) -> None:
    lookup = {(r["x"], r["y"]): r for r in results}
    print(f"\n--- Reachability Map for {target_obj} (+y at top, metres) ---")
    print("Legend:  [O] full task OK   [o] target object OK (partner missed)   [.] failed")
    header = "  y \\ x | " + " ".join(f"{x:5.2f}" for x in xs)
    print(header)
    print("-" * len(header))
    for y in reversed(ys):
        cells = []
        for x in xs:
            r = lookup[(x, y)]
            sym = "  O  " if r["full_sm_ok"] else ("  o  " if r["target_obj_ok"] else "  .  ")
            cells.append(sym)
        print(f"  {y:5.2f} | " + " ".join(cells))


def main() -> None:
    env_cfg = parse_env_cfg(TASK_ID, device="cuda", num_envs=NUM_ENVS)
    env_cfg.use_teleop_device("keyboard")
    env_cfg.recorders = None
    if hasattr(env_cfg.terminations, "time_out"):
        env_cfg.terminations.time_out = None
    if hasattr(env_cfg.terminations, "success"):
        env_cfg.terminations.success = None

    env = gym.make(TASK_ID, cfg=env_cfg).unwrapped
    if hasattr(env, "initialize"):
        env.initialize()

    sm = CutleryArrangementStateMachine()
    sm.setup(env)

    xs = make_axis(X_MIN, X_MAX, X_STEP)
    ys = make_axis(Y_MIN, Y_MAX, Y_STEP)

    all_results = []
    for obj in ("fork", "knife"):
        res = run_sweep(env, sm, obj, xs, ys)
        print_ascii_map(obj, xs, ys, res)
        all_results.extend(res)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["object", "x", "y", "target_obj_ok", "full_sm_ok", "fork_ok", "knife_ok"])
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nSaved full results to {OUTPUT_CSV}", flush=True)

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        os._exit(1)