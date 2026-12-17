"""Read-only, single-environment capture. Never sample an auto-reset observation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .capture_rollout import Images


class Capture:
    def __init__(self, args, joints):
        self.root = Path(args.trajectory_dir)
        self.stride = args.trajectory_stride
        self.images = (
            Images(self.root.parent / "screenshots", args.image_stride)
            if args.image_stride
            else None
        )
        self.error = None
        self.meta = {
            "seed": args.seed,
            "checkpoint": args.policy_checkpoint_path,
            "run": str(self.root.parent),
            "stride": self.stride,
            "joints": joints,
            "units": "env-local m, arm rad, fingers m, gripper sign, time s",
            "endpoint": "pre-termination",
        }

    def sample(self, env, obs, actions):
        if self.error:
            return
        try:
            scene = env.scene
            if self.n == 0:
                self.dt = float(env.unwrapped.step_dt)
                self.buffer = actions.new_empty(
                    (int(env.unwrapped.max_episode_length) + 1, 29)
                )
                self.ee = scene["ee_frame"].data.target_frame_names.index(
                    "end_effector"
                )
            origin = scene.env_origins[0]
            xyz = [scene["ee_frame"].data.target_pos_w[0, self.ee] - origin]
            xyz.extend(
                scene[k].data.root_pos_w[0] - origin for k in ("fork", "knife", "plate")
            )
            self.buffer[self.n].copy_(
                torch.cat([obs["joint_pos"][0], actions[0], *xyz])
            )
            if self.images:
                self.images.sample(self.episode, self.n, obs)
            self.n += 1
        except Exception as exc:  # noqa: BLE001 - optional capture must never abort scoring
            self.error = type(exc).__name__

    def begin(self, episode):
        self.episode, self.n = episode, 0

    def finish(self, status):
        entry = dict(self.meta, episode=self.episode, status=status, steps=self.n)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            if not self.error and self.n:
                step = np.unique(np.r_[0 : self.n : self.stride, self.n - 1])
                data = self.buffer[: self.n].cpu().numpy()[step]
                dest = self.root / f"episode_{self.episode:03}.npz"
                tmp = dest.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(
                        f,
                        step=step,
                        time_s=step * self.dt,
                        joint_pos=data[:, :9],
                        action=data[:, 9:17],
                        ee_xyz=data[:, 17:20],
                        fork_xyz=data[:, 20:23],
                        knife_xyz=data[:, 23:26],
                        plate_xyz=data[:, 26:],
                    )
                tmp.replace(dest)
                entry.update(
                    samples=len(step),
                    dt=self.dt,
                    sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                    partial=status == "aborted",
                    peak_gpu_bytes=torch.cuda.max_memory_allocated()
                    if data.size and self.buffer.is_cuda
                    else 0,
                )
                if self.images:
                    self.images.finish(self.episode, self.n - 1, status)
        except Exception as exc:  # noqa: BLE001 - optional capture must never abort scoring
            self.error = type(exc).__name__
        try:
            with (self.root / "index.jsonl").open("a") as f:
                print(json.dumps(dict(entry, error=self.error)), file=f)
        except OSError:
            self.error = "index write failed"
        if self.error:
            print("[capture] disabled", self.error, flush=True)
