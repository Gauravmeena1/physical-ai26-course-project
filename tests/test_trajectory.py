from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from rollout.analyze_rollout import check_capture, records
from rollout.trajectory import Capture


class Scene(dict):
    env_origins = torch.tensor([[10.0, 0.0, 0.0]])


@pytest.mark.parametrize("stride", [1, 2])
def test_samples(tmp_path, stride):
    args = NS(
        trajectory_dir=tmp_path / "trajectories",
        trajectory_stride=stride,
        image_stride=30,
        seed=45,
        policy_checkpoint_path="test",
    )
    capture = Capture(args, [])
    scene = Scene(
        ee_frame=NS(
            data=NS(
                target_frame_names=["end_effector"],
                target_pos_w=torch.tensor([[[11.0, 2.0, 3.0]]]),
            )
        )
    )
    env = NS(scene=scene, unwrapped=NS(step_dt=1 / 60, max_episode_length=2400))
    image = torch.zeros(1, 480, 640, 3, dtype=torch.uint8)
    image[0, 0, 0] = 1
    rows = []
    for ep in range(2):
        capture.begin(ep)
        for key in ("fork", "knife", "plate"):
            scene[key] = NS(data=NS(root_pos_w=torch.tensor([[10.0 + ep, 0.0, 0.0]])))
        for t in range(4):
            obs = {
                "joint_pos": torch.full((1, 9), float(t)),
                "front": image,
                "wrist": image,
            }
            action = torch.full((1, 8), float(t + ep))
            capture.sample(env, obs, action)
            assert action.eq(t + ep).all() and obs["joint_pos"].eq(t).all()
            scene["plate"].data.root_pos_w += 1
        capture.finish("failed")
        rows.append(
            {
                "status": "failed",
                "factors": {
                    "object_position": {"fork": [ep, 0, 0], "knife": [ep, 0, 0]}
                },
            }
        )
        with np.load(args.trajectory_dir / f"episode_{ep:03}.npz") as a:
            assert a["step"][-1] == 3 and a["step"][0] == 0
            assert a["plate_xyz"][-1, 0] == ep + 3 and a["ee_xyz"][0, 0] == 1
            assert np.array_equal(a["action"][:, 0], a["step"] + ep)
    assert check_capture(tmp_path, rows, True) == []
    del scene["fork"]
    capture.begin(2)
    capture.sample(env, obs, action)
    capture.finish("failed")
    assert records(args.trajectory_dir / "index.jsonl")[-1]["error"]
