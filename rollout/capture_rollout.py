import json

from PIL import Image


class Images:
    def __init__(self, root, stride):
        self.root, self.stride = root, stride
        self.index = []

    def sample(self, episode, step, obs):
        if step == 0:
            self.folder = self.root / f"episode_{episode:03}"
            self.folder.mkdir(parents=True)
            self.steps = []
        self.latest = {key: obs[key][0].clone() for key in ("front", "wrist")}
        if step % self.stride == 0:
            self.save(step)

    def save(self, step):
        for key, tensor in self.latest.items():
            rgb = tensor.cpu().numpy()
            if (
                rgb.shape != (480, 640, 3)
                or rgb.dtype.name != "uint8"
                or rgb.max() == rgb.min()
            ):
                raise ValueError("invalid camera")
            dest = self.folder / f"{key}_{step:06}.png"
            tmp = dest.with_suffix(".tmp")
            Image.fromarray(rgb).save(tmp, format="PNG")
            tmp.replace(dest)
        self.steps.append(step)

    def finish(self, episode, last, status):
        if self.steps[-1] != last:
            self.save(last)
        self.index.append(
            {
                "episode": episode,
                "status": status,
                "steps": self.steps,
                "initial": 0,
                "pre_termination": last,
            }
        )
        tmp = self.root / "index.tmp"
        tmp.write_text(json.dumps(self.index))
        tmp.replace(self.root / "index.json")
