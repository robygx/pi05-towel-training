"""The Encos robot has 7 joints and one binary gripper per arm."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FoldTowelInputs:
    def __call__(self, data):
        state = np.asarray(data["observation.state"], dtype=np.float32)
        if state.shape != (16,):
            raise ValueError(f"Expected 16-D Encos state, got {state.shape}")
        images = {}
        for source, destination in [("head", "base_0_rgb"), ("left_wrist", "left_wrist_0_rgb"), ("right_wrist", "right_wrist_0_rgb")]:
            image = np.asarray(data[f"observation.images.{source}"])
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f"Expected RGB uint8 HWC image for {source}, got {image.shape} {image.dtype}")
            images[destination] = image
        result = {
            "state": state,
            "image": images,
            "image_mask": {key: np.True_ for key in images},
            "prompt": data.get("prompt", "fold a towel with both arms"),
        }
        if "action" in data:
            actions = np.asarray(data["action"], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[-1] != 16:
                raise ValueError(f"Expected horizon x 16 action, got {actions.shape}")
            result["actions"] = actions
        return result


@dataclass(frozen=True)
class FoldTowelOutputs:
    def __call__(self, data):
        return {"actions": np.asarray(data["actions"])[..., :16]}
