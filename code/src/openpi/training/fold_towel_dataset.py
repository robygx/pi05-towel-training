"""Read this pinned LeRobot v3 dataset without changing the old LeRobot install."""
from collections import OrderedDict
import json
import os
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

REPO_ID = "hw-arm-towel/merged_gripper10"
CAMERAS = ("head", "left_wrist", "right_wrist")
DEFAULT_ROOT = "./dataset"


class FoldTowelDataset:
    def __init__(self, root=None, action_horizon=50, decode_images=True):
        self.root = Path(root or os.environ.get("FOLD_TOWEL_DATA_ROOT", DEFAULT_ROOT))
        self.info = json.loads((self.root / "meta/info.json").read_text())
        assert self.info["codebase_version"] == "v3.0"
        assert self.info["features"]["action"]["shape"] == [16]
        assert self.info["features"]["observation.state"]["shape"] == [16]
        self.fps = self.info["fps"]
        self.action_horizon = action_horizon
        self.decode_images = decode_images
        self.episodes = sorted(
            [r for p in sorted((self.root / "meta/episodes").rglob("*.parquet"))
             for r in pq.read_table(p).to_pylist()], key=lambda r: r["episode_index"]
        )
        frames = [pq.read_table(p) for p in sorted((self.root / "data").rglob("*.parquet"))]
        import pyarrow as pa
        table = pa.concat_tables(frames).sort_by([("index", "ascending")])
        self.state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        self.action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        self.episode_index = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
        self.frame_index = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
        self.timestamp = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
        assert np.array_equal(np.asarray(table["index"]), np.arange(len(self.state)))
        self.starts = np.array([r["dataset_from_index"] for r in self.episodes])
        self.ends = np.array([r["dataset_to_index"] for r in self.episodes])
        assert len(self.episodes) == self.info["total_episodes"]
        assert len(self.state) == self.info["total_frames"]
        assert self.starts[0] == 0 and self.ends[-1] == len(self.state)
        assert np.array_equal(self.starts[1:], self.ends[:-1])
        assert np.isfinite(self.state).all() and np.isfinite(self.action).all()
        for i, episode in enumerate(self.episodes):
            assert episode["episode_index"] == i
            assert episode["length"] == self.ends[i] - self.starts[i]
            assert np.all(self.episode_index[self.starts[i]:self.ends[i]] == i)
            assert np.array_equal(self.frame_index[self.starts[i]:self.ends[i]], np.arange(episode["length"]))
        self._containers = OrderedDict()
        self._pid = os.getpid()

    def __len__(self):
        return len(self.state)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_containers"] = OrderedDict()
        return state

    def _image(self, episode, camera, timestamp):
        if self._pid != os.getpid():
            self._containers = OrderedDict()
            self._pid = os.getpid()
        prefix = f"videos/observation.images.{camera}"
        path = self.root / self.info["video_path"].format(
            video_key=f"observation.images.{camera}",
            chunk_index=episode[prefix + "/chunk_index"],
            file_index=episode[prefix + "/file_index"],
        )
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Video path escapes dataset")
        target = float(episode[prefix + "/from_timestamp"]) + timestamp
        if path not in self._containers:
            self._containers[path] = av.open(str(path))
            self._containers[path].streams.video[0].thread_count = 1
            if len(self._containers) > 12:
                _, old = self._containers.popitem(last=False)
                old.close()
        self._containers.move_to_end(path)
        container = self._containers[path]
        stream = container.streams.video[0]
        container.seek(max(0, int(target / stream.time_base)), stream=stream, backward=True, any_frame=False)
        best = None
        best_delta = float("inf")
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            delta = abs(float(frame.pts * stream.time_base) - target)
            if delta < best_delta:
                best, best_delta = frame, delta
            if float(frame.pts * stream.time_base) >= target - 1e-6:
                break
        if best is None or best_delta > 0.51 / self.fps:
            raise ValueError(f"Video timestamp mismatch: {path.name}, camera={camera}, target={target}, delta={best_delta}")
        return best.to_ndarray(format="rgb24")

    def __getitem__(self, index):
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        ep = int(self.episode_index[index])
        episode = self.episodes[ep]
        future = index + np.arange(self.action_horizon)
        clipped = np.minimum(future, self.ends[ep] - 1)
        item = {
            "observation.state": self.state[index].copy(),
            "action": self.action[clipped].copy(),
            "action_is_pad": future >= self.ends[ep],
            "episode_index": ep,
            "frame_index": int(self.frame_index[index]),
            "prompt": "fold a towel with both arms",
        }
        if self.decode_images:
            for camera in CAMERAS:
                item[f"observation.images.{camera}"] = self._image(episode, camera, self.timestamp[index])
        return item
