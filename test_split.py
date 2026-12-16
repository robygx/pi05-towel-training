"""Run 'python -B test_split.py' with NumPy. No HF access or robot data required."""
from hashlib import sha256
import json
from types import SimpleNamespace
import unittest

import numpy as np

from split_check import CAMERAS, PARENT, make_split


OLD = json.loads(PARENT.read_text(encoding="utf-8"))
INFO = dict(fps=30, data_path="data/{chunk_index:03d}/{file_index:04d}.parquet",
            video_path="videos/{video_key}/{chunk_index:03d}/{file_index:04d}.mp4")


def fixture(n):
    files, episodes = {}, []
    for i in range(n):
        row = {"episode_index": i, "data/chunk_index": 7, "data/file_index": 900 - i}
        paths = [f"data/007/{900-i:04d}.parquet"]
        for j, cam in enumerate(CAMERAS):
            prefix = f"videos/observation.images.{cam}"
            paths.append(f"{prefix}/{j:03d}/{800-i:04d}.mp4")
            row[prefix + "/chunk_index"] = j
            row[prefix + "/file_index"] = 800 - i
            row[prefix + "/from_timestamp"] = 0.0
            row[prefix + "/to_timestamp"] = 0.1
        for path in paths:
            files[path] = [1, sha256(path.encode()).hexdigest()]
        episodes.append(row)
    starts = np.arange(n) * 3
    action = np.arange(n * 3 * 16, dtype=np.float32).reshape(-1, 16)
    return SimpleNamespace(episodes=episodes, starts=starts, ends=starts + 3,
                           state=action.copy(), action=action, info=INFO), files


def parent_video(files, child, parent, cams=CAMERAS):
    for cam in cams:
        j = CAMERAS.index(cam)
        files[f"videos/observation.images.{cam}/{j:03d}/{800-child:04d}.mp4"][1] = OLD[parent][2+j]


def reuse_video(raw, source, target, t=0.0, cams=CAMERAS):
    for cam in cams:
        prefix = f"videos/observation.images.{cam}"
        raw.episodes[target][prefix + "/file_index"] = raw.episodes[source][prefix + "/file_index"]
        raw.episodes[target][prefix + "/from_timestamp"] = t
        raw.episodes[target][prefix + "/to_timestamp"] = t + 0.1


class SplitTest(unittest.TestCase):
    def test_fresh(self):
        raw, files = fixture(591)
        split, audit = make_split(raw, files)
        self.assertEqual(audit["counts"], dict(train=473, validation=59, test=59))
        order = np.random.default_rng(42).permutation(591).tolist()
        self.assertEqual(list(split.values()), [sorted(order[:473]), sorted(order[473:532]), sorted(order[532:])])
        self.assertEqual((split, audit), make_split(raw, files))
        self.assertEqual(audit["parent_matches"], 0)
        json.dumps(audit, allow_nan=False)

    def test_reindexed_parent_and_290_new(self):
        raw, files = fixture(591)
        for child in range(301):
            parent_video(files, child, 300 - child)
        split, audit = make_split(raw, files)
        self.assertEqual(audit["counts"], dict(train=473, validation=59, test=59))
        self.assertEqual(audit["parent_matches"], 301)
        self.assertEqual(audit["inherited_counts"], dict(train=241, validation=30, test=30))
        self.assertEqual(sorted(sum(split.values(), [])), list(range(591)))
        for i in range(301):
            self.assertIn(i, split[OLD[300-i][0]])

    def test_duplicate_chain_inherits_parquet_parent(self):
        raw, files = fixture(30)
        files["data/007/0900.parquet"][1] = OLD[6][1]
        raw.action[3:6] = raw.action[0:3]
        reuse_video(raw, 1, 2, t=1e-9)
        split, audit = make_split(raw, files)
        self.assertEqual(audit["duplicate_groups"], [[0, 1, 2]])
        self.assertTrue({0, 1, 2}.issubset(split["test"]))
        self.assertEqual(audit["unlocked_episodes"], 27)

    def test_shared_containers_and_partial_parent(self):
        raw, files = fixture(30)
        parent_video(files, 0, 1, ("head",))
        reuse_video(raw, 0, 1, t=0.1)
        split, audit = make_split(raw, files)
        self.assertEqual(audit["parent_matches"], 0)
        self.assertEqual(audit["partial_parent_matches"], 2)
        self.assertEqual(audit["shared_video_files"], 3)
        self.assertFalse(audit["duplicate_groups"])
        self.assertTrue({0, 1}.issubset(split["validation"]))

    def test_missing_hash_and_unchanged_interval(self):
        raw, files = fixture(30)
        files["data/007/0900.parquet"][1] = "0" * 40
        del files["videos/observation.images.head/000/0800.mp4"]
        reuse_video(raw, 0, 1)
        _, audit = make_split(raw, files)
        self.assertEqual(audit["missing_sha256"], dict(parquet=1, head=2))
        self.assertEqual(audit["duplicate_groups"], [[0, 1]])
        self.assertTrue(audit["limitations"])

    def test_conflicting_files(self):
        raw, files = fixture(30)
        parent_video(files, 0, 0)
        files["data/007/0900.parquet"][1] = OLD[1][1]
        with self.assertRaisesRegex(ValueError, "Conflicting parent splits"):
            make_split(raw, files)

    def test_conflicting_duplicate_group(self):
        raw, files = fixture(30)
        parent_video(files, 0, 0)
        parent_video(files, 1, 1)
        raw.action[3:6] = raw.action[0:3]
        with self.assertRaisesRegex(ValueError, "Conflicting parent splits"):
            make_split(raw, files)


    def test_pinned_release(self):
        from fetch import validate_lock, DATASET_REV, REPO
        spec = json.loads(PARENT.with_name("checked_split.json").read_text())
        lock = validate_lock(json.loads(PARENT.with_name("dataset_files.json").read_text()), REPO, DATASET_REV)
        self.assertEqual(spec["revision"],lock["revision"])
        self.assertEqual(spec["counts"],dict(train=469,validation=59,test=59))
        self.assertEqual(sorted(sum(spec["split"].values(),[])+list(map(int,spec["excluded_short"]))),list(range(591)))
        for k, count in zip(("train","validation","test"), (228,29,29),strict=True):
            ids=spec["interventions_gripper10"][k]
            self.assertEqual(len(ids),count)
            self.assertEqual(spec["split"][k],[i for i,r in enumerate(OLD) if r[0]==k]+ids)

    def test_horizon(self):
        from stage import sample_indices
        raw=SimpleNamespace(starts=np.array([0,50,99]),ends=np.array([50,99,160]))
        ids=sample_indices(raw,[0,2])
        self.assertTrue(np.all((ids==0) | ((ids>=99) & (ids<=110))))
        with self.assertRaises(ValueError):
            sample_indices(raw,[1])


if __name__ == "__main__":
    unittest.main()
