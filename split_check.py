"""Leakage checks for fine-tuning on a LeRobot v3 export.

Each row of parent_fingerprints.json (row number = old episode index) holds
[split, parquet_sha256, head_sha256, left_wrist_sha256, right_wrist_sha256].
The parent export, hw-arm-towel/towel-fold-edited @ ad77faed75e4fd8e330bcfc42ed333630c818f40,
has one file per episode per stream. The child need not have that layout.
"""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


SPLITS = ("train", "validation", "test")
CAMERAS = ("head", "left_wrist", "right_wrist")
STREAMS = ("parquet", *CAMERAS)
PARENT = Path(__file__).with_name("parent_fingerprints.json")


def _parent_index():
    rows = json.loads(PARENT.read_text(encoding="utf-8"))
    if Counter(row[0] for row in rows) != dict(zip(SPLITS, (241, 30, 30))):
        raise ValueError("Invalid Edited 301 split totals")
    lookup = {}
    for i, (label, *hashes) in enumerate(rows):
        for stream, sha in zip(STREAMS, hashes, strict=True):
            if not re.fullmatch("[0-9a-f]{64}", sha) or (stream, sha) in lookup:
                raise ValueError(f"Invalid or ambiguous parent digest: {stream}, episode {i}")
            lookup[stream, sha] = (i, label)
    return lookup


def _paths(info, row):
    # A data file can cover many episodes. Never infer file numbers from episode_index.
    if "data_path" in info and "data/chunk_index" in row and "data/file_index" in row:
        yield "parquet", info["data_path"].format(
            chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
        )
    else:
        yield "parquet", None
    for cam in CAMERAS:
        key = "observation.images." + cam
        prefix = "videos/" + key
        yield cam, info["video_path"].format(
            video_key=key,
            chunk_index=row[prefix + "/chunk_index"],
            file_index=row[prefix + "/file_index"],
        )


def _action_digest(values):
    # Same criterion as the parent audit. Identical actions stay together even if
    # the export changed state or video metadata. Normalize signed zero.
    x = np.array(values, dtype="<f4", order="C", copy=True)
    x[x == 0] = 0
    return hashlib.sha256(x).digest()


def make_split(raw, files):
    """Return sorted episode indices and an audit report. No disk writes or video decode."""
    lookup = _parent_index()
    fps = float(raw.info.get("fps", getattr(raw, "fps", 0)))
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("A positive video fps is required")
    n = len(raw.episodes)
    leaders = list(range(n))

    def root(i):
        while leaders[i] != i:
            leaders[i] = leaders[leaders[i]]
            i = leaders[i]
        return i

    first_action, first_clip = {}, {}
    sha_missing, file_counts = Counter(), Counter()
    matches = {}
    for i, row in enumerate(raw.episodes):
        lo, hi = int(raw.starts[i]), int(raw.ends[i])
        if row["episode_index"] != i or hi <= lo:
            raise ValueError(f"Invalid episode boundaries or ordering at {i}")
        clip = []
        for stream, path in _paths(raw.info, row):
            entry = files.get(path) if path else None
            oid = str(entry[1]).lower() if entry else ""
            if not re.fullmatch("[0-9a-f]{64}", oid):
                sha_missing[stream] += 1
            elif (stream, oid) in lookup:
                matches.setdefault(i, {})[stream] = lookup[stream, oid]
            if stream == "parquet":
                continue
            # Same file plus same *decoded interval*, not just the same container.
            start = row[f"videos/observation.images.{stream}/from_timestamp"]
            begin_frame = round(float(start) * fps)
            identity = oid if re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", oid) else path
            file_counts[stream, identity] += 1
            clip.append((identity, begin_frame, hi - lo))

        # Connected components also catch A=B by action and B=C by video.
        for table, value in ((first_action, _action_digest(raw.action[lo:hi])),
                             (first_clip, tuple(clip))):
            other = table.setdefault(value, i)
            leaders[root(i)] = root(other)

    groups = defaultdict(list)
    for i in range(n):
        groups[root(i)].append(i)
    split = {name: [] for name in SPLITS}
    fresh = []
    for members in groups.values():
        labels = {label for i in members for _, label in matches.get(i, {}).values()}
        if len(labels) > 1:
            raise ValueError(f"Conflicting parent splits {sorted(labels)} for episodes {members}")
        if labels:
            split[labels.pop()].extend(members)
        else:
            fresh.append(members)

    # Allocate by the number of fresh episodes, never breaking a duplicate group.
    inherited = {k: len(v) for k, v in split.items()}
    count = sum(map(len, fresh))
    holdout = round(count * 0.1)
    targets = dict(zip(SPLITS, (count - 2 * holdout, holdout, holdout)))
    remaining = targets.copy()
    for j in np.random.default_rng(42).permutation(len(fresh)):
        members = fresh[j]
        which = next((k for k in SPLITS if remaining[k] >= len(members)),
                     max(SPLITS, key=remaining.get))
        split[which].extend(members)
        remaining[which] -= len(members)
    for indices in split.values():
        indices.sort()

    # A shared video or one matching camera is only evidence of a shared source.
    # Keep these candidates in the parent's partition without declaring identity.
    exact, partial = {}, {}
    for i, hits in matches.items():
        ids = {p for p, _ in hits.values()}
        if len(ids) == 1 and ("parquet" in hits or all(c in hits for c in CAMERAS)):
            exact[str(i)] = next(iter(ids))
        else:
            partial[str(i)] = {stream: p for stream, (p, _) in hits.items()}
    report = {
        "seed": 42,
        "counts": {k: len(v) for k, v in split.items()},
        "inherited_counts": inherited,
        "parent_matches": len(exact),
        "parent_episode_by_child": exact,
        "partial_parent_matches": len(partial),
        "candidate_sources_by_child": partial,
        "unmatched_episodes": n - len(matches),
        "unlocked_episodes": count,
        "unlocked_targets": targets,
        "missing_sha256": dict(sha_missing),
        "shared_video_files": sum(v > 1 for v in file_counts.values()),
        "duplicate_groups": [m for m in groups.values() if len(m) > 1],
        "unique_action_trajectories": len(first_action),
        "unique_three_camera_intervals": len(first_clip),
        "limitations": [
            "A matching parquet or three matching camera files identify a parent source. "
            "A reused file may contain several intervals, not identical episodes.",
            "Partial camera matches conservatively inherit a split, not an episode identity.",
            "Unmatched episodes may still overlap the parent if videos were re-encoded, "
            "repacked or cropped and parquet changed, or SHA-256 data were missing.",
            "Within this export, identical action trajectories or identical three-camera "
            "frame intervals are grouped. Near duplicates and partial overlaps may be missed.",
        ],
    }
    return split, report


def split_merged(raw, files, sources):
    """Use the old split by position only as a precaution, not a proven crosswalk."""
    _, report = make_split(raw, files)
    if (len(sources) != 591 or len(raw.episodes) != 591 or report["duplicate_groups"]
            or report["parent_matches"] or report["partial_parent_matches"]):
        raise ValueError("Source layout or identity evidence changed. Review the split.")
    sources = sorted(sources, key=lambda m: m["episode_index"])
    if len({v["raw_episode"] for v in sources}) != 591:
        raise ValueError("Repeated source IDs require a grouped split.")
    lengths = raw.ends - raw.starts
    for i, row in enumerate(sources):
        expected = ("final_gripper10", i) if i < 301 else ("interventions_gripper10", i-301)
        if (row["episode_index"] != i or row["frames"] != lengths[i]
                or (row["source_dataset"], row["source_episode_index"]) != expected):
            raise ValueError("Episode metadata differs from the pinned merge at " + str(i))
    short = np.flatnonzero(lengths < 50).tolist()
    if short != [333, 341, 363, 369] or sum(lengths[:301]) != 401042 or sum(lengths[301:]) != 68364:
        raise ValueError("Review trajectory lengths before training")
    old = json.loads(PARENT.read_text(encoding="utf-8"))
    split = {k: [i for i, row in enumerate(old) if row[0] == k] for k in SPLITS}
    interventions = np.random.default_rng(42).permutation([i for i in range(301,591) if i not in short]).tolist()
    parts = [interventions[:228], interventions[228:257], interventions[257:]]
    separate = {k: sorted(ids) for k, ids in zip(SPLITS, parts, strict=True)}
    for k in SPLITS:
        split[k].extend(separate[k])
    if sorted(sum(split.values(), []) + short) != list(range(591)):
        raise ValueError("Invalid merged partition")
    # Remove counters from the generic fallback assignment. Keep the file identity audit.
    for key in ("inherited_counts", "unlocked_episodes", "unlocked_targets"):
        report.pop(key, None)
    report.update(
        counts={k: len(v) for k,v in split.items()},
        final_gripper10={k: [i for i in v if i < 301] for k,v in split.items()},
        interventions_gripper10=separate,
        excluded_short={str(i): int(lengths[i]) for i in short},
        evaluation="Report interventions separately. final_gripper10 may overlap the parent.",
        final_policy="Reused old split by index as a precaution. Source identity is unverified.",
    )
    return split, report
