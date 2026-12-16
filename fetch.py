#!/usr/bin/env python3
"""Pin and verify merged_gripper10, the published Edited 301 weights and tokenizer.

Both pinned HF assets are public. No tokens are required or sent.
--inspect pins the revision but only fetches meta/info.json and checks the supplied file inventory.
--check never contacts the network or imports the Hugging Face client.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import urllib.request


REPO = "hw-arm-towel/merged_gripper10"
PARENT = "hw-arm-towel/pi05-encos-fold-towel-93"
PARENT_REV = "9ee61a6e02da8d26c28180a619a12baca313d73f"
SUBFOLDER = "towel-fold-edited-301-from-pi05-base-step-50000"
NORM = "assets/encos_edited301_train/norm_stats.json"
TOK = "big_vision/paligemma_tokenizer.model"
TOKEN_SHA = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"
HUB = "https://huggingface.co"
INFO = "meta/info.json"
CAMERAS = ("head", "left_wrist", "right_wrist")


class AssetError(ValueError):
    """Validation failure safe to show without the HTTP client's request details."""


def require(ok, message):
    if not ok:
        raise AssetError(message)


def read(path):
    require(path.is_file(), f"Missing {path}. Run fetch.py with --root first.")
    return json.loads(path.read_text(encoding="utf-8"))


def publish(src, dst):
    """Do not silently replace existing data or a different revision lock."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    require(not dst.exists() and not dst.is_symlink(), f"Destination occupied: {dst}")
    src.rename(dst)


def record(path, contents):
    if path.exists():
        require(read(path) == contents, f"Conflicting {path}. Choose a new --root.")
        return
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".fetch-", delete=False) as handle:
        json.dump(contents, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
    publish(Path(handle.name), path)


def safe_name(name):
    require(isinstance(name, str) and "\\" not in name and ":" not in name
            and not set(name.split("/")).intersection({"", ".", "..", ".cache", ".git"})
            and not any(ord(c) < 32 for c in name), "Unsafe path in file inventory")


def validate_lock(lock, repo, revision=None):
    require(lock["repo"] == repo and re.fullmatch("[0-9a-f]{40}", lock["revision"]),
            "Unexpected repo or invalid revision in lock")
    require(not revision or revision == lock["revision"],
            "Revision conflicts with the existing pin. Use a fresh --root for another version.")
    require(lock["files"], "Empty file inventory")
    for name, (size, oid) in lock["files"].items():
        safe_name(name)
        require(type(size) is int and size >= 0 and isinstance(oid, str)
                and re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", oid),
                f"Missing or invalid size/hash: {name}")
    return lock


def parent_lock():
    doc = read(Path(__file__).resolve().with_name("parent_files.json"))
    validate_lock(doc, PARENT, PARENT_REV)
    files = doc["files"]
    require(doc["subfolder"] == SUBFOLDER and NORM in files and "params/_METADATA" in files
            and len(files) == 19 and sum(v[0] for v in files.values()) == 12441234459
            and all(k == NORM or k.startswith("params/") for k in files),
            "Incomplete Edited 301 release inventory")
    return doc


DATASET_REV = "2f87dad2deeedd2475846247a849006fc7763f7a"


def dataset_lock(root, revision=None, offline=False):
    # Bundled list of blob identifiers and sizes from the frozen, public HF tree.
    expected = validate_lock(read(Path(__file__).with_name("dataset_files.json")), REPO, DATASET_REV)
    require(len(expected["files"]) == 73 and sum(v[0] for v in expected["files"].values()) == 12218247892,
            "Inconsistent merged_gripper10 inventory")
    require(revision in (None, DATASET_REV), "This handoff is pinned to " + DATASET_REV)
    path = root / "dataset_lock.json"
    if offline or path.exists():
        require(read(path) == expected, "Unexpected dataset lock, use a clean work directory")
    else:
        record(path, expected)
    return expected


def verify(path, size, oid):
    require(path.is_file(), f"Missing file: {path}")
    require(path.stat().st_size == size, f"Unexpected size, original preserved: {path}")
    # A non-LFS file uses the Git blob ID, not a plain SHA-1 digest.
    digest = hashlib.sha1(f"blob {size}\0".encode()) if len(oid) == 40 else hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    require(digest.hexdigest() == oid, f"Hash mismatch, file preserved: {path}")


def get_files(root, lock, offline, inspect=False):
    parent = lock["repo"] == PARENT
    group = "parent" if parent else "dataset"
    dest = root / group
    staging = root / ".fetch" / group / lock["revision"]
    files = lock["files"]
    names = [INFO] if inspect else list(files)
    if not inspect:
        # The loader enumerates parquet shards. An extra stale shard can corrupt a run.
        for folder in (["params"] if parent else ["data", "meta", "videos"]):
            for path in (dest / folder).rglob("*"):
                if path.is_file():
                    require(path.relative_to(dest).as_posix() in files, f"Unpinned extra file: {path}")

    def ensure(name):
        path = dest / name
        size, oid = files[name]
        if offline or path.exists():
            verify(path, size, oid)
            return
        require(path.resolve().is_relative_to(dest.resolve()), "Download path escapes destination")
        from huggingface_hub import hf_hub_download

        # Keep .cache and resumable partial files outside the Orbax and LeRobot trees.
        source = (SUBFOLDER + "/" + name) if parent else name
        tmp = Path(hf_hub_download(repo_id=lock["repo"], revision=lock["revision"],
                                  repo_type="model" if parent else "dataset", filename=source,
                                  token=False, endpoint=HUB, local_dir=staging))
        verify(tmp, size, oid)
        publish(tmp, path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for count, _ in enumerate(pool.map(ensure, names), 1):
            if count % 100 == 0 or count == len(names):
                print(f"{group}: {count}/{len(names)} verified", flush=True)


def inspect_metadata(root, lock):
    meta = read(root / "dataset" / INFO)
    features = meta["features"]
    fields = ["observation.state", "action", *("observation.images." + k for k in CAMERAS)]
    desc = {k: meta.get(k) for k in ("codebase_version", "robot_type", "total_episodes",
                                     "total_frames", "total_tasks", "fps")}
    desc["features"] = {k: {s: features.get(k, {}).get(s) for s in ("dtype", "shape")} for k in fields}
    print(json.dumps(desc, ensure_ascii=False, indent=2), flush=True)
    problems = []
    if meta.get("codebase_version") != "v3.0" or meta.get("total_episodes") != 591 or meta.get("fps") != 30:
        problems.append("expected LeRobot v3.0, 591 episodes and 30 fps")
    for name in fields[:2]:
        if features.get(name, {}).get("shape") != [16]:
            problems.append(f"{name} expected shape [16]")
    for name in fields[2:]:
        if features.get(name, {}).get("dtype") != "video":
            problems.append(f"missing video feature {name}")
    for folder, ext in (("data/", ".parquet"), ("meta/episodes/", ".parquet"), ("videos/", ".mp4")):
        if not any(k.startswith(folder) and k.endswith(ext) for k in lock["files"]):
            problems.append(f"missing {folder}*{ext}")
    require(not problems, "Inspect this export before training: " + ", ".join(problems))


def tokenizer(root, offline):
    path = root / "cache" / TOK
    if offline or path.exists():
        require(path.is_file(), f"Missing tokenizer: {path}")
        verify(path, path.stat().st_size, TOKEN_SHA)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Public object. Never forward a Hub authorization header to Google Storage.
    with urllib.request.urlopen("https://storage.googleapis.com/" + TOK, timeout=60) as response:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".tokenizer-", delete=False) as f:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                f.write(block)
    tmp = Path(f.name)
    verify(tmp, tmp.stat().st_size, TOKEN_SHA)
    publish(tmp, path)


def run(root, revision=None, *, offline=False, inspect=False):
    root = Path(root).expanduser().resolve()
    if revision:
        require(re.fullmatch("[0-9a-f]{40}", revision), "Use the full 40-character commit SHA")
    if not offline:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.environ.setdefault("HF_XET_CACHE", str(root / ".fetch" / "xet"))
    lock = dataset_lock(root, revision, offline)
    receipt = dict(repo=REPO, revision=lock["revision"], verified_files=len(lock["files"]),
                   bytes=sum(x[0] for x in lock["files"].values()))
    print("DATASET_PIN", REPO, lock["revision"], receipt["verified_files"], "files,",
          receipt["bytes"], "bytes", flush=True)
    require(INFO in lock["files"], f"Missing {INFO} in dataset tree")
    get_files(root, lock, offline, inspect=True)
    inspect_metadata(root, lock)
    if inspect:
        print("METADATA_OK (only the inventory and meta/info.json were checked)")
        return lock
    parent = parent_lock()
    get_files(root, lock, offline)
    get_files(root, parent, offline)
    tokenizer(root, offline)
    path = root / "download_verified.json"
    if offline:
        require(read(path) == receipt, "Dataset verification receipt differs from lock")
    else:
        record(path, receipt)
    print("ASSETS_OK", lock["revision"], "parent", PARENT_REV, flush=True)
    return lock


def check(root, revision=None):
    """Fully verify the pinned assets and receipt locally, then return the dataset lock."""
    return run(root, revision, offline=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--revision", help="Optional assertion of the pinned dataset SHA.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify all files without network access")
    mode.add_argument("--inspect", action="store_true", help="Pin and check dataset metadata only")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        run(args.root, args.revision, offline=args.check, inspect=args.inspect)
    except AssetError as exc:
        sys.exit(str(exc))
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        sys.exit(f"{type(exc).__name__}: malformed lock or unexpected dataset schema.")
    except Exception as exc:
        # Hub errors may contain signed URLs. Do not print them or any authorization headers.
        status = getattr(getattr(exc, "response", None), "status_code", None) or getattr(exc, "code", "")
        sys.exit(f"{type(exc).__name__} {status}. Check local paths, disk, network and the "
                 "availability of the public repositories. Retry with the same --root.")


if __name__ == "__main__":
    main()
