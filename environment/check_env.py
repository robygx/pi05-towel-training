"""Prepare or validate only the dependencies used by this JAX training route."""
import argparse
import base64
import hashlib
import importlib.metadata as md
import os
from pathlib import Path
import platform
import sys
import sysconfig

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
PATCH = CODE / "src/openpi/models_pytorch/transformers_replace"
PATCHES = {
    "models/gemma/configuration_gemma.py": "26fd0d0f52730ab32b6f337eb73ae9a26cb71ae0915bc49eced1d0e2ed8d0ec6",
    "models/gemma/modeling_gemma.py": "17eeb54e277939e58cd6f8a92719a275e36baf0c9f463b2754227d42f87aedde",
    "models/paligemma/modeling_paligemma.py": "c945d330b829264f927f3ee5339f977238631772de07a28e855e265bb85fd53c",
    "models/siglip/modeling_siglip.py": "ef2e99500f263fdd78db9d4d9a255e29d844eb92f53c25ad640f8056700ef84b",
}
LEROBOT = {
    "common/datasets/lerobot_dataset.py": "2c56f002392d15f41147f0e635d53cdc31cd04fe676bec6f329206bbea622a0d",
    "common/datasets/video_utils.py": "0bcc946fb5e176aa0a8f547db81f6ad725746aa799f481a7c66160b2fce10e1b",
}


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_versions():
    problems = []
    lines = (HERE / "requirements.txt").read_text(encoding="utf8").splitlines()
    specs = [line for line in lines if line and not line.startswith("#")]
    for spec in specs:
        name, version = spec.split("==")
        try:
            actual = md.version(name)
        except md.PackageNotFoundError:
            actual = "missing"
        if actual != version:
            problems.append(f"{spec} (current: {actual})")
    require(not problems, "Dependency mismatches:\n" + "\n".join(problems))
    print(f"Verified {len(specs)} package versions.")


def check_files(base, entries):
    for rel, wanted in entries.items():
        path = base / rel
        require(path.is_file() and digest(path) == wanted, f"Missing or modified: {path}")


def prepare(venv):
    # Run only within the fresh venv created by rebuild.sh.
    site = Path(sysconfig.get_path("purelib")).resolve()
    require(sys.prefix != sys.base_prefix and Path(sys.prefix).resolve() == venv
            and site.is_relative_to(venv), "Unexpected virtual environment")
    require((venv / "sources/lerobot").is_dir(), "Missing local LeRobot source")
    check_files(venv / "sources/lerobot", LEROBOT)
    check_files(PATCH, PATCHES)
    dist = md.distribution("transformers")
    record = {str(f): f for f in dist.files or []}
    targets = []
    for rel, wanted in PATCHES.items():
        key = "transformers/" + rel
        dest = site / key
        require(dest.is_file() and dest.resolve() == dest and key in record, f"Bad patch target: {key}")
        if digest(dest) == wanted:
            continue
        original = record[key].hash
        actual = base64.urlsafe_b64encode(hashlib.sha256(dest.read_bytes()).digest()).rstrip(b"=").decode()
        require(original and original.mode == "sha256" and actual == original.value,
                f"Refusing to overwrite unknown changes: {key}")
        targets.append((PATCH / rel, dest))
    paths = [venv / "sources", CODE, CODE / "src", CODE / "packages/openpi-client/src"]
    require(all(p.is_dir() for p in paths), "Missing one or more local source roots")
    with (site / "gripper10.pth").open("x", encoding="utf8") as out:
        for p in paths:
            out.write(os.path.relpath(p, site) + "\n")
    for src, dest in targets:
        dest.write_bytes(src.read_bytes())
    check_files(site / "transformers", PATCHES)
    print(f"Applied {len(targets)} verified Transformers replacements in the new environment.")


def smoke(gpu):
    from scripts import train
    from openpi.training import config, data_loader, fold_towel_dataset
    import lerobot
    import av
    import jax
    import torch
    import torchvision
    import transformers
    import wandb
    from PIL import Image

    for mod in (train, config, data_loader, fold_towel_dataset):
        require(Path(mod.__file__).resolve().is_relative_to(CODE), f"Wrong source path for {mod.__name__}")
    check_files(Path(lerobot.__file__).resolve().parent, LEROBOT)
    check_files(Path(transformers.__file__).resolve().parent, PATCHES)
    require(torch.version.cuda == "12.6", f"Unexpected Torch CUDA build {torch.version.cuda}")
    model = config.get_config("pi05_encos_gripper10").model
    require(model.pi05 and model.action_horizon == 50, "Unexpected model configuration")
    require("av1" in av.codecs_available, "PyAV lacks AV1 support")
    print("Import check passed. pi0.5, horizon 50, AV1, Pillow, W&B.")
    print(f"JAX {jax.__version__}, Torch {torch.__version__}, torchvision {torchvision.__version__}")
    if gpu:
        ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        devices = jax.devices()
        require(len(devices) == len(ids) and all(d.platform == "gpu" for d in devices),
                f"Requested {len(ids)} devices, got {devices}")
        for d in devices:
            with jax.default_device(d):
                result = jax.numpy.sum(jax.numpy.arange(16))
                require(int(result.block_until_ready()) == 120, f"GPU arithmetic failed on {d}")
        print("GPU smoke check passed:", devices)


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--prepare", type=Path)
    mode.add_argument("--gpu", action="store_true")
    args = ap.parse_args()
    require(sys.version_info[:2] == (3, 11) and sys.platform == "linux" and platform.machine() == "x86_64",
            "Expected CPython 3.11 on Linux x86_64")
    check_versions()
    if args.prepare:
        prepare(args.prepare.resolve())
    else:
        if args.gpu:
            require(os.environ.get("CUDA_VISIBLE_DEVICES"), "Explicitly select GPUs")
        else:
            os.environ.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
        smoke(args.gpu)


if __name__ == "__main__":
    main()
