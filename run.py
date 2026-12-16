"""Prepare and train Edited-301 -> merged_gripper10. No GPUs used except train/resume."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
PY=sys.executable


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def checksum():
    manifest=HERE/"SHA256SUMS"
    for row in manifest.read_text(encoding="utf-8").splitlines():
        digest,name=row.split("  ",1)
        require(hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest,
                "Pack changed: "+name+". Use a fresh copy or review the diff and regenerate SHA256SUMS.")
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def devices(ids):
    parts=ids.split(",")
    require(len(parts) in (1,2) and len(set(parts))==len(parts) and
            all(x.isdecimal() and str(int(x))==x for x in parts),"Pass --gpus 0,1 or --gpus 0 using assigned device numbers")
    cards=[]
    for i in parts:
        def query(q):
            return subprocess.check_output(["nvidia-smi","-i",i,q,"--format=csv,noheader,nounits"],
                                           text=True,timeout=15).strip()
        model,total,used,util,driver=map(str.strip,query("--query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version").split(","))
        require(not query("--query-compute-apps=pid") and int(used)<512 and int(util)<5,"GPU busy or not available: "+i)
        cards.append(dict(id=i,model=model,total_mib=int(total),used_mib=int(used),driver=driver))
    return cards


def export(log,steps):
    ret=subprocess.run([PY,str(HERE/"metrics/export.py"),"--log",str(log),"--out",str(log.parent),
                        "--dataset","hw-arm-towel/merged_gripper10","--target",str(steps)])
    if ret.returncode:
        print("Metric export failed. Preserve",log,flush=True)


def main():
    require(__debug__,"Do not use -O. Validation requires assertions.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["verify","prepare","train","resume"])
    p.add_argument("--root",type=Path,help="Private, dedicated data disk workspace used by fetch.py")
    p.add_argument("--job",default="stage2",help="Stage-2 subdirectory, e.g. stage2_retry if the first launch failed before saving")
    p.add_argument("--gpus",default="",help="Explicit assigned index list for train or resume")
    p.add_argument("--steps",type=int,help="Stage-2 optimizer updates (default 10000 when starting a run)")
    p.add_argument("--state-scale",type=float,help="Nonzero binary value in the two observed gripper channels (prepare only)")
    p.add_argument("--action-scale",type=float,help="Nonzero binary value in the two action gripper channels (prepare only)")
    a=p.parse_args()
    pack_sha=checksum()
    print("PACKAGE_OK",pack_sha,flush=True)
    if a.mode=="verify":return
    require(a.root and sys.platform=="linux","Supply --root on Linux")
    import fcntl
    import fetch
    import stage
    os.umask(0o077)
    root=a.root.expanduser().resolve()
    require(root.is_dir() and root!=HERE and not root.is_relative_to(HERE),"Use a separate data directory")
    lock=(root/".training.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(re.fullmatch("stage2(?:_[A-Za-z0-9-]+)?",a.job),"Use stage2 or stage2_<suffix>")
    job=root/a.job
    require(not job.is_symlink(),"Use a real job directory")
    folder=job/"checkpoints"/stage.CFG/stage.EXP
    training=a.mode!="prepare"
    require((not training and not a.gpus) or (training and a.gpus),"Specify --gpus only for train/resume")
    require(not training or (a.state_scale is None and a.action_scale is None),"Scale options only apply to prepare")
    require(a.mode=="train" or a.steps is None,"Supply --steps only at first train launch")
    if a.mode!="resume":
        require(not folder.exists() and not (job/"recipe.json").exists(),"Already launched. Use resume for a committed checkpoint or a fresh run directory.")
    else:
        require((job/"recipe.json").is_file() and (folder/"wandb_id.txt").is_file() and
                not (job/"completion.json").exists(),"Resume only an interrupted stage 2 run with checkpoints")
    dataset=fetch.check(root)
    require(fetch.PARENT_REV==stage.PARENT_SHA and fetch.SUBFOLDER==stage.PARENT_DIR,"Wrong parent model")
    # Milestone records and W&B caches live on the data disk, with no token sent to the worker.
    env=dict(os.environ)
    for k in ("HF_TOKEN","HUGGING_FACE_HUB_TOKEN","HUGGINGFACE_HUB_TOKEN","WANDB_API_KEY","JAX_PLATFORMS",
              "JAX_PLATFORM_NAME","XLA_CLIENT_MEM_FRACTION","XLA_PYTHON_CLIENT_PREALLOCATE","JAX_CUDA_VISIBLE_DEVICES"):
        env.pop(k,None)
    for name in ("tmp","wandb_cache","wandb_data","jax_cache"):
        (job/name).mkdir(parents=True,exist_ok=True)
    env.update(PYTHONPATH=os.pathsep.join(str(HERE/x) for x in (".","code","code/src","code/packages/openpi-client/src")),
        PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
        PI05_PARENT_PARAMS=str(root/"parent/params"),FOLD_TOWEL_RUN_ROOT=str(job),OPENPI_DATA_HOME=str(root/"cache"),
        WANDB_MODE="offline",WANDB_DIR=str(job),WANDB_DISABLE_CODE="true",WANDB_DISABLE_GIT="true",
        WANDB_CACHE_DIR=str(job/"wandb_cache"),WANDB_DATA_DIR=str(job/"wandb_data"),
        OPENPI_CHECK_MEMORY_BUDGET="1",XLA_PYTHON_CLIENT_MEM_FRACTION=".88",TMPDIR=str(job/"tmp"),
        JAX_COMPILATION_CACHE_DIR=str(job/"jax_cache"),OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",PYTHONFAULTHANDLER="1",CUDA_VISIBLE_DEVICES=a.gpus)
    if not training:
        env.update(JAX_PLATFORMS="cpu",JAX_ENABLE_COMPILATION_CACHE="false")
        opts=dict(state_scale=a.state_scale if a.state_scale is not None else 1.,
                  action_scale=a.action_scale if a.action_scale is not None else 1.)
        sys.path.insert(0,str(HERE/"code/src"))
        stage.check(root,opts)
        smoke=[PY,"-u","-c","from stage import *; smoke(Path.cwd())"]
        subprocess.run(smoke,cwd=job,env=env,check=True)
        stage.save(root/"prepared.json",dict(validation_sha=stage.sha(root/"validation.json"),pack_sha=pack_sha))
        print("PREPARE_OK",flush=True)
        return
    ready=stage.load(root/"prepared.json")
    val=stage.load(root/"validation.json")
    require(ready==dict(validation_sha=stage.sha(root/"validation.json"),pack_sha=pack_sha) and
            val["lock_sha256"]==stage.sha(root/"dataset_lock.json") and val["revision"]==dataset["revision"] and
            val["split_sha256"]==stage.sha(root/"split.json") and
            val["norm_sha256"]==stage.sha(root/"parent/assets"/stage.ASSET/"norm_stats.json"),"Run prepare on these exact assets first")
    env.update(NCCL_P2P_DISABLE="1",NCCL_CUMEM_HOST_ENABLE="0")
    cards=devices(a.gpus)
    need_gib=300
    resume_label=None
    if a.mode=="resume":
        recipe=stage.load(job/"recipe.json")
        require(recipe["pack_sha"]==pack_sha and recipe["validation_sha"]==ready["validation_sha"] and
                recipe["fsdp"]==len(cards),"Wrong package, dataset, split, or card count for resume")
        labels=sorted(int(x.name) for x in folder.iterdir() if x.name.isdecimal() and x.is_dir())
        require(labels and labels[-1]<recipe["steps"]-1,"No intermediate committed checkpoint")
        resume_label=labels[-1]
        latest=folder/str(resume_label)
        require((stage.load(latest/"_CHECKPOINT_METADATA").get("commit_timestamp_nsecs") or 0)>0
                and all((latest/k/"_METADATA").is_file() for k in ("params","train_state")) and
                stage.load(latest/"assets"/stage.ASSET/"norm_stats.json")==stage.load(root/"parent/assets"/stage.ASSET/"norm_stats.json"),
                "Incomplete stage-2 checkpoint or different normalization")
        need_gib=max(75,300-40*len(labels))
    else:
        steps=10000 if a.steps is None else a.steps
        require(steps>=1000 and steps%500==0,"Use multiples of 500, at least 1000 updates")
        recipe=dict(parent=stage.PARENT_REPO,subfolder=stage.PARENT_DIR,parent_revision=stage.PARENT_SHA,
                parent_completed_updates=50000,init="parent EMA, fresh optimizer",dataset=stage.REPO,
                dataset_revision=val["revision"],data_options=val["data_options"],sampling=val["sampling"],validation_sha=ready["validation_sha"],
                pack_sha=pack_sha,seed=42,fsdp=len(cards),steps=steps,warmup=min(500,steps//10),peak_lr=5e-6,
                end_lr=5e-7,save_every=steps//5,batch=16,log_interval=100,ema=.99,normalization="frozen_parent",
                optimizer="AdamW",beta1=.9,beta2=.95,weight_decay=1e-10,clip_global_norm=1.,horizon=50,compute="bfloat16",
                loss="flow matching mean((v - (noise - action))^2)",wandb="offline scalars")
    free=shutil.disk_usage(job).free
    require(free>=need_gib*1024**3,f"Need {need_gib} GiB free, including space for checkpoint saves")
    print("PREFLIGHT",cards,"bytes_free",free,"output",folder,flush=True)
    if len(cards)==2:
        for test in ["cputest.py","fsdp_guard.py"]:
            subprocess.run([PY,"-u",str(HERE/"environment"/test)],env=dict(env,XLA_PYTHON_CLIENT_PREALLOCATE="false"),cwd=job,check=True)
    else:
        env.setdefault("XLA_FLAGS","--xla_gpu_enable_triton_gemm=false")
    if a.mode=="train":
        stage.save(job/"recipe.json",recipe)
    evidence=job/"evidence"/dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    evidence.mkdir(parents=True)
    for src in (job/"recipe.json",root/"validation.json",root/"split.json",root/"overlap.json",HERE/"SHA256SUMS"):
        shutil.copyfile(src,evidence/src.name)
    record=dict(started_unix=time.time(),mode=a.mode,requested_checkpoint=resume_label,gpus=cards,free_bytes=free)
    stage.save(evidence/"run.json",record)
    cmd=[PY,"-u","-c","from stage import *; run(Path.cwd().parent,Path.cwd(),load(Path('recipe.json')),"+repr(a.mode)+")"]
    log=evidence/"train.log"
    print("LOG",log,flush=True)
    with log.open("xb") as stream:
        proc=subprocess.Popen(cmd,cwd=job,env=env,stdout=stream,stderr=subprocess.STDOUT)
        while True:
            try:
                rc=proc.wait(timeout=300)
                break
            except subprocess.TimeoutExpired:
                export(log,recipe["steps"])
    record.update(exit_code=rc,ended_unix=time.time())
    stage.save(evidence/"run.json",record)
    export(log,recipe["steps"])
    require(rc==0 and (job/"completion.json").exists(),f"Training incomplete. Review {log}")
    shutil.copyfile(job/"completion.json",evidence/"completion.json")
    print("STAGE2_COMPLETED",stage.load(job/"completion.json"))


if __name__=="__main__":
    main()
