"""Stage 2 of Encos folding. No raw recordings are included in this source package."""
import hashlib
import json
from pathlib import Path
import numpy as np

REPO = "hw-arm-towel/merged_gripper10"
PARENT_REPO = "hw-arm-towel/pi05-encos-fold-towel-93"
PARENT_DIR = "towel-fold-edited-301-from-pi05-base-step-50000"
PARENT_SHA = "9ee61a6e02da8d26c28180a619a12baca313d73f"
ASSET = "encos_edited301_train"
PROMPT = "fold a towel with both arms"
CFG = "pi05_encos_gripper10"
EXP = "edited301_50k_to_merged_gripper10"
GRIP = [7,15]


def need(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def adapt(values, scale, name):
    need(values.ndim == 2 and values.shape[1] == 16 and np.isfinite(values).all(),name+" must be finite 16-D")
    need(np.isfinite(scale) and scale>0, "Expected positive gripper scale")
    limits=[]
    for j in GRIP:
        u=np.unique(values[:,j])
        print("GRIPPER",name,j,"distinct",len(u),"range",float(u.min()),float(u.max()),flush=True)
        need(len(u)==2 and np.allclose(u,[0.,scale],rtol=0,atol=1e-5),
             f"{name}[{j}] expected 0/{scale}, got {u[:6]}. Confirm encoding, order and polarity with data owner.")
        limits.append(u.tolist())
    values[:,GRIP] = (values[:,GRIP] > scale/2).astype(np.float32)
    return limits


def build_raw(root,opts,decode):
    from openpi.training.fold_towel_dataset import FoldTowelDataset
    raw=FoldTowelDataset(root/"dataset",50,decode_images=decode)
    raw.grip_observed={"state":adapt(raw.state,opts["state_scale"],"state"),
                       "actions":adapt(raw.action,opts["action_scale"],"action")}
    return raw


class NewDataset:
    def __init__(self,root,opts):
        self.raw=build_raw(root,opts,True)
        self.indices=sample_indices(self.raw,load(root/"split.json")["train"])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self,i):
        return self.raw[int(self.indices[i])]


def sample_indices(raw,train):
    rng=np.random.default_rng(42)
    ids=rng.choice(train,size=sum(int(raw.ends[e]-raw.starts[e]) for e in train))
    # Only real 50-frame windows. Never supervise padded tails on short corrections.
    need(np.all(raw.ends[ids] - raw.starts[ids] >= 50), "Training episode shorter than one horizon")
    return rng.integers(raw.starts[ids],raw.ends[ids]-49)


def check(root,opts):
    import pyarrow.parquet as pq
    from openpi.training.fold_towel_dataset import CAMERAS
    from split_check import split_merged
    data=root/"dataset"
    info=load(data/"meta/info.json")
    lock=load(root/"dataset_lock.json")
    marker=load(root/"download_verified.json")
    need(lock["repo"]==marker["repo"]==REPO and marker["revision"]==lock["revision"],"Dataset lock mismatch")
    need(info["codebase_version"]=="v3.0" and info["total_episodes"]==591 and info["fps"]==30,
         "Expected a 591-episode LeRobot v3.0 export at 30 Hz; review any new version before adapting")
    need(info.get("robot_type")=="encos_dual_arm_towel","Unexpected robot_type")
    for key in ["action","observation.state"]:
        need(info["features"][key]["shape"]==[16],key+" must have 16 fields")
        print("FEATURE",key,info["features"][key].get("names"),flush=True)
    for cam in CAMERAS:
        need("observation.images."+cam in info["features"],"Missing "+cam)
    allowed=set(lock["files"])
    for folder in ("data","meta/episodes"):
        need(all(p.relative_to(data).as_posix() in allowed for p in (data/folder).rglob("*.parquet")),
             "Untracked parquet present, use a separate dataset directory")
    tasks=pq.read_table(data/"meta/tasks.parquet").to_pylist()
    normalize_text=lambda t:" ".join(str(t).lower().strip().rstrip(".").split())
    raw=build_raw(root,opts,False)
    prompts={normalize_text(t) for ep in raw.episodes for t in ep["tasks"]}
    need(len(tasks)==1 and prompts=={PROMPT} and all(len(ep["tasks"])==1 for ep in raw.episodes),
         f"Task mismatch: {sorted(prompts)[:4]} (expected {PROMPT}). Check with the data owner.")
    need(np.max(np.abs(raw.timestamp - raw.frame_index/raw.fps)) < .5/raw.fps,"Timestamp or FPS mismatch")
    for row in raw.episodes:
        for cam in CAMERAS:
            key="observation.images."+cam
            prefix="videos/"+key
            video=info["video_path"].format(video_key=key,chunk_index=row[prefix+"/chunk_index"],file_index=row[prefix+"/file_index"])
            need(video in allowed and (data/video).is_file(),f"Unverified video {video}")
    split,report=split_merged(raw,lock["files"],load(data/"meta/merge_sources.json"))
    reference=load(Path(__file__).with_name("checked_split.json"))
    need(lock["revision"]==reference["revision"] and split==reference["split"]
         and report["excluded_short"]==reference["excluded_short"],"Unexpected partition for the pinned release")
    excluded=list(map(int,report["excluded_short"]))
    need(sorted(sum(split.values(),[])+excluded)==list(range(591)) and all(split.values()),"Missing or non-disjoint split")
    ids=sample_indices(raw,split["train"])
    need(np.all(np.isin(raw.episode_index[ids],split["train"])),"Training includes holdout episodes")
    parent_norm=root/"parent"/"assets"/ASSET/"norm_stats.json"
    stats=load(parent_norm)["norm_stats"]
    ranges={}
    for key,a in [("state",raw.state),("actions",raw.action)]:
        lo,hi=[np.asarray(stats[key][q]) for q in ("q01","q99")]
        need(lo.shape==hi.shape==(16,) and np.all(hi>lo),"Invalid parent normalization for "+key)
        need((lo[GRIP]==0).all() and (hi[GRIP]==1).all(),"Unexpected parent gripper scale")
        sample=a[ids]
        coverage=np.mean((sample<lo)|(sample>hi),axis=0)
        print("OUTSIDE_PARENT_QUANTILES",key,np.round(coverage,3).tolist(),flush=True)
        ranges[key]={"fraction_outside_parent_quantiles":coverage.tolist(),
                     "new_q01":np.quantile(sample,.01,axis=0).tolist(),"new_q99":np.quantile(sample,.99,axis=0).tolist()}
        need(coverage.max()<.95,"At least one channel falls almost entirely outside the parent quantiles. Review units and order.")
    for e,stop in enumerate(raw.ends):
        last=raw[stop-1]
        need(last['episode_index']==e and last['action_is_pad'].sum()==49 and
             np.all(last['action']==raw.action[stop-1]),"Action sequence crosses episode boundary")
    raw.decode_images=True
    n=0
    for e in range(len(raw.episodes)):
        a,b=int(raw.starts[e]),int(raw.ends[e])
        for i in sorted({a,(a+b)//2,b-1}):
            frame=raw[i]
            for cam in CAMERAS:
                rgb=frame["observation.images."+cam]
                need(rgb.dtype==np.uint8 and rgb.ndim==3 and rgb.shape[-1]==3,"Bad RGB video")
                n+=1
        if e%100==0:print("VIDEO_CHECK",e,"/",len(raw.episodes),flush=True)
    save(root/"split.json",split)
    save(root/"overlap.json",report)
    outcome=dict(repo=REPO,revision=lock["revision"],features={k:info["features"][k].get("names") for k in ["observation.state","action"]},
                 fps=raw.fps,episodes=len(raw.episodes),frames=len(raw),gripper_raw=raw.grip_observed,
                 frames_per_split={k:int(sum(raw.ends[e]-raw.starts[e] for e in v)) for k,v in split.items()},
                 excluded_short=report["excluded_short"],intervention_counts={k:len(v) for k,v in report["interventions_gripper10"].items()},
                 sampling="Uniform training episode, then uniform valid 50-frame window, no padding",data_options=opts,task=PROMPT,counts={k:len(v) for k,v in split.items()},rgb_checks=n,quantiles=ranges,
                 inherited_parent=report["parent_matches"],partial_parent=report["partial_parent_matches"],
                 split_sha256=sha(root/"split.json"),norm_sha256=sha(parent_norm),lock_sha256=sha(root/"dataset_lock.json"))
    save(root/"validation.json",outcome)
    print("DATA_OK",outcome["revision"],outcome["counts"],"matches",outcome["inherited_parent"],
          "partial",outcome["partial_parent"],"RGB",n,flush=True)


def smoke(job):
    v=load(job.parent/"validation.json")
    run(job.parent,job,dict(data_options=v["data_options"],steps=10000,warmup=500,save_every=2000,
                           peak_lr=5e-6,end_lr=5e-7,dataset_revision=v["revision"]),"smoke")


def run(root,job,recipe,mode):
    import dataclasses
    import jax
    from openpi.training import config,data_loader,optimizer,weight_loaders
    from scripts import train
    smoke=mode=="smoke"
    active=1 if smoke else recipe["fsdp"]
    need(len(jax.devices())==active and all(x.platform==("cpu" if smoke else "gpu") for x in jax.devices()),"Unexpected devices")
    parent=root/"parent"
    parent_params=parent/"params"
    need((parent_params/"_METADATA").is_file(),"Missing Edited 301 params")
    def create(data_config,action_horizon,model_config):
        need(data_config.repo_id==REPO and action_horizon==50,"Wrong dataset or horizon")
        return NewDataset(root,recipe["data_options"])
    data_loader.create_torch_dataset=create
    base=config.get_config(CFG)
    data=dataclasses.replace(base.data,repo_id=REPO,assets=config.AssetsConfig(assets_dir=str(parent/"assets"),asset_id=ASSET))
    cfg=dataclasses.replace(base,name=CFG,exp_name=EXP,project_name="pi05_gripper10",
        data=data,assets_base_dir=str(parent/"assets"),checkpoint_base_dir=str(job/"checkpoints"),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(parent_params)),
        num_train_steps=recipe["steps"],batch_size=16,fsdp_devices=active,num_workers=4,seed=42,
        save_interval=recipe["save_every"],log_interval=100,keep_period=None,resume=mode=="resume",overwrite=False,
        wandb_enabled=True,wandb_scalar_only=True,ema_decay=.99,
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=recipe["warmup"],peak_lr=recipe["peak_lr"],
            decay_steps=recipe["steps"],decay_lr=recipe["end_lr"]),
        policy_metadata={**base.policy_metadata,"dataset_repo":REPO,"dataset_revision":recipe["dataset_revision"],
                         "parent":PARENT_DIR,"parent_revision":PARENT_SHA,"normalization":"frozen_parent","task_policy":PROMPT})
    need(cfg.model.pi05 and cfg.model.action_horizon==50 and cfg.data.create(cfg.assets_dirs,cfg.model).norm_stats is not None,
         "Unexpected model or missing stats")
    print("SOURCE",PARENT_SHA,PARENT_DIR,"data",recipe["dataset_revision"],"resume",cfg.resume,flush=True)
    if smoke:
        batches=data_loader.create_data_loader(cfg,shuffle=True,num_batches=2)
        i=-1
        for i,(obs,actions) in enumerate(batches):
            need(np.isfinite(np.asarray(obs.state)).all() and np.isfinite(np.asarray(actions)).all()
                 and actions.shape==(16,50,32),"Invalid model input")
            print("INPUT_READY",i,obs.state.shape,actions.shape,flush=True)
        need(i==1,"Incomplete smoke test")
        return
    train.main(cfg)
    end=cfg.checkpoint_dir/str(recipe["steps"]-1)
    need((load(end/"_CHECKPOINT_METADATA").get("commit_timestamp_nsecs") or 0)>0 and
         all((end/i/"_METADATA").is_file() for i in ("params","train_state")),"Final checkpoint incomplete")
    need(load(end/"assets"/ASSET/"norm_stats.json")==load(parent/"assets"/ASSET/"norm_stats.json"),"Stats changed")
    save(job/"completion.json",dict(updates=recipe["steps"],checkpoint=str(end),parent=PARENT_SHA,dataset=recipe["dataset_revision"]))

