"""Edited 301 to merged_gripper10: absolute joint targets, original binary grippers, no GP/GPR."""
from dataclasses import dataclass, replace
from pathlib import Path
import os

from openpi import transforms
from openpi.models.pi0_config import Pi0Config
from openpi.policies.fold_towel_policy import FoldTowelInputs, FoldTowelOutputs
from openpi.training import config as c
from openpi.training import optimizer, weight_loaders

BASE = Path(os.environ.get("FOLD_TOWEL_RUN_ROOT", "./run"))
NAME = "pi05_encos_gripper10"


@dataclass(frozen=True)
class FoldTowelDataConfig(c.DataConfigFactory):
    def create(self, assets_dirs, model_config):
        return replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=transforms.Group(inputs=[FoldTowelInputs()], outputs=[FoldTowelOutputs()]),
            model_transforms=c.ModelTransformFactory()(model_config),
        )


def get_configs():
    return [c.TrainConfig(
        name=NAME,
        exp_name="edited301_50k_to_merged_gripper10",
        model=Pi0Config(pi05=True, action_horizon=50, advantage_input=False, use_gp_prior=False, use_gpr=False),
        data=FoldTowelDataConfig(
            repo_id="hw-arm-towel/merged_gripper10",
            assets=c.AssetsConfig(assets_dir=str(BASE / "assets"), asset_id="encos_edited301_train"),
            base_config=c.DataConfig(prompt_from_task=False),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            os.environ.get("PI05_PARENT_PARAMS", "./parent/params")
        ),
        assets_base_dir=str(BASE / "assets"),
        checkpoint_base_dir=str(BASE / "checkpoints"),
        batch_size=16, num_workers=4, num_train_steps=10000,
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=500, peak_lr=5e-6, decay_steps=10000, decay_lr=5e-7),
        save_interval=2000, keep_period=None, ema_decay=0.99,
        wandb_enabled=True, wandb_scalar_only=True,
        policy_metadata={"robot_type": "encos_dual_arm_towel", "action_dim": 16, "action_space": "absolute_joint_targets", "fps": 30},
    )]
