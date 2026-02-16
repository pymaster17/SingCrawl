import os
import pathlib

# Set TMPDIR to avoid /tmp space issues on compute nodes
# Lightning uses atomic save which writes to tmp first, then moves to final location
# Must be set BEFORE importing other packages that might cache tempdir
tmp_dir = pathlib.Path("ckpt") / ".tmp"
try:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmp_dir.resolve())
except Exception:
    pass

import click
import lightning as pl
from lightning.pytorch.callbacks import ModelCheckpoint, TQDMProgressBar
import torch
import yaml
from torch.utils.data import DataLoader

from dataset import MixedDataset, WeightedBinningAudioBatchSampler, collate_fn
from modules.task.forced_alignment import LitForcedAlignmentTask


@click.command()
@click.option(
    "--config_path",
    "-c",
    type=str,
    default="configs/train_config.yaml",
    show_default=True,
    help="training config path",
)
@click.option(
    "--data_folder",
    "-d",
    type=str,
    default="data",
    show_default=True,
    help="data folder path",
)
@click.option(
    "--pretrained_model_path",
    "-p",
    type=str,
    default=None,
    show_default=True,
    help="pretrained model path. if None, training from scratch",
)
@click.option(
    "--resume",
    "-r",
    is_flag=True,
    default=False,
    show_default=True,
    help="resume training from checkpoint",
)
@click.option(
    "--resume_from",
    type=str,
    default=None,
    help="specific checkpoint path to resume from",
)
def main(config_path: str, data_folder: str, pretrained_model_path, resume, resume_from):
    data_folder = pathlib.Path(data_folder)
    os.environ[
        "TORCH_CUDNN_V8_API_ENABLED"
    ] = "1"  # Prevent unacceptable slowdowns when using 16 precision
    


    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    with open(data_folder / "vocab.yaml") as f:
        vocab = yaml.safe_load(f)
    vocab_text = yaml.safe_dump(vocab)

    with open(data_folder / "global_config.yaml") as f:
        config_global = yaml.safe_load(f)
    config.update(config_global)

    torch.set_float32_matmul_precision(config["float32_matmul_precision"])
    pl.seed_everything(config["random_seed"], workers=True)

    # define dataset
    num_workers = config['dataloader_workers']
    train_dataset = MixedDataset(
        config["data_augmentation_size"], data_folder, prefix="train"
    )

    oversampling_weights = config["oversampling_weights"]
    if isinstance(oversampling_weights, dict):
        oversampling_weights = [
            oversampling_weights["no_label"],
            oversampling_weights["weak_label"],
            oversampling_weights["full_label"],
        ]

    train_sampler = WeightedBinningAudioBatchSampler(
        train_dataset.get_label_types(),
        train_dataset.get_wav_lengths(),
        oversampling_weights,
        config["batch_max_length"] / (2 if config["data_augmentation_size"] > 0 else 1),
        config["binning_length"],
        config["drop_last"],
    )
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_sampler=train_sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=True,
        prefetch_factor=(2 if num_workers > 0 else None),
    )

    valid_dataset = MixedDataset(0, data_folder, prefix="valid")
    valid_dataloader = DataLoader(
        dataset=valid_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )

    # model
    lightning_alignment_model = LitForcedAlignmentTask(
        vocab_text,
        config["model"],
        config["melspec_config"],
        config["optimizer_config"],
        config["loss_config"],
        config["data_augmentation_size"] > 0,
    )

    # trainer
    trainer = pl.Trainer(
        accelerator=config["accelerator"],
        devices=config["devices"],
        precision=config["precision"],
        gradient_clip_val=config["gradient_clip_val"],
        gradient_clip_algorithm=config["gradient_clip_algorithm"],
        default_root_dir=str(pathlib.Path("ckpt") / config["model_name"]),
        val_check_interval=config["val_check_interval"],
        check_val_every_n_epoch=None,
        max_epochs=-1,
        max_steps=config["optimizer_config"]["total_steps"],
        use_distributed_sampler=False,  # Use custom sampler instead of Lightning's distributed sampler
        callbacks=[
            TQDMProgressBar(refresh_rate=100),
            ModelCheckpoint(
                dirpath=pathlib.Path("ckpt") / config["model_name"],
                filename="{epoch}-{step}",
                every_n_train_steps=config.get("save_ckpt_interval", 5000),
                save_top_k=-1,  # Save all checkpoints
                save_last=True,
            ),
        ],
        enable_checkpointing=True,
    )

    ckpt_path = None
    if pretrained_model_path is not None:
        # load pretrained model weights
        pretrained = LitForcedAlignmentTask.load_from_checkpoint(pretrained_model_path)
        lightning_alignment_model.load_pretrained(pretrained)
    elif resume or resume_from:
        if resume_from:
            ckpt_path = resume_from
        else:
            # resume training state
            ckpt_dir = pathlib.Path("ckpt") / config["model_name"]
            ckpt_path_list = list(ckpt_dir.rglob("*.ckpt"))
            
            # Filter and sort by step count first
            step_checkpoints = []
            for p in ckpt_path_list:
                if "step=" in p.name:
                    try:
                        step = int(p.stem.split("step=")[-1])
                        step_checkpoints.append((step, p))
                    except ValueError:
                        continue
            
            if step_checkpoints:
                step_checkpoints.sort(key=lambda x: x[0], reverse=True)
                ckpt_path = str(step_checkpoints[0][1])
            else:
                # Fallback to last.ckpt if no step checkpoints found
                last_ckpt = ckpt_dir / "last.ckpt"
                if last_ckpt.exists():
                    ckpt_path = str(last_ckpt)
                else:
                    # Final fallback to modification time
                    if len(ckpt_path_list) > 0:
                        ckpt_path_list = sorted(
                            ckpt_path_list, key=lambda x: x.stat().st_mtime, reverse=True
                        )
                        ckpt_path = str(ckpt_path_list[0])
                    else:
                        ckpt_path = None

    # start training
    trainer.fit(
        model=lightning_alignment_model,
        train_dataloaders=train_dataloader,
        val_dataloaders=valid_dataloader,
        ckpt_path=ckpt_path,
    )

    trainer.save_checkpoint(
        str(pathlib.Path("ckpt") / config["model_name"]) + ".ckpt", weights_only=True
    )


if __name__ == "__main__":
    main()
