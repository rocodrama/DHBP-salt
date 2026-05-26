from __future__ import annotations
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import hydra
from omegaconf import DictConfig, OmegaConf

import segmentation_models_pytorch as smp

from .data import HairOnlyDataset, AugmentConfig
from .losses import CEDiceLoss
from .metrics import iou_hair_from_logits, dice_hair_from_logits

import cv2
from PIL import Image
from torchvision.transforms import functional as TF

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class EarlyStopper:
    patience: int = 10
    mode: str = "max"  # "max" for IoU
    best: float = -1e9
    bad: int = 0

    def step(self, value: float) -> bool:
        improved = value > self.best if self.mode == "max" else value < self.best
        if improved:
            self.best = value
            self.bad = 0
            return False
        self.bad += 1
        return self.bad >= self.patience


def build_model(cfg: DictConfig) -> torch.nn.Module:
    return smp.UnetPlusPlus(
        encoder_name=str(cfg.model.encoder),
        encoder_weights=str(cfg.model.encoder_weights),
        classes=int(cfg.model.num_classes),
        activation=None,
    )

def run_test_inference(model, test_root, out_dir, device):
    test_root = Path(test_root)
    if not test_root.exists():
        return

    img_paths = list(test_root.rglob("*.png")) + list(test_root.rglob("*.jpg"))
    if not img_paths:
        return

    model.eval()

    for p in img_paths:
        img = Image.open(p).convert("RGB").resize((512, 512))
        img_t = TF.to_tensor(img)
        img_t = TF.normalize(img_t, mean=(0.485,0.456,0.406),
                                     std=(0.229,0.224,0.225))
        img_t = img_t.unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(img_t)
            pred = logits.argmax(dim=1)[0].cpu().numpy()

        mask = (pred == 1).astype(np.uint8) * 255
        img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        overlay = img_bgr.copy()
        overlay[pred==1] = (0,0,255)
        overlay = cv2.addWeighted(overlay,0.4,img_bgr,0.6,0)

        rel = p.relative_to(test_root)
        save_dir = out_dir / "samples" / rel.parent
        save_dir.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(save_dir / f"{p.stem}_mask.png"), mask)
        cv2.imwrite(str(save_dir / f"{p.stem}_overlay.png"), overlay)


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))

    seed_everything(int(cfg.train.seed))

    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

    # optional wandb
    use_wandb = bool(cfg.wandb.enabled)
    if use_wandb:
        import wandb
        mode = str(cfg.wandb.mode)
        if mode == "disabled":
            os.environ["WANDB_DISABLED"] = "true"
        wandb.init(
            project=str(cfg.wandb.project),
            name=cfg.wandb.name,
            entity=cfg.wandb.entity,
            mode=mode,
            config=OmegaConf.to_container(cfg, resolve=True),
            tags=list(cfg.wandb.tags) if cfg.wandb.tags else None,
            notes=cfg.wandb.notes,
        )

    # datasets
    aug_cfg = AugmentConfig(
        hflip_p=float(cfg.augment.hflip_p),
        brightness=float(cfg.augment.jitter.brightness),
        contrast=float(cfg.augment.jitter.contrast),
        saturation=float(cfg.augment.jitter.saturation),
        hue=float(cfg.augment.jitter.hue),
    )

    train_ds = HairOnlyDataset(
        root=str(cfg.data.root),
        split=str(cfg.data.train_dir),
        image_dir=str(cfg.data.image_dir),
        hair_dir=str(cfg.data.hair_dir),
        exts=tuple(cfg.data.image_exts),
        strict=bool(cfg.data.strict),
        augment=bool(cfg.augment.enabled),
        aug_cfg=aug_cfg,
    )
    val_ds = HairOnlyDataset(
        root=str(cfg.data.root),
        split=str(cfg.data.val_dir),
        image_dir=str(cfg.data.image_dir),
        hair_dir=str(cfg.data.hair_dir),
        exts=tuple(cfg.data.image_exts),
        strict=bool(cfg.data.strict),
        augment=False,
        aug_cfg=aug_cfg,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.train.batch_size),
        shuffle=True,
        num_workers=int(cfg.train.num_workers),
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg.train.batch_size),
        shuffle=False,
        num_workers=int(cfg.train.num_workers),
        pin_memory=True,
        drop_last=False,
    )

    model = build_model(cfg).to(device)

    criterion = CEDiceLoss(
        ce_weight=tuple(float(x) for x in cfg.loss.ce_weight),
        dice_weight=float(cfg.loss.dice_weight),
        smooth=float(cfg.loss.smooth),
        loss_type=str(getattr(cfg.loss, "loss_type", "focal_tversky")),
        alpha=float(getattr(cfg.loss, "alpha", 0.7)),
        beta=float(getattr(cfg.loss, "beta", 0.3)),
        gamma=float(getattr(cfg.loss, "gamma", 1.33)),
    ).to(device)


    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.train.lr),
        weight_decay=float(cfg.train.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cfg.train.epochs))

    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg.train.amp))

    out_dir = Path(os.getcwd())
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"

    stopper = EarlyStopper(patience=int(cfg.train.early_stop_patience), mode="max")

    global_step = 0
    best_iou = -1.0

    for epoch in range(1, int(cfg.train.epochs) + 1):
        # ---------------- train ----------------
        model.train()
        tr_loss = 0.0
        tr_iou = 0.0
        tr_dice = 0.0
        n = 0

        for batch in train_loader:
            img = batch["image"].to(device, non_blocking=True)
            tgt = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=bool(cfg.train.amp)):
                logits = model(img)
                loss = criterion(logits, tgt)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_loss += float(loss.item())
            tr_iou += iou_hair_from_logits(logits.detach(), tgt)
            tr_dice += dice_hair_from_logits(logits.detach(), tgt)
            n += 1
            global_step += 1

            if cfg.train.log_every and (global_step % int(cfg.train.log_every) == 0):
                print(f"[train] epoch={epoch} step={global_step} loss={tr_loss/n:.4f} iou={tr_iou/n:.4f} dice={tr_dice/n:.4f}")

        scheduler.step()

        tr_loss /= max(1, n)
        tr_iou /= max(1, n)
        tr_dice /= max(1, n)

        # ---------------- val ----------------
        model.eval()
        va_loss = 0.0
        va_iou = 0.0
        va_dice = 0.0
        m = 0

        with torch.no_grad():
            for batch in val_loader:
                img = batch["image"].to(device, non_blocking=True)
                tgt = batch["label"].to(device, non_blocking=True)

                with torch.cuda.amp.autocast(enabled=bool(cfg.train.amp)):
                    logits = model(img)
                    loss = criterion(logits, tgt)

                va_loss += float(loss.item())
                va_iou += iou_hair_from_logits(logits, tgt)
                va_dice += dice_hair_from_logits(logits, tgt)
                m += 1

        va_loss /= max(1, m)
        va_iou /= max(1, m)
        va_dice /= max(1, m)

        print(f"[epoch {epoch}] train_loss={tr_loss:.4f} train_iou={tr_iou:.4f} val_loss={va_loss:.4f} val_iou={va_iou:.4f}")

        if use_wandb:
            import wandb
            wandb.log({
                "epoch": epoch,
                "train/loss": tr_loss,
                "train/iou_hair": tr_iou,
                "train/dice_hair": tr_dice,
                "val/loss": va_loss,
                "val/iou_hair": va_iou,
                "val/dice_hair": va_dice,
                "lr": scheduler.get_last_lr()[0],
            }, step=global_step)

        # save last
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "cfg": OmegaConf.to_container(cfg, resolve=True),
            "best_iou": best_iou,
        }, last_path)

        # save best
        if va_iou > best_iou:
            best_iou = va_iou
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "cfg": OmegaConf.to_container(cfg, resolve=True),
                "best_iou": best_iou,
            }, best_path)
            run_test_inference(model, Path(cfg.data.root) / "test", out_dir, device)
            print(f"✅ saved best: {best_path} (val_iou={best_iou:.4f})")

        # early stop
        if stopper.step(va_iou):
            print(f"🛑 early stopping: no improvement for {stopper.patience} epochs. best_iou={stopper.best:.4f}")
            break

    if use_wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
