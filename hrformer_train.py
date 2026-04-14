"""
HRFormer Image Translation 학습 스크립트
KAIST 열영상-RGB 쌍(pair) 데이터로 Thermal → Pseudo-RGB 변환 모델 학습
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from pathlib import Path

from hrformer_model import HRFormerGenerator, PatchGANDiscriminator

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ── 설정 ─────────────────────────────────────────────────────
BASE_DIR        = Path("d:/beginer")
THERMAL_TRAIN   = BASE_DIR / "dataset/thermal/images/train"
THERMAL_VAL     = BASE_DIR / "dataset/thermal/images/val"
RGB_TRAIN       = BASE_DIR / "dataset/rgb/images/train"
RGB_VAL         = BASE_DIR / "dataset/rgb/images/val"
SAVE_DIR        = BASE_DIR / "hrformer_weights"
LOG_FILE        = BASE_DIR / "hrformer_log.txt"

IMG_H, IMG_W    = 256, 320
EPOCHS          = 100
BATCH_SIZE      = 4
LR              = 2e-4
LAMBDA_L1       = 100
SAVE_EVERY      = 10
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS     = 0
CACHE_IMAGES    = False
USE_AMP         = True


# ── 데이터셋 ─────────────────────────────────────────────────

class ThermalRGBDataset(Dataset):
    def __init__(self, thermal_dir, rgb_dir, img_h=IMG_H, img_w=IMG_W, cache=False):
        self.thermal_dir = Path(thermal_dir)
        self.rgb_dir = Path(rgb_dir)
        thermal_files = set(f.name for f in self.thermal_dir.glob("*.jpg"))
        rgb_files = set(f.name for f in self.rgb_dir.glob("*.jpg"))
        self.files = sorted(thermal_files & rgb_files)
        assert len(self.files) > 0, f"쌍 데이터 없음: {thermal_dir}"
        self.img_h, self.img_w = img_h, img_w

        self.to_tensor = transforms.Compose([
            transforms.Resize((img_h, img_w)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
        self.hflip = transforms.RandomHorizontalFlip(p=0.5)

        # RAM 캐싱: 첫 epoch에서 디스크 I/O 제거
        self.cache = cache
        self.thermal_cache = {}
        self.rgb_cache = {}
        if cache:
            print(f"이미지 캐싱 중 ({len(self.files)}장)...")
            for fname in self.files:
                self.thermal_cache[fname] = Image.open(self.thermal_dir / fname).convert("RGB")
                self.rgb_cache[fname] = Image.open(self.rgb_dir / fname).convert("RGB")
            print("캐싱 완료")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        if self.cache:
            thermal = self.thermal_cache[fname]
            rgb = self.rgb_cache[fname]
        else:
            thermal = Image.open(self.thermal_dir / fname).convert("RGB")
            rgb = Image.open(self.rgb_dir / fname).convert("RGB")

        # 동일한 flip 적용
        seed = torch.randint(0, 2**32, (1,)).item()
        torch.manual_seed(seed)
        thermal = self.hflip(thermal)
        torch.manual_seed(seed)
        rgb = self.hflip(rgb)

        return self.to_tensor(thermal), self.to_tensor(rgb)


# ── 손실 함수 ────────────────────────────────────────────────

class GANLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = nn.BCEWithLogitsLoss()

    def __call__(self, pred, is_real):
        target = torch.ones_like(pred) if is_real else torch.zeros_like(pred)
        return self.loss(pred, target)


# ── 유틸 ─────────────────────────────────────────────────────

def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_checkpoint(G, D, opt_G, opt_D, epoch, path):
    torch.save({
        "epoch": epoch,
        "G": G.state_dict(),
        "D": D.state_dict(),
        "opt_G": opt_G.state_dict(),
        "opt_D": opt_D.state_dict(),
    }, path)


def load_checkpoint(G, D, opt_G, opt_D, path):
    ckpt = torch.load(path, map_location=DEVICE)
    G.load_state_dict(ckpt["G"])
    D.load_state_dict(ckpt["D"])
    opt_G.load_state_dict(ckpt["opt_G"])
    opt_D.load_state_dict(ckpt["opt_D"])
    return ckpt["epoch"]


# ── 학습 ─────────────────────────────────────────────────────

def train():
    SAVE_DIR.mkdir(exist_ok=True)
    log("=== HRFormer 학습 시작 ===")
    log(f"Device: {DEVICE}")

    # 데이터셋
    train_ds = ThermalRGBDataset(THERMAL_TRAIN, RGB_TRAIN, cache=CACHE_IMAGES)
    val_ds   = ThermalRGBDataset(THERMAL_VAL, RGB_VAL, cache=CACHE_IMAGES)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=False)
    val_dl   = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=NUM_WORKERS)
    log(f"Train: {len(train_ds)}쌍 / Val: {len(val_ds)}쌍")

    # 모델
    G = HRFormerGenerator().to(DEVICE)
    D = PatchGANDiscriminator().to(DEVICE)

    # 옵티마이저 (lr 절반 지점부터 선형 감소)
    opt_G = optim.Adam(G.parameters(), lr=LR, betas=(0.5, 0.999))
    opt_D = optim.Adam(D.parameters(), lr=LR, betas=(0.5, 0.999))

    def lr_lambda(epoch):
        if epoch < EPOCHS // 2:
            return 1.0
        return 1.0 - (epoch - EPOCHS // 2) / (EPOCHS // 2)

    sch_G = optim.lr_scheduler.LambdaLR(opt_G, lr_lambda)
    sch_D = optim.lr_scheduler.LambdaLR(opt_D, lr_lambda)

    gan_loss = GANLoss().to(DEVICE)
    l1_loss  = nn.L1Loss()
    scaler_G = GradScaler(enabled=USE_AMP)
    scaler_D = GradScaler(enabled=USE_AMP)

    # 처음부터 재학습 (기존 체크포인트 무시)
    start_epoch = 0
    log("  → 처음부터 학습 시작 (재학습)")

    best_val_loss = float("inf")

    for epoch in range(start_epoch, EPOCHS):
        G.train(); D.train()
        loss_G_sum = loss_D_sum = 0.0

        for step, (thermal, real_rgb) in enumerate(train_dl):
            thermal  = thermal.to(DEVICE, non_blocking=True)
            real_rgb = real_rgb.to(DEVICE, non_blocking=True)

            # ── Discriminator 학습 (2스텝마다 1회 — mode collapse 방지) ──
            with autocast(enabled=USE_AMP):
                fake_rgb  = G(thermal)
                pred_real = D(thermal, real_rgb)
                pred_fake = D(thermal, fake_rgb.detach())
                loss_D = (gan_loss(pred_real, True) + gan_loss(pred_fake, False)) * 0.5
            if step % 2 == 0:
                opt_D.zero_grad()
                scaler_D.scale(loss_D).backward()
                scaler_D.step(opt_D)
                scaler_D.update()
            else:
                loss_D.detach()

            # ── Generator 학습 ──
            with autocast(enabled=USE_AMP):
                pred_fake2 = D(thermal, fake_rgb)
                loss_G_gan = gan_loss(pred_fake2, True)
                loss_G_l1  = l1_loss(fake_rgb, real_rgb) * LAMBDA_L1
                loss_G = loss_G_gan + loss_G_l1
            opt_G.zero_grad()
            scaler_G.scale(loss_G).backward()
            scaler_G.step(opt_G)
            scaler_G.update()

            loss_G_sum += loss_G.item()
            loss_D_sum += loss_D.item()

        sch_G.step(); sch_D.step()

        # 검증
        G.eval()
        val_l1 = 0.0
        with torch.no_grad(), autocast(enabled=USE_AMP):
            for thermal, real_rgb in val_dl:
                thermal  = thermal.to(DEVICE, non_blocking=True)
                real_rgb = real_rgb.to(DEVICE, non_blocking=True)
                fake_rgb = G(thermal)
                val_l1  += l1_loss(fake_rgb, real_rgb).item()
        val_l1 /= len(val_dl)

        n = len(train_dl)
        log(f"Epoch [{epoch+1}/{EPOCHS}] "
            f"G={loss_G_sum/n:.4f} D={loss_D_sum/n:.4f} "
            f"val_L1={val_l1:.4f}")

        # 체크포인트 저장
        save_checkpoint(G, D, opt_G, opt_D, epoch, last_ckpt)
        if (epoch + 1) % SAVE_EVERY == 0:
            save_checkpoint(G, D, opt_G, opt_D, epoch,
                            SAVE_DIR / f"epoch_{epoch+1:03d}.pt")
        if val_l1 < best_val_loss:
            best_val_loss = val_l1
            save_checkpoint(G, D, opt_G, opt_D, epoch, SAVE_DIR / "best.pt")
            log(f"  → best 갱신 (val_L1={val_l1:.4f})")

    log("=== HRFormer 학습 완료 ===")
    log(f"최적 모델: {SAVE_DIR / 'best.pt'}")


if __name__ == "__main__":
    train()
