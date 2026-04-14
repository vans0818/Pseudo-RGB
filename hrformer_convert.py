"""
HRFormer 변환(추론) 스크립트
학습된 모델로 Thermal 이미지 → Pseudo-RGB 이미지 일괄 변환
대상: KAIST thermal, FLIR thermal
"""

import os
import torch
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
from pathlib import Path
from tqdm import tqdm

from hrformer_model import HRFormerGenerator

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

BASE_DIR     = Path("d:/beginer")
WEIGHTS_PATH = BASE_DIR / "hrformer_weights/best.pt"
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_H, IMG_W = 512, 640

# 변환할 데이터셋 목록: (입력 폴더, 출력 폴더)
CONVERT_TARGETS = [
    # KAIST
    (BASE_DIR / "dataset/thermal/images/train",
     BASE_DIR / "dataset/pseudo_rgb/kaist/images/train"),
    (BASE_DIR / "dataset/thermal/images/val",
     BASE_DIR / "dataset/pseudo_rgb/kaist/images/val"),
    # FLIR
    (BASE_DIR / "dataset/flir_yolo/thermal/images/train",
     BASE_DIR / "dataset/pseudo_rgb/flir/images/train"),
    (BASE_DIR / "dataset/flir_yolo/thermal/images/val",
     BASE_DIR / "dataset/pseudo_rgb/flir/images/val"),
]


def load_generator(weights_path):
    G = HRFormerGenerator().to(DEVICE)
    ckpt = torch.load(weights_path, map_location=DEVICE)
    G.load_state_dict(ckpt["G"])
    G.eval()
    print(f"모델 로드 완료: {weights_path}")
    return G


def convert_folder(G, src_dir, dst_dir):
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((IMG_H, IMG_W)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    files = sorted(list(src_dir.glob("*.jpg")) + list(src_dir.glob("*.png")))
    print(f"\n변환 중: {src_dir} ({len(files)}장) → {dst_dir}")

    with torch.no_grad():
        for fpath in tqdm(files):
            img = Image.open(fpath).convert("RGB")
            x = transform(img).unsqueeze(0).to(DEVICE)  # [1, 3, H, W]
            pseudo_rgb = G(x)                             # [-1, 1]
            pseudo_rgb = (pseudo_rgb * 0.5 + 0.5).clamp(0, 1)  # [0, 1]
            save_image(pseudo_rgb, dst_dir / fpath.name)


def copy_labels():
    """라벨은 그대로 복사 (Pseudo-RGB는 동일 라벨 사용)"""
    import shutil
    label_pairs = [
        (BASE_DIR / "dataset/thermal/labels/train",
         BASE_DIR / "dataset/pseudo_rgb/kaist/labels/train"),
        (BASE_DIR / "dataset/thermal/labels/val",
         BASE_DIR / "dataset/pseudo_rgb/kaist/labels/val"),
        (BASE_DIR / "dataset/flir_yolo/thermal/labels/train",
         BASE_DIR / "dataset/pseudo_rgb/flir/labels/train"),
        (BASE_DIR / "dataset/flir_yolo/thermal/labels/val",
         BASE_DIR / "dataset/pseudo_rgb/flir/labels/val"),
    ]
    for src, dst in label_pairs:
        src = Path(src)
        dst = Path(dst)
        if src.exists():
            dst.mkdir(parents=True, exist_ok=True)
            for f in src.glob("*.txt"):
                shutil.copy2(f, dst / f.name)
    print("라벨 복사 완료")


def write_yamls():
    """YOLOv7용 YAML 파일 생성"""
    kaist_yaml = BASE_DIR / "yolov7/data/kaist_pseudo.yaml"
    flir_yaml  = BASE_DIR / "yolov7/data/flir_pseudo.yaml"

    kaist_yaml.write_text(
        f"train: {BASE_DIR}/dataset/pseudo_rgb/kaist/images/train\n"
        f"val:   {BASE_DIR}/dataset/pseudo_rgb/kaist/images/val\n\n"
        f"nc: 3\n"
        f"names: ['person', 'cyclist', 'car']\n",
        encoding="utf-8"
    )
    flir_yaml.write_text(
        f"train: {BASE_DIR}/dataset/pseudo_rgb/flir/images/train\n"
        f"val:   {BASE_DIR}/dataset/pseudo_rgb/flir/images/val\n\n"
        f"nc: 3\n"
        f"names: ['person', 'bike', 'car']\n",
        encoding="utf-8"
    )
    print(f"YAML 생성: {kaist_yaml}")
    print(f"YAML 생성: {flir_yaml}")


if __name__ == "__main__":
    G = load_generator(WEIGHTS_PATH)

    for src, dst in CONVERT_TARGETS:
        convert_folder(G, src, dst)

    copy_labels()
    write_yamls()

    print("\n=== Pseudo-RGB 변환 완료 ===")
    print("다음 단계: auto_pipeline.py 실행 (Pseudo-RGB YOLOv7 학습)")
