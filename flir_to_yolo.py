"""
FLIR ADAS v2 (COCO JSON) → YOLOv7 형식 변환 스크립트
- images_rgb_train/  → rgb/images/train
- images_thermal_train/ → thermal/images/train
- COCO JSON → YOLO .txt (cx cy w h normalized)
- 논문 관련 클래스: person(0), bike(1), car(2) 만 사용
"""

import json
import shutil
from pathlib import Path

BASE_DIR = Path("d:/beginer")
FLIR_DIR = BASE_DIR / "dataset/flir/FLIR_ADAS_v2"
OUTPUT_DIR = BASE_DIR / "dataset/flir_yolo"

# 논문에서 필요한 클래스만 필터 (person, bike, car)
TARGET_CLASSES = {"person": 0, "bike": 1, "car": 2}

SPLITS = {
    "train": ("images_rgb_train", "images_thermal_train"),
    "val":   ("images_rgb_val",   "images_thermal_val"),
}


def setup_dirs():
    for split in ["train", "val"]:
        for modal in ["rgb", "thermal"]:
            (OUTPUT_DIR / modal / "images" / split).mkdir(parents=True, exist_ok=True)
            (OUTPUT_DIR / modal / "labels" / split).mkdir(parents=True, exist_ok=True)


def coco_to_yolo(bbox, img_w, img_h):
    """COCO [x,y,w,h] → YOLO [cx,cy,w,h] normalized"""
    x, y, w, h = bbox
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    nw = w / img_w
    nh = h / img_h
    return max(0,min(1,cx)), max(0,min(1,cy)), max(0,min(1,nw)), max(0,min(1,nh))


def convert_split(split, rgb_dir_name, thermal_dir_name):
    rgb_dir = FLIR_DIR / rgb_dir_name
    thermal_dir = FLIR_DIR / thermal_dir_name
    rgb_json_path = rgb_dir / "coco.json"
    th_json_path = thermal_dir / "coco.json"

    if not rgb_json_path.exists():
        print(f"  JSON 없음: {rgb_json_path}")
        return

    print(f"\n[{split}] JSON 로드 중...")
    with open(rgb_json_path, encoding="utf-8") as f:
        rgb_coco = json.load(f)

    # Thermal JSON도 따로 로드 (파일명이 RGB와 다름)
    th_img_map = {}
    if th_json_path.exists():
        with open(th_json_path, encoding="utf-8") as f:
            th_coco = json.load(f)
        th_img_map = {img["id"]: img for img in th_coco["images"]}

    # 카테고리 매핑 (RGB JSON 기준)
    cat_map = {}
    for cat in rgb_coco["categories"]:
        name = cat["name"].lower()
        if name in TARGET_CLASSES:
            cat_map[cat["id"]] = TARGET_CLASSES[name]

    # 이미지 ID → 파일명/크기 매핑 (RGB)
    rgb_img_map = {img["id"]: img for img in rgb_coco["images"]}

    # 이미지별 어노테이션 그룹화
    ann_map = {}
    for ann in rgb_coco["annotations"]:
        if ann["category_id"] not in cat_map:
            continue
        img_id = ann["image_id"]
        ann_map.setdefault(img_id, []).append(ann)

    total = len(rgb_img_map)
    print(f"  총 {total}개 이미지 변환 중...")

    converted = 0
    for img_id, img_info in rgb_img_map.items():
        fname = img_info["file_name"]
        img_name = Path(fname).name
        img_w = img_info["width"]
        img_h = img_info["height"]

        stem = Path(img_name).stem
        boxes = []
        for ann in ann_map.get(img_id, []):
            cls = cat_map[ann["category_id"]]
            cx, cy, nw, nh = coco_to_yolo(ann["bbox"], img_w, img_h)
            boxes.append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        # RGB 이미지 복사
        rgb_src = rgb_dir / "data" / img_name
        if rgb_src.exists():
            shutil.copy2(rgb_src, OUTPUT_DIR / "rgb" / "images" / split / img_name)
            (OUTPUT_DIR / "rgb" / "labels" / split / f"{stem}.txt").write_text("\n".join(boxes))

        # Thermal 이미지 복사 (thermal JSON에서 같은 image_id의 파일명 사용)
        if img_id in th_img_map:
            th_fname = th_img_map[img_id]["file_name"]
            th_name = Path(th_fname).name
            th_src = thermal_dir / "data" / th_name
            if th_src.exists():
                shutil.copy2(th_src, OUTPUT_DIR / "thermal" / "images" / split / th_name)
                th_stem = Path(th_name).stem
                (OUTPUT_DIR / "thermal" / "labels" / split / f"{th_stem}.txt").write_text("\n".join(boxes))

        converted += 1
        if converted % 1000 == 0:
            print(f"  {converted}/{total} 완료")

    print(f"  {split} 완료: {converted}개")


def create_yaml():
    for modal in ["rgb", "thermal"]:
        yaml = (
            f"train: d:/beginer/dataset/flir_yolo/{modal}/images/train\n"
            f"val: d:/beginer/dataset/flir_yolo/{modal}/images/val\n\n"
            f"nc: 3\n"
            f"names: ['person', 'bike', 'car']\n"
        )
        out = BASE_DIR / "yolov7" / "data" / f"flir_{modal}.yaml"
        out.write_text(yaml)
        print(f"YAML 생성: {out}")


if __name__ == "__main__":
    setup_dirs()
    for split, (rgb_d, th_d) in SPLITS.items():
        convert_split(split, rgb_d, th_d)
    create_yaml()
    print("\nFLIR 변환 완료! flir_yolo/ 폴더 확인")
