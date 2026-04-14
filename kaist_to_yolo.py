"""
KAIST Multispectral Dataset → YOLOv7 형식 변환 스크립트
- images/{set}/{video}/lwir/*.jpg  → thermal
- images/{set}/{video}/visible/*.jpg → rgb
- annotations-xml-new-sanitized/{set}/{video}/{frame}.xml → YOLO .txt
- 클래스: 0=person, 1=people, 2=cyclist
"""

import tarfile
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_DIR = Path("d:/beginer")
ARCHIVE = BASE_DIR / "dataset/kaist_preview.zip"
EXTRACT_DIR = BASE_DIR / "dataset/kaist"
OUTPUT_DIR = BASE_DIR / "dataset"

CLASS_MAP = {"person": 0, "people": 1, "cyclist": 2}
IMG_W, IMG_H = 640, 480
VAL_RATIO = 0.1


def extract():
    if EXTRACT_DIR.exists():
        print("이미 압축 해제됨, 스킵")
        return
    print("압축 해제 중 (tar.gz)...")
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        tar.extractall(EXTRACT_DIR)
    print("압축 해제 완료")


def parse_xml(xml_path):
    """KAIST XML → YOLO 형식 박스 리스트"""
    boxes = []
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        for obj in root.findall("object"):
            label = obj.find("name").text.strip().lower()
            if label not in CLASS_MAP:
                continue
            bndbox = obj.find("bndbox")
            if bndbox is None:
                continue
            x = int(bndbox.find("x").text)
            y = int(bndbox.find("y").text)
            w = int(bndbox.find("w").text)
            h = int(bndbox.find("h").text)
            if w <= 0 or h <= 0:
                continue
            cx = (x + w / 2) / IMG_W
            cy = (y + h / 2) / IMG_H
            nw = w / IMG_W
            nh = h / IMG_H
            # 범위 클리핑
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            nw = max(0.0, min(1.0, nw))
            nh = max(0.0, min(1.0, nh))
            boxes.append(f"{CLASS_MAP[label]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    except Exception as e:
        pass
    return boxes


def setup_dirs():
    for split in ["train", "val"]:
        for modal in ["rgb", "thermal"]:
            (OUTPUT_DIR / modal / "images" / split).mkdir(parents=True, exist_ok=True)
            (OUTPUT_DIR / modal / "labels" / split).mkdir(parents=True, exist_ok=True)


def convert():
    setup_dirs()
    root = EXTRACT_DIR / "kaist-cvpr15-preview"
    img_root = root / "images"
    ann_root = root / "annotations-xml-new-sanitized"

    # visible 이미지 목록 (._로 시작하는 맥OS 메타파일 제외)
    visible_imgs = [
        p for p in img_root.rglob("visible/*.jpg")
        if not p.name.startswith("._")
    ]
    total = len(visible_imgs)
    val_count = int(total * VAL_RATIO)
    print(f"총 {total}개 이미지 쌍 변환 시작...")

    converted = 0
    for idx, rgb_path in enumerate(sorted(visible_imgs)):
        split = "val" if idx < val_count else "train"

        # set/video/frame 추출
        # rgb_path: .../images/set04/V001/visible/I03158.jpg
        frame = rgb_path.stem
        video = rgb_path.parent.parent.name
        setname = rgb_path.parent.parent.parent.name

        thermal_path = img_root / setname / video / "lwir" / rgb_path.name
        xml_path = ann_root / setname / video / f"{frame}.xml"

        boxes = parse_xml(xml_path)
        stem = f"{setname}_{video}_{frame}"

        # RGB 저장
        rgb_out = OUTPUT_DIR / "rgb" / "images" / split / f"{stem}.jpg"
        shutil.copy2(rgb_path, rgb_out)
        (OUTPUT_DIR / "rgb" / "labels" / split / f"{stem}.txt").write_text("\n".join(boxes))

        # Thermal 저장
        if thermal_path.exists() and not thermal_path.name.startswith("._"):
            th_out = OUTPUT_DIR / "thermal" / "images" / split / f"{stem}.jpg"
            shutil.copy2(thermal_path, th_out)
            (OUTPUT_DIR / "thermal" / "labels" / split / f"{stem}.txt").write_text("\n".join(boxes))

        converted += 1
        if converted % 500 == 0:
            print(f"  {converted}/{total} 완료")

    print(f"\n변환 완료! 총 {converted}개")
    print(f"  RGB:     {OUTPUT_DIR}/rgb/")
    print(f"  Thermal: {OUTPUT_DIR}/thermal/")


def create_yaml():
    for modal in ["rgb", "thermal"]:
        yaml_content = f"train: d:/beginer/dataset/{modal}/images/train\nval: d:/beginer/dataset/{modal}/images/val\n\nnc: 3\nnames: ['person', 'people', 'cyclist']\n"
        yaml_path = BASE_DIR / "yolov7" / "data" / f"kaist_{modal}.yaml"
        yaml_path.write_text(yaml_content)
        print(f"YAML 생성: {yaml_path}")


if __name__ == "__main__":
    extract()
    convert()
    create_yaml()
    print("\n2단계 완료! 다음: python d:/beginer/yolov7/train.py 로 학습 시작")
