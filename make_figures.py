"""
논문용 샘플 이미지 생성 스크립트
Fig.1: KAIST 동일 장면 RGB / Thermal / Pseudo-RGB 3종 비교
Fig.2: FLIR 동일 장면 RGB / Thermal / Pseudo-RGB 3종 비교
Fig.3: KAIST 탐지 결과 비교 (RGB vs Thermal vs Pseudo-RGB)
Fig.4: FLIR 탐지 결과 비교 (RGB vs Thermal vs Pseudo-RGB)
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import shutil

BASE_DIR  = Path("d:/beginer")
YOLO_DIR  = BASE_DIR / "yolov7"
OUT_DIR   = BASE_DIR / "논문초안/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 공통 유틸 ──────────────────────────────────────────────────

def add_label(img, text, font_size=28):
    """이미지 하단에 레이블 추가"""
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", font_size)
    except:
        font = ImageFont.load_default()
    w, h = img.size
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    # 흰 배경 박스
    draw.rectangle([0, h-font_size-10, w, h], fill=(255,255,255))
    draw.text(((w-tw)//2, h-font_size-6), text, fill=(0,0,0), font=font)
    return img

def hstack(images, gap=6):
    """이미지 가로 이어붙이기"""
    h = max(img.height for img in images)
    total_w = sum(img.width for img in images) + gap * (len(images)-1)
    canvas = Image.new("RGB", (total_w, h), (200, 200, 200))
    x = 0
    for img in images:
        canvas.paste(img, (x, 0))
        x += img.width + gap
    return canvas

def vstack(images, gap=6):
    """이미지 세로 이어붙이기"""
    w = max(img.width for img in images)
    total_h = sum(img.height for img in images) + gap * (len(images)-1)
    canvas = Image.new("RGB", (w, total_h), (200, 200, 200))
    y = 0
    for img in images:
        canvas.paste(img, (0, y))
        y += img.height + gap
    return canvas

def resize(img, w=320, h=240):
    return img.resize((w, h), Image.LANCZOS)

# ── Fig.1: KAIST 3종 비교 ──────────────────────────────────────

def make_fig1():
    sample = "set04_V001_I02085.jpg"
    rgb_path     = BASE_DIR / "dataset/rgb/images/train" / sample
    thermal_path = BASE_DIR / "dataset/thermal/images/train" / sample
    pseudo_path  = BASE_DIR / "dataset/pseudo_rgb/kaist/images/train" / sample

    imgs = []
    for path, label in [
        (rgb_path,     "(a) RGB"),
        (thermal_path, "(b) Thermal"),
        (pseudo_path,  "(c) Pseudo-RGB"),
    ]:
        if path.exists():
            img = resize(Image.open(path).convert("RGB"))
            img = add_label(img, label)
            imgs.append(img)
        else:
            print(f"파일 없음: {path}")

    if imgs:
        fig = hstack(imgs)
        out = OUT_DIR / "fig1_kaist_comparison.jpg"
        fig.save(out, quality=95)
        print(f"저장: {out}")

# ── Fig.2: FLIR 3종 비교 ──────────────────────────────────────

def make_fig2():
    # FLIR: RGB는 별도 세트, Thermal/Pseudo는 동일 파일명 공유
    rgb_dir     = BASE_DIR / "dataset/flir_yolo/rgb/images/val"
    thermal_dir = BASE_DIR / "dataset/flir_yolo/thermal/images/val"
    pseudo_dir  = BASE_DIR / "dataset/pseudo_rgb/flir/images/val"

    # Thermal과 Pseudo 공통 파일명 찾기
    thermal_files = set(f.name for f in thermal_dir.glob("*.jpg"))
    pseudo_files  = set(f.name for f in pseudo_dir.glob("*.jpg"))
    common_tp = sorted(thermal_files & pseudo_files)

    if not common_tp:
        print("FLIR Thermal/Pseudo 공통 파일 없음")
        return

    sample_tp = common_tp[0]
    # RGB는 별도로 첫 번째 파일 사용
    rgb_files = sorted(rgb_dir.glob("*.jpg"))
    if not rgb_files:
        print("FLIR RGB 파일 없음")
        return
    sample_rgb = rgb_files[0]

    imgs = []
    for path, label in [
        (sample_rgb,              "(a) RGB"),
        (thermal_dir / sample_tp, "(b) Thermal"),
        (pseudo_dir / sample_tp,  "(c) Pseudo-RGB"),
    ]:
        if Path(path).exists():
            img = resize(Image.open(path).convert("RGB"))
            img = add_label(img, label)
            imgs.append(img)
        else:
            print(f"파일 없음: {path}")

    if imgs:
        fig = hstack(imgs)
        out = OUT_DIR / "fig2_flir_comparison.jpg"
        fig.save(out, quality=95)
        print(f"저장: {out}")

# ── Fig.3: KAIST 탐지 결과 비교 ──────────────────────────────

def make_fig3():
    paths = [
        (YOLO_DIR / "runs/test/kaist_a_rgb_test/test_batch0_pred.jpg",     "(a) RGB only"),
        (YOLO_DIR / "runs/test/kaist_b_thermal_test/test_batch0_pred.jpg", "(b) Thermal only"),
        (YOLO_DIR / "runs/test/kaist_c_pseudo_test/test_batch0_pred.jpg",  "(c) Pseudo-RGB"),
    ]
    imgs = []
    for path, label in paths:
        if path.exists():
            img = Image.open(path).convert("RGB")
            img = img.resize((480, 360), Image.LANCZOS)
            img = add_label(img, label, font_size=24)
            imgs.append(img)
        else:
            print(f"파일 없음: {path}")

    if imgs:
        fig = hstack(imgs)
        out = OUT_DIR / "fig3_kaist_detection.jpg"
        fig.save(out, quality=95)
        print(f"저장: {out}")

# ── Fig.4: FLIR 탐지 결과 비교 ───────────────────────────────

def make_fig4():
    paths = [
        (YOLO_DIR / "runs/test/flir_a_rgb_test/test_batch0_pred.jpg",     "(a) RGB only"),
        (YOLO_DIR / "runs/test/flir_b_thermal_test/test_batch0_pred.jpg", "(b) Thermal only"),
        (YOLO_DIR / "runs/test/flir_c_pseudo_test/test_batch0_pred.jpg",  "(c) Pseudo-RGB"),
    ]
    imgs = []
    for path, label in paths:
        if path.exists():
            img = Image.open(path).convert("RGB")
            img = img.resize((480, 360), Image.LANCZOS)
            img = add_label(img, label, font_size=24)
            imgs.append(img)
        else:
            print(f"파일 없음: {path}")

    if imgs:
        fig = hstack(imgs)
        out = OUT_DIR / "fig4_flir_detection.jpg"
        fig.save(out, quality=95)
        print(f"저장: {out}")

# ── Fig.5: PR Curve 비교 ─────────────────────────────────────

def make_fig5():
    """PR Curve 6개 실험 한 장에 모으기"""
    pr_paths = [
        (YOLO_DIR / "runs/test/kaist_a_rgb_test/PR_curve.png",     "KAIST RGB"),
        (YOLO_DIR / "runs/test/kaist_b_thermal_test/PR_curve.png", "KAIST Thermal"),
        (YOLO_DIR / "runs/test/kaist_c_pseudo_test/PR_curve.png",  "KAIST Pseudo"),
        (YOLO_DIR / "runs/test/flir_a_rgb_test/PR_curve.png",      "FLIR RGB"),
        (YOLO_DIR / "runs/test/flir_b_thermal_test/PR_curve.png",  "FLIR Thermal"),
        (YOLO_DIR / "runs/test/flir_c_pseudo_test/PR_curve.png",   "FLIR Pseudo"),
    ]
    imgs = []
    for path, label in pr_paths:
        if path.exists():
            img = Image.open(path).convert("RGB")
            img = img.resize((400, 300), Image.LANCZOS)
            img = add_label(img, label, font_size=22)
            imgs.append(img)

    if len(imgs) >= 2:
        row1 = hstack(imgs[:3])
        row2 = hstack(imgs[3:])
        fig  = vstack([row1, row2])
        out  = OUT_DIR / "fig5_pr_curves.jpg"
        fig.save(out, quality=95)
        print(f"저장: {out}")

# ── 실행 ─────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== 논문용 샘플 이미지 생성 시작 ===")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print(f"\n=== 완료 ===")
    print(f"저장 위치: {OUT_DIR}")
    for f in sorted(OUT_DIR.glob("*.jpg")):
        print(f"  {f.name}")
