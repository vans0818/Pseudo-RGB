"""
전체 실험 자동 파이프라인
1. KAIST: 가) RGB → 나) Thermal → 다) Fusion → 라) Pseudo-RGB
2. FLIR: 가) RGB → 나) Thermal
모든 학습 완료 후 결과 요약 출력
"""

import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

BASE_DIR = Path("d:/beginer")
YOLO_DIR = BASE_DIR / "yolov7"
DATASET_DIR = BASE_DIR / "dataset"
WEIGHTS = YOLO_DIR / "yolov7.pt"
PYTHON = sys.executable

EPOCHS = 55
BATCH = 8
IMG = 640
CONF = 0.1
IOU = 0.65
WORKERS = 2

# FLIR용 배치 크기 (데이터 많아 OOM 방지)
BATCH_FLIR = 4

LOG_FILE = BASE_DIR / "pipeline_log.txt"


def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd, desc=""):
    log(f"시작: {desc}")
    result = subprocess.run(cmd, cwd=str(YOLO_DIR))
    if result.returncode == 0:
        log(f"완료: {desc}")
    else:
        log(f"실패(code={result.returncode}): {desc}")
    return result.returncode == 0


def train(name, data_yaml, desc, batch=None):
    # 이미 완료된 실험은 스킵 (현재 폴더 또는 _done 폴더 확인)
    best = YOLO_DIR / f"runs/train/{name}/weights/best.pt"
    best_done = YOLO_DIR / f"runs/train/{name}_done/weights/best.pt"
    # epoch 수 확인 (조기종료 감지: epoch_049 이상 있으면 완료로 판단)
    if best.exists() or best_done.exists():
        run_dir = YOLO_DIR / f"runs/train/{name}/weights"
        done_dir = YOLO_DIR / f"runs/train/{name}_done/weights"
        check_dir = done_dir if done_dir.exists() else run_dir
        # epoch_049 이상 있으면 55epoch 완료로 판단
        epochs_done = list(check_dir.glob("epoch_049.pt")) + list(check_dir.glob("epoch_054.pt"))
        if epochs_done:
            log(f"스킵(이미 완료): {desc}")
            return True
        else:
            log(f"재시작(조기종료 감지 - epoch 미달): {desc}")
    b = batch if batch else BATCH
    hyp = str(YOLO_DIR / "data/hyp.scratch.flir.yaml") if batch else str(YOLO_DIR / "data/hyp.scratch.p5.yaml")

    # last.pt가 있으면 --resume으로 이어받기 (FLIR 크래시 재시작 시)
    last_pt = YOLO_DIR / f"runs/train/{name}/weights/last.pt"
    if last_pt.exists():
        log(f"  → last.pt 발견, resume으로 이어받기: {last_pt}")
        return run([
            PYTHON, str(YOLO_DIR / "train.py"),
            "--resume", str(last_pt),
        ], desc)

    return run([
        PYTHON, str(YOLO_DIR / "train.py"),
        "--workers", str(WORKERS),
        "--device", "0",
        "--batch-size", str(b),
        "--epochs", str(EPOCHS),
        "--img", str(IMG), str(IMG),
        "--data", str(data_yaml),
        "--cfg", str(YOLO_DIR / "cfg/training/yolov7.yaml"),
        "--weights", str(WEIGHTS),
        "--name", name,
        "--hyp", hyp,
        "--exist-ok",
    ], desc)


def test(name, data_yaml, desc):
    best = YOLO_DIR / f"runs/train/{name}/weights/best.pt"
    if not best.exists():
        log(f"테스트 스킵(가중치 없음): {desc}")
        return False
    # 테스트 결과 이미 존재하면 스킵
    test_dir = YOLO_DIR / f"runs/test/{name}_test"
    if test_dir.exists() and any(test_dir.iterdir()):
        log(f"스킵(테스트 이미 완료): {desc}")
        return True
    return run([
        PYTHON, str(YOLO_DIR / "test.py"),
        "--data", str(data_yaml),
        "--weights", str(best),
        "--conf-thres", str(CONF),
        "--iou-thres", str(IOU),
        "--task", "test",
        "--name", name + "_test",
        "--exist-ok",
    ], f"테스트: {desc}")


def wait_for_flir():
    """FLIR 다운로드 및 변환 대기"""
    flir_rgb_yaml = YOLO_DIR / "data/flir_rgb.yaml"
    flir_zip = DATASET_DIR / "flir/teledyne-flir-adas-thermal-dataset-v2.zip"

    # 이미 변환 완료된 경우
    if flir_rgb_yaml.exists():
        log("FLIR 데이터셋 이미 준비됨")
        return True

    # zip 다운로드 대기
    log("FLIR 다운로드 대기 중...")
    for _ in range(360):  # 최대 6시간 대기
        if flir_zip.exists():
            size = flir_zip.stat().st_size
            time.sleep(30)
            if flir_zip.stat().st_size == size:  # 다운로드 완료 (크기 변화 없음)
                break
        time.sleep(60)
    else:
        log("FLIR 다운로드 시간 초과")
        return False

    # 변환 실행
    log("FLIR → YOLO 변환 시작")
    result = subprocess.run([PYTHON, str(BASE_DIR / "flir_to_yolo.py")])
    return result.returncode == 0


def run_hrformer_pipeline():
    """
    3단계 Pseudo-RGB 파이프라인:
      1) HRFormer 학습 (KAIST 쌍 데이터)
      2) Thermal → Pseudo-RGB 변환 (KAIST + FLIR)
      3) YOLOv7 Pseudo-RGB 학습·테스트
    """
    hrformer_best   = BASE_DIR / "hrformer_weights/best.pt"
    kaist_pseudo_yaml = YOLO_DIR / "data/kaist_pseudo.yaml"

    # ── 1) HRFormer 학습 ──
    if hrformer_best.exists():
        log("스킵(이미 완료): HRFormer 학습")
    else:
        log("시작: HRFormer 학습")
        result = subprocess.run(
            [PYTHON, str(BASE_DIR / "hrformer_train.py")],
            cwd=str(BASE_DIR)
        )
        if result.returncode != 0:
            log(f"실패(code={result.returncode}): HRFormer 학습")
            return False
        log("완료: HRFormer 학습")

    # ── 2) Pseudo-RGB 변환 ──
    if kaist_pseudo_yaml.exists():
        log("스킵(이미 완료): Pseudo-RGB 변환")
    else:
        log("시작: Pseudo-RGB 변환 (KAIST + FLIR)")
        result = subprocess.run(
            [PYTHON, str(BASE_DIR / "hrformer_convert.py")],
            cwd=str(BASE_DIR)
        )
        if result.returncode != 0:
            log(f"실패(code={result.returncode}): Pseudo-RGB 변환")
            return False
        log("완료: Pseudo-RGB 변환")

    # ── 3) YOLOv7 Pseudo-RGB 학습·테스트 ──
    pseudo_data = {
        "kaist": YOLO_DIR / "data/kaist_pseudo.yaml",
        "flir":  YOLO_DIR / "data/flir_pseudo.yaml",
    }

    # 다) KAIST Pseudo-RGB
    if train("kaist_c_pseudo", pseudo_data["kaist"], "KAIST 다) Pseudo-RGB"):
        test("kaist_c_pseudo", pseudo_data["kaist"], "KAIST 다) Pseudo-RGB")

    # 다) FLIR Pseudo-RGB
    if train("flir_c_pseudo", pseudo_data["flir"], "FLIR 다) Pseudo-RGB", batch=BATCH_FLIR):
        test("flir_c_pseudo", pseudo_data["flir"], "FLIR 다) Pseudo-RGB")

    return True


def print_summary():
    log("\n" + "="*60)
    log("전체 실험 결과 요약")
    log("="*60)
    experiments = [
        ("kaist_a_rgb",      "KAIST RGB only"),
        ("kaist_b_thermal",  "KAIST Thermal only"),
        ("kaist_c_pseudo",   "KAIST Pseudo-RGB (제안)"),
        ("flir_a_rgb",       "FLIR RGB only"),
        ("flir_b_thermal",   "FLIR Thermal only"),
        ("flir_c_pseudo",    "FLIR Pseudo-RGB (제안)"),
    ]
    for name, desc in experiments:
        best = YOLO_DIR / f"runs/train/{name}/weights/best.pt"
        result_csv = YOLO_DIR / f"runs/train/{name}/results.csv"
        status = "완료" if best.exists() else "미완료"
        map_val = "-"
        if result_csv.exists():
            try:
                lines = result_csv.read_text().strip().splitlines()
                last = lines[-1].split(",")
                map_val = f"mAP@0.5={float(last[7]):.3f}"
            except Exception:
                pass
        log(f"  {desc}: {status}  {map_val}")
    log(f"\n결과 폴더: {YOLO_DIR}/runs/train/")
    log(f"로그: {LOG_FILE}")


def main():
    log("=== 자동 파이프라인 시작 ===")

    # ── KAIST 실험 ──
    kaist_data = {
        "rgb":     YOLO_DIR / "data/kaist_rgb.yaml",
        "thermal": YOLO_DIR / "data/kaist_thermal.yaml",
    }

    # 가) KAIST RGB (이미 진행 중 → exist-ok로 이어받음)
    if train("kaist_a_rgb", kaist_data["rgb"], "KAIST 가) RGB only"):
        test("kaist_a_rgb", kaist_data["rgb"], "KAIST 가) RGB only")

    # 나) KAIST Thermal
    if train("kaist_b_thermal", kaist_data["thermal"], "KAIST 나) Thermal only"):
        test("kaist_b_thermal", kaist_data["thermal"], "KAIST 나) Thermal only")

    # ── FLIR 실험 (다운로드 완료 대기) ──
    if wait_for_flir():
        flir_data = {
            "rgb":     YOLO_DIR / "data/flir_rgb.yaml",
            "thermal": YOLO_DIR / "data/flir_thermal.yaml",
        }

        # 가) FLIR RGB (배치 4로 OOM 방지)
        if train("flir_a_rgb", flir_data["rgb"], "FLIR 가) RGB only", batch=BATCH_FLIR):
            test("flir_a_rgb", flir_data["rgb"], "FLIR 가) RGB only")

        # 나) FLIR Thermal (배치 4로 OOM 방지)
        if train("flir_b_thermal", flir_data["thermal"], "FLIR 나) Thermal only", batch=BATCH_FLIR):
            test("flir_b_thermal", flir_data["thermal"], "FLIR 나) Thermal only")
    else:
        log("FLIR 데이터셋 준비 실패 — FLIR 실험 스킵")

    # ── Pseudo-RGB 실험 (HRFormer 학습 → 변환 → YOLOv7) ──
    run_hrformer_pipeline()

    print_summary()
    log("=== 파이프라인 완료 ===")


if __name__ == "__main__":
    main()
