"""
논문 4가지 실험 조건 순서대로 학습 실행 스크립트
조건 가) RGB only
조건 나) Thermal only
조건 다) RGB-LWIR Fusion (replication)
조건 라) Pseudo-RGB (proposed)

실행: python d:/beginer/run_experiments.py
"""

import os
import subprocess
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

YOLO_DIR = Path("d:/beginer/yolov7")
DATASET_DIR = Path("d:/beginer/dataset")
WEIGHTS = YOLO_DIR / "yolov7.pt"

# 논문 하이퍼파라미터
EPOCHS = 55
BATCH = 8         # RTX 4070 Laptop 8GB 기준
IMG_SIZE = 640
CONF = 0.1
IOU = 0.65
WORKERS = 4

EXPERIMENTS = [
    {
        "name": "exp_a_rgb",
        "desc": "조건 가) RGB only",
        "data": str(YOLO_DIR / "data/kaist_rgb.yaml"),
    },
    {
        "name": "exp_b_thermal",
        "desc": "조건 나) Thermal only",
        "data": str(YOLO_DIR / "data/kaist_thermal.yaml"),
    },
    # 다), 라) 는 데이터셋 준비 후 추가 예정
    # {
    #     "name": "exp_c_fusion",
    #     "desc": "조건 다) RGB-LWIR Fusion",
    #     "data": str(YOLO_DIR / "data/kaist_fusion.yaml"),
    # },
    # {
    #     "name": "exp_d_pseudo",
    #     "desc": "조건 라) Pseudo-RGB",
    #     "data": str(YOLO_DIR / "data/kaist_pseudo.yaml"),
    # },
]


def run_train(exp: dict) -> bool:
    print(f"\n{'='*60}")
    print(f"  {exp['desc']}")
    print(f"{'='*60}")
    cmd = [
        sys.executable, str(YOLO_DIR / "train.py"),
        "--workers", str(WORKERS),
        "--device", "0",
        "--batch-size", str(BATCH),
        "--epochs", str(EPOCHS),
        "--img", str(IMG_SIZE), str(IMG_SIZE),
        "--data", exp["data"],
        "--cfg", str(YOLO_DIR / "cfg/training/yolov7.yaml"),
        "--weights", str(WEIGHTS),
        "--name", exp["name"],
        "--hyp", str(YOLO_DIR / "data/hyp.scratch.p5.yaml"),
    ]
    print("명령어:", " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(YOLO_DIR))
    return result.returncode == 0


def run_test(exp: dict) -> bool:
    best_weights = YOLO_DIR / f"runs/train/{exp['name']}/weights/best.pt"
    if not best_weights.exists():
        print(f"  가중치 없음: {best_weights}")
        return False
    print(f"\n[테스트] {exp['desc']}")
    cmd = [
        sys.executable, str(YOLO_DIR / "test.py"),
        "--data", exp["data"],
        "--weights", str(best_weights),
        "--conf-thres", str(CONF),
        "--iou-thres", str(IOU),
        "--task", "test",
        "--name", exp["name"] + "_test",
    ]
    result = subprocess.run(cmd, cwd=str(YOLO_DIR))
    return result.returncode == 0


def main():
    if not WEIGHTS.exists():
        print(f"ERROR: 사전학습 가중치 없음 → {WEIGHTS}")
        print("먼저 yolov7.pt를 다운로드하세요.")
        sys.exit(1)

    results = {}
    for exp in EXPERIMENTS:
        success = run_train(exp)
        if success:
            run_test(exp)
            results[exp["name"]] = "완료"
        else:
            results[exp["name"]] = "실패"
            print(f"  {exp['desc']} 학습 실패 — 다음 실험으로 넘어갑니다.")

    print(f"\n{'='*60}")
    print("전체 실험 결과 요약")
    print(f"{'='*60}")
    for name, status in results.items():
        print(f"  {name}: {status}")
    print(f"\n결과 위치: {YOLO_DIR}/runs/train/")


if __name__ == "__main__":
    main()
