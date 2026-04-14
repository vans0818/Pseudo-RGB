"""
4시간 자동 수행 스크립트
1) HRFormer 완료 감지 → 2) Pseudo-RGB 변환 → 3) auto_pipeline.py (YOLOv7)
"""
import os, subprocess, time, sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
BASE_DIR  = Path("d:/beginer")
YOLO_DIR  = BASE_DIR / "yolov7"
PYTHON    = sys.executable
LOG       = BASE_DIR / "auto_run_log.txt"
DEADLINE  = time.time() + 4 * 3600  # 4시간

def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def wait_hrformer():
    log("=== HRFormer 완료 대기 중 ===")
    best = BASE_DIR / "hrformer_weights/best.pt"
    hrlog = BASE_DIR / "hrformer_log.txt"
    while time.time() < DEADLINE:
        if best.exists():
            # 로그에서 마지막 epoch 확인
            try:
                lines = hrlog.read_text(encoding="utf-8").strip().splitlines()
                for line in reversed(lines):
                    if "Epoch [" in line:
                        ep = int(line.split("Epoch [")[1].split("/")[0])
                        total = int(line.split("/")[1].split("]")[0])
                        if ep >= total - 1:
                            log(f"HRFormer 완료 확인: {ep+1}/{total} epoch")
                            return True
                        break
            except:
                pass
        time.sleep(60)
    log("HRFormer 대기 시간 초과")
    return False

def run_convert():
    log("=== Pseudo-RGB 변환 시작 ===")
    kaist_pseudo = YOLO_DIR / "data/kaist_pseudo.yaml"
    if kaist_pseudo.exists():
        log("스킵: 이미 변환 완료")
        return True
    r = subprocess.run([PYTHON, str(BASE_DIR / "hrformer_convert.py")], cwd=str(BASE_DIR))
    if r.returncode == 0:
        log("Pseudo-RGB 변환 완료")
        return True
    log(f"변환 실패 (code={r.returncode})")
    return False

def run_pipeline():
    log("=== YOLOv7 Pseudo-RGB 학습 시작 ===")
    r = subprocess.run([PYTHON, str(BASE_DIR / "auto_pipeline.py")], cwd=str(BASE_DIR))
    if r.returncode == 0:
        log("파이프라인 완료")
    else:
        log(f"파이프라인 실패 (code={r.returncode})")
    return r.returncode == 0

if __name__ == "__main__":
    log("=== 4시간 자동 수행 시작 ===")
    if wait_hrformer():
        if run_convert():
            run_pipeline()
    log("=== 자동 수행 종료 ===")
