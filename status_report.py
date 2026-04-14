"""
3시간마다 파이프라인 진행 상황을 status.txt에 기록
Windows 작업 스케줄러에서 실행
"""

import time
from pathlib import Path

BASE_DIR  = Path("d:/beginer")
YOLO_DIR  = BASE_DIR / "yolov7"
LOG_FILE  = BASE_DIR / "status.txt"
HRFORMER  = BASE_DIR / "hrformer_weights"

experiments = [
    ("kaist_a_rgb",     "KAIST A) RGB    "),
    ("kaist_b_thermal", "KAIST B) Thermal"),
    ("kaist_c_pseudo",  "KAIST C) Pseudo "),
    ("flir_a_rgb",      "FLIR  A) RGB    "),
    ("flir_b_thermal",  "FLIR  B) Thermal"),
    ("flir_c_pseudo",   "FLIR  C) Pseudo "),
]

def get_epoch(name):
    """results.txt 마지막 줄에서 현재 epoch 추출"""
    r = YOLO_DIR / f"runs/train/{name}/results.txt"
    if not r.exists():
        return None
    try:
        last = r.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[-1]
        epoch = int(last.strip().split()[0].split("/")[0])
        total = int(last.strip().split()[0].split("/")[1]) + 1
        return epoch, total
    except Exception:
        return None

def get_map(name):
    """results.csv 또는 results.txt에서 mAP@0.5 추출"""
    # results.csv 우선
    csv = YOLO_DIR / f"runs/train/{name}/results.csv"
    if csv.exists():
        try:
            last = csv.read_text(encoding="utf-8").strip().splitlines()[-1].split(",")
            return float(last[7])
        except Exception:
            pass
    # results.txt fallback (col index 8: mAP@0.5)
    txt = YOLO_DIR / f"runs/train/{name}/results.txt"
    if txt.exists():
        try:
            last = txt.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[-1].split()
            return float(last[8])
        except Exception:
            pass
    return None

def main():
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    lines = [f"\n{'='*55}", f"[{ts}] Pipeline Status Report", f"{'='*55}"]

    # YOLOv7 실험별 상태
    for name, desc in experiments:
        best      = YOLO_DIR / f"runs/train/{name}/weights/best.pt"
        best_done = YOLO_DIR / f"runs/train/{name}_done/weights/best.pt"
        ep_info   = get_epoch(name)
        map_val   = get_map(name)

        if best_done.exists() or (best.exists() and ep_info and ep_info[0] >= ep_info[1] - 2):
            status = "DONE"
            ep_str = f"{ep_info[0]+1}/{ep_info[1]}" if ep_info else "-"
        elif best.exists() and ep_info:
            status = f"RUNNING {ep_info[0]+1}/{ep_info[1]} ep"
            ep_str = ""
        elif best.exists():
            status = "RUNNING"
            ep_str = ""
        else:
            status = "WAITING"
            ep_str = ""

        map_str = f"mAP@0.5={map_val:.3f}" if map_val is not None else ""
        lines.append(f"  {desc}: {status}  {map_str}")

    # HRFormer 상태
    hrformer_last = HRFORMER / "last.pt"
    hrformer_best = HRFORMER / "best.pt"
    hrformer_log  = BASE_DIR / "hrformer_log.txt"

    if hrformer_best.exists():
        hr_status = "DONE"
    elif hrformer_last.exists():
        hr_epoch = "-"
        if hrformer_log.exists():
            try:
                for line in reversed(hrformer_log.read_text(encoding="utf-8").splitlines()):
                    if "Epoch [" in line:
                        hr_epoch = line.split("Epoch [")[1].split("]")[0]
                        break
            except Exception:
                pass
        hr_status = f"RUNNING {hr_epoch} ep"
    else:
        hr_status = "WAITING"
    lines.append(f"  HRFormer Train  : {hr_status}")

    pseudo_done = YOLO_DIR / "data/kaist_pseudo.yaml"
    lines.append(f"  Pseudo-RGB Conv : {'DONE' if pseudo_done.exists() else 'WAITING'}")

    lines.append(f"{'='*55}")
    report = "\n".join(lines)
    print(report)

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(report + "\n")

if __name__ == "__main__":
    main()
