from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def detect_video(weights: Path, video_path: Path, out_dir: Path, conf: float, imgsz: int) -> None:
    ensure_dir(out_dir)
    annotated_path = out_dir / "annotated.mp4"
    log_path = out_dir / "detections.jsonl"

    model = YOLO(str(weights))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(annotated_path), fourcc, fps, (w, h))

    with open(log_path, "w", encoding="utf-8") as f:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)
            r = results[0]

            annotated = r.plot()
            out.write(annotated)

            if r.boxes is not None and len(r.boxes) > 0:
                for b in r.boxes:
                    cls_id = int(b.cls.item())
                    score = float(b.conf.item())
                    x1, y1, x2, y2 = map(float, b.xyxy[0].tolist())
                    name = model.names.get(cls_id, str(cls_id))
                    record = {
                        "frame": frame_idx,
                        "class_id": cls_id,
                        "class": name,
                        "conf": round(score, 6),
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2),
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

            frame_idx += 1

    cap.release()
    out.release()

    print("✅ Готово!")
    print("Видео:", annotated_path)
    print("Лог :", log_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="путь к весам .pt (best.pt)")
    ap.add_argument("--video", required=True, help="входное видео")
    ap.add_argument("--out", default="outputs", help="папка для результата")
    ap.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    ap.add_argument("--imgsz", type=int, default=640, help="imgsz для YOLO")
    args = ap.parse_args()

    weights = Path(args.weights)
    video = Path(args.video)
    out_dir = Path(args.out)

    if not weights.exists():
        raise SystemExit(f"weights не найден: {weights}")
    if not video.exists():
        raise SystemExit(f"video не найден: {video}")

    detect_video(weights, video, out_dir, args.conf, args.imgsz)


if __name__ == "__main__":
    main()
