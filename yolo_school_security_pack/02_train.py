from __future__ import annotations

import argparse
from pathlib import Path
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/unified_yolo/data.yaml", help="путь к data.yaml")
    ap.add_argument("--model", action="append", choices=["v8", "v11"], required=True,
                    help="какие модели тренировать (можно несколько раз): --model v8 --model v11")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="", help="например 0 или cpu (если пусто — автоподбор)")
    ap.add_argument("--name", default="", help="имя run (если пусто — автоматически)")
    args = ap.parse_args()

    data = Path(args.data)
    if not data.exists():
        raise SystemExit(f"data.yaml не найден: {data}. Сначала запусти 01_build_dataset.py")

    models = []
    for m in args.model:
        if m == "v8":
            models.append(("v8", "yolov8s.pt"))
        elif m == "v11":
            models.append(("v11", "yolo11s.pt"))

    for tag, weights in models:
        run_name = args.name or f"train_{tag}"
        print(f"\n==> Training {tag} using {weights} on {data}")
        model = YOLO(weights)
        model.train(
            data=str(data),
            imgsz=args.imgsz,
            epochs=args.epochs,
            batch=args.batch,
            device=args.device if args.device else None,
            name=run_name,
            task="detect",
        )
        print(f"==> Done {tag}. Check runs/detect/{run_name}")


if __name__ == "__main__":
    main()
