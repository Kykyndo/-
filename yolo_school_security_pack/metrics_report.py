from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
from ultralytics import YOLO


# -------------------- настройки валидации --------------------
IMG_SIZE = 640
CONF = 0.001
IOU = 0.5
SPLIT = "val"   # "val" или "test"

# куда сохранить текстовый отчёт
OUT_TXT = "classification_report_detection.txt"


def safe_div(a, b):
    return a / np.clip(b, 1e-12, None)


def find_first(base: Path, pattern: str) -> Path | None:
    """Находит первый файл по glob-паттерну рекурсивно."""
    hits = list(base.rglob(pattern))
    return hits[0] if hits else None


def pick_best_weights(base: Path) -> Path:
    """
    Ищем best.pt в проекте.
    Приоритет: самый свежий best.pt (по времени модификации).
    """
    best_list = list(base.rglob("best.pt"))
    if not best_list:
        raise FileNotFoundError(f"Не найден best.pt внутри: {base}")

    # сортируем по времени модификации (самый новый в конце)
    best_list.sort(key=lambda p: p.stat().st_mtime)
    return best_list[-1]


def pick_data_yaml(base: Path) -> Path:
    """
    Пытаемся найти datasets/**/data.yaml или dataset.yaml.
    Приоритет: datasets/**/data.yaml (как у тебя).
    """
    cand = list(base.rglob("datasets/**/data.yaml"))
    if cand:
        # если несколько — берём самый короткий путь (обычно правильный)
        cand.sort(key=lambda p: len(str(p)))
        return cand[0]

    cand2 = list(base.rglob("datasets/**/dataset.yaml"))
    if cand2:
        cand2.sort(key=lambda p: len(str(p)))
        return cand2[0]

    # как запасной вариант — любой data.yaml в проекте
    any_data = list(base.rglob("data.yaml"))
    if any_data:
        any_data.sort(key=lambda p: len(str(p)))
        return any_data[0]

    raise FileNotFoundError(f"Не найден data.yaml/dataset.yaml внутри: {base}")


def main():
    base_dir = Path(__file__).resolve().parent  # папка со скриптом
    print("Base dir:", base_dir)

    # 1) Находим веса и data.yaml автоматически
    weights = pick_best_weights(base_dir)
    data_yaml = pick_data_yaml(base_dir)

    print("Using weights:", weights)
    print("Using data   :", data_yaml)

    # 2) Запускаем валидацию YOLOv8
    model = YOLO(str(weights))
    res = model.val(
        data=str(data_yaml),
        imgsz=IMG_SIZE,
        conf=CONF,
        iou=IOU,
        split=SPLIT,
        verbose=False,
    )

    names = res.names  # dict: {id: name}
    nc = len(names)

    lines = []
    lines.append("=== Detection metrics ===")
    lines.append(f"mAP50-95: {res.box.map:.4f}")
    lines.append(f"mAP50   : {res.box.map50:.4f}")

    # per-class AP50-95 (если доступно в твоей версии ultralytics)
    if hasattr(res.box, "maps") and res.box.maps is not None:
        lines.append("\nPer-class AP50-95:")
        for i, ap in enumerate(res.box.maps):
            lines.append(f"{i:2d} {names[i]:15s} AP50-95={float(ap):.4f}")
    else:
        lines.append("\n[!] per-class AP (res.box.maps) недоступно в этой версии ultralytics.")

    # 3) Classification-style report по confusion matrix (P/R/F1)
    if not hasattr(res, "confusion_matrix") or res.confusion_matrix is None:
        lines.append("\n[!] Confusion matrix недоступна в res. "
                     "Обнови ultralytics или пришли версию (pip show ultralytics).")
        report = "\n".join(lines)
        print(report)
        Path(OUT_TXT).write_text(report, encoding="utf-8")
        print(f"\nSaved: {Path(OUT_TXT).resolve()}")
        return

    cm = res.confusion_matrix.matrix.astype(float)  # (nc+1)x(nc+1), last=background

    # берём только блок классы-классы (без background)
    C = cm[:nc, :nc]
    tp = np.diag(C)
    fp = C.sum(axis=0) - tp
    fn = C.sum(axis=1) - tp
    support = C.sum(axis=1)

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)

    lines.append("\n=== Classification-style report (from detection matching) ===")
    lines.append(f"{'class':15s} {'P':>8s} {'R':>8s} {'F1':>8s} {'support':>10s}")
    for i in range(nc):
        lines.append(f"{names[i]:15s} {precision[i]:8.3f} {recall[i]:8.3f} {f1[i]:8.3f} {int(support[i]):10d}")

    # macro/weighted как в sklearn
    macro_p = float(np.mean(precision))
    macro_r = float(np.mean(recall))
    macro_f = float(np.mean(f1))

    w = safe_div(support, support.sum() if support.sum() else 1.0)
    weighted_p = float(np.sum(precision * w))
    weighted_r = float(np.sum(recall * w))
    weighted_f = float(np.sum(f1 * w))

    lines.append("\nSummary:")
    lines.append(f"macro avg    P={macro_p:.3f} R={macro_r:.3f} F1={macro_f:.3f}")
    lines.append(f"weighted avg P={weighted_p:.3f} R={weighted_r:.3f} F1={weighted_f:.3f}")

    report = "\n".join(lines)
    print("\n" + report)

    # 4) Сохраняем отчёт в файл
    Path(OUT_TXT).write_text(report, encoding="utf-8")
    print(f"\nSaved: {Path(OUT_TXT).resolve()}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[ERROR]", repr(e))
        sys.exit(1)