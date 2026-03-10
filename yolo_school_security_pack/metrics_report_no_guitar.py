from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
from ultralytics import YOLO

# ----------- НАСТРОЙКИ -----------
IMG_SIZE = 640
CONF = 0.001
IOU = 0.5
SPLIT = "val"  # "val" или "test"

EXCLUDE_CLASS_NAME = "guitar_case"   # исключаем из отчёта по имени
OUT_TXT = "classification_report_no_guitar_case.txt"
# ---------------------------------


def safe_div(a, b):
    return a / np.clip(b, 1e-12, None)


def pick_best_weights(base: Path) -> Path:
    """Авто-поиск best.pt (берём самый свежий)."""
    best_list = list(base.rglob("best.pt"))
    if not best_list:
        raise FileNotFoundError(f"Не найден best.pt внутри: {base}")
    best_list.sort(key=lambda p: p.stat().st_mtime)
    return best_list[-1]


def pick_data_yaml(base: Path) -> Path:
    """Авто-поиск datasets/**/data.yaml."""
    cand = list(base.rglob("datasets/**/data.yaml"))
    if cand:
        cand.sort(key=lambda p: len(str(p)))
        return cand[0]
    cand2 = list(base.rglob("data.yaml"))
    if cand2:
        cand2.sort(key=lambda p: len(str(p)))
        return cand2[0]
    raise FileNotFoundError(f"Не найден data.yaml внутри: {base}")


def main():
    base_dir = Path(__file__).resolve().parent

    weights = pick_best_weights(base_dir)
    data_yaml = pick_data_yaml(base_dir)

    model = YOLO(str(weights))
    res = model.val(
        data=str(data_yaml),
        imgsz=IMG_SIZE,
        conf=CONF,
        iou=IOU,
        split=SPLIT,
        verbose=False,
    )

    # names: {id: "handgun", ...}
    names = res.names
    id_by_name = {v: k for k, v in names.items()}

    if EXCLUDE_CLASS_NAME not in id_by_name:
        raise ValueError(
            f"Класс '{EXCLUDE_CLASS_NAME}' не найден в модели. Доступно: {list(id_by_name.keys())}"
        )

    exclude_id = int(id_by_name[EXCLUDE_CLASS_NAME])
    nc = len(names)

    if not hasattr(res, "confusion_matrix") or res.confusion_matrix is None:
        raise RuntimeError("Confusion matrix недоступна в res. Обнови ultralytics или пришли версию.")

    cm = res.confusion_matrix.matrix.astype(float)  # (nc+1)x(nc+1), last=background

    # берём только блок классы-классы (без background)
    C_full = cm[:nc, :nc]

    # удаляем строку и колонку exclude_id
    C = np.delete(np.delete(C_full, exclude_id, axis=0), exclude_id, axis=1)

    report_names = [names[i] for i in range(nc) if i != exclude_id]

    tp = np.diag(C)
    fp = C.sum(axis=0) - tp
    fn = C.sum(axis=1) - tp
    support = C.sum(axis=1)

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)

    lines = []
    lines.append(f"=== Classification-style report (excluded: {EXCLUDE_CLASS_NAME}) ===")
    lines.append(f"{'class':15s} {'P':>8s} {'R':>8s} {'F1':>8s} {'support':>10s}")
    for name, p, r, f, sup in zip(report_names, precision, recall, f1, support):
        lines.append(f"{name:15s} {p:8.3f} {r:8.3f} {f:8.3f} {int(sup):10d}")

    # macro/weighted как в sklearn
    macro_p = float(np.mean(precision))
    macro_r = float(np.mean(recall))
    macro_f = float(np.mean(f1))

    w = safe_div(support, support.sum() if support.sum() else 1.0)
    weighted_p = float(np.sum(precision * w))
    weighted_r = float(np.sum(recall * w))
    weighted_f = float(np.sum(f1 * w))

    lines.append("\nSummary:")
    lines.append(f"macro avg     P={macro_p:.3f} R={macro_r:.3f} F1={macro_f:.3f}")
    lines.append(f"weighted avg  P={weighted_p:.3f} R={weighted_r:.3f} F1={weighted_f:.3f}")

    report = "\n".join(lines)
    print(report)

    Path(OUT_TXT).write_text(report, encoding="utf-8")
    print(f"\nSaved: {Path(OUT_TXT).resolve()}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[ERROR]", repr(e))
        sys.exit(1)