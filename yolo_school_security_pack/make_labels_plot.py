from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# -------------------- НАСТРОЙКИ --------------------
# Папка с label-файлами (YOLO txt: cls x y w h), можно train/val отдельно
LABELS_DIR = Path(r"datasets/unified_yolo/labels/val")  # поменяй на val если надо
# Если хочешь имена классов как у тебя:
CLASS_NAMES = [
    "handgun",
    "rifle",
    "knife",
    "box",
    "backpack",
    "suitcase",
    "bag",
]

OUT_PATH = Path("labels_plot.png")

# Сколько bbox рисовать на оверлее (чтобы не было слишком тяжело)
MAX_BOXES_FOR_OVERLAY = 25000

# Бины для heatmap
BINS_XY = 100
BINS_WH = 100
# ---------------------------------------------------


def read_yolo_labels(labels_dir: Path) -> np.ndarray:
    """Считывает все bbox из YOLO labels: [cls, x, y, w, h] (float)."""
    rows = []
    txts = sorted(labels_dir.rglob("*.txt"))
    if not txts:
        raise FileNotFoundError(f"Не найдено .txt в {labels_dir}")

    for p in txts:
        s = p.read_text(encoding="utf-8", errors="ignore").strip()
        if not s:
            continue
        for line in s.splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls, x, y, w, h = parts[:5]
            rows.append([int(float(cls)), float(x), float(y), float(w), float(h)])

    if not rows:
        raise ValueError(f"В {labels_dir} нет разметки (все файлы пустые?)")

    arr = np.array(rows, dtype=float)
    return arr


def plot_labels(arr: np.ndarray, class_names: list[str], out_path: Path):
    cls = arr[:, 0].astype(int)
    x, y, w, h = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]

    nc = len(class_names)
    counts = np.bincount(cls, minlength=nc)

    # Ограничим количество боксов для оверлея
    n = arr.shape[0]
    idx = np.arange(n)
    if n > MAX_BOXES_FOR_OVERLAY:
        rng = np.random.default_rng(0)
        idx = rng.choice(idx, size=MAX_BOXES_FOR_OVERLAY, replace=False)

    xs, ys, ws, hs = x[idx], y[idx], w[idx], h[idx]

    # Переводим xywh (центр/размер) в xyxy (лев/верх/прав/низ) в нормализованных координатах
    x1 = xs - ws / 2
    y1 = ys - hs / 2
    x2 = xs + ws / 2
    y2 = ys + hs / 2

    # Клип в [0,1]
    x1 = np.clip(x1, 0, 1); y1 = np.clip(y1, 0, 1)
    x2 = np.clip(x2, 0, 1); y2 = np.clip(y2, 0, 1)

    fig = plt.figure(figsize=(10, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.25, wspace=0.25)

    # --- (1) Bar: instances per class
    ax0 = fig.add_subplot(gs[0, 0])
    bars = ax0.bar(np.arange(nc), counts)
    ax0.set_title("Instances per class")
    ax0.set_ylabel("instances")
    ax0.set_xticks(np.arange(nc))
    ax0.set_xticklabels(class_names, rotation=75, ha="right")

    # числа над столбиками
    for i, c in enumerate(counts):
        if c > 0:
            ax0.text(i, c, str(int(c)), ha="center", va="bottom", fontsize=9)

    # --- (2) Overlay: all boxes (normalized)
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_title(f"Bounding boxes overlay (sampled {len(idx):,} of {n:,})")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_aspect("equal", adjustable="box")
    ax1.invert_yaxis()  # как в YOLO labels plot часто выглядит “как картинка”

    # Рисуем прямоугольники очень лёгким способом (линиями)
    for a, b, c, d in zip(x1, y1, x2, y2):
        ax1.plot([a, c, c, a, a], [b, b, d, d, b], linewidth=0.3, alpha=0.15)

    ax1.set_xlabel("x")
    ax1.set_ylabel("y")

    # --- (3) Heatmap: centers (x,y)
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_title("Center distribution (x,y)")
    Hxy, xedges, yedges = np.histogram2d(x, y, bins=BINS_XY, range=[[0, 1], [0, 1]])
    # transpose для правильной ориентации
    ax2.imshow(Hxy.T, origin="lower", extent=[0, 1, 0, 1], aspect="equal")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")

    # --- (4) Heatmap: width/height (w,h)
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_title("Size distribution (w,h)")
    Hwh, wedges, hedges = np.histogram2d(w, h, bins=BINS_WH, range=[[0, 1], [0, 1]])
    ax3.imshow(Hwh.T, origin="lower", extent=[0, 1, 0, 1], aspect="equal")
    ax3.set_xlabel("width")
    ax3.set_ylabel("height")

    fig.suptitle(f"YOLO labels summary: {LABELS_DIR}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    arr = read_yolo_labels(LABELS_DIR)
    plot_labels(arr, CLASS_NAMES, OUT_PATH)
    print(f"Saved: {OUT_PATH.resolve()}")


if __name__ == "__main__":
    main()