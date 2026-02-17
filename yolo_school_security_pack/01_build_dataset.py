from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

from tqdm import tqdm
import fiftyone as fo
import fiftyone.zoo as foz
from fiftyone import ViewField as F

import yaml


# ============================================================
# Классы, которые реально учим (ТОЛЬКО ОРУЖИЕ)
# ============================================================

UNIFIED_NAMES = ["handgun", "rifle", "knife"]

# любые входные названия -> unified
ALIASES = {
    # guns
    "gun": "handgun",
    "handgun": "handgun",
    "pistol": "handgun",
    "revolver": "handgun",

    # rifles
    "rifle": "rifle",
    "shotgun": "rifle",   # для простоты сюда

    # knives
    "knife": "knife",
    "kitchen knife": "knife",
    "dagger": "knife",
    "sword": "knife",
}


# ============================================================
# YAML utils
# ============================================================

def read_yaml(p: Path) -> dict:
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def write_yaml(p: Path, data: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def load_names_from_any_yaml(yaml_path: Path) -> List[str]:
    d = read_yaml(yaml_path)
    names = d.get("names")
    if isinstance(names, dict):
        # {0:"a",1:"b"} -> ["a","b"]
        names = [names[k] for k in sorted(names.keys(), key=lambda x: int(x))]
    if not isinstance(names, list):
        return []
    return [str(x) for x in names]


# ============================================================
# Helpers
# ============================================================

def _safe_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def normalize_name(name: str) -> str:
    x = str(name).strip().lower()
    return ALIASES.get(x, x)


def _remap_label_file(src_txt: Path, dst_txt: Path, src_names_norm: List[str], unified_names: List[str]) -> None:
    """
    Копирует разметку YOLO, но:
    - нормализует названия src_names через ALIASES
    - оставляет ТОЛЬКО классы unified_names
    - перенумеровывает id классов под unified_names
    """
    if not src_txt.exists():
        dst_txt.parent.mkdir(parents=True, exist_ok=True)
        dst_txt.write_text("", encoding="utf-8")
        return

    out_lines: List[str] = []
    for line in src_txt.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        try:
            cls = int(parts[0])
        except Exception:
            continue

        if cls < 0 or cls >= len(src_names_norm):
            continue

        mapped = src_names_norm[cls]  # уже нормализовано
        if mapped not in unified_names:
            continue

        new_cls = unified_names.index(mapped)
        out_lines.append(" ".join([str(new_cls)] + parts[1:]))

    dst_txt.parent.mkdir(parents=True, exist_ok=True)
    dst_txt.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")


def find_split_dirs(dataset_dir: Path, split: str) -> Tuple[Path, Path]:
    """
    Ищем структуру YOLO в разных форматах:
    - images/train + labels/train
    - data/images/train + data/labels/train
    - train/images + train/labels
    - images + labels (без split)
    """
    candidates = [
        (dataset_dir / "images" / split, dataset_dir / "labels" / split),
        (dataset_dir / "data" / "images" / split, dataset_dir / "data" / "labels" / split),
        (dataset_dir / split / "images", dataset_dir / split / "labels"),
        (dataset_dir / "images", dataset_dir / "labels"),
    ]
    for img_dir, lbl_dir in candidates:
        if img_dir.exists() and lbl_dir.exists():
            return img_dir, lbl_dir

    raise FileNotFoundError(
        f"Не нашёл images/labels для split='{split}' в {dataset_dir}\n"
        f"Проверял: images/{split}, data/images/{split}, {split}/images, images/"
    )


def load_source_names(dataset_dir: Path) -> List[str]:
    """
    FiftyOne YOLO exporter обычно создаёт dataset.yaml.
    Другие датасеты могут иметь data.yaml / classes.txt
    """
    for yname in ("dataset.yaml", "data.yaml"):
        yp = dataset_dir / yname
        if yp.exists():
            names = load_names_from_any_yaml(yp)
            if names:
                return names

    classes_txt = dataset_dir / "classes.txt"
    if classes_txt.exists():
        return [x.strip() for x in classes_txt.read_text(encoding="utf-8").splitlines() if x.strip()]

    raise FileNotFoundError(f"Нет dataset.yaml/data.yaml/classes.txt в {dataset_dir}")


def _copy_and_remap_split(dataset_dir: Path, split: str, out_dir: Path, unified_names: List[str]) -> None:
    src_names = load_source_names(dataset_dir)
    src_names_norm = [normalize_name(n) for n in src_names]

    img_dir, lbl_dir = find_split_dirs(dataset_dir, split)

    out_split = "val" if split in ["val", "valid", "validation"] else "train"
    out_img = out_dir / "images" / out_split
    out_lbl = out_dir / "labels" / out_split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    prefix = dataset_dir.name.replace(" ", "_")
    images = list(img_dir.glob("*.*"))

    for im in tqdm(images, desc=f"{dataset_dir.name}:{split}"):
        if im.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
            continue

        new_name = f"{prefix}__{im.name}"
        dst_im = out_img / new_name
        _safe_copy(im, dst_im)

        src_txt = lbl_dir / (im.stem + ".txt")
        dst_txt = out_lbl / (Path(new_name).stem + ".txt")
        _remap_label_file(src_txt, dst_txt, src_names_norm, unified_names)


# ============================================================
# OpenImages download/export (только оружие)
# ============================================================

def detect_label_field(ds: fo.Dataset) -> str:
    """
    У OpenImages в FiftyOne обычно ground_truth.
    Но иногда бывает detections.
    """
    for cand in ("ground_truth", "detections"):
        try:
            v = ds.match(F(f"{cand}.detections").length() > 0).limit(1)
            if len(v) > 0:
                return cand
        except Exception:
            pass
    return "ground_truth"


def download_openimages_subset(tmp_root: Path, max_samples: int, seed: int) -> Path:
    # ТОЛЬКО ОРУЖИЕ (чтобы не засорять датасет)
    oi_classes = ["Handgun", "Rifle", "Knife", "Gun", "Shotgun", "Dagger"]

    print(f"==> Download Open Images V7 subset (max_samples={max_samples})")
    ds = foz.load_zoo_dataset(
        "open-images-v7",
        split="train",
        label_types=["detections"],
        classes=oi_classes,
        max_samples=max_samples,
        shuffle=True,
        seed=seed,
    )

    label_field = detect_label_field(ds)
    print(f"==> Using label_field: {label_field}")

    view = ds.shuffle(seed=seed)
    n = len(view)
    n_val = max(1, int(0.10 * n))
    val_view = view.limit(n_val)
    train_view = view.skip(n_val)

    # оставляем только реально размеченные
    train_view = train_view.match(F(f"{label_field}.detections").length() > 0)
    val_view = val_view.match(F(f"{label_field}.detections").length() > 0)

    print(f"==> train samples with boxes: {len(train_view)}")
    print(f"==> val samples with boxes: {len(val_view)}")

    export_dir = tmp_root / "openimages_subset_yolo"
    if export_dir.exists():
        shutil.rmtree(export_dir)  # важно: чтобы не словить конфликт dataset.yaml
    export_dir.mkdir(parents=True, exist_ok=True)

    print(f"==> Export to YOLO: {export_dir}")
    # ВАЖНО: classes одинаковые для train и val
    common_classes = oi_classes

    train_view.export(
        export_dir=str(export_dir),
        dataset_type=fo.types.YOLOv5Dataset,
        split="train",
        label_field=label_field,
        classes=common_classes,
    )
    val_view.export(
        export_dir=str(export_dir),
        dataset_type=fo.types.YOLOv5Dataset,
        split="val",
        label_field=label_field,
        classes=common_classes,
    )

    return export_dir


def download_roboflow_dataset(tmp_root: Path, workspace: str, project: str, version: int) -> Optional[Path]:
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        print("==> Roboflow: ROBOFLOW_API_KEY не задан — пропускаю Roboflow")
        return None

    try:
        from roboflow import Roboflow
    except Exception:
        print("==> Roboflow: пакет roboflow не установлен. Установи: pip install roboflow")
        return None

    print(f"==> Download Roboflow dataset: {workspace}/{project} v{version}")
    rf = Roboflow(api_key=api_key)
    pr = rf.workspace(workspace).project(project)
    ds = pr.version(version).download("yolov8", location=str(tmp_root / "roboflow_dataset"))
    return Path(ds.location)


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets/unified_yolo", help="куда сохранить итоговый YOLO датасет")
    ap.add_argument("--max-samples", type=int, default=5000, help="сколько изображений скачать из Open Images")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--roboflow-workspace", default="", help="Roboflow workspace (опционально)")
    ap.add_argument("--roboflow-project", default="", help="Roboflow project (опционально)")
    ap.add_argument("--roboflow-version", type=int, default=1, help="Roboflow version (опционально)")

    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tmp_root = Path("datasets/_tmp_build")
    tmp_root.mkdir(parents=True, exist_ok=True)

    oi_dir = download_openimages_subset(tmp_root=tmp_root, max_samples=args.max_samples, seed=args.seed)

    rf_dir = None
    if args.roboflow_workspace and args.roboflow_project:
        rf_dir = download_roboflow_dataset(
            tmp_root=tmp_root,
            workspace=args.roboflow_workspace,
            project=args.roboflow_project,
            version=args.roboflow_version,
        )

    print("==> Merge into unified YOLO dataset (ONLY handgun/rifle/knife)")
    # чистим выходные папки
    for p in ["images/train", "images/val", "labels/train", "labels/val"]:
        d = out_dir / p
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    _copy_and_remap_split(oi_dir, "train", out_dir, UNIFIED_NAMES)
    _copy_and_remap_split(oi_dir, "val", out_dir, UNIFIED_NAMES)

    if rf_dir:
        for sp in ("train", "valid", "val"):
            try:
                _copy_and_remap_split(rf_dir, sp, out_dir, UNIFIED_NAMES)
            except FileNotFoundError:
                pass

    # пишем data.yaml для Ultralytics
    data = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": UNIFIED_NAMES,
    }
    write_yaml(out_dir / "data.yaml", data)

    # небольшой контроль: сколько непустых labels
    train_nonempty = sum(1 for p in (out_dir / "labels/train").glob("*.txt") if p.stat().st_size > 0)
    val_nonempty = sum(1 for p in (out_dir / "labels/val").glob("*.txt") if p.stat().st_size > 0)

    print("\n✅ Готово! Итоговый датасет:", out_dir)
    print("   data.yaml:", out_dir / "data.yaml")
    print(f"   labels non-empty: train={train_nonempty}, val={val_nonempty}")
    print("\nСледующий шаг:")
    print("   python 02_train.py --model v8 --epochs 50 --batch 16 --device 0")
    print("   (если будет OOM, batch 8)")


if __name__ == "__main__":
    main()
