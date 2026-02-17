from __future__ import annotations
from pathlib import Path
import yaml

def read_yaml(p: Path) -> dict:
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def write_yaml(p: Path, obj: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)

def load_names_from_data_yaml(data_yaml: Path) -> list[str]:
    d = read_yaml(data_yaml)
    names = d.get("names")
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names.keys())]
    if not isinstance(names, list):
        raise ValueError(f"Не удалось прочитать names из {data_yaml}")
    return names
