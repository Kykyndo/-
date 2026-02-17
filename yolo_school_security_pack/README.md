# YOLO (v8 & v11) — сбор датасета + обучение + детекция по видео

Этот пакет содержит **3 файла**:
1) `01_build_dataset.py` — собирает небольшой датасет (Open Images V7 сабсет) и сохраняет в `datasets/unified_yolo/`
2) `02_train.py` — обучает YOLOv8 и/или YOLOv11 на собранном датасете
3) `03_detect_video.py` — берёт видео, режет на кадры, прогоняет модель и сохраняет размеченное видео + лог детекций

## 0) Установка
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
# source venv/bin/activate

pip install -U pip
pip install -r requirements.txt
```

> Примечание: FiftyOne может ставиться дольше обычного (это нормально).

## 1) Сбор датасета (не слишком большой)
По умолчанию скачивается сабсет Open Images V7 (только нужные классы), ~2000 изображений:
```bash
python 01_build_dataset.py
```

Параметры:
- `--max-samples` — сколько изображений скачать из Open Images (по умолчанию 2000)
- `--out` — куда сохранить итоговый YOLO-датасет (по умолчанию `datasets/unified_yolo`)
- `--include-guitarcase` — если у тебя есть свой маленький датасет гитарных чехлов, добавь его (см. ниже)

### (Опционально) Добавить свой класс `guitar_case`
Структура:
```
custom/guitar_case/
  images/train/*.jpg
  labels/train/*.txt
  images/val/*.jpg
  labels/val/*.txt
  data.yaml
```

Тогда:
```bash
python 01_build_dataset.py --include-guitarcase custom/guitar_case
```

### (Опционально) Добавить Roboflow датасет “abandoned bags / left objects”
Нужно задать ключ и указать workspace/project/version:
```bash
# Windows (cmd)
set ROBOFLOW_API_KEY=YOUR_KEY
# PowerShell:
# $env:ROBOFLOW_API_KEY="YOUR_KEY"

python 01_build_dataset.py --roboflow-workspace drone-analysis --roboflow-project abandoned-bags-2afuo --roboflow-version 1
```

## 2) Обучение
После сборки датасета:
```bash
# обучить обе (v8 и v11):
python 02_train.py --model v8 --model v11

# только v8:
python 02_train.py --model v8

# только v11:
python 02_train.py --model v11
```

Результаты будут в `runs/detect/...`

## 3) Детекция на видео (разбивка на кадры + сбор обратно)
```bash
python 03_detect_video.py --weights runs/detect/train_v8/weights/best.pt --video input.mp4 --out outputs
```

Что сохраняется:
- `outputs/annotated.mp4` — видео с боксами
- `outputs/detections.jsonl` — лог детекций (по строке на бокс)

Параметры:
- `--conf` — порог уверенности (по умолчанию 0.25)
- `--imgsz` — размер для модели (по умолчанию 640)

---
### Важно
Модель детектит **объекты** (оружие, сумки, коробки, чехол). “Подозрительность” лучше считать отдельной логикой (например: оставили без хозяина, в запрещённой зоне и т.п.).
