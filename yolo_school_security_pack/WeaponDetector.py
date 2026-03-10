import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
from ultralytics import YOLO

APP_NAME = "WeaponDetector"

def resource_path(rel: str) -> Path:
    # чтобы работало и в обычном запуске, и в PyInstaller
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / rel

def get_model_path() -> Path:
    # 1) рядом с exe (самый удобный способ распространять/обновлять модель)
    local = Path.cwd() / "best.pt"
    if local.exists():
        return local
    # 2) если зашили в exe
    embedded = resource_path("best.pt")
    return embedded

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def detect_image(model: YOLO, img_path: Path, out_dir: Path, conf: float):
    ensure_dir(out_dir)
    res = model.predict(source=str(img_path), conf=conf, verbose=False)[0]
    annotated = res.plot()  # BGR numpy

    out_path = out_dir / f"{img_path.stem}_annotated.jpg"
    cv2.imwrite(str(out_path), annotated)
    return out_path, res

def detect_video(model: YOLO, vid_path: Path, out_dir: Path, conf: float):
    ensure_dir(out_dir)
    # Ultralytics сам сохранит видео в out_dir
    model.predict(
        source=str(vid_path),
        conf=conf,
        save=True,
        project=str(out_dir),
        name="runs",
        exist_ok=True,
        verbose=False,
    )
    # попробуем найти самый свежий mp4 в out_dir/runs
    run_dir = out_dir / "runs"
    mp4s = sorted(run_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    return mp4s[0] if mp4s else None

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_NAME)
        self.geometry("520x240")
        self.resizable(False, False)

        self.conf_var = tk.DoubleVar(value=0.25)
        self.status_var = tk.StringVar(value="Готово")

        self.model = None

        top = tk.Frame(self, padx=12, pady=12)
        top.pack(fill="both", expand=True)

        tk.Label(top, text="Модель (best.pt):").grid(row=0, column=0, sticky="w")
        self.model_label = tk.Label(top, text="(не загружена)", fg="#444")
        self.model_label.grid(row=0, column=1, sticky="w")

        tk.Label(top, text="Confidence:").grid(row=1, column=0, sticky="w", pady=(10, 0))
        self.conf_scale = tk.Scale(top, from_=0.01, to=0.90, resolution=0.01, orient="horizontal",
                                   variable=self.conf_var, length=260)
        self.conf_scale.grid(row=1, column=1, sticky="w", pady=(10, 0))

        btns = tk.Frame(top, pady=12)
        btns.grid(row=2, column=0, columnspan=2, sticky="w")

        tk.Button(btns, text="Проверить ФОТО", width=18, command=self.on_image).pack(side="left", padx=(0, 10))
        tk.Button(btns, text="Проверить ВИДЕО", width=18, command=self.on_video).pack(side="left")

        tk.Label(top, textvariable=self.status_var, fg="#0a6").grid(row=3, column=0, columnspan=2, sticky="w")

        self.after(100, self.load_model)

    def load_model(self):
        try:
            mp = get_model_path()
            if not mp.exists():
                messagebox.showerror(APP_NAME, f"Не найден файл модели best.pt\nПоложи best.pt рядом с .exe")
                self.status_var.set("Нет best.pt")
                return
            self.model = YOLO(str(mp))
            self.model_label.config(text=str(mp))
            self.status_var.set("Модель загружена. Выбирай файл.")
        except Exception as e:
            messagebox.showerror(APP_NAME, f"Ошибка загрузки модели:\n{e}")
            self.status_var.set("Ошибка модели")

    def on_image(self):
        if self.model is None:
            return
        path = filedialog.askopenfilename(
            title="Выбери изображение",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )
        if not path:
            return
        img_path = Path(path)
        out_dir = Path.cwd() / "outputs"
        self.status_var.set("Обработка фото...")
        self.update_idletasks()

        try:
            out_path, res = detect_image(self.model, img_path, out_dir, float(self.conf_var.get()))
            n = 0 if res.boxes is None else len(res.boxes)
            self.status_var.set(f"Готово! Найдено объектов: {n}. Сохранено: {out_path}")
            # открыть результат
            os_open(out_path)
        except Exception as e:
            messagebox.showerror(APP_NAME, f"Ошибка:\n{e}")
            self.status_var.set("Ошибка")

    def on_video(self):
        if self.model is None:
            return
        path = filedialog.askopenfilename(
            title="Выбери видео",
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv")]
        )
        if not path:
            return
        vid_path = Path(path)
        out_dir = Path.cwd() / "outputs"
        self.status_var.set("Обработка видео (может занять время)...")
        self.update_idletasks()

        try:
            out_vid = detect_video(self.model, vid_path, out_dir, float(self.conf_var.get()))
            if out_vid and out_vid.exists():
                self.status_var.set(f"Готово! Сохранено: {out_vid}")
                os_open(out_vid)
            else:
                self.status_var.set("Готово, но выходной mp4 не найден. Смотри папку outputs\\runs")
        except Exception as e:
            messagebox.showerror(APP_NAME, f"Ошибка:\n{e}")
            self.status_var.set("Ошибка")

def os_open(p: Path):
    try:
        import os
        os.startfile(str(p))
    except Exception:
        pass

if __name__ == "__main__":
    App().mainloop()