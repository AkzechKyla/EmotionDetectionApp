"""
Tkinter UI and camera loop for the emotion detector.
"""

from __future__ import annotations

import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from model_utils import (
    EMOTION_COLORS,
    EMOTION_EMOJIS,
    EMOTIONS,
    build_and_load,
    preprocess_face,
)

FACE_SCALE = 1.1
FACE_NEIGHBORS = 5
FACE_MIN_SIZE = (60, 60)
HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


class EmotionApp:
    BG = "#1a1a2e"
    CARD = "#16213e"
    ACCENT = "#0f3460"
    HIGHLIGHT = "#e94560"
    TEXT = "#eaeaea"
    TEXT_DIM = "#8888aa"
    BAR_BG = "#0d1b2a"
    FONT_TITLE = ("Segoe UI", 20, "bold")
    FONT_LABEL = ("Segoe UI", 10)
    FONT_SMALL = ("Segoe UI", 9)
    FONT_EMOTION = ("Segoe UI", 28, "bold")
    FONT_CONF = ("Segoe UI", 12)

    def __init__(self, root: tk.Tk, model_path: str):
        self.root = root
        self.model_path = model_path
        self.model = None
        self.face_cascade = cv2.CascadeClassifier(HAAR_PATH)
        self.cap = None
        self.running = False
        self.paused = False
        self.camera_index = 0
        self.show_bars = True
        self.smoothed_probs = np.zeros(len(EMOTIONS))
        self.alpha = 0.4
        self.history: list[str] = []
        self.fps_times: list[float] = []

        self._build_ui()
        self._load_model_async()

    def _build_ui(self):
        self.root.title("Live Emotion Detector")
        self.root.configure(bg=self.BG)
        self.root.resizable(True, True)
        self.root.minsize(900, 600)

        self._build_top_bar()
        content = tk.Frame(self.root, bg=self.BG)
        content.pack(fill=tk.BOTH, expand=True, padx=12, pady=8)

        self._build_video_panel(content)
        right = self._build_right_panel(content)
        self._build_status_cards(right)
        self._build_controls(right)
        self._configure_styles()

    def _build_top_bar(self):
        top = tk.Frame(self.root, bg=self.ACCENT, pady=8)
        top.pack(fill=tk.X)
        tk.Label(
            top,
            text="🎭  Live Emotion Detector",
            font=self.FONT_TITLE,
            bg=self.ACCENT,
            fg=self.TEXT,
        ).pack(side=tk.LEFT, padx=16)
        self.status_var = tk.StringVar(value="Loading model…")
        tk.Label(
            top,
            textvariable=self.status_var,
            font=self.FONT_SMALL,
            bg=self.ACCENT,
            fg=self.TEXT_DIM,
        ).pack(side=tk.RIGHT, padx=16)

    def _build_video_panel(self, parent: tk.Widget):
        left = tk.Frame(parent, bg=self.CARD, bd=2, relief=tk.FLAT)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        self.video_label = tk.Label(left, bg="#000000", cursor="none")
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    def _build_right_panel(self, parent: tk.Widget):
        right = tk.Frame(parent, bg=self.BG, width=260)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)
        return right

    def _build_status_cards(self, parent: tk.Widget):
        emo_card = tk.Frame(parent, bg=self.CARD, pady=12, padx=12)
        emo_card.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            emo_card,
            text="Dominant Emotion",
            font=self.FONT_SMALL,
            bg=self.CARD,
            fg=self.TEXT_DIM,
        ).pack()
        self.emo_emoji_var = tk.StringVar(value="🎭")
        self.emo_label_var = tk.StringVar(value="—")
        self.emo_conf_var = tk.StringVar(value="")
        tk.Label(emo_card, textvariable=self.emo_emoji_var, font=("Segoe UI Emoji", 40), bg=self.CARD, fg=self.TEXT).pack()
        tk.Label(emo_card, textvariable=self.emo_label_var, font=self.FONT_EMOTION, bg=self.CARD, fg=self.HIGHLIGHT).pack()
        tk.Label(emo_card, textvariable=self.emo_conf_var, font=self.FONT_CONF, bg=self.CARD, fg=self.TEXT_DIM).pack()

        bars_card = tk.Frame(parent, bg=self.CARD, pady=10, padx=12)
        bars_card.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            bars_card,
            text="Probabilities",
            font=self.FONT_SMALL,
            bg=self.CARD,
            fg=self.TEXT_DIM,
        ).pack(anchor=tk.W)

        self.bar_vars: dict[str, tk.DoubleVar] = {}
        self.bar_labels: dict[str, tk.StringVar] = {}
        for emo in EMOTIONS:
            row = tk.Frame(bars_card, bg=self.CARD)
            row.pack(fill=tk.X, pady=2)
            tk.Label(
                row,
                text=f"{EMOTION_EMOJIS[emo]} {emo}",
                font=self.FONT_SMALL,
                bg=self.CARD,
                fg=self.TEXT,
                width=12,
                anchor=tk.W,
            ).pack(side=tk.LEFT)
            var = tk.DoubleVar(value=0)
            ttk.Progressbar(
                row,
                variable=var,
                maximum=100,
                length=100,
                style="Emotion.Horizontal.TProgressbar",
            ).pack(side=tk.LEFT, padx=4, expand=True, fill=tk.X)
            pct = tk.StringVar(value="0%")
            tk.Label(row, textvariable=pct, font=self.FONT_SMALL, bg=self.CARD, fg=self.TEXT_DIM, width=5).pack(side=tk.LEFT)
            self.bar_vars[emo] = var
            self.bar_labels[emo] = pct

        info_card = tk.Frame(parent, bg=self.CARD, pady=8, padx=12)
        info_card.pack(fill=tk.X, pady=(0, 8))
        self.fps_var = tk.StringVar(value="FPS: —")
        self.faces_var = tk.StringVar(value="Faces: 0")
        tk.Label(info_card, textvariable=self.fps_var, font=self.FONT_SMALL, bg=self.CARD, fg=self.TEXT_DIM).pack(anchor=tk.W)
        tk.Label(info_card, textvariable=self.faces_var, font=self.FONT_SMALL, bg=self.CARD, fg=self.TEXT_DIM).pack(anchor=tk.W)

    def _build_controls(self, parent: tk.Widget):
        ctrl = tk.Frame(parent, bg=self.BG)
        ctrl.pack(fill=tk.X)
        btn_cfg = dict(font=self.FONT_LABEL, relief=tk.FLAT, cursor="hand2", padx=8, pady=6, bd=0)

        self.start_btn = tk.Button(ctrl, text="▶  Start", bg="#27ae60", fg="white", command=self.start_camera, **btn_cfg)
        self.start_btn.pack(fill=tk.X, pady=2)

        self.pause_btn = tk.Button(ctrl, text="⏸  Pause", bg=self.ACCENT, fg="white", command=self.toggle_pause, state=tk.DISABLED, **btn_cfg)
        self.pause_btn.pack(fill=tk.X, pady=2)

        self.stop_btn = tk.Button(ctrl, text="⏹  Stop", bg="#c0392b", fg="white", command=self.stop_camera, state=tk.DISABLED, **btn_cfg)
        self.stop_btn.pack(fill=tk.X, pady=2)

        tk.Button(ctrl, text="📂  Load Model", bg=self.ACCENT, fg="white", command=self.load_model_dialog, **btn_cfg).pack(fill=tk.X, pady=2)

        cam_row = tk.Frame(ctrl, bg=self.BG)
        cam_row.pack(fill=tk.X, pady=(8, 0))
        tk.Label(cam_row, text="Camera:", font=self.FONT_SMALL, bg=self.BG, fg=self.TEXT_DIM).pack(side=tk.LEFT)
        self.cam_var = tk.IntVar(value=0)
        for i in range(3):
            tk.Radiobutton(
                cam_row,
                text=str(i),
                variable=self.cam_var,
                value=i,
                bg=self.BG,
                fg=self.TEXT,
                selectcolor=self.ACCENT,
                font=self.FONT_SMALL,
                command=lambda idx=i: self._switch_camera(idx),
            ).pack(side=tk.LEFT, padx=4)

    def _configure_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Emotion.Horizontal.TProgressbar",
            troughcolor=self.BAR_BG,
            background=self.HIGHLIGHT,
            thickness=12,
        )

    def _load_model_async(self):
        def _load():
            try:
                self.status_var.set("Loading model…")
                self.model = build_and_load(self.model_path)
                self.model.predict(np.zeros((1, 32, 32, 1)), verbose=0)
                self.status_var.set(f"✓ Model ready — {self.model_path}")
                self.start_btn.config(state=tk.NORMAL)
            except Exception as exc:
                self.status_var.set(f"✗ Model error: {exc}")
                messagebox.showerror("Model Error", f"Could not load model:\n{exc}\n\nUse 'Load Model' to pick the .h5 file.")

        self.start_btn.config(state=tk.DISABLED)
        threading.Thread(target=_load, daemon=True).start()

    def load_model_dialog(self):
        path = filedialog.askopenfilename(title="Select .h5 model file", filetypes=[("Keras model", "*.h5"), ("All files", "*.*")])
        if path:
            self.model_path = path
            self._load_model_async()

    def start_camera(self):
        if self.model is None:
            messagebox.showwarning("Not ready", "Model is still loading. Please wait.")
            return

        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error", f"Cannot open camera {self.camera_index}.")
            return

        self.running = True
        self.paused = False
        self.start_btn.config(state=tk.DISABLED)
        self.pause_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.NORMAL)
        self.status_var.set(f"📷 Camera {self.camera_index} active")
        threading.Thread(target=self._video_loop, daemon=True).start()

    def stop_camera(self):
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.start_btn.config(state=tk.NORMAL)
        self.pause_btn.config(state=tk.DISABLED, text="⏸  Pause")
        self.stop_btn.config(state=tk.DISABLED)
        self.status_var.set("⏹ Stopped")
        self.video_label.config(image="", bg="#000000")
        self._reset_bars()

    def toggle_pause(self):
        self.paused = not self.paused
        self.pause_btn.config(text="▶  Resume" if self.paused else "⏸  Pause")
        self.status_var.set("⏸ Paused" if self.paused else f"📷 Camera {self.camera_index} active")

    def _switch_camera(self, idx: int):
        was_running = self.running
        if was_running:
            self.stop_camera()
        self.camera_index = idx
        if was_running:
            self.start_camera()

    def _video_loop(self):
        while self.running:
            if self.paused:
                time.sleep(0.05)
                continue

            ret, frame = self.cap.read()
            if not ret:
                break

            now = time.time()
            self.fps_times.append(now)
            self.fps_times = [timestamp for timestamp in self.fps_times if now - timestamp < 1.0]

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, scaleFactor=FACE_SCALE, minNeighbors=FACE_NEIGHBORS, minSize=FACE_MIN_SIZE)

            dominant_emo = None
            dominant_conf = 0.0
            probs_for_ui = np.zeros(len(EMOTIONS))

            for (x, y, w, h) in faces:
                face_gray = gray[y : y + h, x : x + w]
                inp = preprocess_face(face_gray)
                preds = self.model.predict(inp, verbose=0)[0]

                self.smoothed_probs = self.alpha * preds + (1 - self.alpha) * self.smoothed_probs
                probs_for_ui = self.smoothed_probs

                emo_idx = int(np.argmax(self.smoothed_probs))
                emo_name = EMOTIONS[emo_idx]
                conf = float(self.smoothed_probs[emo_idx])

                if conf > dominant_conf:
                    dominant_emo = emo_name
                    dominant_conf = conf

                color = EMOTION_COLORS[emo_name]
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

                label = f"{emo_name}  {conf * 100:.0f}%"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(frame, (x, y - th - 10), (x + tw + 8, y), color, -1)
                cv2.putText(frame, label, (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

            fps_val = len(self.fps_times)
            cv2.putText(frame, f"FPS: {fps_val}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)

            vw = self.video_label.winfo_width()
            vh = self.video_label.winfo_height()
            if vw > 1 and vh > 1:
                scale = min(vw / img.width, vh / img.height)
                img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)

            photo = ImageTk.PhotoImage(img)
            self.root.after(0, self._update_ui, photo, dominant_emo, dominant_conf, probs_for_ui, len(faces), fps_val)

        self.running = False

    def _update_ui(self, photo, dominant_emo, dominant_conf, probs, face_count, fps_val):
        self.video_label.config(image=photo)
        self.video_label.image = photo

        self.fps_var.set(f"FPS: {fps_val}")
        self.faces_var.set(f"Faces detected: {face_count}")

        if dominant_emo:
            self.emo_emoji_var.set(EMOTION_EMOJIS[dominant_emo])
            self.emo_label_var.set(dominant_emo)
            self.emo_conf_var.set(f"{dominant_conf * 100:.1f}% confidence")
        else:
            self.emo_emoji_var.set("🎭")
            self.emo_label_var.set("No face")
            self.emo_conf_var.set("")
            probs = np.zeros(len(EMOTIONS))

        for index, emo in enumerate(EMOTIONS):
            pct = float(probs[index]) * 100
            self.bar_vars[emo].set(pct)
            self.bar_labels[emo].set(f"{pct:.0f}%")

    def _reset_bars(self):
        self.emo_emoji_var.set("🎭")
        self.emo_label_var.set("—")
        self.emo_conf_var.set("")
        for emo in EMOTIONS:
            self.bar_vars[emo].set(0)
            self.bar_labels[emo].set("0%")
        self.fps_var.set("FPS: —")
        self.faces_var.set("Faces: 0")

    def on_close(self):
        self.stop_camera()
        self.root.destroy()