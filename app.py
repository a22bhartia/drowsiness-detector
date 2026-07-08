"""
app.py
------
Full GUI for drowsiness detection — Image, Video, Webcam.
Designed for a YOLO26 model trained on full face images.
No mediapipe required.

Usage:
    python app.py --weights "path/to/best.pt"
    python app.py  (browse for weights on first run)
"""

import argparse
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image, ImageTk

# ── Colors ────────────────────────────────────────────────────────────────────
BG      = "#0f0f13"
CARD    = "#1a1a24"
ACCENT  = "#6c63ff"
GREEN   = "#22c55e"
RED     = "#ef4444"
ORANGE  = "#f97316"
TEXT    = "#f1f5f9"
SUBTEXT = "#94a3b8"
BORDER  = "#2e2e3e"
YELLOW  = "#eab308"

CONF              = 0.45
EYE_CLOSED_FRAMES = 15
FONT              = cv2.FONT_HERSHEY_DUPLEX

MODEL = None


# ── Inference ─────────────────────────────────────────────────────────────────

def load_model(path: str) -> bool:
    global MODEL
    try:
        MODEL = YOLO(path)
        return True
    except Exception as e:
        messagebox.showerror("Model Error", str(e))
        return False


def run_inference(frame: np.ndarray):
    results  = MODEL(frame, conf=CONF, verbose=False)[0]
    out      = frame.copy()
    has_open = has_closed = False

    for box in results.boxes:
        cls   = int(box.cls[0])
        score = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = MODEL.names[cls]
        color = (50, 220, 50) if label == "open" else (0, 100, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"{label} {score:.2f}",
                    (x1, max(y1 - 6, 10)), FONT, 0.55, color, 1)
        if label == "open":   has_open   = True
        if label == "closed": has_closed = True

# If eyes are closed (and no open eyes are detected)
    if has_closed and not has_open:
        return out, "😴  DROWSY — Eyes Closed", RED
    
    # If at least one open eye is detected
    elif has_open:
        return out, "✅  AWAKE — Eyes Open", GREEN
    
    # If no eyes are detected at all
    return out, "🔍  No Eyes Detected", ORANGE


def overlay_warning(frame: np.ndarray, tick: int) -> np.ndarray:
    h, w    = frame.shape[:2]
    overlay = frame.copy()
    overlay[:, :, 2] = np.clip(overlay[:, :, 2].astype(int) + 80, 0, 255)
    frame   = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
    pulse   = int(abs(np.sin(tick * 0.3)) * 10) + 4
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 200), pulse)
    text    = "! DROWSINESS DETECTED !"
    (tw, _), _ = cv2.getTextSize(text, FONT, 1.2, 2)
    tx, ty  = (w - tw) // 2, h // 2
    cv2.putText(frame, text, (tx + 2, ty + 2), FONT, 1.2, (0, 0, 0),    3)
    cv2.putText(frame, text, (tx,     ty),     FONT, 1.2, (255,255,255), 2)
    sub     = "Please take a break!"
    (sw, _), _ = cv2.getTextSize(sub, FONT, 0.75, 1)
    cv2.putText(frame, sub, ((w - sw) // 2, ty + 45), FONT, 0.75, (255,255,255), 1)
    return frame


def cv2_to_tk(img_bgr: np.ndarray, max_w: int, max_h: int) -> ImageTk.PhotoImage:
    h, w   = img_bgr.shape[:2]
    scale  = min(max_w / w, max_h / h, 1.0)
    nw, nh = max(int(w * scale), 1), max(int(h * scale), 1)
    rgb    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil    = Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS)
    return ImageTk.PhotoImage(pil)


# ── App ───────────────────────────────────────────────────────────────────────

class App(tk.Tk):
    def __init__(self, weights: str):
        super().__init__()
        self.title("Drowsiness Detector")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(750, 660)

        self._video_running  = False
        self._webcam_running = False
        self._cap            = None
        self._result_bgr     = None
        self._closed_count   = 0
        self._alert_tick     = 0

        self._build_ui()
        self._center()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        if weights:
            self._set_weights(weights)
        else:
            self.after(200, self._browse_weights)

    # ── UI ────────────────────────────────────────────────────────────────

    def _build_ui(self):
        hdr = tk.Frame(self, bg=CARD, pady=14)
        hdr.pack(fill="x")
        tk.Label(hdr, text="😴  Drowsiness Detector",
                 font=("Segoe UI", 18, "bold"), bg=CARD, fg=TEXT).pack()
        tk.Label(hdr, text="Image • Video • Webcam",
                 font=("Segoe UI", 10), bg=CARD, fg=SUBTEXT).pack()

        wbar = tk.Frame(self, bg=BORDER, pady=1)
        wbar.pack(fill="x")
        wf = tk.Frame(wbar, bg=CARD, padx=12, pady=8)
        wf.pack(fill="x")
        tk.Label(wf, text="Model:", font=("Segoe UI", 9),
                 bg=CARD, fg=SUBTEXT).pack(side="left")
        self.weights_lbl = tk.Label(wf, text="No model loaded",
                                    font=("Segoe UI", 9), bg=CARD, fg=ORANGE)
        self.weights_lbl.pack(side="left", padx=6)
        tk.Button(wf, text="Change Model", font=("Segoe UI", 9),
                  bg=ACCENT, fg=TEXT, relief="flat", cursor="hand2",
                  padx=10, command=self._browse_weights).pack(side="right")

        self.canvas_frame = tk.Frame(self, bg=BG, padx=20, pady=16)
        self.canvas_frame.pack(fill="both", expand=True)
        self.canvas_lbl = tk.Label(
            self.canvas_frame,
            text="📂\n\nUpload an image or video\nor start your webcam below",
            font=("Segoe UI", 13), bg=CARD, fg=SUBTEXT, relief="flat", bd=0)
        self.canvas_lbl.pack(fill="both", expand=True)

        self.status_var = tk.StringVar(value="")
        self.status_lbl = tk.Label(self, textvariable=self.status_var,
                                   font=("Segoe UI", 13, "bold"),
                                   bg=BG, fg=TEXT, pady=4)
        self.status_lbl.pack()

        bf = tk.Frame(self, bg=BG, pady=12)
        bf.pack()

        self.img_btn = tk.Button(
            bf, text="📸  Image", font=("Segoe UI", 10, "bold"),
            bg=ACCENT, fg=TEXT, relief="flat", padx=18, pady=9,
            cursor="hand2", command=self._upload_image)
        self.img_btn.pack(side="left", padx=6)

        self.vid_btn = tk.Button(
            bf, text="🎥  Video", font=("Segoe UI", 10, "bold"),
            bg="#0ea5e9", fg=TEXT, relief="flat", padx=18, pady=9,
            cursor="hand2", command=self._upload_video)
        self.vid_btn.pack(side="left", padx=6)

        self.cam_btn = tk.Button(
            bf, text="📷  Webcam", font=("Segoe UI", 10, "bold"),
            bg="#10b981", fg=TEXT, relief="flat", padx=18, pady=9,
            cursor="hand2", command=self._toggle_webcam)
        self.cam_btn.pack(side="left", padx=6)

        self.save_btn = tk.Button(
            bf, text="💾  Save", font=("Segoe UI", 10),
            bg=CARD, fg=TEXT, relief="flat", padx=18, pady=9,
            cursor="hand2", state="disabled", command=self._save_result)
        self.save_btn.pack(side="left", padx=6)

    # ── Helpers ───────────────────────────────────────────────────────────

    def _center(self):
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h   = 860, 700
        self.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")

    def _set_status(self, text, color=TEXT):
        self.status_var.set(text)
        self.status_lbl.config(fg=color)

    def _show_frame(self, bgr):
        cw = max(self.canvas_frame.winfo_width()  - 10, 400)
        ch = max(self.canvas_frame.winfo_height() - 10, 300)
        tk_img = cv2_to_tk(bgr, cw, ch)
        self.canvas_lbl.config(image=tk_img, text="")
        self.canvas_lbl.image = tk_img

    def _stop_all(self):
        self._video_running  = False
        self._webcam_running = False
        if self._cap:
            self._cap.release()
            self._cap = None
        self._closed_count = 0
        self._alert_tick   = 0
        self.cam_btn.config(text="📷  Webcam", bg="#10b981")
        self.vid_btn.config(text="🎥  Video",  bg="#0ea5e9")

    def _check_model(self):
        if MODEL is None:
            messagebox.showwarning("No Model", "Please load a model first.")
            self._browse_weights()
            return False
        return True

    # ── Model ─────────────────────────────────────────────────────────────

    def _browse_weights(self):
        path = filedialog.askopenfilename(
            title="Select best.pt",
            filetypes=[("PyTorch weights", "*.pt"), ("All files", "*.*")])
        if path:
            self._set_weights(path)

    def _set_weights(self, path):
        self._set_status("Loading model…", ORANGE)
        self.update()
        if load_model(path):
            self.weights_lbl.config(text=Path(path).name, fg=GREEN)
            self._set_status("✅  Model loaded — ready!", GREEN)
        else:
            self._set_status("❌  Failed to load model", RED)

    # ── Image ─────────────────────────────────────────────────────────────

    def _upload_image(self):
        if not self._check_model(): return
        self._stop_all()
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"),
                       ("All files", "*.*")])
        if not path: return
        self._set_status("Analysing…", SUBTEXT)
        self.img_btn.config(state="disabled")

        def task():
            bgr = cv2.imread(path)
            if bgr is None:
                self.after(0, lambda: messagebox.showerror("Error", f"Cannot read:\n{path}"))
                self.after(0, lambda: self.img_btn.config(state="normal"))
                return
            result, status, color = run_inference(bgr)
            self._result_bgr = result
            def ui():
                self._show_frame(result)
                self._set_status(status, color)
                self.img_btn.config(state="normal")
                self.save_btn.config(state="normal")
            self.after(0, ui)

        threading.Thread(target=task, daemon=True).start()

    # ── Video ─────────────────────────────────────────────────────────────

    def _upload_video(self):
        if not self._check_model(): return
        if self._video_running:
            self._stop_all()
            self._set_status("Video stopped.", SUBTEXT)
            return
        self._stop_all()
        path = filedialog.askopenfilename(
            title="Select a video",
            filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                       ("All files", "*.*")])
        if not path: return
        self._cap           = cv2.VideoCapture(path)
        self._video_running = True
        self.vid_btn.config(text="⏹  Stop", bg=RED)
        self._set_status("▶  Playing video…", YELLOW)
        self._play_frame()

    def _play_frame(self):
        if not self._video_running or self._cap is None:
            return
        ret, frame = self._cap.read()
        if not ret:
            self._stop_all()
            self._set_status("✅  Video finished.", GREEN)
            return
        self._process_stream_frame(frame)
        self.after(33, self._play_frame)

    # ── Webcam ────────────────────────────────────────────────────────────

    def _toggle_webcam(self):
        if self._webcam_running:
            self._stop_all()
            self._set_status("Webcam stopped.", SUBTEXT)
            return
        if not self._check_model(): return
        self._stop_all()
        self._cap = cv2.VideoCapture(0)
        if not self._cap.isOpened():
            messagebox.showerror("Webcam Error", "Could not open webcam.")
            self._cap = None
            return
        self._webcam_running = True
        self.cam_btn.config(text="⏹  Stop", bg=RED)
        self._set_status("📷  Webcam active…", GREEN)
        self._webcam_frame()

    def _webcam_frame(self):
        if not self._webcam_running or self._cap is None:
            return
        ret, frame = self._cap.read()
        if not ret:
            self._stop_all()
            self._set_status("Webcam disconnected.", RED)
            return
        self._process_stream_frame(frame)
        self.after(30, self._webcam_frame)

    # ── Shared stream processing ──────────────────────────────────────────

    def _process_stream_frame(self, frame):
        result, status, color = run_inference(frame)

        if "DROWSY" in status:
            self._closed_count += 1
        else:
            self._closed_count = 0   # instant recovery

        if self._closed_count >= EYE_CLOSED_FRAMES:
            self._alert_tick += 1
            result = overlay_warning(result, self._alert_tick)
            status, color = "😴  DROWSY — Eyes Closed!", RED
        else:
            self._alert_tick = 0

        self._result_bgr = result
        self._show_frame(result)
        self._set_status(status, color)
        self.save_btn.config(state="normal")

    # ── Save ──────────────────────────────────────────────────────────────

    def _save_result(self):
        if self._result_bgr is None: return
        path = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")],
            title="Save result")
        if path:
            cv2.imwrite(path, self._result_bgr)
            messagebox.showinfo("Saved", f"Saved to:\n{path}")

    def _on_close(self):
        self._stop_all()
        self.destroy()


# ── Entry ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="",
                        help="Path to best.pt (optional)")
    args = parser.parse_args()
    App(args.weights).mainloop()
