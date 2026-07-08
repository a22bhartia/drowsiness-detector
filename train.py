"""
train.py
--------
Trains a YOLO26 model to detect open vs closed eyes (full face images).

Usage:
    python train.py                        # default settings
    python train.py --model yolo26s.pt     # use small variant
    python train.py --epochs 50 --imgsz 640
"""

import argparse
import os
from pathlib import Path
from ultralytics import YOLO


def train(args):
    model = YOLO(args.model)

    results = model.train(
        data=str(Path(__file__).parent / "dataset.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,

        # ── Augmentation ─────────────────────────────────────────────────
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,

        # ── Output ────────────────────────────────────────────────────────
        project=str(Path(__file__).parent / "runs" / "train"),
        name="drowsiness_v1",
        save=True,
        plots=True,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\n✅ Training complete.  Best weights → {best_weights}")
    return best_weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   default="yolo26n.pt",
                        choices=["yolo26n.pt","yolo26s.pt","yolo26m.pt","yolo26l.pt","yolo26x.pt"])
    parser.add_argument("--epochs",  type=int,   default=100)
    parser.add_argument("--imgsz",   type=int,   default=640)
    parser.add_argument("--batch",   type=int,   default=16)
    parser.add_argument("--device",  default="0")
    parser.add_argument("--workers", type=int,   default=8)
    args = parser.parse_args()
    train(args)
