"""
Reproducible inference for the Yoshi-mug detector (Milestone 3).

Runs the fine-tuned YOLO11n model on one image or a folder of images, saves
annotated images (boxes + confidence scores) and a CSV with every detection.

Examples (run from the project root or from milestone3_yolo/):
    python milestone3_yolo/predict.py --source data/Dataset/images/test
    python milestone3_yolo/predict.py --source my_photo.jpg --conf 0.5
    python milestone3_yolo/predict.py --source data/Dataset/images/test --conf 0.05 --name low_conf

Settings used in the report: conf=0.25, iou=0.7 (Ultralytics default NMS IoU),
imgsz=640, device=cpu, Ultralytics 8.4.230.
"""
import argparse
import csv
from pathlib import Path
from typing import Any

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent  # milestone3_yolo/


def parse_args():
    p = argparse.ArgumentParser(description="Detect the Yoshi mug in images.")
    p.add_argument("--source", required=True, help="image file or folder of images")
    p.add_argument("--weights", default=str(HERE / "weights" / "best.pt"),
                   help="path to trained weights (default: milestone3_yolo/weights/best.pt)")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold (default 0.25)")
    p.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold (default 0.7)")
    p.add_argument("--imgsz", type=int, default=640, help="inference image size (default 640)")
    p.add_argument("--device", default="cpu", help="'cpu', or a GPU index such as '0'")
    p.add_argument("--project", default=str(HERE / "predictions"), help="output folder")
    p.add_argument("--name", default="inference", help="sub-folder name inside --project")
    return p.parse_args()


def main():
    args = parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"Weights not found: {weights}")
    if not Path(args.source).exists():
        raise SystemExit(f"Source not found: {args.source}")

    model = YOLO(str(weights))
    results: list[Any] = list(model.predict(
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        save=True,            # annotated images with boxes and confidence scores
        project=args.project,
        name=args.name,
        exist_ok=True,
        verbose=False,
    ))

    out_dir = Path(args.project) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "detections.csv"

    n_with, n_total = 0, len(results)
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "n_detections", "confidence", "x1", "y1", "x2", "y2"])
        for r in results:
            name = Path(r.path).name
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                writer.writerow([name, 0, "", "", "", "", ""])
                continue
            n_with += 1
            for conf, xyxy in zip(boxes.conf.tolist(), boxes.xyxy.tolist()):
                x1, y1, x2, y2 = (round(v, 1) for v in xyxy)
                writer.writerow([name, len(boxes), round(conf, 3), x1, y1, x2, y2])

    print(f"{n_with}/{n_total} images with at least one detection "
          f"(conf>={args.conf}, iou={args.iou}, imgsz={args.imgsz}, device={args.device})")
    print(f"Annotated images: {out_dir}")
    print(f"Detections CSV:   {csv_path}")


if __name__ == "__main__":
    main()
