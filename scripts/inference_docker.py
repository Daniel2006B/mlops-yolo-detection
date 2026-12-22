from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import json
from ultralytics import YOLO


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def parse_args():
    parser = ArgumentParser(
        description="YOLO Batch Inference in Docker"
    )

    parser.add_argument(
        "--model",
        default="/app/models/best.pt",
        help="Path to trained YOLO model"
    )

    parser.add_argument(
        "--source",
        default="/app/input",
        help="Input image or directory"
    )

    parser.add_argument(
        "--output",
        default="/app/output",
        help="Directory for inference results"
    )

    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--conf", type=float, default=0.25)

    return parser.parse_args()


def validate_inputs(model_path, source_path):
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not source_path.exists():
        raise FileNotFoundError(f"Source not found: {source_path}")

    if source_path.is_dir():
        images = [
            p for p in source_path.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        if not images:
            raise ValueError("No supported images found")

    elif source_path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError("Unsupported image format")


def main():
    args = parse_args()

    model_path = Path(args.model).resolve()
    source_path = Path(args.source).resolve()
    output_path = Path(args.output).resolve()

    validate_inputs(model_path, source_path)
    output_path.mkdir(parents=True, exist_ok=True)

    start = perf_counter()
    model = YOLO(str(model_path))
    model_loading_seconds = perf_counter() - start

    start = perf_counter()

    results = model.predict(
        source=str(source_path),
        imgsz=args.imgsz,
        device=args.device,
        conf=args.conf,
        save=True,
        project=str(output_path.parent),
        name=output_path.name,
        exist_ok=True
    )

    inference_seconds = perf_counter() - start

    images_processed = len(results)

    total_detections = sum(
        len(result.boxes)
        for result in results
        if result.boxes is not None
    )

    average_model_inference_ms = (
        sum(result.speed["inference"] for result in results)
        / images_processed if images_processed else 0
    )

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": str(model_path),
        "source": str(source_path),
        "output": str(output_path),
        "imgsz": args.imgsz,
        "device": args.device,
        "conf": args.conf,
        "images_processed": images_processed,
        "total_detections": total_detections,
        "model_loading_seconds": model_loading_seconds,
        "inference_seconds": inference_seconds,
        "average_model_inference_ms": average_model_inference_ms,
        "throughput_images_per_second": (
            images_processed / inference_seconds
            if inference_seconds > 0 else 0
        )
    }

    with open(output_path / "inference_summary.json", "w") as file:
        json.dump(summary, file, indent=4)

    print("\nInference completed")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
