from pathlib import Path
import argparse
import random
import shutil
import yaml


def copy_split(src_root, dst_root, split, count, seed=42):
    images_dir = src_root / "images" / split
    labels_dir = src_root / "labels" / split

    dst_images = dst_root / "images" / split
    dst_labels = dst_root / "labels" / split

    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in images_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    random.Random(seed).shuffle(images)
    selected = images[:count]

    for image_path in selected:
        label_path = labels_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            raise FileNotFoundError(
                f"Label not found for image: {image_path.name}"
            )

        shutil.copy2(image_path, dst_images / image_path.name)
        shutil.copy2(label_path, dst_labels / label_path.name)

    print(f"{split}: {len(selected)} images copied")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=100)
    parser.add_argument("--val", type=int, default=30)
    parser.add_argument("--test", type=int, default=30)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    src_root = Path("datasets/construction-ppe")
    dst_root = Path("datasets/construction-ppe-small")

    if not src_root.exists():
        raise SystemExit("Full Construction-PPE dataset not found.")

    if dst_root.exists():
        if args.overwrite:
            shutil.rmtree(dst_root)
        else:
            raise SystemExit(
                "datasets/construction-ppe-small already exists. "
                "Use --overwrite to recreate it."
            )

    copy_split(src_root, dst_root, "train", args.train)
    copy_split(src_root, dst_root, "val", args.val)
    copy_split(src_root, dst_root, "test", args.test)

    data = {
        "path": "datasets/construction-ppe-small",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {
            0: "helmet",
            1: "gloves",
            2: "vest",
            3: "boots",
            4: "goggles",
            5: "none",
            6: "Person",
            7: "no_helmet",
            8: "no_goggle",
            9: "no_gloves",
            10: "no_boots",
        },
    }

    with open(dst_root / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(
            data,
            f,
            sort_keys=False,
            allow_unicode=True,
        )

    print(f"Created dataset: {dst_root}")


if __name__ == "__main__":
    main()
