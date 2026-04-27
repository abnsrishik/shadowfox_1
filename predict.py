import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image


def load_label_file(label_path: Path):
    if not label_path.exists():
        raise FileNotFoundError(
            f"Label file not found: {label_path}. Run train.py first."
        )

    data = json.loads(label_path.read_text(encoding="utf-8"))
    return data["classes"], tuple(data.get("image_size", [32, 32]))


def prepare_image(image_path: Path, image_size):
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    image = image.resize(image_size)
    image_array = np.asarray(image, dtype="float32") / 255.0
    return np.expand_dims(image_array, axis=0)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tag an image using the trained CIFAR-10 image classifier."
    )
    parser.add_argument("image", type=Path, help="Path to the image to tag.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/image_tagger.keras"),
        help="Path to the trained Keras model.",
    )
    parser.add_argument(
        "--label-path",
        type=Path,
        default=Path("models/labels.json"),
        help="Path to the saved labels file.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of most likely tags to display.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {args.model_path}. Train it with python train.py first."
        )

    class_names, image_size = load_label_file(args.label_path)
    image = prepare_image(args.image, image_size)
    model = tf.keras.models.load_model(args.model_path)

    probabilities = model.predict(image, verbose=0)[0]
    top_k = min(args.top_k, len(class_names))
    top_indices = probabilities.argsort()[-top_k:][::-1]

    print("Predicted tags:")
    for index in top_indices:
        confidence = probabilities[index] * 100
        label = class_names[index]
        display_label = "car" if label == "automobile" else label
        print(f"- {display_label}: {confidence:.2f}%")


if __name__ == "__main__":
    main()
