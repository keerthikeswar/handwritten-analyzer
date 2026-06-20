import argparse
from pathlib import Path

from PIL import Image

from utils.predictor import predict_character


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a handwritten digit or character from an image.")
    parser.add_argument("image_path", help="Path to a PNG, JPG, or JPEG handwriting image.")
    args = parser.parse_args()

    image_path = Path(args.image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    result = predict_character(Image.open(image_path).convert("RGB"))
    print(f"Predicted character: {result.predicted_label}")
    print(f"Confidence: {result.confidence:.2%}")
    print(f"Model: {result.model_name}")
    print("Top 5 predictions:")
    for label, probability in result.top_predictions:
        print(f"  {label}: {probability:.2%}")


if __name__ == "__main__":
    main()
