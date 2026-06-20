import cv2
import numpy as np
from PIL import Image, ImageOps


def load_image_from_upload(uploaded_file) -> Image.Image:
    return Image.open(uploaded_file).convert("RGB")


def preprocess_image(image: Image.Image, target_size: tuple[int, int] = (28, 28)) -> np.ndarray:
    arr = preprocess_steps(image, target_size)["cnn_input"]
    return arr.reshape(1, target_size[0], target_size[1], 1)


def preprocess_steps(image: Image.Image, target_size: tuple[int, int] = (28, 28)) -> dict[str, np.ndarray]:
    gray = np.array(ImageOps.grayscale(image))
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)
    resized = cv2.resize(denoised, target_size, interpolation=cv2.INTER_AREA)

    if resized.mean() > 127:
        resized = 255 - resized

    normalized = resized.astype("float32") / 255.0
    return {
        "grayscale": gray,
        "denoised": denoised,
        "resized": resized,
        "cnn_input": normalized,
    }


def preprocess_for_preview(image: Image.Image) -> Image.Image:
    arr = preprocess_image(image)[0, :, :, 0]
    arr = (arr * 255).astype("uint8")
    return Image.fromarray(arr).resize((224, 224), Image.Resampling.NEAREST)
