# Handwritten Character Recognition System

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Cloud%20Ready-FF4B4B?logo=streamlit&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-CNN-FF6F00?logo=tensorflow&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-06B6D4)

A professional AI-powered Streamlit dashboard for recognizing handwritten digits and characters using image processing and CNN-based deep learning. The project is prepared for GitHub and Streamlit Cloud deployment, with extension points for CRNN/LSTM word and sentence recognition.

## Features

- Handwritten image upload with JPG, JPEG, and PNG support
- Interactive drawing canvas for live character recognition
- CNN training pipeline for MNIST and EMNIST
- Top-5 prediction probabilities and confidence meter
- Analytics dashboard with dataset, metric, and class distribution views
- Explainable AI dashboard placeholders for feature maps, saliency, and Grad-CAM
- Downloadable PDF prediction reports
- Session prediction history
- Futuristic responsive Streamlit UI with glassmorphism styling
- Streamlit Cloud compatible structure with no local absolute path dependency

## Project Structure

```text
Handwritten-Character-Recognition/
├── app.py
├── assets/
├── datasets/
├── models/
├── notebooks/
├── pages/
├── reports/
├── saved_models/
├── utils/
│   ├── __init__.py
│   ├── predictor.py
│   ├── preprocessing.py
│   ├── reporting.py
│   └── ui.py
├── train_model.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

On macOS/Linux, activate with:

```bash
source .venv/bin/activate
```

## Training

Train a digit recognizer with MNIST:

```bash
python train_model.py --dataset mnist --epochs 8 --model-path saved_models/hcr_cnn.keras
```

Train a 62-class character recognizer with EMNIST:

```bash
python train_model.py --dataset emnist --epochs 12 --model-path saved_models/emnist_cnn.keras
```

The app automatically loads the first available model from:

- `saved_models/hcr_cnn.keras`
- `saved_models/mnist_cnn.keras`
- `saved_models/emnist_cnn.keras`

If no model exists, the app uses an image-processing fallback so the interface remains demo-ready.

## Model Architecture

```mermaid
flowchart LR
    A["28x28 grayscale image"] --> B["Conv2D 32 + BatchNorm + MaxPool"]
    B --> C["Conv2D 64 + BatchNorm + MaxPool"]
    C --> D["Conv2D 128 + Dropout"]
    D --> E["Dense 192 + Dropout"]
    E --> F["Softmax classes"]
```

## Deployment On Streamlit Cloud

1. Push this repository to GitHub.
2. Open [Streamlit Community Cloud](https://streamlit.io/cloud).
3. Create a new app from the repository.
4. Select `app.py` as the entry point.
5. Add a trained model under `saved_models/` if your repository size allows it, or connect external storage in a future extension.

## Future Extensions

- CRNN + LSTM word recognition with IAM handwriting data
- Sentence recognition and language-model post-processing
- Webcam detection module
- Grad-CAM and saliency generation from trained CNN layers
- Multi-language handwriting datasets
- Character similarity scoring and writing feedback

## Screenshots

Add screenshots in `assets/screenshots/` after running the app locally.

## Contributing

Contributions are welcome. Please open an issue for major changes, keep PRs focused, and include a clear description of model or UI behavior changes.

## License

This project is released under the MIT License.
