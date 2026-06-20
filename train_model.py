import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def build_cnn(num_classes: int):
    import tensorflow as tf

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(192, activation="relu"),
            tf.keras.layers.Dropout(0.35),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_mnist():
    import tensorflow as tf

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    return x_train[..., None], y_train, x_test[..., None], y_test, 10


def load_emnist():
    try:
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise RuntimeError("Install `tensorflow-datasets` to train on EMNIST.") from exc

    train_ds, test_ds = tfds.as_numpy(tfds.load("emnist/byclass", split=["train", "test"], batch_size=-1, as_supervised=True))
    x_train, y_train = train_ds
    x_test, y_test = test_ds
    x_train = np.transpose(x_train, (0, 2, 1, 3)).astype("float32") / 255.0
    x_test = np.transpose(x_test, (0, 2, 1, 3)).astype("float32") / 255.0
    return x_train, y_train, x_test, y_test, 62


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNN for handwritten character recognition.")
    parser.add_argument("--dataset", choices=["mnist", "emnist"], default="mnist")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--model-path", default="saved_models/hcr_cnn.keras")
    args = parser.parse_args()

    if args.dataset == "mnist":
        x_train, y_train, x_test, y_test, num_classes = load_mnist()
    else:
        x_train, y_train, x_test, y_test, num_classes = load_emnist()

    model = build_cnn(num_classes)
    callbacks = [
        __import__("tensorflow").keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
        __import__("tensorflow").keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5),
    ]
    model.fit(
        x_train,
        y_train,
        validation_data=(x_test, y_test),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
    )
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    predictions = model.predict(x_test, batch_size=args.batch_size, verbose=0).argmax(axis=1)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_test, predictions)
    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")

    output_path = Path(args.model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(output_path)
    joblib.dump(
        {
            "dataset": args.dataset,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "test_loss": float(loss),
            "test_accuracy": float(accuracy),
            "classification_report": report,
            "confusion_matrix": matrix,
        },
        output_path.with_suffix(".metrics.joblib"),
    )
    print(f"Saved model to {output_path}")


if __name__ == "__main__":
    main()
