"""Load, split and scale the scikit-learn digits dataset.

Run `python -m src.data` to print a dataset summary and save a grid of sample digits.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class Splits:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    test_images: np.ndarray  # unscaled test pixels, for display only


def load_splits(seed: int = 0, val_size: float = 0.2, test_size: float = 0.2) -> Splits:
    """Stratified train/val/test split; the scaler is fit on the training set only."""
    X, y = load_digits(return_X_y=True)
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_size / (1 - test_size), stratify=y_rest, random_state=seed
    )
    scaler = StandardScaler().fit(X_train)
    f32 = lambda a: scaler.transform(a).astype(np.float32)
    return Splits(f32(X_train), y_train, f32(X_val), y_val, f32(X_test), y_test, X_test)


def digit_grid(images: np.ndarray, titles: list[str], cols: int = 10, dark: bool = False):
    """Matplotlib figure of 8x8 digit images (raw 0-16 pixels or flattened 64-vectors) with a title each.

    dark=True draws white ink on the dashboard's near-black background.
    """
    import matplotlib.pyplot as plt

    rows = -(-len(images) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 0.75, rows * 1.0), squeeze=False)
    if dark:
        fig.patch.set_facecolor("#0b0b0c")
    for ax in axes.flat:
        ax.axis("off")
    for ax, img, title in zip(axes.flat, images, titles):
        ax.imshow(np.reshape(img, (8, 8)), cmap="gray" if dark else "gray_r")
        ax.set_title(title, fontsize=9, color=(1, 1, 1, 0.72) if dark else "black")
    fig.tight_layout()
    return fig


def save_digit_grid(path: Path, n: int = 20) -> None:
    digits = load_digits()
    fig = digit_grid(digits.images[:n], [str(t) for t in digits.target[:n]])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)


def main() -> None:
    digits = load_digits()
    print(f"Samples: {digits.data.shape[0]}  features: {digits.data.shape[1]}  "
          f"image shape: {digits.images.shape[1:]}  pixel range: {digits.data.min():.0f}-{digits.data.max():.0f}")
    print("Each feature is one pixel's ink intensity (0 = blank, 16 = full); label = the digit 0-9.")

    s = load_splits()
    for name, y in [("train", s.y_train), ("val", s.y_val), ("test", s.y_test)]:
        print(f"{name:5s} n={len(y):4d}  per class: {np.bincount(y, minlength=10).tolist()}")

    out = Path("results/sample_digits.png")
    save_digit_grid(out)
    print(f"Saved sample digits to {out}")


if __name__ == "__main__":
    main()
