from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


PLOT_CONFIGS = [
    ("outputs/lstm_small_loss_curve.png", "LSTM Small"),
    ("outputs/lstm_medium_loss_curve.png", "LSTM Medium"),
    ("outputs/lstm_large_loss_curve.png", "LSTM Large"),
    ("outputs/transformer_small_5yan_4ju_loss_curve.png", "Transformer Small"),
    ("outputs/transformer_medium_5yan_4ju_loss_curve.png", "Transformer Medium"),
    ("outputs/transformer_large_5yan_4ju_loss_curve.png", "Transformer Large"),
]

OUTPUT_PATH = Path("outputs/combined_loss_curves.png")


def main():
    images = []
    titles = []
    for image_path, title in PLOT_CONFIGS:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Missing plot: {path}")
        images.append(Image.open(path).convert("RGB"))
        titles.append(title)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image)
        ax.set_title(title, fontsize=14)
        ax.axis("off")

    fig.suptitle("Training and Validation Loss Curves of Six Models", fontsize=20, y=0.97)
    fig.text(0.5, 0.03, "Comparison of LSTM and Transformer Models on Poetry Generation", ha="center", fontsize=13)
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=200)
    plt.close()
    print(f"Saved merged figure to: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
