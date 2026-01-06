import math

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns

def _init_active_learning_plot():
    plt.ion()

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(8, 5))

    line, = ax.plot(
        [], [],
        lw=2.8,
        color="#1f77b4",
        solid_capstyle="round"
    )

    ax.set_xlabel("Labeled Samples", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Active Learning — Score vs Labeled Samples", fontsize=13)

    ax.grid(True, linestyle="--", linewidth=0.8, alpha=0.45)

    plt.tight_layout()

    return fig, ax, line

def _update_active_learning_plot(fig, ax, line, sizes, accuracies):
    line.set_data(sizes, accuracies)
    ax.relim()
    ax.autoscale_view()

    if np.max(accuracies) > 80:
        ax.set_ylim(80, 100)

    fig.canvas.draw()
    fig.canvas.flush_events()
    plt.pause(0.001)

def _finalize_plot():
    plt.ioff()
    plt.show()

def plot(scores, accuracies):
    plt.ion()

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(8, 5))

    line, = ax.plot(
        scores,
        accuracies,
        lw=2.8,
        color="#1f77b4",
        solid_capstyle="round"
    )

    ax.grid(True, linestyle="--", linewidth=0.8, alpha=0.45)

    ax.relim()
    ax.autoscale_view()

    plt.tight_layout()

    return fig, ax, line

def show_pseudo_batch(x, y):
    """
    x: (B, 1, H, W) tensor
    y: (B,) tensor of labels
    """
    print("detaching!")
    x = x.detach().cpu()
    y = y.detach().cpu()

    B = x.size(0)

    n_cols = min(8, B)
    n_rows = math.ceil(B / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2*n_cols, 2*n_rows))
    axes = axes.flatten() if B > 1 else [axes]

    print("drawing graph!")

    for i in range(n_rows * n_cols):
        ax = axes[i]

        if i < B:
            img = x[i]
            label = y[i].item()

            # (1,28,28) -> (28,28) MNIST image
            img_to_show = img.squeeze(0)
            ax.imshow(img_to_show, cmap="gray")

            title = f"pseudo-label: {label}"
            ax.set_title(title, fontsize=8)
        else:
            ax.axis("off")

        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.show()

