"""Run the original toy cells and an MNIST classification extension."""
import gzip
import json
from pathlib import Path
import sys
import types

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def toy():
    cells = json.loads((ROOT / "toy_models.ipynb").read_text(encoding="utf-8"))["cells"]
    module = types.ModuleType("official_toy")
    sys.modules[module.__name__] = module
    env = vars(module)
    for i in (2, 3, 4, 5):
        source = "".join(cells[i]["source"])
        source = source.replace("from tqdm.notebook import trange", "from tqdm import trange")
        lines = [line for line in source.splitlines()
                 if not line.startswith(("import pandas", "import plotly", "from plotly"))]
        exec("\n".join(lines), env)
    plt.show = lambda: None
    summaries = {}
    for cell, name, options in (
        (7, "intro", {"print_freq": 1000}),
        (11, "sparsity", {"n_batch": 192, "steps": 3000, "print_freq": 500}),
        (16, "geometry", {"n_batch": 192, "steps": 3000, "print_freq": 500}),
    ):
        exec("".join(cells[cell]["source"]), env)
        model = env["model"]
        env["optimize"](model, **options)
        with torch.no_grad():
            w = model.W.detach().cpu()
            norm = w.norm(dim=-1)
            freq = model.feature_probability.flatten().cpu()
            batches = model.generate_batch(4096)
            mse = ((model(batches) - batches)**2).mean(dim=(0, 2)).cpu()
        counts = (norm > .5).sum(1)
        summaries[name] = dict(density=freq.tolist(), count=counts.tolist(), mse=mse.tolist())
        if cell == 7:
            exec("".join(cells[9]["source"]), env)
            fig = plt.gcf()
            for ax, p, n in zip(fig.axes, freq, counts):
                ax.set_title(f"p={p:.2f}, {n}/5 active", fontsize=10)
            fig.savefig(OUT / "toy_intro.png", dpi=150, bbox_inches="tight")
        elif cell == 11:
            fig, ax = plt.subplots(figsize=(8, 3))
            im = ax.imshow(norm.square().T, aspect="auto", cmap="viridis", origin="lower")
            ax.set(xticks=[0, 5, 10, 15, 19],
                   xticklabels=[f"{freq[i]:.2f}" for i in [0, 5, 10, 15, 19]],
                   xlabel="Feature density", ylabel="Feature index",
                   title="100 features in 20 dimensions")
            fig.colorbar(im, label="Squared feature norm")
            fig.tight_layout()
            fig.savefig(OUT / "toy_sparsity.png", dpi=150)
        else:
            exec("".join(cells[19]["source"]), env)
            fraction = env["compute_dimensionality"](w)
            fig, axes = plt.subplots(1, 2, figsize=(8, 3))
            axes[0].plot(freq, counts, "o-")
            axes[0].axhline(20, color="gray", linestyle="--")
            axes[0].set(xlabel="Feature density", ylabel="Number with norm > 0.5")
            for idx in [0, 10, 19]:
                good = fraction[idx][norm[idx] > .5]
                axes[1].hist(good, bins=np.linspace(0, 1.001, 26), histtype="step",
                             label=f"p={freq[idx]:.2f}")
            axes[1].set(xlabel="Feature dimensionality fraction", ylabel="Count")
            axes[1].legend()
            fig.tight_layout()
            fig.savefig(OUT / "toy_geometry.png", dpi=150)
        plt.close("all")
        (OUT / "toy.json").write_text(json.dumps(summaries, indent=2))


def read_mnist(prefix):
    root = ROOT / "data" / "MNIST" / "raw"
    with gzip.open(root / f"{prefix}-images-idx3-ubyte.gz") as stream:
        images = np.frombuffer(stream.read(), dtype=np.uint8, offset=16).copy()
    with gzip.open(root / f"{prefix}-labels-idx1-ubyte.gz") as stream:
        labels = np.frombuffer(stream.read(), dtype=np.uint8, offset=8).copy()
    return torch.from_numpy(images).reshape(-1, 784) / 255., torch.from_numpy(labels).long()


def mnist():
    x, y = read_mnist("train")
    test, labels = read_mnist("t10k")
    scores = []
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, width in zip(axes, (6, 16)):
        torch.manual_seed(521)
        encoder = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64),
                                nn.ReLU(), nn.Linear(64, width))
        head = nn.Linear(width, 10)
        optimizer = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=.001)
        for _ in range(10):
            for indices in torch.randperm(len(x)).split(256):
                loss = F.cross_entropy(head(encoder(x[indices])), y[indices])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            h = encoder(test)
            logits = head(h)
            accuracy = (logits.argmax(1) == labels).float().mean()
            # Fold the softmax's common-logit invariance out of the readout.
            weights = head.weight - head.weight.mean(0)
            directions = F.normalize(weights, dim=1)
            gram = directions @ directions.T
            drops = []
            per_class = []
            for digit, direction in enumerate(directions):
                select = labels == digit
                base = (logits[select].argmax(1) == digit).float().mean()
                altered = h - (h @ direction)[:, None] * direction
                projected = (head(altered)[select].argmax(1) == digit).float().mean()
                per_class.append(float(base))
                drops.append(float(base - projected))
            scores.append(dict(width=width, accuracy=float(accuracy),
                               rank=int(torch.linalg.matrix_rank(weights)),
                               offdiag_cos_mean=float(gram[~torch.eye(10, dtype=bool)].abs().mean()),
                               class_accuracy=per_class, class_ablation_drop=drops))
        im = ax.imshow(gram, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set(title=f"Width {width} | test accuracy {accuracy:.1%}", xlabel="Digit", ylabel="Digit",
               xticks=range(10), yticks=range(10))
        print(scores[-1], flush=True)
    fig.colorbar(im, ax=axes, label="Centered class-direction cosine", shrink=.75)
    fig.savefig(OUT / "mnist.png", bbox_inches="tight", dpi=160)
    (OUT / "mnist.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(521)
    (mnist if len(sys.argv) > 1 and sys.argv[1] == "mnist" else toy)()
