"""Run Q1 with the five assignment images and the starter's ResNet-18 preprocessing."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import kendalltau, spearmanr
from skimage.segmentation import slic, find_boundaries
from sklearn.linear_model import Ridge
import torch
from torchvision import models, transforms

HERE = Path(__file__).resolve().parent
PREPROCESS = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
])
NORMALIZE = transforms.Normalize([.485, .456, .406], [.229, .224, .225])
SEGMENTS, MASKS, WIDTH, ALPHA = 64, 1024, .25, 1.0
NOISY, SIGMA, SEED = 64, .10, 521
EXPECTED = ("mountain_bike", "mousetrap", "paintbrush", "peacock", "piggy_bank")


def lime(model, image, pixels, target, batch_size, rng):
    """Fit a kernel-weighted local linear model on binary superpixel masks."""
    labels = slic(pixels, n_segments=SEGMENTS, compactness=10,
                  sigma=1, start_label=0, channel_axis=-1)
    count = int(labels.max()) + 1
    flat = labels.ravel()
    sizes = np.bincount(flat, minlength=count)
    means = np.stack([
        np.bincount(flat, weights=channel.ravel(), minlength=count) / sizes
        for channel in pixels.transpose(2, 0, 1)
    ])
    baseline = image.new_tensor(means[:, labels])
    masks = rng.integers(0, 2, size=(MASKS, count)).astype(bool)
    masks[0] = True
    masks[-1] = False
    distance = 1 - np.sqrt(masks.mean(axis=1))
    weights = np.exp(-distance**2 / (2 * WIDTH**2))
    index = torch.as_tensor(labels, device=image.device)
    scores = []
    with torch.inference_mode():
        for start in range(0, MASKS, batch_size):
            keep = torch.as_tensor(masks[start:start + batch_size],
                                   device=image.device)[:, index]
            batch = torch.where(keep[:, None], image, baseline)
            scores.extend(model(NORMALIZE(batch)).softmax(dim=1)[:, target].cpu().tolist())
    fit = Ridge(alpha=ALPHA).fit(masks, scores, sample_weight=weights)
    return labels, fit.coef_


def gradient(model, batch, target):
    """Differentiate the predicted class logit with respect to RGB pixels."""
    batch = batch.detach().requires_grad_()
    score = model(NORMALIZE(batch))[:, target].sum()
    return torch.autograd.grad(score, batch)[0]


def smoothgrad(model, image, target, batch_size, rng):
    """Average signed RGB gradients before taking the pixelwise channel norm."""
    noise = rng.normal(0, SIGMA, size=(NOISY, *image.shape)).astype(np.float32)
    total = torch.zeros_like(image)
    for chunk in range(0, NOISY, batch_size):
        perturbation = image.new_tensor(noise[chunk:chunk + batch_size])
        batch = (image + perturbation).clamp(0, 1)
        total += gradient(model, batch, target).sum(dim=0)
    return (total / NOISY).norm(dim=0).cpu().numpy()


def save_visuals(out, name, pixels, labels, coefficients, smooth, plain):
    original = Image.fromarray(np.round(pixels * 255).astype(np.uint8))
    original.save(out / f"{name}-input.png")
    signed = coefficients[labels]
    amount = .8 * np.abs(signed) / max(np.abs(signed).max(), 1e-12)
    green, red = np.array([.12, .84, .38]), np.array([.95, .23, .19])
    colors = np.where(signed[..., None] >= 0, green, red)
    overlay = pixels * (1 - amount[..., None]) + colors * amount[..., None]
    overlay[find_boundaries(labels, mode="inner")] *= .73
    Image.fromarray(np.round(overlay * 255).astype(np.uint8)).save(out / f"{name}-lime.png")
    for method, saliency in (("smoothgrad", smooth), ("gradient", plain)):
        if saliency is not None:
            scale = max(np.quantile(saliency, .99), 1e-12)
            gray = np.round(255 * np.clip(saliency / scale, 0, 1)).astype(np.uint8)
            Image.fromarray(gray).save(out / f"{name}-{method}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=HERE / "imagenet_samples")
    parser.add_argument("--output", type=Path, default=HERE / "q1_results")
    parser.add_argument("--weights", type=Path, help="Optional local official ResNet-18 checkpoint")
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    paths = {p.stem.lower(): p for p in args.images.rglob("*")
             if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
             and p.stem.lower() in EXPECTED}
    if missing := set(EXPECTED) - paths.keys():
        parser.error(f"Missing assignment images in {args.images}: {', '.join(sorted(missing))}")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=None if args.weights else weights)
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model = model.to(device).eval().requires_grad_(False)
    classes = json.loads((HERE / "imagenet_class_index.json").read_text())
    results = []
    for i, name in enumerate(EXPECTED):
        with Image.open(paths[name]) as source:
            image = PREPROCESS(source.convert("RGB")).to(device)
        pixels = image.permute(1, 2, 0).cpu().numpy()
        with torch.inference_mode():
            probabilities = model(NORMALIZE(image[None]))[0].softmax(dim=0)
            target = int(probabilities.argmax())
        labels, coefficients = lime(model, image, pixels, target, args.batch_size,
                                    np.random.default_rng([SEED, i, 0]))
        smooth = smoothgrad(model, image, target, args.batch_size,
                            np.random.default_rng([SEED, i, 1]))
        plain = (gradient(model, image[None], target)[0].norm(dim=0).cpu().numpy()
                 if name == "peacock" else None)
        regional_smooth = np.bincount(labels.ravel(), weights=smooth.ravel(),
                                      minlength=len(coefficients))
        importance = np.abs(coefficients)
        save_visuals(args.output, name, pixels, labels, coefficients, smooth, plain)
        synset, predicted = classes[str(target)]
        row = dict(image=name, prediction=predicted, synset=synset,
                   probability=float(probabilities[target]), superpixels=len(coefficients),
                   kendall_tau=float(kendalltau(importance, regional_smooth).statistic),
                   spearman_rho=float(spearmanr(importance, regional_smooth).statistic))
        results.append(row)
        print(row, flush=True)
    (args.output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
