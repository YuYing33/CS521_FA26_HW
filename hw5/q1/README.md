# HW5 Problem 1 — ResNet-18 explanations

`imagenet_explain.py` uses the starter's ImageNet class-index mapping and ResNet-18 preprocessing. It implements LIME and SmoothGrad directly. Place the five original named JPEGs from the assignment Box ZIP in `imagenet_samples`. The script also finds them in nested folders.

Run from this directory with Python 3.12:

```bash
python -m pip install torch torchvision numpy scipy scikit-image scikit-learn pillow reportlab
python imagenet_explain.py
python make_q1_report.py
```

The first command that runs the experiment saves the original crops, explanation maps, and rank statistics in `q1_results`. It downloads the official ImageNet ResNet-18 weights on first use. For an offline run with the local checkpoint, use `python imagenet_explain.py --weights .torch/resnet18-f37072fd.pth`. Use a smaller `--batch-size` if memory is limited.

The report script writes `q1_report.pdf` from the saved results. Its image-specific discussion describes the five assigned inputs and this experiment's settings. The original inference-only starter remains in `imagenet_resnet_infer.py`.
