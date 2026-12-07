# CS 521 Homework 5

The combined submission is `hw5_report.pdf`. The first page is also available as `q1/q1_report.pdf`. Each experiment directory contains the figures or maps and machine-readable results used in the report.

## Running the experiments

Use Python 3.12. From the `hw5` directory, install the dependencies:

```bash
python -m pip install torch torchvision numpy scipy scikit-image scikit-learn pillow reportlab pymupdf matplotlib einops tqdm transformers
```

### Problem 1

```bash
python q1/imagenet_explain.py --weights q1/.torch/resnet18-f37072fd.pth
```

The five assigned Box samples are in `q1/imagenet_samples`. Omit `--weights` to let torchvision download the official checkpoint.

### Problem 2

```bash
python q2/run_superposition.py
python q2/run_superposition.py mnist
```

The toy script executes the model, optimizer and configurations directly from the released Anthropic notebook in `q2/toy_models.ipynb`. Plots used in the submission are freshly generated in `q2/results`. The MNIST extension reads the four original gzip files in `q2/data/MNIST/raw`, available from the torchvision MNIST mirror at `https://ossci-datasets.s3.amazonaws.com/mnist/`.

### Problem 3

```bash
python q3/run_steering.py refusal
python q3/run_steering.py truth
```

The model and tokenizer default to `q3/model`. Use `--model HuggingFaceTB/SmolLM2-135M-Instruct` to load from Hugging Face. The six official dataset split files are under `q3/data` and come from the authors' `andyrdt/refusal_direction` repository under `dataset/splits`. The refusal experiment saves counts and scores, and the truthfulness experiment saves the per-class accuracy and average logit margins.

### Combined report

From the hw5 directory, compile the current LaTeX source:

```bash
tectonic hw5_report.tex
```

Page 1 is also provided separately as the Q1 report. The LaTeX source references the experiment figures in their result directories.
