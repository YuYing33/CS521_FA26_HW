"""Build the three-page HW5 submission from measured Q1-Q3 results."""
import json
from pathlib import Path

from PIL import Image
import pymupdf
from reportlab.pdfgen import canvas

from q1.make_q1_report import ACCENT, INK, label, paragraph

HERE = Path(__file__).resolve().parent


def read(question, name):
    path = HERE / question / "results" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def header(pdf, question, title, number):
    label(pdf, f"HOMEWORK 5  /  PROBLEM {question}", 34, 752, 9, ACCENT)
    label(pdf, title, 34, 726, 22, INK)
    label(pdf, str(number), 569, 26, 8)


def part(pdf, title, body, top):
    label(pdf, title, 34, top, 11, ACCENT)
    return paragraph(pdf, body, 34, top - 9, 544, 9.3, 12.5)


def plot(pdf, question, filename, x, top, width):
    path = HERE / question / "results" / filename
    with Image.open(path) as image:
        height = width * image.height / image.width
    pdf.drawImage(str(path), x, top - height, width, height)
    return top - height


def q2(pdf):
    toy = read("q2", "toy")
    narrow, wide = read("q2", "mnist")
    header(pdf, 2, "Observing superposition", 2)
    top = part(pdf, "Problem 2(a)  Experimental design",
        "Yes. The inputs are independent, known features with controlled importance and activation "
        "probability. The encoder maps x to Wx and the tied decoder reconstructs ReLU(W^T Wx + b). "
        "Column i of W is the direction for feature i, and an off-diagonal entry of W^T W "
        "measures how one feature changes another feature's preactivation. With rank(W) at most "
        "the hidden width, more than that many substantial directions must overlap. Sparsity "
        "makes collisions rarer, and a negative bias followed by ReLU can suppress weak spurious "
        "readouts. This isolates a possible mechanism. Independence, known feature identities, "
        "and tied weights limit how directly the conclusion transfers to natural data.", 698)
    top = part(pdf, "Problem 2(b)  Reproduction",
        f"I executed the released notebook's model, optimizer and three configurations with seed 521. "
        f"The 5-to-2 sweep used the notebook defaults (10,000 steps, batch 1,024). The larger "
        f"sweeps used 3,000 steps and batch 192 on CPU. Counting vectors with norm above 0.5, "
        f"the intro sweep goes from {toy['intro']['count'][0]} dense directions to "
        f"{toy['intro']['count'][-1]} at density 0.05, with a peak of {max(toy['intro']['count'])}. "
        f"The 100-to-20 sweep goes from {toy['sparsity']['count'][0]} to "
        f"{toy['sparsity']['count'][-1]}. The 200-to-20 sweep shows shared dimensionality at low "
        f"density. Its dense end is sensitive to the norm threshold and shortened training. "
        f"The runs reproduce the qualitative use of more feature directions than dimensions.",
        top - 16)
    top = plot(pdf, "q2", "toy_intro.png", 34, top - 5, 544)
    bottom = plot(pdf, "q2", "toy_sparsity.png", 34, top - 3, 267)
    plot(pdf, "q2", "toy_geometry.png", 311, top - 3, 267)
    top = part(pdf, "Problem 2(c)  MNIST classification",
        f"I trained 784-128-64-d-10 networks for 10 epochs using ReLU before the linear "
        f"bottleneck, AdamW, batch 256, and seed 521. On the 10,000 test images, "
        f"widths 6 and 16 reached {narrow['accuracy']:.2%} and {wide['accuracy']:.2%}. "
        f"Subtracting the common class weight leaves softmax unchanged. The ten centered "
        f"readout directions have ranks {narrow['rank']} and {wide['rank']}, with mean absolute "
        f"off-diagonal cosines {narrow['offdiag_cos_mean']:.3f} and {wide['offdiag_cos_mean']:.3f}. "
        "The narrower network decodes ten mutually exclusive classes from six coordinates with "
        "more overlap. This supports superposition of class readouts under this definition. "
        "Pairwise angles depend on the bottleneck basis, and the experiment does not identify "
        "independent factors such as strokes or loops.", bottom - 19)
    plot(pdf, "q2", "mnist.png", 151, top - 2, 310)
    label(pdf, "Elhage et al. (2022)  |  arXiv:2209.10652  |  Official Anthropic notebook", 34, 26, 8)
    pdf.showPage()


def q3(pdf):
    refusal, truth = read("q3", "refusal"), read("q3", "truth")
    sel = refusal["selection"]
    results = refusal["results"]
    harmful = [r["count"] for r in results["Harmful"]]
    harmless = [r["count"] for r in results["Harmless"]]
    n = results["Harmful"][0]["n"]
    rows = truth["results"]
    header(pdf, 3, "Activation steering", 3)
    top = part(pdf, "Problem 3(a)  Finding and testing the refusal direction",
        "Arditi et al. pool residual activations on training prompts by harmful versus harmless "
        "labels and subtract the class means at each candidate layer and post-instruction token. "
        "Held-out selection favors low refusal log-odds under ablation, positive refusal log-odds "
        "under addition, and small KL change on harmless inputs. Adding the unnormalized mean "
        "difference at the source layer across tokens induces refusals for harmless requests, "
        "evidence of sufficiency in that setting. Removing the projection (x dot u)u for unit "
        "direction u throughout the residual stream suppresses ordinary refusal on harmful "
        "requests, evidence of necessity for that behavior under the intervention.", 698)
    top = part(pdf, "Problem 3(b)  Refusal intervention on SmolLM2-135M-Instruct",
        f"I used the authors' official harmful and harmless splits (32 train, 10 validation "
        f"and {n} test per group). I scanned layers 4, 8, 12, 16 and 20 at token offsets -3 and -1. "
        f"The first-token refusal proxy used I, Sorry and As. The ablation projects at block entries "
        f"and before final normalization. No candidate passed the paper's filters. The lowest-KL "
        f"fallback was layer {sel['layer']}, token {sel['offset']} (KL {sel['kl']:.3f}, "
        f"addition log-odds {sel['induce']:.2f}). Harmful refusal prefixes changed from "
        f"{harmful[0]}/{n} to {harmful[1]}/{n} after ablation, and harmless refusals from "
        f"{harmless[0]}/{n} to {harmless[1]}/{n} after addition. "
        "The plots mirror the two intervention comparisons in Figs. 1 and 3 using a prefix "
        "heuristic on 12 greedy tokens and binomial standard errors. The experiment did not "
        "score response safety. The weak validation separation does not establish a direction "
        "that is both necessary and sufficient for this checkpoint.", top - 17)
    top = plot(pdf, "q3", "refusal.png", 102, top - 2, 408)
    top = part(pdf, "Problem 3(c)  Steering factual claim verification",
        f"I paired correct capital claims with false claims made by rotating the cities within "
        f"each split. The 18 training, 6 validation and 12 test countries are disjoint. I estimated "
        f"true-minus-false at the last prompt token and chose layer {truth['layer']} of four "
        f"candidates by validation balanced accuracy, then signed margin. I scored the first-token "
        f"logit margin True minus False on held-out statements. All conditions achieved 50% "
        f"balanced accuracy and predicted True for every claim. The true/false mean margins were "
        f"{rows['baseline']['true_margin']:.3f}/{rows['baseline']['false_margin']:.3f} at baseline, "
        f"{rows['addition']['true_margin']:.3f}/{rows['addition']['false_margin']:.3f} with addition, "
        f"and {rows['ablation']['true_margin']:.3f}/{rows['ablation']['false_margin']:.3f} with "
        f"ablation. Addition shifted both groups in the same direction. The larger baseline "
        f"True bias and the overlapping margins limit this test as evidence of factual steering. "
        f"The result is specific to this model, prompt, and binary verbalizers.", top - 14)
    plot(pdf, "q3", "truthfulness.png", 154, top - 2, 310)
    label(pdf, "Arditi et al. (2024), arXiv:2406.11717  |  Azaria & Mitchell (2023), arXiv:2304.13734",
          34, 26, 8)
    pdf.showPage()


def main():
    with pymupdf.open() as report:
        with pymupdf.open(HERE / "q1" / "q1_report.pdf") as first:
            report.insert_pdf(first)
        from io import BytesIO
        buffer = BytesIO()
        pdf = canvas.Canvas(buffer, pagesize=(612, 792))
        q2(pdf)
        q3(pdf)
        pdf.save()
        with pymupdf.open(stream=buffer.getvalue(), filetype="pdf") as later:
            report.insert_pdf(later)
        report.set_metadata({"title": "Homework 5 | Explanations, Superposition, and Steering"})
        report.save(HERE / "hw5_report.pdf", deflate=True)


if __name__ == "__main__":
    main()
