"""Typeset the one-page report after running imagenet_explain.py."""
import argparse
from html import escape
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

HERE = Path(__file__).resolve().parent
INK = "#162237"
MUTED = "#475871"
ACCENT = "#20567C"


def paragraph(pdf, text, x, top, width, size=9, leading=12):
    style = ParagraphStyle("body", fontName="Helvetica", fontSize=size,
                           leading=leading, textColor=colors.HexColor(INK))
    block = Paragraph(text, style)
    _, height = block.wrap(width, 792)
    block.drawOn(pdf, x, top - height)
    return top - height


def label(pdf, text, x, y, size=9, color=MUTED):
    pdf.setFillColor(colors.HexColor(color))
    pdf.setFont("Helvetica-Bold", size)
    pdf.drawString(x, y, text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "q1_results")
    parser.add_argument("--output", type=Path, default=HERE / "q1_report.pdf")
    args = parser.parse_args()
    rows = json.loads((args.results / "results.json").read_text(encoding="utf-8"))

    pdf = canvas.Canvas(str(args.output), pagesize=(612, 792))
    pdf.setTitle("HW5 Problem 1 | Explaining ResNet-18")
    label(pdf, "HW5  /  PROBLEM 1", 28, 754, color=ACCENT)
    label(pdf, "Explaining ResNet-18 predictions", 28, 725, 23, INK)
    paragraph(pdf,
              "<b>(a) LIME.</b> SLIC target 64 (compactness 10, blur 1 px). Draw 1,024 binary masks "
              "with independent Bernoulli(0.5) entries, including forced all-on and all-off endpoints. "
              "Masked regions take their own mean RGB. Fit weighted ridge (alpha = 1, with intercept) "
              "to the top-class probability. The kernel is exp[-d^2 / (2 * 0.25^2)], "
              "where d is cosine distance from the all-on mask.", 28, 705, 556)
    paragraph(pdf,
              "<b>(b) SmoothGrad.</b> Average 64 signed RGB gradients of the top-class logit "
              "with Gaussian noise (sigma = 0.10 on [0, 1] RGB, clipped to the valid range), "
              "then take the channel L2 norm. LIME green supports the predicted class and red opposes it. "
              "Brighter pixels indicate higher sensitivity (99th-percentile scaling). On the peacock, both gradient maps highlight central quills and the lower body, with less fine speckle after smoothing.",
              28, 653, 556)
    columns = [(28, "Input"), (107, "(a) LIME"), (186, "(b) SmoothGrad"), (265, "Plain gradient"),
               (345, "(c)(i) Prediction and visual interpretation"), (526, "Tau-b"), (560, "Rho")]
    for x, title in columns:
        label(pdf, title, x, 598, 8, ACCENT)
    for index, row in enumerate(rows):
        name = row["image"]
        top = 588 - 87 * index
        pdf.setStrokeColor(colors.HexColor("#D6DFEA"))
        pdf.line(28, top + 3, 584, top + 3)
        for x, method in zip((28, 107, 186, 265), ("input", "lime", "smoothgrad", "gradient")):
            path = args.results / f"{name}-{method}.png"
            if method != "gradient" or name == "peacock":
                pdf.drawImage(str(path), x, top - 75, 75, 75)
        title = name.replace("_", " ").capitalize()
        prediction = row["prediction"].replace("_", " ")
        label(pdf, title, 345, top - 8, 8.8, INK)
        paragraph(pdf, f"{escape(prediction)} ({row['probability']:.1%}) / "
                  f"{row['superpixels']} regions<br/>{escape(NOTES[name])}", 345, top - 13,
                  174, size=8.1, leading=10)
        for x, key in ((526, "kendall_tau"), (560, "spearman_rho")):
            label(pdf, f"{row[key]:.2f}", x, top - 10, 8, INK)
    label(pdf, "(c) Analysis", 28, 147, 9, ACCENT)
    paragraph(pdf, COMPARISON, 28, 137, 556)
    label(pdf, "Ribeiro et al. (2016)  |  Smilkov et al. (2017)  |  torchvision ImageNet-1K V1",
          28, 28, 8)
    pdf.save()


NOTES = {
    "mountain_bike": "Correct. The frame and wheels are the clearest human cues. LIME supports the frame and rider, while SmoothGrad also traces the fork and frame edges.",
    "paintbrush": "Incorrect. The bristles and ferrule identify the brush. LIME supports the grid-lined background and opposes the ferrule and handle, consistent with a ruler-like cue. SmoothGrad also responds along the brush and nearby lines.",
    "peacock": "Correct. The open feather fan is the human cue. LIME supports the plume fan, while SmoothGrad concentrates on central quills and the lower body.",
    "piggy_bank": "Incorrect. A human can use the rounded pig shape and feet. LIME supports parts of the patterned surface and opposes the lettering. SmoothGrad responds to painted motifs and edges, consistent with a decorative fabric-like cue.",
    "mousetrap": "Incorrect. A human can use the wire spring and wooden base. The maps emphasize the hands and the contact area around the mechanism, suggesting ambiguous local cues for this low-confidence prediction.",
}
COMPARISON = (
    "<b>(c)(ii) Rank correlations.</b> Rank the same SLIC regions by absolute LIME coefficient and the sum "
    "of SmoothGrad pixel norms. Kendall's tau-b (0.20-0.39) and Spearman's rho (0.29-0.53) are positive for all five inputs. <b>(c)(iii) Agreement.</b> The rankings agree only partially. "
    "Summing sensitivity can favor larger regions. LIME measures the effects of replacing whole "
    "regions on class probability, while SmoothGrad measures local sensitivity of a logit."
)


if __name__ == "__main__":
    main()







