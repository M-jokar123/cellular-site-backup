import matplotlib.font_manager
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor as H

for label, name in [("R", "Regular"), ("B", "Bold"), ("I", "Italic")]:
    pm.registerFont(
        TTFont(
            label,
            str(
                Path(
                    matplotlib.font_manager.findfont(
                        matplotlib.font_manager.FontProperties(
                            family="Liberation Sans",
                            weight="bold" if label == "B" else "normal",
                            style="italic" if label == "I" else "normal",
                        )
                    )
                )
            ),
        )
    )
import math
from pathlib import Path

Path("generated").mkdir(exist_ok=True)
h = 183
c = Canvas("generated/Figure_1.pdf", pagesize=(232, h))
c.setTitle("Cellular site backup during a grid outage")
c.setLineCap(1)
c.setLineJoin(1)
n = "#172F47"
g = "#006C63"
b = "#215B95"
s = "#435669"
l = "#ADBFCC"
white = "#FFFFFF"


def txt(x, y, t, k=7.6, f="R", col=n, a="center"):
    c.setFillColor(H(col))
    c.setFont(f, k)
    getattr(
        c,
        {
            "left": "drawString",
            "center": "drawCentredString",
            "right": "drawRightString",
        }[a],
    )(x, h - y, t)


def line(x, y, X, Y, col=n, w=0.85):
    c.setLineWidth(w)
    c.setStrokeColor(H(col))
    c.line(x, h - y, X, h - Y)


def box(x, y, w, d, fill, edge=None, r=0):
    c.setFillColor(H(fill))
    c.setStrokeColor(H(edge or fill))
    c.setLineWidth(0.8)
    c.roundRect(x, h - y - d, w, d, r, stroke=bool(edge), fill=1)


def dot(x, y, r, col):
    c.setFillColor(H(col))
    c.circle(x, h - y, r, stroke=0, fill=1)


def head(x, y, dir, col):
    p = c.beginPath()
    p.moveTo(x, h - y)
    p.lineTo(x - 4 * dir, h - y + 2.25)
    p.lineTo(x - 4 * dir, h - y - 2.25)
    p.close()
    c.setFillColor(H(col))
    c.drawPath(p, fill=1, stroke=0)


def arrow(x, X, y, col, both=False):
    line(x, y, X, y, col, 1.3)
    head(X, y, 1, col)
    if both:
        head(x, y, -1, col)


txt(1, 8, "(a)  Power flow during a grid outage", 8.8, "B", n, "left")
# EV
for x, y, X, Y in [
    (9, 28, 14, 21),
    (14, 21, 29, 21),
    (29, 21, 35, 28),
    (22, 21, 22, 28),
]:
    line(x, y, X, Y, g, 1.15)
box(5, 28, 35, 8, "#DCF3ED", g, 2)
for x in [12, 33]:
    dot(x, 36, 3.3, g)
    dot(x, 36, 1.45, white)
txt(23, 49, "Parked or", 7.7, "B", g)
txt(23, 58, "on-call EV", 7.7, "B", g)
arrow(44, 63, 32, g)
box(64, 18, 65, 28, "#E6F6F1", g, 3)
txt(96.5, 29, "V2L interface", 8, "B", g)
txt(96.5, 39, "One EV at a time", 7.4, "R", n)
arrow(129, 158, 32, g)
line(159, 24, 159, 75, n, 2.4)
txt(159, 18, "Site bus", 7.6, "B")
for y in [32, 51, 70]:
    dot(159, y, 2.2, n)
arrow(130, 156, 70, b, True)
box(4, 64, 23, 13, "#EBF3FE", b, 1.5)
box(27, 68, 2, 5, b)
for x in (6.5, 13, 19.5):
    box(x, 66.5, 5, 8, b)
txt(35, 73, "Stationary battery", 8, "B", b, "left")
txt(110, 73, "B", 8.5, "I", b)
arrow(161, 187, 51, n)
for j in (-1, 1):
    line(209, 34, 209 + 10 * j, 60, n, 1.25)
    for r in [7, 11]:
        c.setStrokeColor(H(n))
        c.setLineWidth(1.05)
        c.arc(209 - r, h - 32 - r, 209 + r, h - 32 + r, -43 if j == 1 else 137, 86)
dot(209, 32, 2.25, n)
line(196, 60, 222, 60, n, 1.2)
for a, d in [(43, 51), (51, 60)]:
    for j in [-1, 1]:
        line(209 + j * (a - 34) * 0.38, a, 209 - j * (d - 34) * 0.38, d, n, 0.8)
txt(209, 70, "Site load", 8, "B")
txt(209, 80, "P(t)", 8, "I")
line(1, 86, 231, 86, l, 0.65)
txt(1, 99, "(b)  On-call example with no parked EV", 8.8, "B", n, "left")
for x, t, a in [
    (2, "t = 0", "left"),
    (41, "Request", "center"),
    (82, "Accepted", "center"),
    (165, "EV connected", "center"),
]:
    txt(x, 113, t, 7.3, "B", g if x == 165 else n, a)
    line(x, 117, x, 124, s, 0.7)
    dot(x, 118, 1.3, s)
for i, (x, X, t) in enumerate(
    [(2, 41, "Wait"), (41, 82, "Reply"), (82, 116, "Travel"), (116, 165, "Setup and")]
):
    box(
        x + 0.4,
        124,
        X - x - 0.8,
        21,
        ["#EDF1F5", "#E3EBF1", "#EDF1F5", "#E3EBF1", "#D7F1EB"][i],
    )
    txt((x + X) / 2, 137 if i in (0, 2) else 132.4, t, 7.35, "R", g if i == 4 else n)
    if i in (1, 3, 4):
        txt(
            (x + X) / 2,
            141,
            ["", "delay", "", "transfer", "available"][i],
            7.35,
            "R",
            g if i == 4 else n,
        )
box(2, 147, 162.6, 15, b)
box(165.4, 124, 64.6, 38, g)
txt(83, 157.5, "Battery alone supplies the site", 7.7, "B", white)
txt(197.5, 141, "EV power", 8, "B", white)
txt(197.5, 151, "available", 8, "B", white)
line(2, 170, 230, 170, s, 0.7)
head(230, 170, 1, s)
txt(2, 180, "Grid outage begins at t = 0", 7.3, "R", s, "left")
txt(230, 180, "Time (not to scale)", 7.3, "R", s, "right")
c.showPage()
c.save()
