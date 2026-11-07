#!/usr/bin/env python
"""Render a Markdown report (restricted subset) to an A4 PDF with matplotlib only.

Supported: '# title' (first line, title page), '## ' / '### ' headings, paragraphs, '- ' bullets,
pipe tables (| a | b |, second row ---), images on their own line ![caption](relative/path.png),
'<!-- pagebreak -->'. Inline **bold** and `code` markers are stripped (plain text in the PDF).
    python reports/build_report.py reports/pilot_report.md reports/pilot_report.pdf
"""
from __future__ import annotations

import re
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

W, H = 8.27, 11.69                       # A4 inches
ML, MR, MT, MB = 0.85, 0.85, 0.8, 0.85   # margins
TW = W - ML - MR
INK, INK2, MUTED, RULE, ACCENT = "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#2a78d6"
BODY = 9.6


def clean(s: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"`(.+?)`", r"\1", s)
    s = s.replace("$", r"\$")
    return s


def wrap_chars(fontsize: float, width_in: float) -> int:
    return max(20, int(width_in * 72 / (fontsize * 0.53)))


class Doc:
    def __init__(self, path: Path, short_title: str):
        self.pdf = PdfPages(path)
        self.short = short_title
        self.page = 0
        self.fig = None
        self.y = 0.0

    def new_page(self):
        self.finish_page()
        self.page += 1
        self.fig = plt.figure(figsize=(W, H))
        self.y = H - MT
        if self.page > 1:
            self.text(ML, MB - 0.45, self.short, 7.5, MUTED)
            self.text(W - MR, MB - 0.45, str(self.page), 7.5, MUTED, ha="right")
            self.fig.add_artist(plt.Line2D([ML / W, (W - MR) / W], [(MB - 0.3) / H] * 2, color=RULE, lw=0.5))

    def finish_page(self):
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
            self.fig = None

    def text(self, x, y, s, size, color=INK, weight="normal", style="normal", ha="left", family="DejaVu Sans"):
        self.fig.text(x / W, y / H, s, fontsize=size, color=color, weight=weight, style=style, ha=ha, va="top",
                      family=family)

    def need(self, h):
        if self.fig is None or self.y - h < MB:
            self.new_page()

    def lines(self, s, size, indent=0.0, color=INK, weight="normal", style="normal", gap=1.38):
        width = TW - indent
        for para_line in textwrap.wrap(s, wrap_chars(size, width)) or [""]:
            lh = size * gap / 72
            self.need(lh)
            self.text(ML + indent, self.y, para_line, size, color, weight, style)
            self.y -= lh

    def heading(self, s, level):
        size = {2: 14, 3: 11.2}[level]
        self.need(0.9 if level == 2 else 0.6)
        self.y -= 0.18 if level == 2 else 0.1
        self.lines(clean(s), size, weight="bold", color=INK if level == 2 else INK2, gap=1.3)
        if level == 2:
            self.fig.add_artist(plt.Line2D([ML / W, (W - MR) / W], [(self.y + 0.02) / H] * 2, color=ACCENT, lw=0.8))
        self.y -= 0.08

    def paragraph(self, s):
        self.lines(clean(s), BODY)
        self.y -= 0.09

    def bullet(self, s, depth=0):
        ind = 0.18 + 0.2 * depth
        first = True
        for ln in textwrap.wrap(clean(s), wrap_chars(BODY, TW - ind - 0.05)) or [""]:
            lh = BODY * 1.38 / 72
            self.need(lh)
            if first:
                self.text(ML + ind - 0.13, self.y, "•", BODY, ACCENT)
                first = False
            self.text(ML + ind, self.y, ln, BODY)
            self.y -= lh
        self.y -= 0.03

    def table(self, rows):
        rows = [[clean(c) for c in r] for r in rows]
        ncol = max(len(r) for r in rows)
        rows = [r + [""] * (ncol - len(r)) for r in rows]
        widths = [max(len(r[j]) for r in rows) + 3 for j in range(ncol)]
        size = 8.4
        while sum(widths) * size * 0.62 / 72 > TW and size > 5.8:
            size -= 0.2
        scale = TW / max(sum(widths) * size * 0.62 / 72, 1e-6)
        colw = [w * size * 0.62 / 72 * min(scale, 1.0) for w in widths]
        lh = size * 1.55 / 72
        self.need(min(len(rows), 6) * lh + 0.1)
        for i, r in enumerate(rows):
            self.need(lh)
            x = ML
            for j, c in enumerate(r):
                self.text(x + 0.03, self.y - 0.02, c, size, INK if i else INK, "bold" if i == 0 else "normal")
                x += colw[j]
            yline = self.y - lh + 0.02
            self.fig.add_artist(plt.Line2D([ML / W, (ML + sum(colw)) / W], [yline / H] * 2,
                                           color=INK2 if i == 0 else RULE, lw=0.8 if i == 0 else 0.4))
            self.y -= lh
        self.y -= 0.14

    def image(self, path: Path, caption: str):
        if not path.is_file():
            self.paragraph(f"[missing figure: {path}]")
            return
        img = plt.imread(path)
        h_px, w_px = img.shape[:2]
        w_in = TW
        h_in = w_in * h_px / w_px
        # landscape / square figures at most 4.3 in tall; portrait figures may use the page
        max_h = H - MT - MB - 0.6 if h_px / w_px > 1.15 else 4.3
        if h_in > max_h:
            h_in, w_in = max_h, max_h * w_px / h_px
        cap_lines = textwrap.wrap(clean(caption), wrap_chars(8.4, TW))
        self.need(h_in + 0.12 + len(cap_lines) * 8.4 * 1.35 / 72)
        x0 = ML + (TW - w_in) / 2
        ax = self.fig.add_axes([x0 / W, (self.y - h_in) / H, w_in / W, h_in / H])
        ax.imshow(img, interpolation="lanczos")
        ax.axis("off")
        self.y -= h_in + 0.08
        for ln in cap_lines:
            self.text(ML, self.y, ln, 8.4, INK2, style="italic")
            self.y -= 8.4 * 1.35 / 72
        self.y -= 0.16

    def title_page(self, title, subtitle_lines):
        self.new_page()
        self.y = H - 2.6
        for ln in textwrap.wrap(title, 42):
            self.text(ML, self.y, ln, 22, INK, "bold")
            self.y -= 0.42
        self.y -= 0.15
        self.fig.add_artist(plt.Line2D([ML / W, (ML + 1.6) / W], [self.y / H] * 2, color=ACCENT, lw=2.5))
        self.y -= 0.3
        for ln in subtitle_lines:
            self.lines(clean(ln), 11, color=INK2, gap=1.5)
        self.finish_page()

    def close(self):
        self.finish_page()
        self.pdf.close()


def build(md_path: Path, pdf_path: Path):
    lines = md_path.read_text().splitlines()
    title = lines[0].lstrip("# ").strip()
    i = 1
    sub = []
    while i < len(lines) and not lines[i].startswith("## "):
        if lines[i].strip() and not lines[i].startswith("<!--"):
            sub.append(lines[i].strip())
        i += 1
    doc = Doc(pdf_path, title)
    doc.title_page(title, sub)
    para: list[str] = []
    table: list[list[str]] = []

    def flush():
        nonlocal para, table
        if para:
            doc.paragraph(" ".join(para))
            para = []
        if table:
            doc.table(table)
            table = []

    for raw in lines[i:]:
        s = raw.rstrip()
        if s.startswith("|"):
            if para:
                doc.paragraph(" ".join(para))
                para = []
            cells = [c.strip() for c in s.strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                table.append(cells)
            continue
        if table:
            doc.table(table)
            table = []
        if not s.strip():
            flush()
        elif s.strip() == "<!-- pagebreak -->":
            flush()
            doc.new_page()
        elif s.startswith("<!--"):
            continue
        elif s.startswith("### "):
            flush()
            doc.heading(s[4:], 3)
        elif s.startswith("## "):
            flush()
            doc.heading(s[3:], 2)
        elif re.match(r"^\s*- ", s):
            flush()
            depth = (len(s) - len(s.lstrip())) // 2
            doc.bullet(s.strip()[2:], depth)
        elif m := re.match(r"^!\[(.*)\]\((.+)\)$", s.strip()):
            flush()
            doc.image(md_path.parent / m.group(2), m.group(1))
        else:
            para.append(s.strip())
    flush()
    doc.close()
    print(f"wrote {pdf_path} ({doc.page} pages)")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
