#!/usr/bin/env python
"""Assemble reports/final_report.md = front matter + Part I (pilot report, unchanged text) + Part II
(reports/part2_main50.md, with reports/part2_compression50.md inserted at <!-- COMP50 -->) + closing
sections (reports/final_closing.md); reports/part2_combination_cv.md (II.17), part2_compression_cv.md (II.18)
and part2_cross_dataset.md (II.19), each if present, go before Section III in that order. Then render reports/final_report.pdf.

    python reports/assemble_final.py
"""
import re
import subprocess
import sys
from pathlib import Path

R = Path(__file__).resolve().parent

FRONT = """# Classical Digital Image Processing for Analysing Facial Deepfake Artifacts
Final report - Part I: pilot study (10 FaceForensics++ target videos); Part II: main study (50 target videos) with compression study (c0 / c23 / c40)
CS7.404 Digital Image Processing
Saloni Goyal (2023115001), Nilanjana De (2023115002), Shravani K (2023115009)
8 November 2026, updated 2 December 2026 (Sections II.13-II.19) - code: github.com/Saloni-go/Dip_Project
"""


def part_one() -> str:
    pilot = (R / "pilot_report.md").read_text()
    start = pilot.index("## 2. Data and experimental design")
    end = pilot.index("## 7. Limitations")
    body = pilot[start:end]
    body = re.sub(r"^## (\d+)\. ", r"## I.\1 ", body, flags=re.M)
    body = re.sub(r"^### (\d+)\.(\d+) ", r"### I.\1.\2 ", body, flags=re.M)
    body = body.replace("(Section 2.2)", "(Section I.2.2)").replace("(Section 4.5)", "(Section I.4.5)")
    summary = pilot[pilot.index("## 1. Summary"):start]
    summary = summary.replace("## 1. Summary", "### I.1 Pilot summary (as written after the pilot)")
    return "## I. Pilot study: 10 FaceForensics++ target videos\n\n" + summary + body


def main() -> int:
    part2 = (R / "part2_main50.md").read_text()
    comp = R / "part2_compression50.md"
    extra = R / "part2_extra.md"
    part2 = part2.replace("<!-- COMP50 -->", (comp.read_text() if comp.is_file() else "") + "\n" +
                          (extra.read_text() if extra.is_file() else ""))
    # Sections II.17 (classifier experiment, beyond the original scope), II.18 (compression with the II.17
    # framework) and II.19 (cross-dataset, DFD), each only if present, in this order at the end of Part II -
    # i.e. just before Section III, which starts final_closing.md (Part II itself contains no "## III." heading)
    for name in ("part2_combination_cv.md", "part2_compression_cv.md", "part2_cross_dataset.md"):
        f = R / name
        if f.is_file():
            part2 = part2.rstrip() + "\n\n" + f.read_text()
    summary = (R / "final_summary.md").read_text()
    closing = (R / "final_closing.md").read_text()
    md = FRONT + "\n" + summary + "\n" + part_one() + "\n" + part2 + "\n" + closing
    out = R / "final_report.md"
    out.write_text(md)
    print(f"wrote {out} ({len(md.split())} words)")
    return subprocess.call([sys.executable, str(R / "build_report.py"), str(out), str(R / "final_report.pdf")])


if __name__ == "__main__":
    sys.exit(main())
