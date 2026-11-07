#!/usr/bin/env python
"""Write the synthetic FF++-like test tree (see src/ffpp_dip/synthetic.py) to --out."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ffpp_dip.synthetic import face_spec, make_synthetic_ffpp  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--faces", choices=["none", "color_blob", "mtcnn"], default="none",
                    help="face videos: color_blob -> drawn faces, mtcnn -> real face (astronaut)")
    args = ap.parse_args()
    if args.faces == "none":
        written = make_synthetic_ffpp(Path(args.out))
    else:
        kind = "drawn" if args.faces == "color_blob" else "astronaut"
        written = make_synthetic_ffpp(Path(args.out), spec=face_spec(kind), extra_files={}, n_frames=30)
    print(f"wrote {len(written)} files under {args.out}")
