"""Optional extraction from the DOE source PDF. No graphs are redistributed."""

import csv
import hashlib
from pathlib import Path
import sys
import fitz
import numpy as np

EXPECTED = "7982ec24468a776117402e4a3497c0ba56aedc1aaf14ad2e77f2001375dd3079"


def extract(file):
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == EXPECTED
    doc = fitz.open(file)
    xref, alpha, width, height, *_ = next(
        x for x in doc[23].get_images() if x[2:4] == (661, 619)
    )
    assert xref == 137 and alpha == 136
    pix = fitz.Pixmap(doc, xref)
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(height, width, 3)
    mask = np.frombuffer(fitz.Pixmap(doc, alpha).samples, dtype=np.uint8).reshape(
        height, width
    )
    rr, cc = np.where((mask > 140) & (rgb.max(axis=2) < 35))
    data = []
    for k in range(8, 20):
        center = round(132.5 + 484 * np.log10(k / 5))
        top, bottom = (192, 325) if k <= 10 else (192, 258) if k == 11 else (91, 258)
        for half in [1, 2, 3]:
            rows = rr[(abs(cc - center) <= half) & (rr >= top) & (rr <= bottom)]
            if not len(rows):
                continue
            data.append(
                [k, center, half, len(rows), rows.min(), np.median(rows), rows.max()]
            )
    return data


if __name__ == "__main__":
    with open(sys.argv[2], "w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            ["k", "col", "half_width", "pixels", "row_top", "row_median", "row_bottom"]
        )
        w.writerows(extract(sys.argv[1]))
