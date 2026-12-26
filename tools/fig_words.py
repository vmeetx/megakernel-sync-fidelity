"""Dump words with coordinates from a vector PDF figure (read-only).
Usage: python -I fig_words.py <pdf> > out.tsv   Output TSV: page, x0, y0, x1, y1, word (sorted by page, y, x)."""
import sys
import fitz

doc = fitz.open(sys.argv[1])
print("page\tx0\ty0\tx1\ty1\tword")
for pno, page in enumerate(doc):
    for x0, y0, x1, y1, w, *_ in sorted(page.get_text("words"), key=lambda t: (round(t[1]), t[0])):
        print(f"{pno}\t{x0:.1f}\t{y0:.1f}\t{x1:.1f}\t{y1:.1f}\t{w}")
