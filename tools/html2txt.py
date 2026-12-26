"""Extract visible text from an HTML file, one block per line. Usage: python -I html2txt.py in.html out.txt"""
import sys, html.parser

SKIP = {"script", "style", "noscript", "svg", "head"}
BLOCK = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "tr", "br", "pre", "td", "th", "section", "article", "figcaption", "blockquote"}

class P(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True); self.out = []; self.skip = 0
    def handle_starttag(self, t, a):
        if t in SKIP: self.skip += 1
        if t in BLOCK: self.out.append("\n")
    def handle_endtag(self, t):
        if t in SKIP and self.skip: self.skip -= 1
        if t in BLOCK: self.out.append("\n")
    def handle_data(self, d):
        if not self.skip: self.out.append(d)

p = P(); p.feed(open(sys.argv[1], encoding="utf-8", errors="replace").read())
lines = [" ".join(l.split()) for l in "".join(p.out).splitlines()]
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(l for l in lines if l) + "\n")
