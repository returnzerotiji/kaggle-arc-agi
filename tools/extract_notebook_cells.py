"""Extract code cells and outputs from a Kaggle __results__.html (classic nbconvert).

Usage: python -I extract_notebook_cells.py <results.html> <out_code.py> <out_outputs.txt>
"""
import html
import sys
from html.parser import HTMLParser


class CellExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.mode = None          # "code" or "output" while inside such a div
        self.div_depth = 0        # nesting depth of divs inside the current area
        self.buffer = []
        self.cells = []           # list of (kind, text)

    def handle_starttag(self, tag, attrs):
        classes = dict(attrs).get("class") or ""
        if tag == "div":
            if self.mode is None and "input_area" in classes.split():
                self.mode = "code"
                self.div_depth = 1
                self.buffer = []
                return
            if self.mode is None and "output_area" in classes.split():
                self.mode = "output"
                self.div_depth = 1
                self.buffer = []
                return
            if self.mode is not None:
                self.div_depth += 1
        if tag == "br" and self.mode is not None:
            self.buffer.append("\n")

    def handle_endtag(self, tag):
        if tag == "div" and self.mode is not None:
            self.div_depth -= 1
            if self.div_depth == 0:
                self.cells.append((self.mode, "".join(self.buffer)))
                self.mode = None

    def handle_data(self, data):
        if self.mode is not None:
            self.buffer.append(data)


def main():
    source_path, code_path, output_path = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(source_path, encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    extractor = CellExtractor()
    extractor.feed(text)
    code_number = 0
    with open(code_path, "w", encoding="utf-8") as code_file, \
            open(output_path, "w", encoding="utf-8") as output_file:
        for kind, content in extractor.cells:
            if kind == "code":
                code_number += 1
                code_file.write(f"\n# ======================= CELL {code_number} =======================\n")
                code_file.write(html.unescape(content).strip("\n") + "\n")
            else:
                output_file.write(f"\n# ------- output after code cell {code_number} -------\n")
                output_file.write(html.unescape(content).strip("\n") + "\n")
    print(f"{code_number} code cells -> {code_path}")


if __name__ == "__main__":
    main()
