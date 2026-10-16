"""Convert a rendered HTML dump into readable text lines (drops scripts/styles).

Usage: python -I html_to_text.py <file.html> [max_lines]
"""
import sys
from html.parser import HTMLParser


class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip_depth = 0
        self.lines = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "svg"):
            self.skip_depth += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg") and self.skip_depth > 0:
            self.skip_depth -= 1

    def handle_data(self, data):
        if self.skip_depth == 0:
            text = data.strip()
            if text:
                self.lines.append(text)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    path = sys.argv[1]
    max_lines = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    with open(path, encoding="utf-8", errors="replace") as handle:
        html = handle.read()
    extractor = TextExtractor()
    extractor.feed(html)
    print(f"[{len(html):,} bytes of HTML, {len(extractor.lines)} text lines]")
    for line in extractor.lines[:max_lines]:
        print(line)


if __name__ == "__main__":
    main()
