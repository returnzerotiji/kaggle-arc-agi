"""List Kaggle notebook links (href + visible text) from a rendered Code-tab HTML dump.

Usage: python -I extract_notebook_links.py <file.html>
"""
import re
import sys
from html.parser import HTMLParser


class LinkCollector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.current_href = None
        self.current_text = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            attributes = dict(attrs)
            href = attributes.get("href") or ""
            if re.match(r"^(https://www\.kaggle\.com)?/code/[^/]+/[^/?#]+", href):
                self.current_href = href
                self.current_text = []

    def handle_data(self, data):
        if self.current_href is not None:
            text = data.strip()
            if text:
                self.current_text.append(text)

    def handle_endtag(self, tag):
        if tag == "a" and self.current_href is not None:
            self.links.append((self.current_href, " | ".join(self.current_text)))
            self.current_href = None


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with open(sys.argv[1], encoding="utf-8", errors="replace") as handle:
        html = handle.read()
    collector = LinkCollector()
    collector.feed(html)
    seen = set()
    for href, text in collector.links:
        key = (href, text)
        if key in seen:
            continue
        seen.add(key)
        print(f"{href}    ::    {text[:160]}")


if __name__ == "__main__":
    main()
