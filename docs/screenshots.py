"""Take the pictures of the page that the README shows.

    fedspeak-bench site site
    python docs/screenshots.py site/index.html

writes docs/page-light.png and docs/page-dark.png: the top of the page in
Chromium, 1280 by 1250 CSS pixels at two device pixels each, once in the
light and once in the dark colour scheme. Nothing is drawn or retouched:
the pictures are the page as the browser shows it.

Needs Playwright, which fedspeak-bench itself does not use:

    pip install playwright
    playwright install chromium
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

DOCS = Path(__file__).resolve().parent
WIDTH, HEIGHT, SCALE = 1280, 1250, 2


def main(arguments: list[str]) -> int:
    if len(arguments) != 1:
        sys.stderr.write("usage: python docs/screenshots.py PAGE.html\n")
        return 2
    address = Path(arguments[0]).resolve().as_uri()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        for scheme in ("light", "dark"):
            page = browser.new_page(
                viewport={"width": WIDTH, "height": HEIGHT},
                device_scale_factor=SCALE,
                color_scheme=scheme,
            )
            page.goto(address)
            picture = DOCS / f"page-{scheme}.png"
            page.screenshot(path=picture)
            page.close()
            print(f"wrote {picture}")
        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
