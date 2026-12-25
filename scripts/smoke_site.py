"""Load every page of a built site in headless Chromium; fail on any error.

    uv run --with playwright python scripts/smoke_site.py site

Checks, per page: no uncaught JavaScript error, no console error, and the
page's main content rendered (a CSS selector that must match, with a minimum
count), and no page wider than the screen. Desktop and phone widths. The
deploy job runs this before publishing.

SMOKE_CHROMIUM=/path/to/chrome uses an installed Chromium instead of
Playwright's (skips `playwright install`).
"""

from __future__ import annotations

import functools
import http.server
import json
import os
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright


def serve(root: Path) -> tuple[http.server.ThreadingHTTPServer, str]:
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass
    handler = functools.partial(Quiet, directory=str(root))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}/"


def site_checks(root: Path, prefix: str = "") -> list[tuple[str, str, int]]:
    """(route, selector, minimum matches) for one site: the men's at the root, the women's under w/."""
    data = json.loads((root / "data.json").read_text())
    women = data.get("league") == "women"
    top = [t["id"] for t in data["teams"][:2]]
    checks = [
        ("#/", "main table tbody tr", 50),
        ("#/", "main svg circle", 300),
        ("#/", "#league a.on", 1),                 # the Men / Women switch
        ("#/games", "main .game", 1),
        (f"#/team/{top[0]}", "main table.profile tbody tr", 10),
        (f"#/team/{top[0]}", "main svg path.line", 1),
        (f"#/matchup/{top[0]}/{top[1]}", "main table.battles tbody tr", 5),
        (f"#/matchup/{top[0]}/{top[1]}", "main .proj-head", 1),
    ]
    if not women:                                 # the women's site has no player box scores yet
        checks += [
            ("#/availability", "main table tbody tr", 1),
            (f"#/matchup/{top[0]}/{top[1]}", "main .grid2 ul.players li", 6),   # three per team at least
            (f"#/team/{top[0]}", "main ul.players li", 3),
        ]
    t0, t1 = (json.loads((root / "teams" / f"{t}.json").read_text()) for t in top)
    if t0.get("style"):                         # ESPN play-by-play may still be catching up
        checks.append((f"#/team/{top[0]}", "main table.profile", 2))
        if t1.get("style"):
            checks.append((f"#/matchup/{top[0]}/{top[1]}", "main section .scroll table tbody tr", 12))
    bracket = json.loads((root / "bracket.json").read_text())
    checks.append(("#/bracket", "main table tbody tr", 64) if bracket else ("#/bracket", "main h1", 1))
    # AP poll projection and model report: full tables when their data was built, else the empty-state page.
    checks.append(("#/polls", "main table.polls tbody tr", 25) if (root / "polls.json").exists() else ("#/polls", "main h1", 1))
    checks.append(("#/model", "main .stat-tiles .tile", 3) if (root / "model.json").exists() else ("#/model", "main h1", 1))
    if not women:                                 # Kalshi prices cover the men's markets only
        fu = root / "futures.json"
        priced = fu.exists() and json.loads(fu.read_text())["markets"]
        checks.append(("#/futures", "main table.futures tbody tr", 5) if priced else ("#/futures", "main h1", 1))
    if (root / "recaps.json").exists():
        rid = json.loads((root / "recaps.json").read_text())[0]["id"]
        checks += [("#/games", "main .seg a[href='#/recaps']", 1),             # the way in from Games
                   ("#/recaps", "main .days button", 2), ("#/recaps", "main .recap-row, main .muted", 1), (f"#/recap/{rid}", "main svg .shot", 40),
                   (f"#/recap/{rid}", "main svg path.mline", 1), (f"#/recap/{rid}", "main ul.take li", 4),
                   (f"#/recap/{rid}", "main table.boxscore tbody tr", 10),
                   (f"#/recap/{rid}", "main .story p", 4)]
    return [(prefix + route, sel, n) for route, sel, n in checks]


def main(root: str) -> int:
    root = Path(root)
    checks = site_checks(root)
    if (root / "w" / "data.json").exists():
        checks += site_checks(root / "w", "w/")
    httpd, base = serve(root)
    failures = []
    with sync_playwright() as p:
        # SMOKE_CHROMIUM: path to an already-installed Chromium, instead of Playwright's own.
        browser = p.chromium.launch(executable_path=os.environ.get("SMOKE_CHROMIUM") or None)
        for width in (1280, 375):
            page = browser.new_page(viewport={"width": width, "height": 900})
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
            page.on("console", lambda m: m.type == "error" and errors.append(f"console: {m.text}"))
            for route, sel, n in checks:
                page.goto(base + route)
                page.wait_for_load_state("networkidle")
                try:
                    page.wait_for_function(f"document.querySelectorAll({json.dumps(sel)}).length >= {n}",
                                           timeout=5000)
                except Exception:
                    got = page.locator(sel).count()
                    failures.append(f"[{width}px] {route}: expected {n}+ of '{sel}', found {got}")
                overflow = page.evaluate("document.documentElement.scrollWidth - innerWidth")
                if overflow > 1:
                    failures.append(f"[{width}px] {route}: page is {overflow}px wider than the screen")
            failures += [f"[{width}px] {e}" for e in errors]
            page.close()
        browser.close()
    httpd.shutdown()
    for f in failures:
        print("FAIL", f)
    print(f"smoke test: {len(checks) * 2} page checks, {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "site"))
