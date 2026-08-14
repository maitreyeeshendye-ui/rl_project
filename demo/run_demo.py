"""
Live presentation driver for the self-healing UI test demo (multi-UI).

Opens demo/index.html in a REAL (headed) Chromium window and walks through the story on a
chosen app UI, rendering every step into the page's own dashboard:

  1. Run the traditional test on the ORIGINAL ui   -> PASS
  2. "Developer changes the UI"                     -> visible on screen
  3. Run the traditional test again                 -> FAIL (locator broke)
  4. Run the self-healing agent                     -> RECOVERS

Available UIs: login, checkout, admin, signup  (one per teammate, if you like).

Usage:
  python demo/run_demo.py                      # login, auto-paced
  python demo/run_demo.py --ui checkout        # pick the app
  python demo/run_demo.py --ui admin --manual  # press Enter to advance each beat
  python demo/run_demo.py --ui signup --pace 3 # slower auto-play
  python demo/run_demo.py --all                # walk through every UI in turn

Note: if `python` opens the Microsoft Store, call the real interpreter by full path
(see the main README).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEMO_HTML = Path(__file__).resolve().parent / "index.html"
UIS = ["login", "checkout", "admin", "signup"]


def _pause(page, manual: bool, pace: float, prompt: str):
    if manual:
        input(f"  next -> {prompt} (press Enter) ")
    else:
        page.wait_for_timeout(int(pace * 1000))


def _walk_ui(page, key: str, manual: bool, pace: float):
    page.evaluate("(k) => window.__demo.loadUI(k)", key)
    page.wait_for_timeout(400)

    # Beat 1: traditional test on ORIGINAL ui -> PASS
    _pause(page, manual, pace, f"[{key}] run traditional test (original UI)")
    page.evaluate("() => window.__demo.runStatic()")
    page.wait_for_timeout(500)

    # Beat 2: developer breaks the UI (visible mutation)
    _pause(page, manual, pace, f"[{key}] developer changes the UI")
    page.evaluate("() => window.__demo.breakUI()")
    page.wait_for_timeout(500)

    # Beat 3: traditional test again -> FAIL
    _pause(page, manual, pace, f"[{key}] run traditional test on the changed UI")
    page.evaluate("() => window.__demo.runStatic()")
    page.wait_for_timeout(500)

    # Beat 4: self-healing agent -> RECOVERS
    _pause(page, manual, pace, f"[{key}] run the self-healing agent")
    page.evaluate("() => window.__demo.runHealing()")
    page.wait_for_timeout(600)
    page.evaluate(
        "() => window.__demo.log('Result: traditional broke, self-healing recovered.', 'l-ok')"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ui", choices=UIS, default="login", help="which app UI to demo")
    parser.add_argument("--all", action="store_true", help="walk through every UI in turn")
    parser.add_argument("--manual", action="store_true",
                        help="advance each beat with Enter instead of timed auto-play")
    parser.add_argument("--pace", type=float, default=2.2,
                        help="seconds between beats in auto-play mode")
    args = parser.parse_args()

    if not DEMO_HTML.exists():
        print(f"demo page not found: {DEMO_HTML}", file=sys.stderr)
        sys.exit(1)

    from playwright.sync_api import sync_playwright

    url = DEMO_HTML.as_uri()
    keys = UIS if args.all else [args.ui]
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False, args=["--start-maximized"])
        page = browser.new_context(no_viewport=True).new_page()
        page.goto(url)
        page.wait_for_timeout(600)

        for key in keys:
            _walk_ui(page, key, args.manual, args.pace)
            if len(keys) > 1:
                _pause(page, args.manual, args.pace, "next app")

        print("\nDemo finished. The browser stays open — close it, or press Enter here to exit.")
        try:
            input()
        except EOFError:
            pass
        browser.close()


if __name__ == "__main__":
    main()
