"""
Sudoku bot v5 for https://sudoku.com/extreme/  (canvas board, digits recognised from a screenshot)

Setup (once):   pip install playwright pillow numpy

Flow:
  1. A Brave window opens.
  2. You set up the puzzle, then CLICK THE FIRST EMPTY CELL and press Enter in the terminal.
  3. The bot finds the board canvas under your click, screenshots it, recognises the digits with
     built-in templates, solves the puzzle, shows you the grid, and (after you press Enter) types the answers.

    python sudoku_v5.py            # normal run
    python sudoku_v5.py --dry      # read + solve only, don't type anything
    python sudoku_v5.py --image board.png --dry   # test recognition on a saved board screenshot (no browser)
"""
import argparse
import base64
import io
import sys

import numpy as np
from PIL import Image

URL = "https://sudoku.com/extreme/"
BRAVE_PATH = "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"
VIEWPORT = {"width": 1280, "height": 900}
TYPE_DELAY_MS = 60
MIN_SCORE = 0.85          # recognition confidence below this aborts the run
CONSENT_BUTTONS = [
    "button:has-text('Accept')",
    "button:has-text('Agree')",
    "button:has-text('Got it')",
    "#onetrust-accept-btn-handler",
]

# Digit templates (1-9, 30x36 px each, side by side) built from a real board screenshot.
TEMPLATE_PNG_B64 = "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"


# ------------------------------- SOLVER --------------------------------------
def solve(grid):
    """Solve a 9x9 grid (list of 81 ints, 0 = empty). Returns solved list or None."""
    rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9
    g = grid[:]

    for i, v in enumerate(g):
        if v:
            bit = 1 << v
            r, c = divmod(i, 9)
            b = (r // 3) * 3 + c // 3
            if rows[r] & bit or cols[c] & bit or boxes[b] & bit:
                return None
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit

    def candidates(i):
        r, c = divmod(i, 9)
        return ~(rows[r] | cols[c] | boxes[(r // 3) * 3 + c // 3]) & 0x3FE

    def place(i, v):
        bit = 1 << v
        r, c = divmod(i, 9)
        rows[r] |= bit
        cols[c] |= bit
        boxes[(r // 3) * 3 + c // 3] |= bit
        g[i] = v

    def unplace(i, v):
        bit = ~(1 << v)
        r, c = divmod(i, 9)
        rows[r] &= bit
        cols[c] &= bit
        boxes[(r // 3) * 3 + c // 3] &= bit
        g[i] = 0

    def search():
        best, best_mask, best_n = -1, 0, 10
        for i in range(81):
            if g[i] == 0:
                m = candidates(i)
                n = bin(m).count("1")
                if n == 0:
                    return False
                if n < best_n:
                    best, best_mask, best_n = i, m, n
                    if n == 1:
                        break
        if best == -1:
            return True
        for v in range(1, 10):
            if best_mask & (1 << v):
                place(best, v)
                if search():
                    return True
                unplace(best, v)
        return False

    return g if search() else None


def print_grid(g):
    for r in range(9):
        if r and r % 3 == 0:
            print("------+-------+------")
        row = g[r * 9:(r + 1) * 9]
        print(" | ".join(" ".join(str(x or ".") for x in row[k:k + 3]) for k in (0, 3, 6)))


# ----------------------------- RECOGNITION -----------------------------------
H, W = 36, 30


def _darkness(img):
    g = np.array(img.convert("RGB")).astype(float).mean(axis=2)
    return np.clip((200 - g) / (200 - 73), 0, 1)       # 1 = ink, 0 = background / grid lines


def _blur(a):
    p = np.pad(a, 1)
    return sum(p[i:i + a.shape[0], j:j + a.shape[1]] for i in range(3) for j in range(3)) / 9


def _glyph(cell):
    m = cell > 0.35
    if m.sum() < 30:
        return None                                      # empty cell
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = cell[y0:y1, x0:x1]
    h, w = crop.shape
    if h > H or w > W:
        return "big"
    out = np.zeros((H, W))
    oy, ox = (H - h) // 2, (W - w) // 2
    out[oy:oy + h, ox:ox + w] = crop
    return _blur(out)


def _score(a, b):
    best = -1.0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            s = np.roll(np.roll(a, dy, 0), dx, 1)
            best = max(best, float((s * b).sum() / (np.linalg.norm(s) * np.linalg.norm(b) + 1e-9)))
    return best


def load_templates():
    sheet = np.array(Image.open(io.BytesIO(base64.b64decode(TEMPLATE_PNG_B64))).convert("L")).astype(float) / 255
    return {d: sheet[:, (d - 1) * W:d * W] for d in range(1, 10)}


def read_board_image(img, templates=None):
    """Recognise a board screenshot. Returns (grid[81], problems[list of strings])."""
    templates = templates or load_templates()
    img = img.convert("RGB")
    if img.size != (500, 500):
        img = img.resize((500, 500), Image.LANCZOS)
    dark = _darkness(img)
    S, INS = 500 / 9, 7
    grid, problems = [0] * 81, []
    for r in range(9):
        for c in range(9):
            cell = dark[int(round(r * S)) + INS:int(round((r + 1) * S)) - INS,
                        int(round(c * S)) + INS:int(round((c + 1) * S)) - INS]
            g = _glyph(cell)
            if g is None:
                continue
            if isinstance(g, str):
                problems.append(f"row {r + 1}, col {c + 1}: shape too large (notes or an overlay?)")
                continue
            sc = {d: _score(g, t) for d, t in templates.items()}
            best = max(sc, key=sc.get)
            if sc[best] < MIN_SCORE:
                problems.append(f"row {r + 1}, col {c + 1}: low confidence ({sc[best]:.2f} for '{best}')")
            grid[r * 9 + c] = best
    return grid, problems


# ------------------------------- BROWSER -------------------------------------
CLICK_JS = "window.__clicks = []; window.addEventListener('pointerdown', e => window.__clicks.push([e.clientX, e.clientY]), true);"

JS_CANVASES = """
(pt) => {
  const out = [];
  document.querySelectorAll('canvas').forEach((c, i) => {
    if (c.closest('.smart-hint_canvas, #sh-canvas')) return;      // hint overlay, not the board
    const r = c.getBoundingClientRect();
    if (r.width < 300 || r.height < 300) return;
    if (pt && (pt[0] < r.x || pt[0] > r.x + r.width || pt[1] < r.y || pt[1] > r.y + r.height)) return;
    out.push({i, x: r.x, y: r.y, w: r.width, h: r.height});
  });
  out.sort((a, b) => a.w * a.h - b.w * b.h);                       // smallest canvas under the click
  return out;
}
"""


def dismiss_popups(page):
    for sel in CONSENT_BUTTONS:
        try:
            btn = page.locator(sel).first
            if btn.is_visible(timeout=500):
                btn.click()
        except Exception:
            pass


def cell_center(cv, idx):
    r, c = divmod(idx, 9)
    return cv["x"] + (c + 0.5) * cv["w"] / 9, cv["y"] + (r + 0.5) * cv["h"] / 9


def finish(grid, problems, click, cv, dry):
    """Shared by image mode and browser mode. Returns solved grid or None."""
    print("\nPuzzle read:")
    print_grid(grid)
    if problems:
        print("\nRecognition problems:")
        for p in problems:
            print("  -", p)
        print("Not continuing. Send me board_latest.png and this output.")
        return None
    print(f"\n{sum(1 for v in grid if v)} givens recognised.")

    if click and cv:
        r = min(8, max(0, int((click[1] - cv["y"]) / cv["h"] * 9)))
        c = min(8, max(0, int((click[0] - cv["x"]) / cv["w"] * 9)))
        if grid[r * 9 + c] != 0:
            print(f"WARNING: the cell you clicked (row {r + 1}, col {c + 1}) should be empty but I read "
                  f"{grid[r * 9 + c]} there. The grid mapping may be off.")
        else:
            print(f"Check OK: your clicked cell (row {r + 1}, col {c + 1}) is empty in the grid I read.")

    solved = solve(grid)
    if solved is None:
        print("\nUnsolvable - the grid was probably misread. Not typing anything.")
        return None
    print("\nSolution:")
    print_grid(solved)
    return solved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="read and solve only")
    ap.add_argument("--image", help="recognise + solve a saved board screenshot (no browser)")
    args = ap.parse_args()

    if args.image:
        grid, problems = read_board_image(Image.open(args.image))
        finish(grid, problems, None, None, True)
        return

    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=BRAVE_PATH, headless=False)
        page = browser.new_page(viewport=VIEWPORT)
        page.add_init_script(CLICK_JS)
        page.goto(URL, wait_until="domcontentloaded")
        page.wait_for_timeout(8000)
        dismiss_popups(page)
        page.wait_for_timeout(1000)

        page.evaluate("window.__clicks = []")
        print("\nIn the browser window: make sure the Extreme puzzle is showing,")
        print("then CLICK THE FIRST EMPTY CELL, and come back here and press Enter.")
        input("Press Enter when done... ")

        clicks = page.evaluate("window.__clicks")
        click = clicks[-1] if clicks else None
        cands = page.evaluate(JS_CANVASES, click) or page.evaluate(JS_CANVASES, None)
        if not cands:
            print("No board canvas found.")
            browser.close()
            sys.exit(1)
        cv = cands[0]
        print(f"\nBoard canvas: {cv['w']:.0f}x{cv['h']:.0f} at ({cv['x']:.0f},{cv['y']:.0f})")

        png = page.screenshot(clip={"x": cv["x"], "y": cv["y"], "width": cv["w"], "height": cv["h"]})
        open("board_latest.png", "wb").write(png)
        grid, problems = read_board_image(Image.open(io.BytesIO(png)))

        solved = finish(grid, problems, click, cv, args.dry)
        if solved is None or args.dry:
            browser.close()
            sys.exit(0 if args.dry and solved else 1)

        input("\nCompare the puzzle above with the screen. Press Enter to type the answers (Ctrl+C to abort)... ")

        cv = page.evaluate(JS_CANVASES, [cv["x"] + 5, cv["y"] + 5])[0]   # refresh geometry in case of scroll
        for i in range(81):
            if grid[i] == 0:
                x, y = cell_center(cv, i)
                page.mouse.click(x, y)
                page.keyboard.press(str(solved[i]))
                page.wait_for_timeout(TYPE_DELAY_MS)

        page.wait_for_timeout(3000)
        input("Done. Press Enter to close the browser... ")
        browser.close()


if __name__ == "__main__":
    main()
