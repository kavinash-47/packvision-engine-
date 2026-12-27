"""Timed manual inspection for Objective 4 (replaces the stopwatch).

    python tools/manual_timer.py                    # uses final_test/

Shows the photos listed in final_test/truth.csv one at a time (never the answers). The inspector looks at each
pack as they normally would and presses:
    G = good      D = damaged      Backspace = go back one photo      Esc = stop (progress is saved)
The time from showing the photo to the key press is recorded. Every answer is saved at once to
final_test/manual.csv (photo, manual_result, seconds), so it can be stopped and continued later.

Rules for a fair comparison: the inspector must NOT be the person who filled truth.csv, must not look at
truth.csv, and should inspect each pack as carefully as on a normal working day.
Needs only Python with tkinter (standard on Windows) and Pillow.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageOps, ImageTk

ROOT = Path(__file__).resolve().parents[1]


def photo_list(folder: Path) -> list[str]:
    truth = folder / "truth.csv"
    if truth.is_file():
        with open(truth, newline="", encoding="utf-8-sig") as f:
            names = [(r.get("photo") or "").strip() for r in csv.DictReader(f)]
        names = [n for n in names if n and (folder / n).is_file()]
        if names:
            return names
    return sorted(p.name for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.name.startswith("t"))


def load_manual(path: Path) -> dict[str, tuple[str, str]]:
    if not path.is_file():
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {(r.get("photo") or "").strip(): ((r.get("manual_result") or "").strip(), (r.get("seconds") or "").strip())
                for r in csv.DictReader(f)}


def save_manual(path: Path, photos: list[str], answers: dict[str, tuple[str, str]]) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["photo", "manual_result", "seconds"])
        for p in photos:
            res, secs = answers.get(p, ("", ""))
            w.writerow([p, res, secs])
    tmp.replace(path)


class App:
    def __init__(self, root: tk.Tk, folder: Path):
        self.root, self.folder = root, folder
        self.photos = photo_list(folder)
        if not self.photos:
            raise SystemExit(f"No photos found in {folder}")
        self.out = folder / "manual.csv"
        self.answers = {k: v for k, v in load_manual(self.out).items() if v[0] in ("good", "damaged")}
        self.i = next((n for n, p in enumerate(self.photos) if p not in self.answers), len(self.photos))
        self.shown_at = 0.0
        root.title("PackVision - timed manual inspection")
        root.configure(bg="#101922")
        self.info = tk.Label(root, font=("Segoe UI", 13), fg="white", bg="#101922")
        self.info.pack(pady=6)
        self.canvas = tk.Label(root, bg="#101922")
        self.canvas.pack(expand=True)
        tk.Label(root, text="G = good    D = damaged    Backspace = back    Esc = stop and save",
                 font=("Segoe UI", 12), fg="#9aa8b8", bg="#101922").pack(pady=6)
        root.bind("<Key>", self.key)
        root.geometry("900x900")
        self.show()

    def show(self) -> None:
        if self.i >= len(self.photos):
            total = sum(float(s) for _, s in self.answers.values() if s)
            self.canvas.configure(image="", text=f"All {len(self.photos)} packs done.\nTotal {total:.0f} s.\nSaved to {self.out}",
                                  fg="white", font=("Segoe UI", 16))
            self.info.configure(text="Finished - you can close this window.")
            return
        p = self.photos[self.i]
        img = ImageOps.exif_transpose(Image.open(self.folder / p))
        img.thumbnail((860, 780))
        self.tkimg = ImageTk.PhotoImage(img)
        self.canvas.configure(image=self.tkimg, text="")
        self.info.configure(text=f"Pack {self.i + 1} of {len(self.photos)}   ({p})   - is this pack good or damaged?")
        self.root.update_idletasks()
        self.shown_at = time.perf_counter()

    def key(self, e: tk.Event) -> None:
        k = (e.keysym or "").lower()
        if k == "escape":
            save_manual(self.out, self.photos, self.answers)
            self.root.destroy()
            return
        if k == "backspace" and self.i > 0:
            self.i -= 1
            self.answers.pop(self.photos[self.i], None)
            save_manual(self.out, self.photos, self.answers)
            self.show()
            return
        if self.i >= len(self.photos) or k not in ("g", "d"):
            return
        secs = time.perf_counter() - self.shown_at
        self.answers[self.photos[self.i]] = ("good" if k == "g" else "damaged", f"{secs:.2f}")
        save_manual(self.out, self.photos, self.answers)
        self.i += 1
        self.show()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default=str(ROOT / "final_test"))
    args = ap.parse_args(argv)
    root = tk.Tk()
    App(root, Path(args.folder))
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
