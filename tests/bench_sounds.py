import csv
import sys

from pathlib import Path


import numpy as np

import support
import audio
import naming
import timeline
from sound_names import ACCEPT, right


def main():
    folder, split = Path(sys.argv[1]), sys.argv[2]
    with open(folder / "esc50.csv", newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["category"] in ACCEPT and (folder / "audio" / r["filename"]).exists()]
    rows.sort(key=lambda r: r["category"])
    rows = [r for i, r in enumerate(rows) if (i % 3 == 0) == (split == "tune")]
    sounds = [audio.load(folder / "audio" / r["filename"]) for r in rows]
    named, engine = naming.name_all(sounds)
    first = second = 0
    for row, sound, windows in zip(rows, sounds, named):
        found = [f for f in timeline.choose(timeline.spans(windows, sound)) if f["family"] != "speech"]
        found.sort(key=lambda f: -f["sure"] * f["count"])
        top = found[0] if found else None
        names = [] if not top else [top["name"], *[n for n, v in top["names"].items() if v >= 0.75 * top["sure"]], *top.get("rivals", [])]
        first += bool(names) and right(row["category"], names[0])
        second += any(right(row["category"], n) for n in names)
        if not names or not right(row["category"], names[0]):
            print(f"  {row['category']:<18} heard as {', '.join(dict.fromkeys(names)) or 'nothing'}")
    print(f"{len(rows)} recordings, heard with {engine}")
    print(f"named right {first} of {len(rows)}, right name among the ones it lists {second} of {len(rows)}")


if __name__ == "__main__":
    main()
