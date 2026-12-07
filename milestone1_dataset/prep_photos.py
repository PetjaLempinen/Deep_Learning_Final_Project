"""
prep_photos.py - Step 1 of the dataset pipeline (Member 1).

Takes the raw phone photos, sorted into session folders, and produces clean,
consistently named images ready for CVAT annotation.

Input layout A - photos already renamed (any folders under --raw):

    raw/
      s01_pos01.jpg  s01_neg01.jpg  s02_pos01.png ...

Input layout B - original photos sorted into folders:

    raw/
      s01_table/
        pos/   <- photos WITH the Yoshi mug
        neg/   <- photos WITHOUT it
      s02_rug/
        pos/
        neg/
      ...

What the script does for every photo:
  1. Applies the phone's EXIF rotation, so the image is stored upright
     (otherwise CVAT and YOLO can disagree about orientation -> wrong boxes).
  2. Removes all metadata (including GPS location) by re-saving the pixels only.
  3. Resizes so the longest side is at most --max-side pixels (default 1280).
  4. Saves as JPEG with a clean name: s01_pos_001.jpg, s01_neg_001.jpg, ...
  5. Writes manifest.csv (new name, session, label, original file name).
  6. Flags near-duplicate pairs in duplicates.csv using a perceptual hash
     (it does NOT delete anything - you look and decide).

Videos (.mov/.mp4, e.g. Live Photo clips) are skipped and listed.

Usage:
    python prep_photos.py --raw raw --out clean
    python prep_photos.py --raw raw --out clean --max-side 1280 --dup-threshold 6
"""

import argparse
import csv
import re
import sys
from pathlib import Path

from PIL import Image, ImageOps

try:  # optional HEIC support (iPhone "High Efficiency" photos)
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIC_OK = True
except ImportError:
    HEIC_OK = False

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
VIDEO_EXT = {".mov", ".mp4", ".m4v"}
SESSION_RE = re.compile(r"^(s\d+)", re.IGNORECASE)
NAMED_RE = re.compile(r"^(s\d+)_(pos|neg)_?(\d+)$", re.IGNORECASE)


def dhash(img: Image.Image, size: int = 8) -> int:
    """Difference hash: 64-bit fingerprint, robust to resizing and small changes."""
    g = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    px = list(g.tobytes())
    bits = 0
    for row in range(size):
        for col in range(size):
            left = px[row * (size + 1) + col]
            right = px[row * (size + 1) + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="raw", help="input folder with session subfolders")
    ap.add_argument("--out", default="clean", help="output folder")
    ap.add_argument("--max-side", type=int, default=1280, help="longest side in pixels after resizing")
    ap.add_argument("--quality", type=int, default=92, help="JPEG quality")
    ap.add_argument("--dup-threshold", type=int, default=6,
                    help="max hash distance (0-64) to flag two photos as near-duplicates")
    args = ap.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)
    img_out = out / "images"
    img_out.mkdir(parents=True, exist_ok=True)

    if not raw.is_dir():
        sys.exit(f"Input folder not found: {raw}")

    rows, hashes, skipped, problems = [], [], [], []

    # Layout A: photos already renamed like s01_pos01.jpg / s01_neg01.png,
    # anywhere under --raw (any folder structure). Names are kept, extension -> .jpg.
    named = sorted(f for f in raw.rglob("*") if f.is_file() and NAMED_RE.match(f.stem))
    if named:
        for f in named:
            m = NAMED_RE.match(f.stem)
            session, label, num = m.group(1).lower(), m.group(2).lower(), int(m.group(3))
            ext = f.suffix.lower()
            if ext not in IMAGE_EXT or (ext in {".heic", ".heif"} and not HEIC_OK):
                skipped.append(f"{f} (unsupported type)")
                continue
            new_name = f"{session}_{label}_{num:03d}.jpg"
            if any(r["file"] == new_name for r in rows):
                problems.append(f"{f}: duplicate name {new_name} - skipped")
                continue
            try:
                with Image.open(f) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.thumbnail((args.max_side, args.max_side), Image.Resampling.LANCZOS)
                    clean = Image.new("RGB", im.size)
                    clean.paste(im)
                    clean.save(img_out / new_name, "JPEG", quality=args.quality, optimize=True)
                    hashes.append((new_name, dhash(clean)))
                    rows.append({"file": new_name, "session": session, "label": label,
                                 "width": clean.width, "height": clean.height,
                                 "original": str(f.relative_to(raw))})
            except Exception as e:
                problems.append(f"{f}: {e}")

    for session_dir in ([] if named else sorted(p for p in raw.iterdir() if p.is_dir())):
        m = SESSION_RE.match(session_dir.name)
        if not m:
            problems.append(f"Folder '{session_dir.name}' does not start with sNN - skipped")
            continue
        session = m.group(1).lower()

        for label in ("pos", "neg"):
            label_dir = session_dir / label
            if not label_dir.is_dir():
                continue
            files = sorted(f for f in label_dir.iterdir() if f.is_file())
            counter = 0
            for f in files:
                ext = f.suffix.lower()
                if ext in VIDEO_EXT:
                    skipped.append(f"{f} (video)")
                    continue
                if ext not in IMAGE_EXT:
                    skipped.append(f"{f} (not an image)")
                    continue
                if ext in {".heic", ".heif"} and not HEIC_OK:
                    skipped.append(f"{f} (HEIC - install pillow-heif or export as JPG)")
                    continue
                try:
                    with Image.open(f) as im:
                        im = ImageOps.exif_transpose(im)   # apply rotation
                        im = im.convert("RGB")             # drops alpha + metadata
                        im.thumbnail((args.max_side, args.max_side), Image.Resampling.LANCZOS)
                        counter += 1
                        new_name = f"{session}_{label}_{counter:03d}.jpg"
                        clean = Image.new("RGB", im.size)  # pixel-only copy: no EXIF/GPS
                        clean.paste(im)
                        clean.save(img_out / new_name, "JPEG", quality=args.quality, optimize=True)
                        hashes.append((new_name, dhash(clean)))
                        rows.append({
                            "file": new_name,
                            "session": session,
                            "label": label,
                            "width": clean.width,
                            "height": clean.height,
                            "original": str(f.relative_to(raw)),
                        })
                except Exception as e:  # corrupt file etc.
                    problems.append(f"{f}: {e}")

    # manifest
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "session", "label", "width", "height", "original"])
        w.writeheader()
        w.writerows(rows)

    # near-duplicates (all pairs; fine for a few hundred images)
    dups = []
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            d = hamming(hashes[i][1], hashes[j][1])
            if d <= args.dup_threshold:
                dups.append((hashes[i][0], hashes[j][0], d))
    with open(out / "duplicates.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file_a", "file_b", "distance (0 = identical)"])
        w.writerows(sorted(dups, key=lambda x: x[2]))

    # summary
    print(f"\nProcessed {len(rows)} images -> {img_out}")
    sessions = sorted({r['session'] for r in rows})
    print(f"\n{'session':<10}{'pos':>6}{'neg':>6}")
    for s in sessions:
        p = sum(1 for r in rows if r["session"] == s and r["label"] == "pos")
        n = sum(1 for r in rows if r["session"] == s and r["label"] == "neg")
        print(f"{s:<10}{p:>6}{n:>6}")
    tp = sum(r["label"] == "pos" for r in rows)
    tn = sum(r["label"] == "neg" for r in rows)
    print(f"{'TOTAL':<10}{tp:>6}{tn:>6}   ({len(rows)} images, target >= 200)")

    if dups:
        print(f"\n{len(dups)} possible near-duplicate pair(s) - check {out / 'duplicates.csv'}")
    if skipped:
        print(f"\nSkipped {len(skipped)} file(s):")
        for s in skipped:
            print("  ", s)
    if problems:
        print("\nProblems:")
        for p in problems:
            print("  ", p)


if __name__ == "__main__":
    main()
