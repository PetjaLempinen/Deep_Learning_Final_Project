"""
build_dataset.py - Milestone 1, final step (Member 1).

Builds the shared train/val/test split and both dataset layouts from:
  * the cleaned images            (output of prep_photos.py)
  * the YOLO label export         (makesense.ai / CVAT, labels/*.txt)
  * manifest.csv                  (file, session, label, ...)

Split rules (from the project brief):
  * split BEFORE any augmentation, ~70 / 15 / 15
  * whole photo sessions stay in one split (no near-duplicate leakage);
    sessions taken in the same place at the same time can be merged into one
    group with --merge (we merge s01 and s02: same table, same day)
  * positive / negative ratio preserved (every session is 5 pos + 5 neg)
  * identical membership for the CNN and for YOLO

Outputs (under --out):
  Dataset/images/{train,val,test}/*.jpg
  Dataset/labels/{train,val,test}/*.txt   (empty .txt for negatives)
  Dataset/data.yaml
  Classification/{train,val,test}/{Target_Absent,Target_Present}/*.jpg
  split.csv          file, session, group, split, label, n_boxes
  split_counts.csv   positives / negatives per split

Usage:
  python build_dataset.py --images clean/images --labels export/labels/train \
      --manifest clean/manifest.csv --out final --seed 42 --merge s01,s02 \
      --keep-in-train s21,s22
"""

import argparse
import csv
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

SPLITS = ("train", "val", "test")


def read_boxes(path: Path):
    """Return list of (cls, x, y, w, h); raises on malformed lines."""
    boxes = []
    if not path.exists():
        return boxes
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path.name} line {n}: expected 5 values, got {len(parts)}")
        c, x, y, w, h = int(parts[0]), *map(float, parts[1:])
        if c != 0:
            raise ValueError(f"{path.name} line {n}: class id {c}, expected 0")
        if not all(0.0 <= v <= 1.0 for v in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError(f"{path.name} line {n}: coordinates not normalised to [0,1]")
        boxes.append((c, x, y, w, h))
    return boxes


def pick_groups(groups, sizes, target, rng_order):
    """Greedy: take groups (in shuffled order) while it moves the total closer to target."""
    chosen, total = [], 0
    for g in rng_order:
        if g not in groups:
            continue
        if abs(total + sizes[g] - target) < abs(total - target):
            chosen.append(g)
            total += sizes[g]
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True, help="folder with YOLO .txt files (positives)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--merge", action="append", default=[],
                    help="comma-separated sessions that form one group, e.g. s01,s02 (repeatable)")
    ap.add_argument("--keep-in-train", default="",
                    help="comma-separated sessions that must stay in train, e.g. s21,s22 "
                         "(the only sessions with Yoshi + Moomin together)")
    ap.add_argument("--yaml-path", default="/path/to/Dataset",
                    help="value written to 'path:' in data.yaml (set to where Dataset/ lives)")
    args = ap.parse_args()

    img_dir, lab_dir, out = Path(args.images), Path(args.labels), Path(args.out)
    rows = list(csv.DictReader(open(args.manifest, encoding="utf-8")))

    # ---- session -> group
    group_of = {}
    for m in args.merge:
        members = [s.strip().lower() for s in m.split(",") if s.strip()]
        for s in members:
            group_of[s] = "+".join(members)

    # ---- validate labels vs manifest
    errors = []
    for r in rows:
        stem = Path(r["file"]).stem
        if not (img_dir / r["file"]).exists():
            errors.append(f"missing image {r['file']}")
            continue
        try:
            boxes = read_boxes(lab_dir / f"{stem}.txt")
        except ValueError as e:
            errors.append(str(e))
            continue
        r["n_boxes"] = len(boxes)
        r["group"] = group_of.get(r["session"], r["session"])
        if r["label"] == "pos" and not boxes:
            errors.append(f"{stem}: positive image has no box")
        if r["label"] == "neg" and boxes:
            errors.append(f"{stem}: negative image has a box")
    extra = {p.stem for p in lab_dir.glob("*.txt")} - {Path(r["file"]).stem for r in rows}
    errors += [f"label file without image: {e}.txt" for e in sorted(extra)]
    if errors:
        print("Problems found - fix these first:")
        for e in errors:
            print("  ", e)
        sys.exit(1)

    # ---- grouped split
    sizes = defaultdict(int)
    for r in rows:
        sizes[r["group"]] += 1
    groups = sorted(sizes)
    order = groups[:]
    random.Random(args.seed).shuffle(order)
    n = len(rows)
    keep = {group_of.get(x.strip().lower(), x.strip().lower()) for x in args.keep_in_train.split(",") if x.strip()}
    eligible = set(groups) - keep
    test_g = pick_groups(eligible, sizes, args.test * n, order)
    val_g = pick_groups(eligible - set(test_g), sizes, args.val * n, order)
    split_of = {g: ("test" if g in test_g else "val" if g in val_g else "train") for g in groups}
    for r in rows:
        r["split"] = split_of[r["group"]]

    # ---- write folders
    if out.exists():
        shutil.rmtree(out)
    for s in SPLITS:
        (out / "Dataset/images" / s).mkdir(parents=True)
        (out / "Dataset/labels" / s).mkdir(parents=True)
        for c in ("Target_Absent", "Target_Present"):
            (out / "Classification" / s / c).mkdir(parents=True)

    for r in rows:
        stem, s = Path(r["file"]).stem, r["split"]
        src = img_dir / r["file"]
        shutil.copy2(src, out / "Dataset/images" / s / r["file"])
        lab_src = lab_dir / f"{stem}.txt"
        lab_dst = out / "Dataset/labels" / s / f"{stem}.txt"
        if r["label"] == "pos":
            shutil.copy2(lab_src, lab_dst)
        else:
            lab_dst.write_text("")                     # empty file for negatives
        cls_dir = "Target_Present" if r["label"] == "pos" else "Target_Absent"
        shutil.copy2(src, out / "Classification" / s / cls_dir / r["file"])

    (out / "Dataset/data.yaml").write_text(
        f"# Yoshi mug detection - single class\n"
        f"# Set 'path' to the absolute location of this Dataset folder on your machine.\n"
        f"path: {args.yaml_path}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"names:\n"
        f"  0: yoshi_mug\n",
        encoding="utf-8",
    )

    with open(out / "split.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "session", "group", "split", "label", "n_boxes"])
        for r in sorted(rows, key=lambda r: (SPLITS.index(r["split"]), r["file"])):
            w.writerow([r["file"], r["session"], r["group"], r["split"], r["label"], r["n_boxes"]])

    # ---- counts
    print(f"\nseed={args.seed}  groups={len(groups)}  images={n}")
    print(f"{'split':<7}{'pos':>6}{'neg':>6}{'total':>7}{'share':>8}   sessions")
    with open(out / "split_counts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "positive", "negative", "total", "share", "sessions"])
        for s in SPLITS:
            p = sum(r["split"] == s and r["label"] == "pos" for r in rows)
            q = sum(r["split"] == s and r["label"] == "neg" for r in rows)
            sess = sorted({r["session"] for r in rows if r["split"] == s})
            w.writerow([s, p, q, p + q, f"{(p + q) / n:.1%}", " ".join(sess)])
            print(f"{s:<7}{p:>6}{q:>6}{p + q:>7}{(p + q) / n:>8.1%}   {' '.join(sess)}")
        tp = sum(r["label"] == "pos" for r in rows)
        w.writerow(["total", tp, n - tp, n, "100%", ""])

    # ---- leakage check
    seen = defaultdict(set)
    for r in rows:
        seen[r["group"]].add(r["split"])
    leaks = {g: s for g, s in seen.items() if len(s) > 1}
    print("\nleakage check:", "OK - every session group is in exactly one split" if not leaks else leaks)


if __name__ == "__main__":
    main()
