# Milestone 1 – Yoshi mug dataset

## Target definition
**Target (class 0, `yoshi_mug`):** one specific green ceramic mug printed with the Yoshi character, seen from any angle, including the back or handle side where the character is not visible, upside down or lying on its side.

**Negative examples:** any image where this mug is not visible. These include other mugs (the green Moomin mug with characters, white, blue, striped, dark grey and pink mugs), green objects such as an olive-oil bottle, and empty scenes.

**Box rule:** one tight box around the whole visible mug including the handle. When the mug is partly hidden or cut by the image edge, only the visible part is boxed.

## Collection
* **220 unique photos:** 110 positive, 110 negative. No augmented copies.
* All photos were taken with a phone camera, in 22 short photo sessions (`s01`–`s22`) of 5 positives and 5 negatives each.
* In most sessions the negatives were shot in the same scene with the target removed or swapped for a lookalike. This means the model cannot use the background to decide.
* Locations and conditions:

| Sessions | Location |
|---|---|
| s01, s02 | Dining table (same table, same day, so one group) |
| s03 | Grey patterned rug |
| s04 | Windowsill, warm evening light |
| s05 | Sofa |
| s06 | Balcony, including far shots |
| s07 | Stovetop |
| s08 | Backpack on floor |
| s09 | Hallway runner |
| s10 | Grey shelf, dim light |
| s11 | Glass coffee table |
| s12 | Patterned duvet |
| s13 | Bath mat |
| s14 | White bed sheet |
| s15 | Wooden floor |
| s16 | Door threshold |
| s17 | White desk with TV |
| s18 | Kitchen counter |
| s19 | Fireplace |
| s20 | Christmas tree skirt |
| s21 | Floor by wall, Yoshi together with the Moomin mug |
| s22 | Grey armchair |

* **Variation covered:** distance (close to very far), viewpoint (side, top-down, low, back or handle side, lying down, upside down), occlusion (behind a laptop, other mugs or a bag), objects cut by the frame edge, cluttered and plain backgrounds, and daylight, lamp and dim light.
* **Ethics:** no people's faces and no personal information. All metadata, including GPS, was removed.

## Preprocessing (`prep_photos.py`)
Each photo was processed as follows:
1. Rotated using its EXIF orientation, so pixels are stored upright.
2. Re-saved as pixel data only, which removes all metadata.
3. Resized so the longest side is at most 1280 px.
4. Saved as JPEG and renamed `sNN_pos_XXX.jpg` / `sNN_neg_XXX.jpg`.

A perceptual-hash check found no duplicates.

## Annotation
* Tool: app.cvat.ai Export: YOLO TXT.
* Format: one line per object, `class_id x_center y_center width height`, normalised to [0, 1]. The class ID is always 0.
* Every positive has exactly 1 box. Every negative has an **empty** `.txt` file.
* All 110 boxes were checked visually by drawing them onto the images (`box_check/`).

## Split (`build_dataset.py`, seed 42)
The split was made **before any augmentation**. Each whole session goes into a single split, so no near-duplicates leak between splits. s01 and s02 are kept together.

Because every session has 5 positives and 5 negatives, the positive/negative ratio is exactly preserved in every split.

| Split | Positive | Negative | Total | Share | Sessions |
|---|---|---|---|---|---|
| train | 80 | 80 | 160 | 72.7 % | s01 s02 s03 s04 s05 s08 s09 s10 s12 s13 s14 s18 s19 s20 s21 s22 |
| val | 15 | 15 | 30 | 13.6 % | s11 s15 s17 |
| test | 15 | 15 | 30 | 13.6 % | s06 s07 s16 |
| **total** | **110** | **110** | **220** | | |

The split is in whole sessions of 10 photos, so 70/15/15 is approximated as 160/30/30. `split.csv` lists every file with its session, split, label and number of boxes.

## Folder layout
```
Dataset/                      YOLO detection
  images/{train,val,test}/
  labels/{train,val,test}/    one .txt per image (empty for negatives)
  data.yaml                   set 'path:' to this folder's absolute location
Classification/               CNN, Option A (same images, same splits)
  {train,val,test}/Target_Absent/   label 0
  {train,val,test}/Target_Present/  label 1
```
Load the classification data with `tf.keras.utils.image_dataset_from_directory(..., label_mode="binary")`, using `shuffle=True` for train and `shuffle=False` for val and test. Keras orders classes alphabetically, so Target_Absent = 0 and Target_Present = 1.

## Limitations
* Three images (`s02_neg_005`, `s03_pos_005`, `s04_pos_005`) came from screenshots and have a slightly different aspect ratio.
* Three negatives (`s22_neg_003`–`005`) are landscape; all other images are portrait.
* All photos come from one phone and one person's home, so generalisation to other cameras and places is untested.

## Reproduce
```
python prep_photos.py --raw raw --out clean
python build_dataset.py --images clean/images --labels <export>/labels/train \
    --manifest clean/manifest.csv --out final --seed 42 --merge s01,s02 --keep-in-train s21,s22
```
