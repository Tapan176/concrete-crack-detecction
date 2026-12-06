# Training our own crack model on Roboflow

Written from Roboflow's public docs and pricing pages (December 2026). **I could
not open your Roboflow workspace** (the connector needs you to sign in), so
menu names below may differ slightly from what you see. Check the current
[pricing](https://roboflow.com/pricing) and
[docs](https://docs.roboflow.com/) before you spend credits.

## Read first

1. **Roboflow credits are limited, so we train elsewhere.** The Free Tier gives
   10 credits a month, charged for training GPU time and hosted inference.
   We therefore use Roboflow for **labelling, dataset versions and serving**,
   and train on free Kaggle/Colab GPUs (Steps 5 to 7). Running a model yourself
   with Roboflow Inference is free.
2. **Make the project Private.** On the Free Tier new projects start as
   *Public*; you must pick *Private* when creating one. A public project
   publishes your lab photos on Roboflow Universe. New workspaces also allow
   Roboflow to use private data to improve its products and to license it to
   others; switch that off in workspace settings (opt-out is free).
3. **The data is the bottleneck, not the platform.** We hold about 13 lab frames
   from one beam (9 cracks) plus one close-up. Roboflow's tools do not fix
   that. A first model worth testing needs roughly 300 to 500 labelled
   images from at least 8 different beams or sessions. Fewer, and every
   number you see is memorisation.
4. **Do not let a model replace the width measurement.** Hairline cracks are 1
   to 3 px wide in a whole-beam frame; instance masks from any detector are
   coarser than that. Use the model to decide *where* cracks are and to reject
   false positives (shadows, rig edges, stains), and keep the classical
   code in [crackmon/vision/cracks.py](../crackmon/vision/cracks.py) for width
   and length.
5. **The app is not wired to Roboflow yet.** It currently loads a local ONNX
   classifier ([crackmon/vision/classifier.py](../crackmon/vision/classifier.py)).
   The adapter is a small job once a trained model exists; it is not worth
   writing before.

## Choose the task

| Task | Annotation effort | Use it for |
|---|---|---|
| Classification (crack / no crack per tile) | lowest: sort tiles | drop-in replacement for today's ResNet50 gate |
| Object detection (boxes) | low | poor fit for long diagonal cracks |
| **Instance segmentation (polygons)** | highest | **recommended**: gives crack regions the measurement code can refine |

Start with segmentation, one class: `crack`. If annotation turns out too slow,
fall back to tile classification: it is the cheapest route to a better gate
than the current model.

## Step 1: Build the dataset

Sources, in order of value:

| Source | Use | Licence (as stated on its page) |
|---|---|---|
| **Our own beam footage** | the only data that matches the deployment | ours |
| [SDNET2018](https://digitalcommons.usu.edu/all_datasets/48/) | image-level labels on 256 px concrete tiles; negatives and classification pre-training only, no masks | CC BY 4.0 |
| [Surface Crack, Mendeley](https://data.mendeley.com/datasets/5y9wdsg2zt/2) | 40,000 227 px tiles; the current model's data, too easy | CC BY 4.0 |
| [DeepCrack](https://github.com/yhlleo/DeepCrack) | pixel masks, mixed surfaces | none; text says non-commercial research and education only |
| [CrackForest (CFD)](https://github.com/cuilimeng/CrackForest-dataset) | pixel masks, roads | non-commercial research only |
| CRACK500 (pavement) | pixel masks | none stated; no direct link found |

### Roboflow Universe (searched 6 Dec 2026)

Universe has dozens of "crack" segmentation sets, mostly CC BY 4.0, but **none
shows a whole beam in a lab test**. I looked at sample images from five of the
larger ones: all are single-surface close-ups where the crack fills the frame
(far wider than ours), and some are the wrong material (stone masonry, asphalt) or
earthquake-damaged buildings. Listed image counts are inflated: one set's four sample
images included three near-identical copies, and the numbers include augmented duplicates.

| Dataset | Images (listed) | Looks like | Use |
|---|---|---|---|
| [concrete crack segmentation](https://universe.roboflow.com/capstone-project-szino/concrete-crack-segmentation-mjznr) | 500 | grey concrete close-ups, near-duplicates | pre-training |
| [concrete crack & spalling](https://universe.roboflow.com/1-7frt7/concrete-crack-spalling) | 1390 | concrete close-ups, 640 px, also a spalling class | pre-training (drop spalling) |
| [crack (sateesh)](https://universe.roboflow.com/sateesh/crack-ekaue) | 1075 | mixed concrete and asphalt, 448 px | check, then maybe |
| [Concrete-Crack](https://universe.roboflow.com/thanh-nguyen-ws5r9/concrete-crack-dfd3i) | 10000 | not inspected; likely augmented copies | skip until inspected |
| crack-only-thesis | 1160 | stone-block walls | **no**: wrong material |
| [concrete crack (srtucture3age)](https://universe.roboflow.com/srtucture3age-ncdqh/concrete-crack-g8mbu) | 32 | earthquake-damaged buildings | **no** |

Better matches are in the literature, not on Universe: the **CrackQuant** laboratory
dataset ([Scientific Data](https://www.nature.com/articles/s41597-026-08662-6),
induced cracks in reinforced concrete specimens, manually annotated) and a small
beam crack-tracking set (arXiv 2610.33550, reported as about 53 images from 8
specimens, no download link found). I could not open either (the first needs a
browser sign-in redirect), so licence, size and how to download are unknown:
open the CrackQuant page yourself and read its Data Availability section.

**Scale matching.** Our hairlines are 1 to 3 px wide, while these sets show cracks
tens of pixels wide. Downscaling close-ups 4 to 8 times before pre-training makes
a public crack look roughly like ours. This is an untested idea; check on held-out
lab beams that it helps rather than assuming it does.

Rules that decide whether the result means anything:

- **Public sets are close-ups; our camera sees a whole beam.** Crack scale and
  texture differ. Use them for pre-training or extra negatives, never for the
  validation or test set. **Validate and test on held-out lab beams only.**
- **Split by beam, not by frame.** Frames of one beam are near-duplicates. The
  prep script below enforces this.
- Check the non-commercial licences against your plans (the project has a
  registered design and SSIP funding) before you train on DeepCrack or CFD.
- Include 10 to 20 % frames with **no** crack, and frames with shadows,
  grid lines, rig edges and stains. These are what the model must learn to ignore.
- Capture better data: fixed camera, even light, **higher resolution or
  closer** (a crack under 5 px wide cannot be resolved), a few different
  concrete surfaces and lighting conditions, several beams.

### Prepare lab frames

```powershell
.venv\Scripts\python.exe tools\dataset_prepare.py --out datasets\lab `
  --source beam-2023-04-04=data\sample\flexural-2023-04-04 `
  --source beam-b2=D:\footage\beam2.mp4 --every-s 10
```

One `--source` per beam or session (folder of images, or a video). It writes
`images/`, `manifest.csv` (file, source, split) and `preannotations.coco.json`
(proposed polygons from our detector). With fewer than 3 sources it marks
everything `train` and warns: you then have no honest test set.
Output goes in `datasets/`, which git ignores.

The proposals are wrong in known ways (shadows, rig edges, anything under about
5 px). They save clicking, nothing more. Every polygon must be reviewed.

## Step 2: Create the project and upload

0. **Check your workspace plan first.** When the connector was linked, the workspace's
   only project (hand-gesture detection) was listed as **public**. Roboflow's
   older free "Public" plan cannot hold private projects, so lab photos uploaded
   there would be published. Create the project on a plan that allows Private
   (the current Free Tier does, but moving to it is reported to be one-way), or
   label locally and upload only images you are happy to publish.
1. Workspace settings: turn off use of your data for Roboflow's products.
2. *Create Project*: type **Instance Segmentation**, class `crack`,
   visibility **Private**.
3. Upload `images/` together with `preannotations.coco.json`. Roboflow reads
   COCO polygons as annotations.
4. Assign each image to *Train / Valid / Test* following `manifest.csv`.
   Roboflow's automatic random split would mix frames of one beam across sets:
   do not accept it.

## Step 3: Annotate

- Tool: polygon, or *Smart Polygon* (SAM-assisted); try both on 10 images and
  time them.
- Trace the crack's dark line, one polygon per connected crack. Do not label
  shadows, pencil grid lines or rig edges. A crack that passes under a
  marking is still one crack.
- Label a crack once it is visible to **you** at full size. Agree one rule
  with whoever else labels, and write it down.
- Have a second person re-label 10 % of the images; where you disagree, the
  rule is unclear and no model will do better than your agreement.
- Leave crack-free frames in the dataset with no annotations (they are
  negatives).

## Step 4: Generate a version

*Preprocessing*

- **Auto-orient**: on.
- **Resize**: do not stretch a 640x256 beam strip to a square. Use *Fit*
  (letterbox) or, for higher-resolution footage, **Tile** into 640 px pieces so
  hairlines keep their pixels.
- Grayscale: off for the first run.

*Augmentation (training set only; Roboflow applies it after the split)*

| Setting | Value | Why |
|---|---|---|
| Horizontal flip | on | cracks are symmetric left to right |
| Vertical flip | **off** | flexural cracks start at the tension face; flipped ones never occur |
| Rotation | ±5° | slight camera tilt |
| Brightness / exposure | ±20 % | lab lighting changes |
| Blur | up to 1 px | focus differences |
| Noise | low (about 1 %) | sensor noise |
| Crop, shear, hue | off | change crack geometry or colour needlessly |

Keep the multiplier at 2x or 3x; more copies of 30 images are the same 30 images.

## Step 5: Export the labelled dataset

In Roboflow, generate a version (Step 4) and **Export Dataset** as
**COCO** (segmentation). `rfdetr` reads COCO folders `train/`, `valid/`, `test/`,
each with `_annotations.coco.json` and the images.

Put the three folders where the notebook expects them:

- **Colab**: Google Drive, `MyDrive/crack-seg/dataset/`.
- **Kaggle**: a **private** Kaggle Dataset named `crack-seg-dataset`.

## Step 6: Train on Colab or Kaggle with checkpoints

Open [notebooks/train_rfdetr_seg.ipynb](../notebooks/train_rfdetr_seg.ipynb).
It checks the dataset (and stops if one beam is in two splits), trains
`RFDETRSegSmall`, resumes by itself after a disconnect, renders test
overlays, uploads to Roboflow and tests it with the API key.

| | Colab | Kaggle |
|---|---|---|
| Dataset and checkpoints | Google Drive (mounted) | Kaggle Dataset in; `/kaggle/working` out |
| Survive a disconnect | yes: output is written to Drive | only if you **Save Version**; feed that output back in via `RESUME_DIR` |
| Limits | not published by Google; sessions end unpredictably | about 30 GPU hours a week and 9 to 12 hours per session (reported, unofficial) |

Use Colab first because Drive is natural there. Kaggle cannot mount Drive; bridging
it needs a service-account or rclone token stored as a Kaggle Secret, which is
more credential exposure than it is worth.

Starting settings (all editable in the notebook, tune on the validation set):
60 epochs, batch 4 with 4 gradient-accumulation steps, learning rate 1e-4,
early stopping after 10 epochs without improvement, a checkpoint every 5 epochs.
The version is pinned (`rfdetr==1.13.0`) because checkpoint names changed between releases:
the latest one is `last.ckpt` in this version, and the best weights-only file is
`checkpoint_best_total.pth`.

**Input size is a real risk for hairlines.** The library's default input for the
Small segmentation model is only about 384 px, and Nano 312, Large 504. A
2 px crack in a 640 px frame is then under 2 px. Tile larger frames (Step 4),
and compare Small with Large before concluding the approach fails. Check the
`rfdetr` docs for resolution rules before changing `resolution`.

### Read the result honestly

- Judge on the **test split of held-out beams**, once, at the end.
- Look at predictions on your hardest frames, not just mAP. Count phantom
  cracks on crack-free frames; a missed hairline and a phantom crack are both costly.
- Compare against what we have: run the same frames through
  [crackmon](../crackmon) and keep whichever finds the 9 known cracks without
  inventing more.
- A score near 1.0 on a handful of beams means the test set is too easy or leaks.

## Step 7: Add the model to Roboflow and use it

Needs a dataset **version** in the project. The notebook's section 7 calls
`version.deploy(model_type, model_path, filename)` with `rfdetr-seg-small`.
Roboflow lists `rfdetr-seg-nano` to `rfdetr-seg-2xlarge` as supported upload types
([docs](https://docs.roboflow.com/deploy/upload-custom-weights)). Not stated there, and
untested by us: which file name RF-DETR uploads must have, and whether the Free Tier allows uploads.
If the upload is rejected, the error and that page decide.

Use it with the API key (notebook section 8):

```python
from inference import get_model
model = get_model(model_id="<project>/<version>", api_key=API_KEY)
result = model.infer(image)[0]
```

This downloads the weights once, then runs on the lab PC without credits. The hosted
API needs no GPU but uses credits per call and needs internet in the lab.

**Keep your own copy.** Roboflow is a convenience layer, not the source of truth:
store `checkpoint_best_total.pth` and the dataset export on Drive. If credits, the account or
the upload path change, you can still run the model from the weights (`rfdetr` can also export
ONNX), and the lab application would not depend on an online service.

## Keeping credentials safe

- The Roboflow key goes in **Colab Secrets** or **Kaggle Secrets** as `ROBOFLOW_API_KEY`,
  never in a cell. Clear all outputs before saving the notebook to GitHub or sharing it.
- Mounting Drive gives the notebook access to your **whole** Drive, and `pip`
  packages run code. Run only notebooks you trust; consider a separate Google
  account that holds just the project folder.
- Keep the Drive folder and Kaggle Dataset private (no "anyone with the link"): they
  hold lab photos.
- Never commit an API key, a `.env`, or a downloaded dataset to this repository.

## What to do next

1. Capture or collect footage from more beams (the single biggest improvement).
2. Sign in to Roboflow, create the **private** project, upload, label about 50
   images, and export a COCO version.
3. Run the notebook on Colab with Small, then compare with Large.
4. If the result beats today's gate on held-out beams, I will add the adapter
   to the application.
