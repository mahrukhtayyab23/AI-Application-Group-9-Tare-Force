# Gas-bottle sorting (AI Applications, Group 9)

One folder per workshop under `notebooks/`. Run the workshops in order, and the notebooks inside a folder by their number.
A notebook only uses project data and outputs of earlier workshops. Every notebook finds the project folder itself (the first parent folder with `requirements.txt`).
Shared code (bottle IDs, OCR parser, decision rules, metrics): `notebooks/primagaz_utils.py`.

## What is in this repository

Included: all notebooks, `notebooks/primagaz_utils.py`, the results of every workshop (`results/`), the trained models (`models/ok_nok_cls.pt`, detector `results/cvat_training/yolo11n_cvat_all/weights/best.pt`, `results/gas_bottle_training/*/weights/best.pt`), the CVAT labels (`datasets/cvat_batch_*/labels/`), the 50 labelled OCR crops (`data/ocr_benchmark/`) and the detection caches (`data/ws6_tracks/`, `data/ws8_tracks/`).
`WORKSHOPS_PROCESS_AND_RESULTS.txt` describes every workshop in detail, including what we did the first time and what changed after the feedback.

Not included (too large for GitHub; put them in the same folders to re-run the notebooks):
- `videos/`, `videos_2/` — Primagaz recordings and xlsx logfiles (course material); `videos_1/` — YouTube videos (links in WS2)
- `datasets/cvat_batch_*/images/` — the labelled images; `datasets/gas_bottles/`, `datasets/gas_cylinder/` — Roboflow datasets (download links in their `README.roboflow.txt`)
- `data/ai_applications_set_1/`, `data/all_images/` — classifier and baseline images (course material)
- crops and frames that the notebooks re-create (`data/ws6_crops/`, `data/ws8_crops/`, ...)

Install: `pip install -r requirements.txt` (Python 3.11).

**Recordings**

| Session | Used in | Files |
|---|---|---|
| 14_43 (168 bottles), 14_55 (112 bottles) | WS2–WS6, tuning in WS8 | `videos/<session>_<camera>_cropped.mp4` (front, back_left, back_right), `videos/<session>_ground_truth_ai_app.xlsx` |
| 13_44 (156 bottles) | WS8 benchmark only | `videos/13_44_<camera>_cropped.mp4`, `videos/13_44_ground_truth_ai_app.xlsx` |
| 14_43 / 14_55 compressed | WS2 tracking, WS4 demos | `videos_2/optimized_<session>_<camera>_cropped.mp4` |

---

## WS2 · Detection and tracking — `notebooks/ws2_detection_tracking/`

**Process:** extract frames → label them in CVAT → test a pretrained YOLO → compare two trackers → fine-tune YOLO on public gas-bottle datasets → evaluate.

| Notebook | Inputs | Outputs |
|---|---|---|
| `ws2_1_extract_frames` | `videos/14_43_*`, `videos/14_55_*`; YouTube videos in `videos_1/` (links below) | `data/<video>/` (80 frames per video), `data/frames_1/` (YouTube frames). Labelled in CVAT → `datasets/cvat_batch_1a` (111 plant photos), `cvat_batch_1b` (210 frames of 14_55), `cvat_batch_2` (72 YouTube frames) |
| `ws2_2_baseline_pretrained_yolo` | `data/all_images/` (321 images), `models/yolo11n.pt` | `results/gas_bottle_baseline/annotated/` |
| `ws2_3_tracker_comparison` | `videos_2/` (first 60 s of each video), `models/yolo11n.pt` | `results/tracking/frames/<video>/<tracker>/` |
| `ws2_4_finetune_public_datasets` | `datasets/gas_bottles/`, `datasets/gas_cylinder/` (Roboflow) | `results/gas_bottle_training/yolo11n_<dataset>/weights/best.pt` (kept: `RETRAIN = False`) |
| `ws2_5_evaluate_public_models` | the two `best.pt` above + the datasets | `results/gas_bottle_evaluation/` (metrics, annotated images) |

YouTube videos (`videos_1/`): [Bolivia: FLEXSPEED for Side-Entry Valves](https://www.youtube.com/watch?v=PtKnRpGvPM4) · [Portugal: Petrogal LPG filling plant](https://www.youtube.com/watch?v=UH-u0g3B8Pw) · [Automatic LPG cylinder filling plant](https://www.youtube.com/shorts/sdo9Pg50GNY) · [LPG cylinder filling carousel](https://www.youtube.com/shorts/dvBFjJub6rE) · [LPG cylinder robotic loading](https://www.youtube.com/watch?v=TIVIFfRqbgU) · filling_plant_bolivia

**Results**
- Pretrained YOLO11n (COCO) has no gas-bottle class. It found an object in 247 of 321 images, but called the bottles "vase" (128), "person" (97), "chair" (32) or "bottle" (30).
- Trackers on the 6 videos (60 s each): ByteTrack 21.1 fps, 53.8 IDs per video; BoT-SORT 15.5 fps, 56.8 IDs per video. ByteTrack is faster with slightly fewer ID switches.
- Fine-tuned YOLO11n:

| Dataset | Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| gas_bottles (18,137 train images) | test | 0.963 | 0.902 | 0.986 | 0.946 |
| gas_cylinder (80 train images) | test | 0.194 | 0.247 | 0.177 | 0.096 |

  54 images of the gas_bottles validation set have broken labels and are skipped by Ultralytics.

---

## WS4 · Our own detector and tracking over 3 cameras — `notebooks/ws4_sync_tracking/`

**Process:** merge the 3 CVAT batches → split train / validation by scene → train YOLO11n → track the 3 cameras with one shared ID list.

| Notebook | Inputs | Outputs |
|---|---|---|
| `ws4_1_cvat_dataset_training` | `datasets/cvat_batch_1a`, `cvat_batch_1b`, `cvat_batch_2`, `models/yolo11n.pt` | `data/cvat_merged/`, `data/cvat_split/` (+ `data.yaml`), detector `results/cvat_training/yolo11n_cvat_all/weights/best.pt` (kept: `RETRAIN = False`), `results/cvat_training/val/`, `results/cvat_training/annotated/` |
| `ws4_2_synchronised_tracking` | `videos_2/` (60 s per video), detector | demo videos `results/synchronised_tracking/demos/sync_*.mp4` |

**Results**
- Detector on the validation scenes (234 images, 405 bottles): precision 0.831, recall 0.677, mAP50 0.734, mAP50-95 0.532.
- Limitation: the split put 234 images in validation and only 132 in training, because all 192 labelled 14_55 frames form one scene.
- Synchronised tracking: 67 global bottle IDs over the 6 clips. The validated version of this step is `ws6_1`.

---

## WS5 · OK/NOK classifier and first OCR test — `notebooks/ws5_classification_ocr/`

**Process:** read tare and year with EasyOCR on 50 labelled crops → train an OK/NOK classifier on labelled bottle crops, with a validation split by bottle.

| Notebook | Inputs | Outputs |
|---|---|---|
| `ws5_1_ocr_first_test` | `data/ocr_benchmark/*.jpg` (50 crops of the stamped line, 14_43 + 14_55), `data/ocr_benchmark/benchmark_labels.csv` (values read by eye, `x` = not visible) | printed reads and score |
| `ws5_2_classifier` | `data/ai_applications_set_1/ok/`, `nok/` (only 14_43, 14_55 and plant photos; 13_32, 13_44, 14_32 left out), `models/yolo11n-cls.pt` | `data/ws5_classifier/train/`, `val/`; `results/ws5/classifier/` (training run); classifier `models/ok_nok_cls.pt`; `results/ws5/learning_curves.png`, `confusion_matrix.png`, `false_alarms.png`, `summary_ws5.json` |

**Results**
- OCR on the 50 crops (only 5 show a tare, 1 a year): 1 of 5 tares correct, 0 of 1 years.
- Classifier (YOLO11n-cls, 884 train / 275 validation images, NOK repeated 5× in train):

| Validation | Recall NOK | Precision NOK | Accuracy | AUROC |
|---|---|---|---|---|
| per image (44 NOK, 231 OK) | 0.909 | 0.909 | 0.971 | 0.990 |
| per bottle (16 NOK, 77 OK) | 0.875 | 1.000 | 0.978 | 0.997 |

- Confusion matrix per image: 40 NOK found, 4 NOK missed, 4 false alarms, 227 OK correct.
- Training stopped after 21 epochs. `best.pt` is epoch 11, the one with the highest validation accuracy. The training loss kept falling (0.35 → 0.06) while the validation loss rose (0.10 → 0.19): mild overfitting.
- These numbers are optimistic. The validation set also picks the epoch, and one bottle seen by two cameras can be in both splits. On real video crops the classifier is much weaker (see WS8).

---

## WS6 · OCR of tare and year on the videos — `notebooks/ws6_ocr/`

**Process:** detect and track the bottles in the 3 cameras → link the detections into one passing bottle → merge the cameras → give each bottle the lector's `id` by aligning the order and the black/cyan colours with the xlsx → cut up to 3 crops of the stamped line per bottle and camera → EasyOCR → regex parser → vote over all crops of a bottle → compare with the xlsx.

| Notebook | Inputs | Outputs |
|---|---|---|
| `ws6_1_bottle_ids` | `videos/14_43_*`, `videos/14_55_*` + xlsx; detector from WS4 | `data/ws6_tracks/<s>_<camera>_tracks.csv`, `_chains.csv`; `results/ws6/bottles_<s>.csv`, `bottle_map_<s>.csv`, `bottle_gt_<s>.csv`, `ws6_bottle_ids.png`, `summary_ws6_1.json` |
| `ws6_2_ocr_on_videos` | outputs of `ws6_1`, videos | `data/ws6_crops/`; `results/ws6/ws6_crop_manifest.csv`, `ws6_ocr_per_crop.csv` (raw OCR text), `ws6_bottle_results_<s>.csv` (tare / year per bottle vs xlsx), `link_check_<s>.png/.csv`, `summary_ws6_2.json` |
| `ws6_3_ocr_benchmark_and_summary` | `data/ocr_benchmark/`, `summary_ws6_1.json`, `summary_ws6_2.json` | `results/ws6/ws6_benchmark_ocr.csv`, `ws6_all_results.json`, demo videos **`results/ws6/demo_bottle_ids_14_43.mp4`**, **`demo_bottle_ids_14_55.mp4`** (3 cameras side by side, every bottle labelled with its lector id, xlsx tare and OCR tare) |

**Results**

| | 14_43 | 14_55 |
|---|---|---|
| Bottles in the video / given the lector's id | 168 / 161 | 112 / 107 |
| Hidden xlsx colours predicted correctly (chance = shuffled colours) | 99.1 % (62.3 %) | 96.5 % (67.1 %) |
| Crops read by OCR | 763 | 495 |
| Tare read / correct within 0.15 kg | 3 of 158 / 3 | 6 of 100 / 6 |
| Year read / exact | 3 of 128 / 3 | 4 of 68 / 4 |

- Parser unit tests: 35 of 35 pass.
- OCR alone on the 50 labelled crops: the best setting reads 1 of 5 visible tares (correct). Inverted image or tuned EasyOCR settings do not read more.
- Conclusion: every value the OCR reads on 14_43/14_55 is right, but the stamped line is legible on only a few bottles at this video resolution.

---

## WS8 · Full application on 13_44 and benchmark — `notebooks/ws8_benchmark/`

**Process:** on 13_44, run the same steps as WS6 (bottle IDs, OCR) → P(NOK) per bottle and camera with the WS5 classifier → push / fill decision → compare with the operator. The decision rules are tuned on 14_43 + 14_55 only. **Strict policy: fill only what we can fully check.** Missing an OK bottle is acceptable, filling a NOK bottle is not. A bottle is filled (to tare + 15 kg) only if the classifier says OK (low P(NOK) threshold), the tare is read and the year is read and ≥ 2025; otherwise it is pushed. Tuning order on 14_43 + 14_55: no operator push filled → no NOK filled → no dangerous overfill → most correct fills → stricter setting on a tie.

| Notebook | Inputs | Outputs |
|---|---|---|
| `ws8_1_full_pipeline` | `videos/13_44_*` + `videos/13_44_ground_truth_ai_app.xlsx`; detector (WS4); `models/ok_nok_cls.pt` (WS5); for tuning `results/ws6/bottle_gt_<s>.csv`, `bottle_map_<s>.csv`, `ws6_bottle_results_<s>.csv`, `data/ws6_tracks/` (s = 14_43, 14_55) | `data/ws8_tracks/`, `data/ws8_crops/`, `data/ws8_full_crops/`; `results/ws8/bottle_gt_13_44.csv`, `bottle_map_13_44.csv`, `bottles_13_44.csv`, `ocr_crop_manifest.csv`, `ocr_per_crop.csv`, `ocr_bottle_results_13_44.csv`, `classifier_per_crop_<s>.csv`, **`results_13_44.xlsx`** (one row per bottle in the lector's format), **`summary_ws8.json`**, demo video **`demo_decisions_13_44.mp4`** (every bottle with its lector id, AI push/fill and operator push/fill) |
| `ws8_2_ocr_experiments` | from WS6: `results/ws6/ws6_ocr_per_crop.csv`, `bottle_gt_<s>.csv`, `bottle_map_<s>.csv`, `data/ws6_crops/`, `data/ws6_tracks/`; `videos/14_55_*` | `results/ws8/ocr_experiments/` (visible-text test set, OCR versions compared, more frames per bottle), `data/ws8_crops_more/` |

**Results on 13_44 (156 bottles, 7 pushed by the operator)**

**Strict policy (current), 13_44:**

| Check | Result |
|---|---|
| Operator pushes filled by the AI | **0** of 7 |
| NOK bottles (lector) filled | **0** of 2 |
| Filled bottles with tare and year read | **1** of 1 |
| 1. Dangerously overfilled bottles | **0** of 156 |
| 2. Push F3 (always push = 0.320) | **0.321** (155 pushes, 1 fill) |
| 3. RMS deviation of the filled net gas | **500 g** on 1 bottle (bottle 542044: plate 10,7 kg, OCR read 10.2 → 0.5 kg too little gas, not dangerous) |

Chosen on 14_43 + 14_55: NOK if any camera has P(NOK) ≥ 0.1, fill after one good tare read if ≥ 90 % of the reads agree, year must be read.
With perfect OCR (what-if) the same policy would fill 77 bottles but also 2 of the 7 operator pushes: the classifier alone does not catch every bottle the operator rejects. Today every NOK bottle is stopped, but partly because almost nothing is readable.

**Previous rules (an unreadable year could be filled), 13_44:**
- Bottle IDs: 153 of 156 bottles given the lector's id; hidden colours 94.9 % correct (chance 79.2 %, because 13_44 has only 19 cyan bottles).
- OCR: 689 crops; tare read on 5 of 150 bottles, 1 correct within 0.15 kg; year read on 3 of 123, 2 exact.

| Benchmark number | Our system | Always push |
|---|---|---|
| 1. Dangerously overfilled bottles (AI tare > real tare + 0.5 kg) | **1** of 156 (0.64 %) | 0 |
| 2. Push F3 (β = 3) | **0.326** (recall 1.00, precision 0.046, 152 pushes) | 0.320 |
| 3. RMS deviation of the filled net gas | **2,564 g** on 4 filled bottles | — |

Why the 4 filled bottles went wrong (crops checked by eye):

| Bottle id | Plate | AI tare | Cause |
|---|---|---|---|
| 542031 | 10,6 kg | 11.6 | OCR misread the 0 as "l" → 1 kg overfill (the dangerous one) |
| 542064 | 10,9 kg | 10.9 | OCR right, but the bottle was linked to the xlsx row 2 places further (real tare 15.9) |
| 541990 | 10,8 kg | 10.6 | OCR misread 8 as 6 |
| 542044 | 10,7 kg | 10.2 | OCR read 7 as "Z", which the parser turns into 2 |

What-if, replacing one part by the logfile (13_44):

| | Dangerous | F3 | Pushes |
|---|---|---|---|
| Real system | 1 | 0.326 | 152 |
| Perfect OCR + our classifier | 0 | 0.397 | 63 |
| Our OCR + perfect classifier | 1 | 0.327 | 151 |
| Perfect OCR + perfect classifier | 0 | 0.568 | 25 |
| Always push | 0 | 0.320 | 156 |

Classifier alone vs the lector's `classification`, per bottle:

| Session | Bottles | NOK | Predicted NOK | Recall | Precision | AUROC (mean P) |
|---|---|---|---|---|---|---|
| 14_43 | 161 | 4 | 22 | 0.50 | 0.09 | 0.70 |
| 14_55 | 107 | 6 | 15 | 0.50 | 0.20 | 0.85 |
| 13_44 | 153 | 2 | 48 | 1.00 | 0.04 | 0.86 |

**Can the OCR read more? (`ws8_2`, tested on 14_43 / 14_55 only)** Only 64 of 1,258 crops (5 %, 40 bottles) show part of the stamped line. On those, EasyOCR (current setting) reads the correct tare in 15 crops and the year in 13; Tesseract (2× upscaled, inverted) only 3 and 3.

| OCR version (64 crops with visible text) | Correct tare | Correct year |
|---|---|---|
| EasyOCR, inverted, 1200 px (current) | **15** | **13** |
| EasyOCR, inverted, 2400 px (2× upscaled) | 6 | 10 (+1 wrong) |
| EasyOCR, inverted + sharpened, 1200 px | 11 (+1 wrong) | 13 |
| EasyOCR, not inverted, 1200 px | 11 | 12 (+2 wrong) |
| Tesseract, 2× upscaled, inverted | 3 (+1 wrong) | 3 |

More frames per bottle (first 40 bottles of 14_55): 10 instead of 3 crops per camera (386 instead of 183 crops) gives 3 tares and 1 year instead of 4 and 1, all correct. Neither idea reads more, so `ws8_1` keeps the current setting: the limit is the image (text too small or turned away), not the OCR settings.

**Conclusions**
- The OCR is the bottleneck. Only 5 tares are read, so 101 bottles are pushed for "no tare read". With perfect OCR, F3 rises from 0.326 to 0.397.
- A single read is not safe enough. On 14_43/14_55 every read was right, so tuning kept the weakest tare gate (one read). On 13_44, 3 of the 4 filled bottles had a wrong decimal digit or a wrong first digit.
- The classifier does not transfer from the training crops to the video crops: 48 NOK predictions on 13_44 against 2 real NOK.
- Old WS8 rules for comparison (any camera NOK, unreadable year = push): 0 dangerous, F3 0.321, 155 pushes.

---

## Caches (kept so a re-run continues instead of starting over)
- `data/ws6_tracks/`, `data/ws8_tracks/` — detections per camera (about 30–60 min per session on CPU).
- `data/ws6_crops/`, `data/ws8_crops/`, `results/ws6/ws6_ocr_per_crop.csv`, `results/ws8/ocr_per_crop.csv` — crops and raw OCR text (about 5 s per crop).
- `results/ws8/classifier_per_crop_<s>.csv` — classifier scores.
- trained weights: `results/cvat_training/yolo11n_cvat_all/`, `results/gas_bottle_training/`, `results/ws5/classifier/`, `models/ok_nok_cls.pt`.

Delete a cache to recompute it. After retraining the detector, delete the track and crop caches.
