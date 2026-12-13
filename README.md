# GASS: push or fill gas bottles from camera video

AI Applications 2026, Group 9 (Mahrukh Tayyab, Angela Kje Sin Thu Ya)

Repository: https://github.com/mahrukhtayyab23/AI-Application-Group-9-Tare-Force
Issues: https://github.com/mahrukhtayyab23/AI-Application-Group-9-Tare-Force/issues

Three cameras (front, back left, back right) film the filling carousel at Primagaz. For every bottle the program decides to fill it (tare + 15 kg) or push it off the line:

1. Detect and track the bottles (YOLO11n trained on our own CVAT labels, ByteTrack).
2. Link the three cameras and find the bottle's row in the logfile (order of the bottles and black/cyan colour).
3. Read the tare and year on the bottle (EasyOCR, a regex parser and a vote over several crops).
4. Check if the bottle is OK or NOK (YOLO11n-cls image classifier).
5. Fill only if the classifier says OK, at least 2 crops read the same tare and the year is read and is 2025 or later. Otherwise push.

## Installation

1. Python 3.11.
2. `python -m venv .venv`, activate it, `pip install -r requirements.txt`.
3. Optional, for demo videos that play in a browser: `pip install imageio-ffmpeg`.

## Data

The videos and images are not in the repository (too large). Put them in these folders:

| Folder | Content |
|---|---|
| `videos/` | Primagaz recordings `<session>_<camera>_cropped.mp4` and the logfiles `<session>_ground_truth_ai_app.xlsx` (14_43, 14_55, 13_44) and `13_32_test_*` |
| `videos_1/` | YouTube filling-plant videos (links in `ws2_1_extract_frames`) |
| `videos_2/` | compressed 14_43 / 14_55 videos (`optimized_*`) |
| `datasets/cvat_batch_*/images/` | our labelled images (the labels are in the repository) |
| `datasets/gas_bottles/`, `datasets/gas_cylinder/` | Roboflow datasets (links in their `README.roboflow.txt`) |
| `data/ai_applications_set_1/`, `data/all_images/` | classifier and baseline images (course material) |

Included in the repository: all notebooks, the trained models, the results of every workshop, the CVAT labels, 50 labelled OCR crops (`data/ocr_benchmark/`) and the detection caches (`data/ws6_tracks/`, `data/ws8_tracks/`).

## How to run

Open the notebooks in VS Code or Jupyter. Each notebook finds the project folder itself. Run the workshops in order and the notebooks of a workshop by their number. A notebook only uses files from earlier workshops.

Shared code: `notebooks/primagaz_utils.py` (bottle IDs, OCR parser with 35 unit tests, decision rules, metrics, demo videos).

To get our final numbers:
- 13_44 benchmark: `notebooks/ws8_benchmark/ws8_1_full_pipeline.ipynb`. Uses the saved detections and OCR text, runs in a few minutes.
- 13_32 test: `notebooks/ws9_final_test/ws9_1_final_test_13_32.ipynb`. Needs the 13_32 videos, about 1 to 2 hours on CPU. It saves its progress and continues after a stop.

Training is off by default (`RETRAIN = False`) because the trained weights are in the repository. If you retrain the detector, delete `data/ws6_tracks/` and `data/ws8_tracks/`.

## Recordings

| Session | Bottles | Used for |
|---|---|---|
| 14_43 | 168 | WS2 to WS6, tuning in WS8 |
| 14_55 | 112 | WS2 to WS6, tuning in WS8 |
| 13_44 | 156 | WS8 benchmark |
| 13_32 | 120 | WS9 final test |

All results were made on CPU in December 2026.

## WS2: Detection and tracking (`notebooks/ws2_detection_tracking/`)

We extracted frames, labelled them in CVAT, tested a pretrained YOLO, compared two trackers and trained YOLO on public gas-bottle datasets.

| Notebook | Input | Output |
|---|---|---|
| `ws2_1_extract_frames` | `videos/14_43_*`, `videos/14_55_*`, `videos_1/` | `data/<video>/`, `data/frames_1/`; labelled in CVAT as `datasets/cvat_batch_1a` (111 plant photos), `cvat_batch_1b` (210 frames of 14_55), `cvat_batch_2` (72 YouTube frames) |
| `ws2_2_baseline_pretrained_yolo` | `data/all_images/`, `models/yolo11n.pt` | `results/gas_bottle_baseline/` |
| `ws2_3_tracker_comparison` | `videos_2/` (first 60 s) | `results/tracking/frames/` |
| `ws2_4_finetune_public_datasets` | `datasets/gas_bottles/`, `datasets/gas_cylinder/` | `results/gas_bottle_training/` |
| `ws2_5_evaluate_public_models` | trained weights and datasets | `results/gas_bottle_evaluation/` |

Results:
- Pretrained YOLO11n has no gas-bottle class. It found objects in 247 of 321 images but called the bottles "vase", "person" or "chair".
- ByteTrack: 21.1 fps, 53.8 IDs per video. BoT-SORT: 15.5 fps, 56.8 IDs per video. We use ByteTrack.
- YOLO11n trained on gas_bottles, test set: precision 0.963, recall 0.902, mAP50 0.986. On gas_cylinder (80 training images): mAP50 0.177.

## WS4: Our own detector and tracking over 3 cameras (`notebooks/ws4_sync_tracking/`)

We merged our three CVAT batches, trained YOLO11n on them and tracked the three cameras with one shared list of IDs.

| Notebook | Input | Output |
|---|---|---|
| `ws4_1_cvat_dataset_training` | `datasets/cvat_batch_1a`, `1b`, `2` | `data/cvat_merged/`, `data/cvat_split/`, detector `results/cvat_training/yolo11n_cvat_all/weights/best.pt` |
| `ws4_2_synchronised_tracking` | `videos_2/`, detector | `results/synchronised_tracking/demos/` |

Results:
- Detector on validation scenes (234 images): precision 0.831, recall 0.677, mAP50 0.734.
- The split is uneven (132 training, 234 validation images) because all 14_55 frames are one scene.
- 67 shared IDs over the six one-minute clips.

## WS5: OK/NOK classifier and first OCR test (`notebooks/ws5_classification_ocr/`)

We tried EasyOCR on labelled crops and trained a YOLO11n-cls classifier on bottle images of 14_43, 14_55 and the plant photos. Train and validation are split by bottle. 13_32, 13_44 and 14_32 images are not used.

| Notebook | Input | Output |
|---|---|---|
| `ws5_1_ocr_first_test` | `data/ocr_benchmark/` (50 crops and labels) | printed reads and score |
| `ws5_2_classifier` | `data/ai_applications_set_1/` | `data/ws5_classifier/`, `results/ws5/`, `models/ok_nok_cls.pt` |

Results:
- OCR on the 50 crops (5 show a tare, 1 a year): 1 tare correct, 0 years.
- Classifier on 275 validation images: recall 0.91, precision 0.91, accuracy 0.97, AUROC 0.99. Training stopped after 21 epochs; the best epoch was 11.

## WS6: Reading tare and year from the videos (`notebooks/ws6_ocr/`)

We track each bottle in the three cameras, join the cameras and match the bottles to the logfile by their order and colour. Then we cut up to 3 crops of the stamped line per bottle and camera, read them with EasyOCR, parse the text with regular expressions and vote per bottle.

| Notebook | Input | Output |
|---|---|---|
| `ws6_1_bottle_ids` | 14_43 and 14_55 videos and logfiles, detector | `data/ws6_tracks/`, `results/ws6/bottle_*`, `ws6_bottle_ids.png` |
| `ws6_2_ocr_on_videos` | output of `ws6_1`, videos | `data/ws6_crops/`, `results/ws6/ws6_ocr_per_crop.csv`, `ws6_bottle_results_<s>.csv` |
| `ws6_3_ocr_benchmark_and_summary` | `data/ocr_benchmark/`, WS6 summaries | `results/ws6/ws6_all_results.json`, demo videos `demo_bottle_ids_<s>.mp4` |

Results:

| | 14_43 | 14_55 |
|---|---|---|
| Bottles matched to the logfile | 161 of 168 | 107 of 112 |
| Hidden colours predicted (chance) | 99.1% (62.3%) | 96.5% (67.1%) |
| Tare read, all correct | 3 bottles | 6 bottles |
| Year read, all correct | 3 bottles | 4 bottles |

The parser passes 35 of 35 tests. The OCR is right when it reads something, but the stamped line is readable on very few bottles.

## WS8: Full application on 13_44 (`notebooks/ws8_benchmark/`)

The full program runs on 13_44. All settings are chosen on 14_43 and 14_55 only.

| Notebook | Input | Output |
|---|---|---|
| `ws8_1_full_pipeline` | 13_44 videos and logfile, detector, classifier, WS6 results for tuning | `data/ws8_tracks/`, `results/ws8/` with `results_13_44.xlsx`, `summary_ws8.json`, `demo_decisions_13_44.mp4` |
| `ws8_2_ocr_experiments` | WS6 crops and OCR text | `results/ws8/ocr_experiments/` |
| `ws8_3_size_guess` | WS6 logfiles, classifier scores | `results/ws8/size_guess/` |

Decision rule: NOK if the mean P(NOK) over the cameras is 0.1 or more. Fill only if the bottle is OK, at least 2 crops read the same tare and the year is read and is 2025 or later.

Results on 13_44 (156 bottles, 7 pushed by the operator):

| | Result |
|---|---|
| Bottles matched to the logfile | 153 of 156 |
| Tare read / year read | 4 of 150 / 3 of 123 |
| Bottles filled | 0 |
| Dangerous overfills | 0 |
| Push F3 (always push: 0.320) | 0.320 |
| Operator pushes caught | 7 of 7 |

What-if with the logfile values instead of our parts: perfect OCR gives F3 0.360 (76 pushes); perfect OCR and classifier gives F3 0.495 (38 pushes).

Classifier on video crops: AUROC 0.70 (14_43), 0.85 (14_55), 0.86 (13_44). On 13_44 it calls 56 of 153 bottles NOK.

Experiments (14_43 and 14_55 only):
- OCR settings on 64 crops with visible text: our setting reads 15 tares and 13 years; 2x upscaled 6 and 10; sharpened 11 and 13; not inverted 11 and 12; Tesseract 3 and 3. More frames per bottle (10 instead of 3 per camera) did not read more.
- Filling with the lowest tare of the bottle size: F3 0.385 and 0.493 against 0.513 and 0.568 for always push, and it fills bottles the operator pushed. Not used.

## WS9: Final test on 13_32 (`notebooks/ws9_final_test/`)

The WS8 program runs once on 13_32 without any change. The 13_32 logfile has 129 rows; 120 of these bottles pass in the video and are counted.

| Notebook | Input | Output |
|---|---|---|
| `ws9_1_final_test_13_32` | 13_32 videos and logfile, detector, classifier, tuning inputs of `ws8_1` | `data/ws8_tracks/13_32_*`, `results/ws9/` with `results_13_32.xlsx`, `summary_test_13_32.json`, `demo_decisions_13_32.mp4` |

Results on 13_32 (120 bottles, 11 pushed by the operator, 3 NOK by the lector):

| | Result |
|---|---|
| Bottles matched to the logfile | 111 of 120 (hidden colours 85.3%, chance 60.8%) |
| Tare read / year read | 2 of 116 / 2 of 90, all correct |
| Bottles filled | 1, with the correct tare (10.8 kg) and year (2034) |
| Dangerous overfills | 0 |
| Push F3 (always push: 0.502) | 0.505 |
| RMS deviation of the filled gas | 0 g on 1 bottle |
| Operator pushes caught | 11 of 11 |
| NOK bottles filled | 0 of 3 |

Why bottles were pushed: no tare read 82, classifier NOK 27, not matched to the logfile 9, no year read 1.

Classifier on 13_32 video crops: AUROC 0.86, 2 of 3 NOK found, 27 of 111 called NOK.

What-if: with perfect OCR the program would push 51 bottles (F3 0.467), but 4 of the 11 operator pushes would be filled. With perfect OCR and classifier: 36 pushes, F3 0.370. So reading more is not enough; the operator also pushes for reasons we do not check.

## Extra: top camera on 13_32 (`notebooks/ws9_final_test/ws9_2_top_camera.ipynb`)

Made after the final test and not part of the WS9 report. The same rules as `ws9_1`, but the tare and year are read from the top camera. From above the bottle is a circle: a Hough circle search finds it, the passings are matched with the logfile by order and colour, and EasyOCR reads crops of the bottle top with turned text allowed. The OK/NOK check still uses the side cameras. Choices made on 13_15 and 13_44, 13_32 run once.

| Notebook | Input | Output |
|---|---|---|
| `ws9_2_top_camera` | top videos and logfiles of 13_15, 13_44, 13_32, side camera results of `ws8_1` and `ws9_1` | `data/ws9_top/` (not pushed), `results/ws9/top_camera/` with `summary_top_camera.json`, `top_results_13_32.xlsx`, `demo_top_13_32.mp4` |

| 13_32 | Side cameras (`ws9_1`) | Top camera |
|---|---|---|
| Bottles matched | 111 of 120 | 110 of 120 |
| Tares read (correct) | 2 (2) | 14 (13) |
| Years read (correct) | 2 (2) | 14 (13) |
| Bottles filled (correct) | 1 (1) | 4 (3) |
| Operator pushes filled | 0 | 1 |
| Dangerous overfills / NOK filled | 0 / 0 | 0 / 0 |
| Push F3 (always push 0.502) | 0.505 | 0.465 |

The top camera reads about 7 times more tares. One bottle the operator pushed was filled: its tare and year were read correctly and the classifier and the lector both said OK, so it was pushed for a reason we do not check (for example rust or damage). Better reading also needs a better condition check (#5). A tare-like number is still found on only about 15% of bottles, because the text runs round the bottle and is partly hidden by the collar.

## Known issues

| Issue | Problem |
|---|---|
| [#3](https://github.com/mahrukhtayyab23/AI-Application-Group-9-Tare-Force/issues/3) | The stamped tare and year are rarely readable from the side cameras, so almost every bottle is pushed. A first test of the top camera is in `ws9_2_top_camera`. |
| [#5](https://github.com/mahrukhtayyab23/AI-Application-Group-9-Tare-Force/issues/5) | The classifier calls too many OK bottles NOK on video images (27 of 111 on 13_32). |
| [#6](https://github.com/mahrukhtayyab23/AI-Application-Group-9-Tare-Force/issues/6) | Some bottles are not matched to their logfile row (9 of 120 on 13_32). |

## Saved intermediate files

So a notebook can be run again without starting over:
- `data/ws6_tracks/`, `data/ws8_tracks/`: detections per camera.
- `results/ws6/ws6_ocr_per_crop.csv`, `results/ws8/ocr_per_crop.csv`: raw OCR text.
- `results/ws8/classifier_per_crop_<s>.csv`: classifier scores.

Delete a file to compute it again.
