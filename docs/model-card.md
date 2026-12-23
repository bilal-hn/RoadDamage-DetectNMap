# RoadDetection-D&M model card

## Intended use

RoadDetection-D&M detects visible longitudinal cracks (D00), transverse cracks (D10), alligator cracks (D20), and potholes (D40) in road images. It supports inspection review and record keeping. Detection scores express the model's confidence in individual boxes. Road condition, defect severity, and repair priority require inspection judgment.

## Model and data

The detector uses COCO-pretrained YOLO11n weights fine-tuned for 60 epochs on RDD2022. Training used 640 px images, batch 8 and mixed precision on a Colab Tesla T4 with Ultralytics 8.4.240. The [training notebook](../notebooks/02_training.ipynb) includes the configuration, results, and examples.

The [RDD2022 v1 release](https://doi.org/10.6084/m9.figshare.21431547.v1) provides the data. The [maintainers' release repository](https://github.com/sekilab/RoadDamageDetector) attributes the images to the dataset authors and lists CC BY-SA 4.0. See [the dataset audit](../notebooks/01_dataset_audit.ipynb) for grouping, annotation checks and exclusions.

| Split | Images |
| --- | ---: |
| Training | 28,594 |
| Validation | 3,442 |
| Held-out test | 3,452 |

Seed 42, source image hashes, approximate capture sequences and visual matches informed grouping. Six countries and all four classes are present in each split. The Chinese held-out examples all come from the drone collection, and the image IDs only approximate capture groups. Empty annotations define negatives in this experiment. The official image-only challenge split is outside this evaluation.

## Limitations

Shadows, seams, markings, repair patches and changes in road surface or lighting can cause false positives. Fine or occluded cracks can be missed. Country and collection imbalance limits geographic comparisons. Local road performance was not independently measured. The map displays user-supplied coordinates for reports with predicted defects, so mapped locations need review as well.

## Operating point and local latency

Model version `road-damage-13b428418d5b` uses threshold 0.196196, NMS IoU 0.70, image size 640 px, and up to 300 detections. The threshold maximizes mean per-class F1 on the grouped validation set. Evaluation uses class-aware matching at IoU 0.50 for its fixed-threshold metrics. Average precision uses detections collected from a confidence floor of 0.001.

The frozen model's warmed batch-one CPU benchmark used 30 audited validation images on an Intel Core i5-8350U with PyTorch 2.16.0+cpu, Ultralytics 8.4.240 and seven Torch threads. Median inference took 84.8 ms. Median full prediction, including file reading and postprocessing, took 100.9 ms, with p95 of 143.1 ms.

The [evaluation notebook](../notebooks/03_evaluation.ipynb) records selection and held-out results. The [API and architecture reference](architecture.md) explains the image, coordinate and report contracts.

## Held-out results

The frozen model scored 0.5025 mAP@0.50 and 0.2425 mAP@0.50–0.95 in the standalone validation run and 0.4995 and 0.2411 on the 3,452 held-out images. The held-out set contains 5,585 annotated defects. Precision, recall, and F1 below use the frozen confidence and a matching IoU of 0.50.

| Class | Support | Precision | Recall | F1 | AP@0.50 | AP@0.50–0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D00 longitudinal crack | 2,669 | 0.571 | 0.462 | 0.511 | 0.483 | 0.245 |
| D10 transverse crack | 1,208 | 0.566 | 0.477 | 0.518 | 0.487 | 0.219 |
| D20 alligator crack | 1,079 | 0.637 | 0.585 | 0.610 | 0.612 | 0.320 |
| D40 pothole | 629 | 0.563 | 0.362 | 0.441 | 0.417 | 0.179 |
| Micro average | 5,585 | 0.583 | 0.478 | 0.525 | — | — |
| Macro average | — | 0.584 | 0.472 | 0.520 | 0.500 | 0.241 |

Potholes had the lowest recall, at 36.2%. The notebook shows an unmatched alligator-crack prediction around a circular pavement feature and a faint longitudinal crack the detector missed near an image edge. The examples illustrate why review of the original image matters.
