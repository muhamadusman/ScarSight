<div align="center">

# ScarSight

**Finding laser treatment marks in color fundus photos**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776ab?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.1-5c3ee8?logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-f7931e?logo=scikitlearn&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

[Overview](#overview) · [Samples](#samples) · [Results](#results) · [Repository structure](#repository-structure) · [Getting started](#getting-started) · [Data](#data) · [Citation](#citation)

</div>

## Overview

Laser treatment for diabetic retinopathy leaves small scars on the retina. Screening software can mistake them for disease, so it helps to find them first. ScarSight marks the scars and decides whether a photo shows a treated eye.

1. **Separate the background.** Find the field of view and bring every photo to the same size.
2. **Enhance the contrast.** Bring out small round spots that are pale next to the orange retina.
3. **Find candidates.** Threshold the enhanced image, and remove the optic disc and the blood vessels.
4. **Describe.** Compute nine color, texture and shape features per region.
5. **Classify.** A support vector machine accepts or rejects each region. The ten strongest regions decide for the photo.
6. **Outline.** In a treated eye, a second and more sensitive pass outlines the marks.

<p align="center">
  <img src="images/scarsight_architecture.png" width="900" alt="Pipeline in eleven panels. Top row: fundus photo, background mask, detected vessels and optic disc, enhanced contrast. Middle row, strict pass: 15 candidate regions, one enlarged region with its nine feature values, the ranked SVM outputs, and the decision that the photo score 0.87 is above 0.27. Bottom row, sensitive pass: 49 candidate regions, a second SVM, and the photo with 30 outlined marks.">
</p>

This follows our INMIC 2014 paper, now on public data. The main change is step 2, which uses color instead of the gray image. [`METHOD.md`](METHOD.md) lists what was kept, what was changed and why.

> [!IMPORTANT]
> This is research code. It is not a medical device and is not intended for clinical use.

## Samples

The clearest treated eye in the test set, found correctly:

<p align="center">
  <img src="results/figures/test_hit_408.png" width="900" alt="Four panels: a fundus photo with a group of grey-green laser scars on the right, the enhanced image with bright spots there, 49 white candidate regions on black, and the photo with 30 outlined marks, most of them on the scars.">
</p>

More examples, including a false alarm, are in [`results/figures`](results/figures).

## Results

These numbers come from a proof run on 500 RFMiD photos. The test set has only 15 treated eyes, so the ranges (95% confidence) are wide.

| Set | Treated / other | Sensitivity | Specificity | Accuracy | AUC |
| --- | :---: | :---: | :---: | :---: | :---: |
| RFMiD test | 15 / 85 | 0.67 (0.42–0.85) | 0.80 (0.70–0.87) | 0.78 | 0.82 (0.69–0.93) |
| RFMiD test, one camera | 14 / 55 | 0.71 (0.45–0.88) | 0.73 (0.60–0.83) | 0.72 | 0.81 (0.65–0.92) |
| RFMiD test, other = untreated diabetic retinopathy | 15 / 20 | 0.67 (0.42–0.85) | 0.55 (0.34–0.74) | 0.60 | 0.68 (0.49–0.85) |
| RFMiD 2.0, not used in training | 16 / 744 | 0.88 (0.64–0.96) | 0.79 (0.76–0.82) | 0.80 | 0.93 (0.89–0.96) |
| *Gray image as in the paper:* RFMiD test | 15 / 85 | 0.53 (0.30–0.75) | 0.64 (0.53–0.73) | 0.62 | 0.67 (0.54–0.80) |
| *Gray image as in the paper:* RFMiD 2.0 | 16 / 744 | 0.94 (0.72–0.99) | 0.72 (0.69–0.75) | 0.72 | 0.91 (0.84–0.96) |

The paper reported a sensitivity of 0.94, a specificity of 0.97 and an accuracy of 0.96 on 380 private photos, 51 of them treated. This run does not reach those numbers. The photos, cameras and labels differ, and the paper leaves several settings open, so the two are not directly comparable.

**Known limits.** RFMiD says which photos show laser scars, but not where. The outlined marks are therefore not verified, some are wrong, and the segmentation itself is not scored. Telling scars from the exudates of untreated diabetic retinopathy is the hardest part.

## Repository structure

| Path | Contents |
| --- | --- |
| [`scarsight.py`](scarsight.py) | The image processing steps and the nine features |
| [`classify.py`](classify.py) | Region classifier and the decision per photo |
| [`compare.py`](compare.py) | Compares settings, without reading the test photos |
| [`run_all.py`](run_all.py) | Trains the classifier, and writes the tables and figures |
| [`detect.py`](detect.py) | Marks laser scars in your own photos |
| [`download_data.py`](download_data.py) | Downloads the public datasets |
| [`METHOD.md`](METHOD.md) | Method, settings, checks and data sources |
| [`images`](images) | Pipeline figure (PNG and PDF) and the script that draws it |
| [`results`](results) | Sample figures and result tables |

## Getting started

### Install

```bash
git clone https://github.com/muhamadusman/ScarSight.git
cd ScarSight
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Reproduce the results

Get the data (about 1.3 GB), then train and test:

```bash
python download_data.py --rfmid2
python run_all.py
python run_all.py --channel gray --out results_gray   # gray image, as in the paper
python compare.py                                     # settings table
```

To use all 3200 RFMiD photos (about 8 GB), choose a number of parallel processes that suits your machine:

```bash
python download_data.py --full --rfmid2
python run_all.py --workers 16
```

Results are written to `results/` and replace the ones there.

### Check your own photos

After `run_all.py` has saved the model:

```bash
python detect.py photo.jpg -o marks/
```

| Option | Default | Description |
| --- | --- | --- |
| `--accept` | `0.5` | Strictness from 0 to 1. Lower values outline more marks, and more false ones |
| `--always` | – | Outline marks even if the photo is judged untreated |

## Data

The datasets are not included.

| Dataset | Used for | License |
| --- | --- | --- |
| [RFMiD](https://doi.org/10.3390/data6020014) | Training, validation and test | CC BY 4.0 |
| [RFMiD 2.0](https://doi.org/10.5281/zenodo.7505822) | Outside check | CC BY 4.0 |

The official copy of RFMiD is on [IEEE DataPort](https://ieee-dataport.org/open-access/retinal-fundus-multi-disease-image-dataset-rfmid) and needs a free account. The download script reads a [public mirror](https://huggingface.co/datasets/ctmedtech/RFMID).

## Citation

If you use this code in your research, please cite the paper and this repository:

```bibtex
@inproceedings{syed2014laser,
  title     = {Automated laser mark segmentation from colored retinal images},
  author    = {Syed, Adeel Muzaffar and Akbar, Muhammad Usman and Akram, Muhammad Usman and Fatima, Joddat},
  booktitle = {IEEE International Multi-Topic Conference (INMIC)},
  year      = {2014},
  doi       = {10.1109/INMIC.2014.7097352}
}

@software{akbar2026scarsight,
  title  = {ScarSight},
  author = {Akbar, Muhammad Usman},
  year   = {2026},
  url    = {https://github.com/muhamadusman/ScarSight}
}
```

## License

Released under the [MIT License](LICENSE). The sample photos come from RFMiD (CC BY 4.0); see [`results/LICENSE-RFMiD`](results/LICENSE-RFMiD).
