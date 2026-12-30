# Method

Replication of "Segmentation of Laser Marks from Colored Retinal Images", slides 8-17 of a reading group
presentation from 11 February 2019, on public data. The work was first published as A. M. Syed, M. U. Akbar,
M. U. Akram and J. Fatima, "Automated laser mark segmentation from colored retinal images", IEEE INMIC 2014.

## 1. What the slides say, and where it is in the code

| Slide | Content | Code |
|---|---|---|
| 11 | Preprocessing, candidate detection, feature extraction, classification | `process`, `run_all.py` |
| 12 | Background separation | `separate_background` |
| 13 | Contrast enhancement and binary image | `enhance`, `candidates` |
| 14 | Nine features: mean red, green, blue; energy; entropy; aspect ratio; area; compactness; perimeter | `region_features` |
| 15 | Classification of the candidate regions, final segmentation | `fit`, `overlay` |
| 16 | 380 images from AFIO, 51 with laser marks, private | RFMiD instead |
| 17 | Image-level confusion matrix | `evaluate` |

## 2. What the slides leave open, and what was chosen

| Open point | Choice |
|---|---|
| Working size | The field of view is resized to 900 px wide, so that area and perimeter are comparable between cameras |
| Contrast enhancement | The channel is flattened by its local mean and contrast, then filtered with differences of Gaussians (sigma 4, 6, 9 and 13 px) |
| Channel | log(G) + log(B) - 2 log(R), called pallor here. See below |
| Binary image | Hysteresis threshold: 0.45 to start a region, 0.25 to grow it; 40 to 3500 px |
| Classifier | Random forest, 300 trees. The slides name none |
| Region labels | RFMiD has no outlines of laser marks. Each region takes the label of its photo, and each photo has the same total weight |
| Image decision | Mean of the ten highest region probabilities, with missing regions counted as 0 |
| Image threshold | Largest sensitivity + specificity on the validation split |

**Why not the green channel.** On the green channel the brightest spots are hard exudates, which are yellow.
Old laser scars are pale grey. They lose the red of the choroid, so comparing green and blue with red brings them
out. Channel and thresholds were compared by cross-validation on the training split and on the validation split
(AUC, image score with the ten best regions):

| Start / grow threshold | Green: CV / validation | Pallor: CV / validation | Both: CV / validation |
|---|:---:|:---:|:---:|
| 0.45 / 0.25 | 0.80 / 0.63 | **0.86 / 0.92** | 0.87 / 0.88 |
| 0.35 / 0.20 | 0.87 / 0.75 | 0.85 / 0.89 | 0.84 / 0.88 |
| 0.25 / 0.15 | 0.84 / 0.87 | 0.81 / 0.84 | 0.80 / 0.85 |

With a lower threshold the green channel gets close, so the gain is moderate. `results/metrics_green.csv` has the
test results of the green channel at the same thresholds as pallor (0.45 / 0.25), which is not its best setting.

## 3. Data

The official RFMiD splits are used. The sample has every photo labelled LS (laser scar) and a random draw of the
others, close to the share of laser images on slide 16:

| Set | Laser marks | Other |
|---|:---:|:---:|
| RFMiD train | 47 | 253 |
| RFMiD validation | 17 | 83 |
| RFMiD test | 15 | 85 |
| RFMiD 2.0, all splits (never used for training) | 16 | 744 |

RFMiD 2.0 describes 860 photos; the Zenodo archive holds files for 760 of the labelled ones.

## 4. Checks

- **Camera.** 14 of the 15 laser photos in the test split come from one camera, so the results are also given for that camera alone.
- **Colour of the whole photo.** A classifier that only sees the mean colour gets a test AUC of 0.57. The overall tint does not explain the result.
- **Similar disease.** Most laser photos also show diabetic retinopathy. The results against diabetic retinopathy without laser are given separately, and are clearly lower.
- **Duplicates.** Two RFMiD 2.0 photos are copies of RFMiD test photos. None was found to match a training photo.
- **Patients.** RFMiD gives no patient numbers, so two photos of one patient could be in different splits.

## 5. Not covered

Without outlines of the marks, the segmentation itself cannot be scored. The green regions are what the classifier
picked, not verified laser marks. Datasets that could close this gap:

| Dataset | Labels | Status in December 2026 |
|---|---|---|
| [LMD](https://home.deec.uc.pt/~lcruz/lmd/) | Image level, 237 with and 434 without laser marks | Free for research after a short form; redistribution not allowed |
| [Jiang et al. 2021](https://doi.org/10.1155/2021/8766517) | Pixel level, 154 photos | The paper says the data is attached, but no attachment was found |
| [IRIS-CVD](https://pmc.ncbi.nlm.nih.gov/articles/PMC13896225/) | Pixel level, 10 photos with laser scars | Listed at the Indian Biological Images Archive, not tried |
| [Fundus10K](https://github.com/li-xirong/fundus10k) | Image level, 404 with laser scars | Form, plus photos from Kaggle |
