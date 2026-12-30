# Method

Replication on public data of A. M. Syed, M. U. Akbar, M. U. Akram and J. Fatima, "Automated laser mark
segmentation from colored retinal images", IEEE INMIC 2014, pp. 282-286. Section numbers refer to the paper.

## 1. What the paper says, and where it is in the code

| Section | Content | Code |
|---|---|---|
| II-A1 | Background separation | `separate_background` |
| II-A2 | Grey image, contrast enhancement | `enhance` |
| II-B1 | Thresholding to a binary image | `candidates` |
| II-B2 | Removal of the optic disc and blood vessels | `find_disc`, `find_vessels`, `candidates` |
| II-C | Nine features: mean red, green, blue; energy; entropy; aspect ratio; area; compactness; perimeter | `region_features` |
| II-D | Support vector machine with an RBF kernel, one decision per region | `RegionClassifier` |
| III | 380 private photos, 51 with laser marks; 70/30 random splits, repeated 10 times | RFMiD with its official splits |
| III | Sensitivity, specificity and accuracy per photo | `evaluate` |

## 2. What differs or was left open

| Point | Choice |
|---|---|
| Working size | The field of view is resized to 900 px wide, so that area and perimeter are comparable between cameras |
| Contrast enhancement | The paper names no filter. Here the channel is flattened by its local mean and contrast, then filtered with differences of Gaussians (sigma 4, 6, 9 and 13 px) |
| Channel | **Changed.** log(G) + log(B) - 2 log(R), called pallor here, instead of the grey image. See below |
| Threshold | Hysteresis: 0.45 to start a region, 0.25 to grow it; 40 to 3500 px |
| Vessels | Bottom-hat filter on the green channel, long structures only. Simpler than the methods the paper cites |
| Optic disc | Brightest spot of disc size where vessels meet. Correct by eye in at least 52 of 56 training photos |
| SVM settings | C = 1, gamma from the feature variance, features standardised |
| Region labels | RFMiD has no outlines of laser marks. Each region takes the label of its photo, and each photo has the same total weight |
| Decision per photo | The paper gives no rule. Here: mean of the ten highest region values, with missing regions counted as 0, against the threshold with the largest sensitivity + specificity on the validation split |

**Why not the grey image.** On the grey image the brightest spots are often hard exudates, which are yellow. Old
laser scars are pale grey. They lose the red of the choroid, so comparing green and blue with red brings them out.
`compare.py` tests the channels, thresholds and classifiers on the training split (5-fold cross-validation) and on
the validation split. The table gives the AUC as cross-validation / validation:

| Start / grow threshold | Classifier | Grey | Green | Pallor |
|---|---|:---:|:---:|:---:|
| 0.45 / 0.25 | SVM | 0.76 / 0.66 | 0.84 / 0.66 | **0.91 / 0.90** |
| 0.45 / 0.25 | Random forest | 0.76 / 0.63 | 0.81 / 0.65 | 0.88 / 0.92 |
| 0.35 / 0.20 | SVM | 0.79 / 0.62 | 0.84 / 0.73 | 0.86 / 0.89 |
| 0.35 / 0.20 | Random forest | 0.78 / 0.64 | 0.85 / 0.74 | 0.88 / 0.90 |
| 0.25 / 0.15 | SVM | 0.80 / 0.77 | 0.82 / 0.85 | 0.82 / 0.88 |
| 0.25 / 0.15 | Random forest | 0.82 / 0.83 | 0.84 / 0.86 | 0.83 / 0.85 |

`results/metrics_gray.csv` has the test results of the grey image at its own best SVM threshold (0.25 / 0.15).

## 3. Data

The official RFMiD splits are used. The sample has every photo labelled LS (laser scar) and a random draw of the
others, close to the share of laser images in the paper:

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
- **Test split.** An earlier version with a random forest and without disc and vessel removal was scored on the same test split (AUC 0.84). The current version was chosen on training and validation only, and its test AUC of 0.80 is not better. With 15 laser photos the difference is within chance.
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
