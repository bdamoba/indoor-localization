# Indoor localization from Wi-Fi fingerprints

**[Open the 3D viewer](https://bdamoba.github.io/indoor-localization/)** · **[Read the report (PDF)](report/Indoor_Localization_Report.pdf)** · **[DOI: 10.5281/zenodo.25569703](https://doi.org/10.5281/zenodo.25569703)**

GPS fails indoors, but a phone still hears nearby Wi-Fi access points. This project finds the phone's building, floor and position from those signal strengths alone, and compares three machine learning methods written in NumPy.

This is a term project for EEE 485, Statistical Learning and Data Analytics, at Bilkent University (Fall 2026), by Berkay Deniz Akırmak and Alp Eren Eşiyok.

## Summary

**Data.** UJIIndoorLoc is a public dataset from three buildings of Universitat Jaume I in Spain. After cleaning, there are 19,227 training scans. The 1,111 test scans were recorded 3–4 months later by a new user, mostly with phones that never appear in training. Each scan holds the signal strengths of up to 520 access points, and only 3.5% of the entries hold a reading.

**Task.** Predict the building and floor (13 classes) and the horizontal position.

**Methods.** Each one is implemented from scratch in NumPy and checked against numerical derivatives or reference implementations:

1. Regularized linear models: ridge, lasso and softmax regression
2. A random forest with grouped bootstrap
3. A neural network that predicts the class and the position together, with optional autoencoder pretraining

**Validation.** About 20 near-identical scans were taken at every point. If scans of the same point land in both training and validation, the measured error comes out 2–10 times too small. All methods therefore use the same 5 folds, which keep the scans of a point together. The test file is used only once per final model.

## Results on the 1,111 test scans

| | Linear models | Random forest | Neural network | Forest + network |
|---|---|---|---|---|
| Right building | 99.8% | 100.0% | 99.8% | 100.0% |
| Right floor | 90.3% | 90.0% | **93.0%** | 92.3% |
| Mean position error | 17.3 m | 11.0 m | **9.2 m** | 9.4 m |
| Median position error | 13.7 m | 7.7 m | 7.1 m | 7.1 m |
| 90th percentile | 33.0 m | 23.9 m | **18.0 m** | 18.9 m |

![Predicted positions of the random forest and the neural network on the campus map](images/prediction_map.png)

*Predicted test positions, coloured by the true building. Both methods mostly follow the corridors, because they learn where people can actually be.*

![Share of test scans below each position error, for all methods](images/error_cdf.png)

*Share of test scans within a given position error. The network wins mainly by making fewer large errors.*

**What we learned**

- The neural network is the best single method for both floor and position.
- Autoencoder pretraining does not help when all scans are labelled. It lowers the position error only when about 2% of the points have labels.
- Dropout makes the network's positions much worse, so it is regularized in other ways.
- The main remaining problem is the change of user and phones between training and test data.

Distances are in the dataset's own metres. It uses web map coordinates (EPSG:3857), which are about 1.31 times longer than metres on the ground at this latitude.

## What is in this repository

| Path | Contents |
|---|---|
| `index.html` | The 3D viewer, ready to open |
| `report/` | Public version of the project report |
| `code/ujiloc/` | Data pipeline, validation and Method 1 (linear models) |
| `code/ujiloc_rf/` | Method 2 (random forest) |
| `code/ujiloc_nn/` | Method 3 (neural network) and the comparison of all methods |
| `code/visualizer/` | Source of the 3D viewer |

Each folder in `code/` has its own README with the files, settings and detailed results.

## How to run

**The viewer:** there is nothing to install. Open the [live viewer](https://bdamoba.github.io/indoor-localization/), or download `index.html` and open it in Chrome, Safari or Firefox. It replays recorded scans; it is not live tracking.

**The methods:** you need Python 3 with NumPy and Matplotlib. scikit-learn is optional and used only as a reference in the checks.

1. Download the dataset from the [UCI Machine Learning Repository](https://doi.org/10.24432/C5MS59) and put `trainingData.csv` and `validationData.csv` in `code/ujiloc/data/`.
2. Run the scripts inside each folder, for example:

```
cd code/ujiloc
python3 check_models.py      # quick correctness checks
python3 run_linear.py        # Method 1, about 30 minutes

cd ../ujiloc_rf
python3 run_forest.py        # Method 2, about 10 minutes

cd ../ujiloc_nn
python3 run_nn.py            # Method 3, about 20-40 minutes
python3 run_combine.py       # table of all methods, a few seconds
```

## Contributing

This is a finished course project, but ideas and bug reports are welcome. Open an issue, or send a pull request for small fixes.

## License and credits

The code is under the [MIT License](LICENSE). These parts keep their own terms:

- Data inside `index.html`: Torres-Sospedra, Montoliu, Martínez-Usó, Arnau and Avariento (2014), UJIIndoorLoc, UCI Machine Learning Repository, https://doi.org/10.24432/C5MS59, CC BY 4.0. Cleaned and converted for the viewer. The dataset itself is not in this repository.
- Building footprints: © OpenStreetMap contributors, ODbL.
- 3D library: three.js r128, MIT License.
- The report: © 2026 Berkay Deniz Akırmak and Alp Eren Eşiyok.

The 3D viewer was built with AI assistance (Claude).

## How to cite

Akırmak, B. D., & Eşiyok, A. E. (2026). Indoor localization from Wi-Fi fingerprints (Version v1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25569703
