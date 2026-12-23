# Method 3: Neural network with autoencoder pretraining

A multi-task neural network that predicts the building-floor class and the position from one Wi-Fi scan, with an optional denoising-autoencoder pretraining step. Everything is written from scratch in NumPy: layers, backpropagation, Adam, the autoencoder and PCA. The data, the 465 access points and the cross-validation folds are the same as in Methods 1 and 2, so all three are directly comparable. The folder also combines the forest and the network and compares all methods.

## Folder layout and data

Put this folder **next to** the other two:

```
code/
  ujiloc/          <- Method 1 (its data/ folder has the two CSVs)
  ujiloc_rf/       <- Method 2
  ujiloc_nn/       <- this folder (Method 3)
```

The scripts read the CSVs from `ujiloc_nn/data/` if they are there, otherwise from `../ujiloc/data/`. `run_combine.py` and `make_nn_figures.py` also read the results of Methods 1 and 2 from `../ujiloc/results/` and `../ujiloc_rf/results/`.

## Files

| File | What it does |
|---|---|
| `neural_net.py` | Dense, ReLU and Dropout layers with backpropagation; the multi-task network; the autoencoder; Adam; training loops with early stopping; PCA |
| `nn_pipeline.py` | Shared experiment steps: inputs, scaling, early-stopping split, training one network, scoring. **The chosen settings (`DEFAULTS`) are here.** |
| `check_nn.py` | Correctness tests (a few seconds) |
| `tune_nn.py` | How the settings were chosen (optional, ~12 min) |
| `run_nn.py` | Main experiment: grouped CV, final networks, autoencoder vs PCA (~20–40 min) |
| `run_combine.py` | Forest + network combination and one table with all methods (seconds) |
| `run_label_efficiency.py` | When does pretraining help? Training with only 2–50% of the labels (optional, ~6–10 min) |
| `run_nn_timing.py` | Training time of the final network on one CPU core (optional, ~2 min) |
| `make_nn_figures.py` | The `nn_*` figures |
| `data.py`, `validation.py`, `plotstyle.py` | Identical copies of Method 1's files |

## How to run

From inside `ujiloc_nn`:

```
python3 check_nn.py               # should end with ALL CHECKS PASSED
python3 run_nn.py                 # main experiment
python3 run_combine.py            # combination + table of all methods
python3 run_label_efficiency.py   # optional
python3 run_nn_timing.py          # optional
python3 make_nn_figures.py        # figures
```

Only NumPy and Matplotlib are needed. The results are already in `results/`, so `run_combine.py` and `make_nn_figures.py` work without the long runs.

**Numbers differ slightly between machines.** Network training depends on the exact rounding of millions of multiplications, and different computers use different matrix libraries. Expect differences of a few tenths of a metre and a few tenths of a percent. On one machine, runs repeat exactly. Methods 1 and 2 give the same results on every machine we tried.

## The network

| Part | Shape |
|---|---|
| Input | 465 access points, scaled as (RSSI code − training mean) / 105, so every AP has the same scale, values in about [−1, 1] |
| Shared trunk | 465 → 256 → 128 → 64, ReLU |
| Classification head | 64 → 64 → 13, softmax (building-floor class) |
| Position head | 64 → 64 → 2, linear (longitude and latitude, centred and divided by one common scale of 97.5 m) |

**Loss:** cross-entropy + 10 × squared position error + 10⁻⁴ × sum of squared weights. **Training:** Adam (learning rate 10⁻³, batches of 256). The learning rate is cut to 30% after 5 epochs without improvement, and training stops after 15. The epoch with the lowest validation loss is kept. During training, each detected access point is switched to "not detected" with probability 10% (input masking), so the network learns to cope with access points a phone misses.

**Pretraining.** A denoising autoencoder (465 → 256 → 128 → 64 → 128 → 256 → 465) learns to reconstruct a clean scan from a copy with 20% of its detected access points switched off. Its encoder (the first three layers) becomes the starting point of the trunk.

**Early stopping never uses the data being evaluated.** Every training set gives up 15% of its reference points for early stopping.

**Method 3** is the average of three networks trained with different random seeds: their class probabilities and their positions are averaged.

## How the settings were chosen (`tune_nn.py`)

The settings were chosen on the training file only, with 20% of its reference points held out (a split different from the CV folds), changing one setting at a time. The test file was not used.

| Setting | Class error | Mean position error |
|---|---|---|
| **Chosen settings** | 1.86% | 9.59 m |
| Dropout 0.1 / 0.2 | 2.20% / 3.77% | 12.68 / 15.50 m |
| Position-loss weight 1 / 3 / 30 | 1.57% / 1.59% / 1.91% | 12.25 / 10.54 / 9.29 m |
| Weight decay 10⁻⁵ / 10⁻³ | 1.93% / 1.86% | 9.69 / 9.60 m |
| No input masking / masking 0.25 | 2.10% / 2.30% | 10.06 / 9.95 m |
| Per-AP z-score scaling | 4.62% | 15.86 m |
| No pretraining | 1.66% | 9.17 m |

- **Dropout badly hurts the position:** the random noise it adds makes precise coordinates impossible, so the network is regularised by weight decay, early stopping and input masking instead.
- **The position-loss weight trades the two tasks:** a larger weight improves position and worsens the class; 10 is a compromise.
- **Per-AP z-scores fail:** an AP detected only a few times gets a tiny standard deviation, so its values become huge (up to 139).
- The full table is in `results/tuning.md`.

## Results

### Grouped 5-fold CV (same folds as Methods 1 and 2; one network per fold)

| | Building-floor error | Mean position error |
|---|---|---|
| Pretrained | 2.18% ± 0.42 | 8.57 ± 0.23 m |
| Random initialisation | 1.83% ± 0.54 | 7.98 ± 0.25 m |
| *Method 2, forest* | *3.20%* | *8.9 m* |
| *Method 1, best linear* | *2.37%* | *14.3 m* |

### Test file

| | Floor accuracy | Mean / median / 90th pct. position error |
|---|---|---|
| Pretrained, single networks (3 seeds) | 91.6% / 92.6% / 92.3% | 9.64 / 9.72 / 9.77 m |
| **Method 3: average of the 3 pretrained networks** | **93.0%** (building 99.8%) | **9.2 / 7.1 / 18.0 m** |
| Random init., average of 3 networks | 92.2% | 9.0 m |

All methods on the test file (`results/comparison_all.md`):

| | Method 1 (linear) | Method 2 (forest) | Method 3 (network) | Forest + network |
|---|---|---|---|---|
| Building accuracy | 99.8% | 100.0% | 99.8% | 100.0% |
| Floor accuracy | 90.3% | 90.0% | **93.0%** | 92.3% |
| Building-floor CV error | 2.37% | 3.20% | **2.18%** | – |
| Position: mean error | 17.3 m | 11.0 m | **9.2 m** | 9.4 m |
| Position: median error | 13.7 m | 7.7 m | 7.1 m | 7.1 m |
| Position: 90th percentile | 33.0 m | 23.9 m | **18.0 m** | 18.9 m |
| Position: CV mean error | 14.3 m | 8.9 m | **8.6 m** | – |

### Main findings

- **The network is the best method on both tasks.**
  - **Floor:** 93.0% accuracy, against about 90% for the other two. The gain is mostly in building 1, the weak building for every method (87.3% floor accuracy, against about 79–80%). On its floor 1, 116 of 143 scans are correct, against 96 for the forest and 95 for the linear model.
  - **Position:** 9.2 m mean, against 11.0 m for the forest. The median is almost the same (7.1 against 7.7 m). The gain is in the **large errors**: only 7.6% of test scans are more than 20 m off, against 13.3% for the forest, and the 90th percentile drops from 23.9 to 18.0 m. It is better in buildings 1 and 2 (10.1 and 10.9 m against 12.8 and 14.8 m) and about equal in building 0 (7.9 against 8.1 m).
- **Pretraining does not help with all labels.** In CV and on the test file, the randomly initialised network is as good or slightly better, and it trains about 6 times faster (no pretraining step). With 19,227 labelled scans, learning a representation from the fingerprints alone adds nothing that supervised training cannot learn itself.
- **Pretraining helps only when labels are very scarce** (`nn_label_efficiency.png`, test file, mean of 2 seeds): with labels for 2% of the reference points it lowers the position error from 47.3 to 42.0 m. At 5% and above, the two are within noise, and pretraining is even worse at 10%. The class error never benefits.
- **The autoencoder code is a worse summary than PCA.** PCA with 64 components reconstructs the scans with about half the error of the 64-number autoencoder code (4.6 against 8.0 × 10⁻⁴ on the test file); PCA needs only 32 components to match the autoencoder. Given the same small network on top of each frozen 64-number representation, PCA gives better floor accuracy (92.8% against 89.1%) and a slightly worse position (15.1 against 14.5 m). Both are much worse than training the whole network (9.2 m), so the network's advantage comes from learning features for the task, not from compressing the input. One reason: the denoising autoencoder is trained to fill in missing access points, not just to reconstruct, and it stops after about 40 epochs.
- **Forest + network** (equal-weight average, fixed in advance) has the same median (7.1 m) but a slightly worse mean (9.4 m) and floor accuracy (92.3%) than the network alone. The two methods' errors are correlated (0.59), so averaging cancels less than hoped.
- **The CV-to-test gap remains**: 2.2% against 7.0% class error and 8.6 against 9.2 m. The new user and phones affect every method.
- **Training time, one CPU core** (`run_nn_timing.py`): 72 s pretraining plus 53 s training (56 epochs, 0.94 s each); prediction of all 1,111 test scans takes 33 ms. Without pretraining one network trains in about 20 s with all cores.

## Figures (`figures/`)

| File | Shows |
|---|---|
| `nn_pretraining.png` | Autoencoder training curves; reconstruction error of PCA vs number of components, with the autoencoder at 64 |
| `nn_learning_curves.png` | Early-stopping-set error per epoch, pretrained vs random, with the kept epoch circled |
| `nn_pretrained_vs_random.png` | CV (mean ± SE and folds) and test (3 seeds and their average) for both initialisations |
| `nn_confusion_matrix.png` | Test-set confusion matrix of Method 3 |
| `nn_error_cdf.png` | Cumulative test position error of all methods and the combination |
| `nn_prediction_map.png` | Predicted test positions: forest vs network |
| `nn_label_efficiency.png` | Test errors when only 2–50% of the reference points have labels |

## Checks (`check_nn.py`)

1. Backpropagation of the multi-task network, including dropout and the L2 penalty, matches central finite differences (relative error about 10⁻⁸).
2. The same for the autoencoder.
3. Adam reaches the exact minimiser of a convex quadratic.
4. A **linear** autoencoder trained by gradient descent finds the same subspace as PCA (principal angle 0.001°) with the same reconstruction error. This is the known link between autoencoders and PCA, and it tests the autoencoder end to end.
5. The network fits a tiny training set perfectly, and its probabilities sum to 1.
6. Input masking switches off about 25% of detected access points and never touches undetected ones; dropout keeps the mean activation and does nothing at test time.
7. Copying the pretrained encoder into the trunk reproduces the encoder's output exactly.

In checks 1–2 the biases are set to small random values: with all biases at 0, a unit whose inputs are all dropped sits exactly on the ReLU's kink, where a finite difference is not a derivative.
