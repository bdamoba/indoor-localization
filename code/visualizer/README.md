# 3D viewer

**This viewer was built with AI assistance (Claude).**

It replays the 1,111 test scans of UJIIndoorLoc in a 3D model of the three buildings. It shows the true position next to the guesses of the linear models, the random forest, the neural network, and the forest and network together. You can switch access points off or weaken all signals, and the network runs again in the browser. It is a replay of recorded scans, not live tracking.

The finished viewer is `index.html` at the top of this repository.

## Files

| File | What it does |
|---|---|
| `build_app.py` | Collects the saved results of all methods and writes the viewer (a few seconds, NumPy only) |
| `train_final_networks.py` | Trains the three final networks and saves their weights (about 7 minutes) |
| `template.html` | The page and its code |
| `campus.json` | Building footprints, traced from OpenStreetMap (© OpenStreetMap contributors, ODbL) |
| `weights/` | Network weights used in the browser, and `check.json` with their test scores |
| `lib/` | three.js r128 (MIT License) |

## How to build

Keep this folder next to `ujiloc`, `ujiloc_rf` and `ujiloc_nn`, with the two dataset files in `ujiloc/data/`. Then:

```
python3 build_app.py
```

This writes `Indoor_Localization_3D.html`, one file that works offline.

## Notes

- The replay uses the saved predictions behind the report.
- `run_nn.py` does not save network weights, so the interactive part uses networks trained again with `train_final_networks.py`. They reach 92.7% floor accuracy and a 9.4 m mean error, against 93.0% and 9.2 m in the report. Small differences like this come from rounding on different machines.
- Floor spacing is stretched so that every floor is visible.
- The dataset does not contain access point positions. Each access point is drawn where the training scans hear it strongest. Those heard in several buildings are not drawn.
- The dataset's coordinates are web map metres (EPSG:3857), 1.305 times longer than metres on the ground at this latitude.
