# Indoor localization from Wi-Fi fingerprints

**[Open the 3D viewer](https://bdamoba.github.io/indoor-localization/)**

GPS fails indoors, but a phone still hears nearby Wi-Fi access points. This project finds the phone's building, floor and position from those signal strengths alone.

By Berkay Deniz Akırmak and Alp Eren Eşiyok. Term project for EEE 485, Statistical Learning and Data Analytics, Bilkent University, Fall 2026.

## Results on 1,111 test scans

| Method | Right floor | Mean position error |
|---|---|---|
| Linear models | 90.3% | 17.3 m |
| Random forest | 90.0% | 11.0 m |
| Neural network | **93.0%** | **9.2 m** |

All three methods are implemented from scratch in NumPy. This repository holds the viewer only.

## The viewer

It replays the test scans in a 3D model of three university buildings and shows where each method places the phone. You can switch access points off, and the neural network runs again in your browser. It is a replay of recorded scans, not live tracking. `index.html` also works offline.

The viewer was built with Claude.

## Credits

- Data: Torres-Sospedra, Montoliu, Martínez-Usó, Arnau and Avariento (2014), UJIIndoorLoc, UCI Machine Learning Repository, https://doi.org/10.24432/C5MS59, CC BY 4.0. Cleaned and converted for the viewer.
- Building footprints: © OpenStreetMap contributors, ODbL.
- 3D library: three.js r128, MIT licence.
