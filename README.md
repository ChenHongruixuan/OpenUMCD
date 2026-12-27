<div align="center">
<h1 align="center">🛰️OpenUMCD🛰️</h1>

<h3>Start here for unsupervised multimodal change detection:<br>15 methods and 11 datasets, ready to run</h3>

[Hongruixuan Chen](https://scholar.google.ch/citations?user=XOk4Cf0AAAAJ&hl=zh-CN&oi=ao)

[![SR-GCAE](https://img.shields.io/badge/IEEE_TGRS_2022-SR--GCAE-cyan)](https://doi.org/10.1109/TGRS.2022.3229027) [![FD-MCD](https://img.shields.io/badge/ISPRS_JPRS_2023-FD--MCD-blue)](https://doi.org/10.1016/j.isprsjprs.2023.03.004) [![IM4CD](https://img.shields.io/badge/ISPRS_JPRS_2026-IM4CD-green)](https://doi.org/10.1016/j.isprsjprs.2026.02.004) [![License](https://img.shields.io/badge/License-Apache_2.0-yellow)](LICENSE)

[**Overview**](#overview) | [**Methods**](#methods) | [**Datasets**](data/README.md) | [**Get Started**](#get-started) | [**Benchmark**](#benchmark) | [**Common Issues**](#common-issues)

</div>

## 🛎️Updates
* **` Dec 27th, 2026`**: The first version of OpenUMCD is online. You are warmly welcome to use it!!

<a name="overview"></a>
## 🔭Overview

* **[15 methods](#methods), one interface**: our SR-GCAE, FD-MCD and IM4CD, and twelve methods by other authors, all in Python.
* **[11 datasets](data/README.md) included** (about 70 MB): SAR-optical, SAR-SAR, optical-optical and map-optical pairs, among them two disaster scenes from [BRIGHT](https://github.com/ChenHongruixuan/BRIGHT).
* **No training data, no GPU**: most runs take a few seconds on a CPU.
* **Improved versions of our methods**: the frameworks of the papers, with [higher accuracy and speed](docs/methods.md).

<p align="center">
  <img src="./docs/overview.png" alt="change maps" width="97%">
</p>
<p align="center">Our three methods on four of the datasets. White: change found, red: false alarm, blue: missed. All change maps are <a href="docs/benchmark.md">here</a>.</p>

<a name="methods"></a>
## 🧩Supported Methods

| Method | Name in commands | Paper | Original code |
| :--- | :--- | :--- | :--- |
| **SR‑GCAE** | `srgcae` | [Unsupervised Multimodal Change Detection Based on Structural Relationship Graph Representation Learning](https://doi.org/10.1109/TGRS.2022.3229027), IEEE TGRS 2022 | this repo |
| **FD‑MCD** | `fdmcd` | [Fourier domain structural relationship analysis for unsupervised multimodal change detection](https://doi.org/10.1016/j.isprsjprs.2023.03.004), ISPRS JPRS 2023 | this repo |
| **IM4CD** | `im4cd` | [Multimodal remote sensing change detection: An image matching perspective](https://doi.org/10.1016/j.isprsjprs.2026.02.004), ISPRS JPRS 2026 | this repo |
| AMD‑RF | `amdrf` | [Unsupervised Image Regression for Heterogeneous Change Detection](https://doi.org/10.1109/TGRS.2019.2930348), IEEE TGRS 2019 | [Heterogeneous_CD](https://github.com/llu025/Heterogeneous_CD/tree/master/legacy/Image_Regression) |
| FPMS | `fpms` | [A Fractal Projection and Markovian Segmentation-Based Approach for Multimodal Change Detection](https://doi.org/10.1109/TGRS.2020.2986239), IEEE TGRS 2020 | [FPMSMCD](http://www-labs.iro.umontreal.ca/~mignotte/ResearchMaterial/index.html#FPMSMCD) |
| CICM | `cicm` | [A Circular Invariant Convolution Model-Based Mapping for Multimodal Change Detection](https://doi.org/10.25046/aj0505155), ASTES Journal 2020 | [CICMMCD](http://www-labs.iro.umontreal.ca/~mignotte/ResearchMaterial/index.html#CICMMCD) |
| NACCL | `naccl` | [MRF Models Based on a Neighborhood Adaptive Class Conditional Likelihood For Multimodal Change Detection](https://doi.org/10.5772/acrt.02), ACRT 2022 | [NACCL](http://www-labs.iro.umontreal.ca/~mignotte/ResearchMaterial/index.html#NACCL) |
| M3CD | `m3cd` | [Multimodal Change Detection in Remote Sensing Images Using an Unsupervised Pixel Pairwise-Based Markov Random Field Model](https://doi.org/10.1109/TIP.2019.2933747), IEEE TIP 2020 | [M3CD](http://www-labs.iro.umontreal.ca/~mignotte/ResearchMaterial/index.html#M3CD) |
| NPSG | `npsg` | [Nonlocal patch similarity based heterogeneous remote sensing change detection](https://doi.org/10.1016/j.patcog.2020.107598), Pattern Recognition 2021 | [NPSG](https://github.com/yulisun/NPSG) |
| INLPG | `inlpg` | [Structure Consistency-Based Graph for Unsupervised Change Detection With Homogeneous and Heterogeneous Remote Sensing Images](https://doi.org/10.1109/TGRS.2021.3053571), IEEE TGRS 2022 | [INLPG](https://github.com/yulisun/INLPG) |
| IRG‑McS | `irgmcs` | [Iterative Robust Graph for Unsupervised Change Detection of Heterogeneous Remote Sensing Images](https://doi.org/10.1109/TIP.2021.3093766), IEEE TIP 2021 | [IRG-McS](https://github.com/yulisun/IRG-McS) |
| SCASC | `scasc` | [Sparse-Constrained Adaptive Structure Consistency-Based Unsupervised Image Regression for Heterogeneous Remote-Sensing Change Detection](https://doi.org/10.1109/TGRS.2021.3110998), IEEE TGRS 2022 | [SCASC](https://github.com/yulisun/SCASC) |
| VDF‑HCD | `vdfhcd` | [Graph Signal Processing for Heterogeneous Change Detection](https://doi.org/10.1109/TGRS.2022.3221489), IEEE TGRS 2022 | [HCD-GSP](https://github.com/yulisun/HCD-GSP) |
| AGSCC | `agscc` | [Image Regression With Structure Cycle Consistency for Heterogeneous Change Detection](https://doi.org/10.1109/TNNLS.2022.3184414), IEEE TNNLS 2024 | [AGSCC](https://github.com/yulisun/AGSCC) |
| SRF | `srf` | [Structural Regression Fusion for Unsupervised Multimodal Change Detection](https://doi.org/10.1109/TGRS.2023.3294884), IEEE TGRS 2023 | [SRF](https://github.com/yulisun/SRF) |

Our methods are in bold. [This page](docs/methods.md) explains how all of them work.

<a name="get-started"></a>
## 🗝️Let's Get Started!
### `A. Installation`

```bash
git clone https://github.com/ChenHongruixuan/OpenUMCD.git
cd OpenUMCD
conda create -n umcd python=3.12
conda activate umcd
pip install -e .
```

Tested on Linux with Python 3.12. PyTorch is only needed for SR-GCAE, and its small CPU version is enough. To get that one, run `pip install torch --index-url https://download.pytorch.org/whl/cpu` before the last line.

### `B. Run a Method on a Dataset`

```bash
python -m umcd run <method> <dataset>
python -m umcd run im4cd shuguang      # for example
python -m umcd run all shuguang        # all methods
```

| | Names |
| :--- | :--- |
| `<method>` | `srgcae`, `fdmcd`, `im4cd`, `amdrf`, `fpms`, `cicm`, `naccl`, `m3cd`, `npsg`, `inlpg`, `irgmcs`, `scasc`, `vdfhcd`, `agscc`, `srf` |
| `<dataset>` | `shuguang`, `river`, `farmland`, `texas`, `sardinia`, `hanyang`, `toulouse_a`, `toulouse_b`, `aachen`, `bright_congo`, `bright_noto` |

`python -m umcd list` shows them with a short description. Each run prints OA, F1 and Kappa, and saves the change map and an overview picture in `results/<dataset>/`.

### `C. Run It on Your Own Images`

```bash
python -m umcd run fdmcd before.tif after.tif --types sar opt
```

`--types` tells for each image whether it is a SAR image (`sar`) or anything else (`opt`). The two images must be co-registered and have the same size; the number of bands does not matter. GeoTIFF, PNG, JPEG and NPY files work, and a GeoTIFF gives a georeferenced change map.

### `D. Use It in Python`

```python
import umcd

pair = umcd.load('shuguang')                      # one of the datasets
result = umcd.detect(pair, 'im4cd')               # result['change_map'], result['difference'], ...
result = umcd.detect(pair, 'fdmcd', window=9)     # with another value of a parameter

print(umcd.evaluate(result['change_map'], pair))  # OA, F1, KC, ...
umcd.overview(pair, result, 'overview.png')       # a picture of everything

pair = umcd.read('before.tif', 'after.tif', types=('sar', 'opt'))    # your own images
```

### `E. Tune and Compare`

```bash
python -m umcd tune fdmcd shuguang --grid window=3,7,15 modes=50,100   # try parameters
python -m umcd benchmark --out scores.csv                              # all methods on all datasets
```

See the [main parameters](docs/methods.md#main-parameters) of all methods. The benchmark takes about 10 minutes.

### `F. Add Your Own Method or Dataset`

**A method** is one file in `umcd/methods/`, for example `mymethod.py`. It is found automatically: `python -m umcd run mymethod shuguang`.

```python
from dataclasses import dataclass
import numpy as np

INFO = dict(name='MyMethod', venue='', doi='', idea='normalised difference')

@dataclass
class Config:
    threshold: float = 2.0

def run(pair, cfg=Config()):
    a, b = (img.astype(float).mean(2) for img in (pair.t1, pair.t2))
    d = np.abs((a - a.mean()) / a.std() - (b - b.mean()) / b.std())
    return dict(change_map=d > cfg.threshold, difference=d)
```

**A dataset** is one folder in `data/` with `t1.tif`, `t2.tif`, `gt.png` (0 = unchanged) and `info.json`, which only needs `{"types": ["sar", "opt"]}`.

<a name="benchmark"></a>
## 📊Benchmark

Kappa of all methods, with settings tuned for each dataset. Bold: the best of all methods. OA, F1, all change maps and the results with the [default settings](docs/benchmark.md#kappa-with-the-default-settings) are [here](docs/benchmark.md).

| Dataset | SR‑GCAE | FD‑MCD | IM4CD | AMD‑RF | FPMS | CICM | NACCL | M3CD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Shuguang | 0.849 | 0.865 | 0.863 | 0.848 | 0.713 | 0.863 | 0.782 | 0.756 |
| River | 0.785 | **0.858** | 0.554 | 0.777 | 0.661 | 0.175 | 0.666 | 0.292 |
| Farmland | 0.885 | **0.907** | 0.808 | 0.889 | 0.804 | 0.819 | 0.825 | 0.719 |
| Texas | 0.949 | **0.957** | 0.913 | 0.956 | 0.920 | 0.956 | 0.952 | 0.893 |
| Sardinia | 0.708 | 0.749 | 0.713 | 0.501 | 0.772 | 0.515 | 0.651 | 0.651 |
| Hanyang | **0.854** | 0.770 | 0.553 | 0.838 | 0.702 | 0.677 | 0.822 | 0.611 |
| Toulouse A | 0.481 | 0.590 | 0.566 | 0.453 | 0.629 | 0.453 | **0.634** | 0.468 |
| Toulouse B | **0.742** | 0.703 | 0.703 | 0.575 | 0.372 | 0.521 | 0.301 | 0.262 |
| Aachen | 0.388 | 0.426 | 0.446 | **0.475** | 0.176 | 0.158 | 0.168 | 0.125 |
| BRIGHT Congo | 0.299 | 0.168 | **0.609** | 0.464 | 0.552 | 0.286 | 0.545 | 0.055 |
| BRIGHT Noto | -0.004 | 0.076 | **0.571** | 0.032 | 0.347 | 0.266 | 0.043 | 0.000 |
| **Average** | 0.631 | 0.643 | **0.664** | 0.619 | 0.604 | 0.517 | 0.581 | 0.439 |

| Dataset | NPSG | INLPG | IRG‑McS | SCASC | VDF‑HCD | AGSCC | SRF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Shuguang | 0.800 | 0.819 | 0.832 | 0.805 | 0.830 | 0.843 | **0.871** |
| River | 0.828 | 0.788 | 0.726 | 0.764 | 0.763 | 0.751 | 0.792 |
| Farmland | 0.888 | 0.888 | 0.799 | 0.797 | 0.820 | 0.792 | 0.862 |
| Texas | 0.844 | 0.910 | 0.939 | 0.924 | 0.932 | 0.936 | 0.955 |
| Sardinia | 0.771 | 0.735 | 0.734 | 0.681 | 0.755 | 0.698 | **0.773** |
| Hanyang | 0.710 | 0.633 | 0.667 | 0.634 | 0.677 | 0.649 | 0.619 |
| Toulouse A | 0.469 | 0.435 | 0.382 | 0.464 | 0.244 | 0.452 | 0.506 |
| Toulouse B | 0.473 | 0.470 | 0.475 | 0.501 | 0.476 | 0.526 | 0.724 |
| Aachen | 0.267 | 0.341 | 0.089 | 0.031 | 0.180 | 0.270 | 0.051 |
| BRIGHT Congo | 0.349 | 0.362 | 0.115 | 0.425 | 0.371 | 0.494 | 0.471 |
| BRIGHT Noto | 0.431 | 0.155 | 0.033 | 0.514 | 0.049 | 0.415 | 0.150 |
| **Average** | 0.621 | 0.594 | 0.526 | 0.595 | 0.554 | 0.621 | 0.616 |

<a name="common-issues"></a>
## 🤔Common Issues

| Issue | Solution |
| :---: | :---: |
| Which method should I take for my images? | Start with SR-GCAE or FD-MCD, or use `all` as the method and compare the change maps. IM4CD also takes images that are not exactly registered. |
| The first run is slow | Numba compiles the code once. The next runs are faster. |
| Out of memory | Use `--set reduce=2` or cut the images into tiles. |

## 📜Reference

If this toolkit contributes to your research, please kindly consider citing our papers and give this repo ⭐️ :)

```
@article{Chen2022SRGCAE,
  title = {Unsupervised Multimodal Change Detection Based on Structural Relationship Graph Representation Learning},
  author = {Chen, Hongruixuan and Yokoya, Naoto and Wu, Chen and Du, Bo},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  volume = {60},
  pages = {1--18},
  year = {2022},
  doi = {10.1109/TGRS.2022.3229027}
}
@article{Chen2023FDMCD,
  title = {Fourier domain structural relationship analysis for unsupervised multimodal change detection},
  author = {Chen, Hongruixuan and Yokoya, Naoto and Chini, Marco},
  journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
  volume = {198},
  pages = {99--114},
  year = {2023},
  doi = {10.1016/j.isprsjprs.2023.03.004}
}
@article{Chen2026IM4CD,
  title = {Multimodal remote sensing change detection: An image matching perspective},
  author = {Chen, Hongruixuan and Lan, Cuiling and Song, Jian and Iba{\~n}ez, Damian and Xia, Junshi and Schindler, Konrad and Yokoya, Naoto},
  journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
  volume = {233},
  pages = {487--501},
  year = {2026},
  doi = {10.1016/j.isprsjprs.2026.02.004}
}
```

Please also cite the [papers of the other methods](docs/methods.md#other-methods) and the [sources of the datasets](data/README.md) that you use.

## 🤝Acknowledgments

NPSG, INLPG, IRG-McS, SCASC, VDF-HCD, AGSCC and SRF follow the code of [Yuli Sun](https://github.com/yulisun), FPMS, CICM, NACCL and M3CD the code of [Max Mignotte](http://www-labs.iro.umontreal.ca/~mignotte/) and Redha Touati, and AMD-RF the paper of [Luigi T. Luppino](https://sites.google.com/view/luppino/data) and colleagues. Many thanks to them, and to everyone who made the datasets public. The licences are listed in [THIRD_PARTY.md](THIRD_PARTY.md) and [data/README.md](data/README.md).

## 🙋Q & A
***For any questions, please feel free to open an [issue](https://github.com/ChenHongruixuan/OpenUMCD/issues).***
