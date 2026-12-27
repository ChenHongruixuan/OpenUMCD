# Datasets

Eleven image pairs, the ones that are used in the papers of SR-GCAE, FD-MCD and IM4CD. `python -m umcd list` shows them, and `umcd.load('shuguang')` loads one.

| Name | Before | After | Pixels | Changed (%) | Dates | Place | Change | Used in |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| `shuguang` | Radarsat-2 (SAR) | Google Earth (RGB) | 593 x 921 | 4.6 | June 2008 / September 2012 | Dongying, China | new buildings on farmland | SR-GCAE, FD-MCD, IM4CD |
| `river` | Radarsat-2 (SAR) | Landsat-7 (panchromatic) | 343 x 291 | 3.4 | June 2008 / September 2010 | Yellow River, China | bank erosion | SR-GCAE, FD-MCD |
| `farmland` | Radarsat-2 (SAR, 1 look) | Radarsat-2 (SAR, 4 looks) | 291 x 306 | 5.9 | June 2008 / June 2009 | Eastern China | farmland reclamation | SR-GCAE, FD-MCD |
| `texas` | Landsat-5 (7 bands) | EO-1 ALI (10 bands) | 1534 x 808 | 10.6 | August 2011 / September 2011 | Texas, USA | forest fire | SR-GCAE, FD-MCD |
| `sardinia` | Landsat-5 (near infrared) | Google Earth (RGB) | 300 x 412 | 6.2 | September 1995 / July 1996 | Sardinia, Italy | lake overflow | FD-MCD |
| `hanyang` | GaoFen-2 (4 bands) | GaoFen-2 (4 bands) | 1000 x 1000 | 12.4 | April 2016 / September 2016 | Wuhan, China | urban development | SR-GCAE |
| `toulouse_a` | TerraSAR-X (SAR) | Pleiades (panchromatic) | 2600 x 4404 | 8.0 | February 2009 / July 2013 | Toulouse, France | construction | IM4CD |
| `toulouse_b` | Pleiades (RGB) | WorldView-2 (RGB) | 2000 x 2000 | 15.2 | May 2012 / July 2013 | Toulouse, France | construction | IM4CD |
| `aachen` | OpenStreetMap (map) | aerial photo (RGB) | 1000 x 1000 | 31.5 | May 2023 / November 2022 | Aachen, Germany | map differs from image | IM4CD |
| `bright_congo` | VHR optical | VHR SAR | 1024 x 1024 | 19.2 | 2021 | Goma, DR Congo | volcanic eruption | IM4CD |
| `bright_noto` | VHR optical | VHR SAR | 1024 x 1024 | 17.7 | 2024 | Noto, Japan | earthquake and fire | IM4CD |

* **Hanyang**: the reference labels only a part of the image (`valid.png`), and only this part counts in the scores.
* **Aachen**: a map and a photo of almost the same time. The changes are the places where the two do not agree.
* **BRIGHT**: only destroyed buildings count as changes.

## Format

```
data/<name>
├── t1.tif       # image before, original values, any number of bands
├── t2.tif       # image after
├── gt.png       # reference: 0 = unchanged
├── valid.png    # only if a part of the image has no reference: 0 = does not count
└── info.json    # "types": "sar" or "opt" for each image; the rest is a description
```

A new folder of this form is a new dataset. Only `t1.tif`, `t2.tif` and `info.json` with `{"types": [...]}` are needed. An optional entry `"show"` gives the bands of the two images for red, green and blue in the pictures, counted from 0. For example, `"show": [[3, 2, 1], [5, 3, 2]]`. To keep your data somewhere else, set the environment variable `UMCD_DATA` to that folder.

## Sources and licences

The images belong to their providers. Please cite the reference when you use a dataset, and check the licence at the source before you pass it on.

| Name | Obtained from | Please cite | Licence stated by the source |
| :--- | :--- | :--- | :--- |
| `shuguang` | this repo | [Chen et al., 2022](https://doi.org/10.1109/TGRS.2022.3229027) | not stated |
| `river` | [LPEM](https://github.com/yulisun/LPEM), dataset#7 | [Sun et al., 2024](https://doi.org/10.1109/TNNLS.2024.3401696) | not stated |
| `farmland` | [LPEM](https://github.com/yulisun/LPEM), dataset#13 | [Sun et al., 2024](https://doi.org/10.1109/TNNLS.2024.3401696) | not stated |
| `texas` | [Zenodo](https://zenodo.org/records/8046719) | [Volpi et al., 2015](https://doi.org/10.1016/j.isprsjprs.2015.02.005) | CC BY 4.0 |
| `sardinia` | [LPEM](https://github.com/yulisun/LPEM), dataset#8 | [Sun et al., 2024](https://doi.org/10.1109/TNNLS.2024.3401696) | not stated |
| `hanyang` | [KPCAMNet](https://github.com/ChenHongruixuan/KPCAMNet) | [Wu et al., 2022](https://doi.org/10.1109/TCYB.2021.3086884) | not stated |
| `toulouse_a` | [FPMS](http://www-labs.iro.umontreal.ca/~mignotte/), Img6 | [Mignotte, 2020](https://doi.org/10.1109/TGRS.2020.2986239) | not stated |
| `toulouse_b` | [FPMS](http://www-labs.iro.umontreal.ca/~mignotte/), Img7 | [Mignotte, 2020](https://doi.org/10.1109/TGRS.2020.2986239) | not stated |
| `aachen` | [OpenMapCD](https://zenodo.org/records/14028095), aachen_4 | [OpenMapCD](https://zenodo.org/records/14028095) | CC BY 4.0 |
| `bright_congo` | [BRIGHT](https://zenodo.org/records/14619797), congo-volcano_00000093 | [Chen et al., 2025](https://doi.org/10.5194/essd-17-6217-2025) | optical image and labels CC BY-NC 4.0, SAR image CC BY 4.0 |
| `bright_noto` | [BRIGHT](https://zenodo.org/records/14619797), noto-earthquake_00000038 | [Chen et al., 2025](https://doi.org/10.5194/essd-17-6217-2025) | optical image and labels CC BY-NC 4.0, SAR image CC BY 4.0 |
