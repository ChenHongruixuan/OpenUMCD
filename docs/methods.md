# How the methods work

All methods take two co-registered images from different sensors and return a change map, without any training data. They differ in what they
compare, because pixel values of different sensors cannot be compared directly.

- [SR-GCAE](#sr-gcae), [FD-MCD](#fd-mcd), [IM4CD](#im4cd): our methods, step by step
- [Other methods](#other-methods)
- [Main parameters](#main-parameters)

## SR-GCAE

*H. Chen, N. Yokoya, C. Wu, B. Du. Unsupervised Multimodal Change Detection Based on Structural Relationship Graph Representation Learning.
IEEE TGRS 60, 2022.* · [code](../umcd/methods/srgcae.py)

**Idea.** Pixels that look alike before a change still look alike after it, whatever the sensor. So the relations between pixels are compared
instead of the pixel values.

1. **Objects.** Both images are stacked and segmented together with SLIC, at three scales (500, 1500 and 4500 objects).
2. **Alignment.** One linear map per image gives both the same channels, signs and scales. It is estimated on the object means, using the 80 %
   of the area that agrees best.
3. **Graphs.** 32 pixels are drawn from every object. They are the vertices of a fully connected graph whose edges are the pixel affinities.
4. **Local difference.** A graph convolutional autoencoder that both images share is trained to reproduce the edges of all graphs. The difference
   of the representations of an object in both images says how much its inner structure has changed.
5. **Nonlocal difference.** A second network of the same form is trained to reproduce the vertices of the original images. For every object, the most
   similar objects are searched in one image; if they are not similar in the other image, the object has changed.
6. **Fusion.** Both maps are averaged over the scales and added, weighted by their variance.
7. **Change map.** Otsu threshold with two or three classes, closing, and opening by reconstruction.

**Improvements in this version**

- alignment of the two images before their representations are compared
- a vertex reconstruction term in the local branch
- three object scales, and open-source segmentation
- training in batches: a few seconds per image pair on a CPU

## FD-MCD

*H. Chen, N. Yokoya, M. Chini. Fourier domain structural relationship analysis for unsupervised multimodal change detection. ISPRS JPRS 198,
2023.* · [code](../umcd/methods/fdmcd.py)

**Idea.** The amplitude spectrum of a small window describes its structure and depends less on the sensor than the pixel values. The same holds
for the spectrum of a graph of objects.

1. **Input.** Images with more than about 0.6 million pixels are reduced. Both images are segmented together with SLIC (400 to 1500 objects) and
   aligned as in SR-GCAE.
2. **Local difference.** Fourier amplitudes of the *w* x *w* window around every pixel, compared between the images. Each frequency is one box
   filter, so all windows are transformed at once.
3. **Nonlocal difference.** The mean amplitudes of the objects are the signal on one Gaussian graph per image. Each signal is filtered in the graph
   Fourier domain (first *S* modes, Chebyshev filter of order *K*) with its own graph and with that of the other image. Where the structure is
   unchanged, both give the same. Objects that look changed lose their edges, and the step is repeated once.
4. **Fusion in the frequency domain.** Low frequencies of both maps are weighted by their variance. High frequencies come from the map that is
   smoother at that place.
5. **Change map.** Otsu threshold with two or three classes, closing, and opening by reconstruction.

**Improvements in this version**

- alignment of the two images before the comparison
- window spectra from running sums: a few seconds per image pair
- open-source segmentation
- a threshold with two or three classes and a morphological filter in the last step

## IM4CD

*H. Chen, C. Lan, J. Song, D. Ibañez, J. Xia, K. Schindler, N. Yokoya. Multimodal remote sensing change detection: An image matching perspective.
ISPRS JPRS 233, 2026.* · [code](../umcd/methods/im4cd.py)

**Idea.** An unchanged place can be matched between the two images, even across sensors. A changed place cannot. This also makes the method robust
to registration errors.

1. **Features.** Oriented gradients (CFOG) describe the structure of both images independently of the sensor.
2. **Points.** Corners are detected in both images, so that structures that appeared and structures that disappeared are both covered.
3. **Matching.** A template around every point is searched in the other image. The working scale and the size of the template are increased until at
   least half of the points agree with one transformation.
4. **Changed points.** One projective transformation is fitted, and the points with the largest residuals are dropped until the rest agrees within
   *tau* pixels. Dropped points are changed.
5. **From points to superpixels.** A classifier trained on the superpixels with points, the matching response of every pixel and the share of
   changed points nearby give the probability of change of each of the 3000 superpixels.
6. **Random field.** Neighbouring superpixels, and superpixels that look alike in one image, should get the same label if they are also related in
   the other image. One graph cut gives the change map.

**Improvements in this version**

- automatic choice of the working scale and the size of the template
- the matching response of every pixel and the changed points nearby support the classifier
- grey values in the description of the superpixels
- a threshold that adapts to the distribution of the probabilities
- optional unchanged samples from the superpixels without feature points

## Other methods

| Method | How it works | Paper |
| :--- | :--- | :--- |
| [AMD-RF](../umcd/methods/amdrf.py) | Patches with equal affinity matrices in both images are taken as unchanged. They train a random forest that predicts each image from the other; the prediction errors are the changes. | Luppino et al., [Unsupervised Image Regression for Heterogeneous Change Detection](https://doi.org/10.1109/TGRS.2019.2930348), IEEE TGRS 57, 2019 |
| [FPMS](../umcd/methods/fpms.py) | The first image is encoded by its own self-similarity (fractal coding) and decoded on the second one. The result is the second image without changes. | Mignotte, [A Fractal Projection and Markovian Segmentation-Based Approach for Multimodal Change Detection](https://doi.org/10.1109/TGRS.2020.2986239), IEEE TGRS 58, 2020 |
| [CICM](../umcd/methods/cicm.py) | A small filter with circular symmetry maps each image to the other one. It is estimated on the pixels that look unchanged; the mapping errors are the changes. | Touati et al., [A Circular Invariant Convolution Model-Based Mapping for Multimodal Change Detection](https://doi.org/10.25046/aj0505155), ASTES Journal 5, 2020 |
| [NACCL](../umcd/methods/naccl.py) | For every pixel, places with similar surroundings are searched in the first image. Their grey levels in the second image say what to expect there; unlikely values are changes. | Mignotte, [MRF Models Based on a Neighborhood Adaptive Class Conditional Likelihood For Multimodal Change Detection](https://doi.org/10.5772/acrt.02), AI, Computer Science and Robotics Technology, 2022 |
| [M3CD](../umcd/methods/m3cd.py) | Two pixels are as different in one image as in the other, unless one of them has changed. A Markov model on pairs of pixels finds the labels that fit best. | Touati et al., [Multimodal Change Detection in Remote Sensing Images Using an Unsupervised Pixel Pairwise-Based Markov Random Field Model](https://doi.org/10.1109/TIP.2019.2933747), IEEE TIP 29, 2020 |
| [NPSG](../umcd/methods/npsg.py) | The patches most similar to a patch in one image should be similar to it in the other image. | Sun et al., [Nonlocal patch similarity based heterogeneous remote sensing change detection](https://doi.org/10.1016/j.patcog.2020.107598), Pattern Recognition 109, 2021 |
| [INLPG](../umcd/methods/inlpg.py) | NPSG with similar patches from the whole image. The change levels of both directions are fused by wavelets. | Sun et al., [Structure Consistency-Based Graph for Unsupervised Change Detection With Homogeneous and Heterogeneous Remote Sensing Images](https://doi.org/10.1109/TGRS.2021.3053571), IEEE TGRS 60, 2022 |
| [IRG-McS](../umcd/methods/irgmcs.py) | The same idea with superpixels. A Markov co-segmentation finds the changed ones, which are left out as neighbours in the next iteration. | Sun et al., [Iterative Robust Graph for Unsupervised Change Detection of Heterogeneous Remote Sensing Images](https://doi.org/10.1109/TIP.2021.3093766), IEEE TIP 30, 2021 |
| [SCASC](../umcd/methods/scasc.py) | A graph of similar superpixels describes the structure of one image. The other image is changed at as few superpixels as possible until it has this structure; what had to be changed is the change. | Sun et al., [Sparse-Constrained Adaptive Structure Consistency-Based Unsupervised Image Regression for Heterogeneous Remote-Sensing Change Detection](https://doi.org/10.1109/TGRS.2021.3110998), IEEE TGRS 60, 2022 |
| [VDF-HCD](../umcd/methods/vdfhcd.py) | An image is a signal on the graph of its superpixels. Each image is filtered with its own graph and with that of the other image; the results are equal where nothing has changed. | Sun et al., [Graph Signal Processing for Heterogeneous Change Detection](https://doi.org/10.1109/TGRS.2022.3221489), IEEE TGRS 60, 2022 |
| [AGSCC](../umcd/methods/agscc.py) | Image regression as in SCASC, with a graph that is learned together with the regression and a second regression back to the first image. | Sun et al., [Image Regression With Structure Cycle Consistency for Heterogeneous Change Detection](https://doi.org/10.1109/TNNLS.2022.3184414), IEEE TNNLS 35, 2024 |
| [SRF](../umcd/methods/srf.py) | Image regression in both directions at the same time. A superpixel that has changed in one direction is more likely to have changed in the other one. | Sun et al., [Structural Regression Fusion for Unsupervised Multimodal Change Detection](https://doi.org/10.1109/TGRS.2023.3294884), IEEE TGRS 61, 2023 |

## Main parameters

`reduce` is available for all methods: with `reduce=4`, a method runs on images that are four times smaller.

| Method | Parameter | Meaning |
| :--- | :--- | :--- |
| SR-GCAE | `scales` | numbers of objects |
| | `align` | alignment of the two images: `cca`, `band` or `both` |
| FD-MCD | `window`, `modes`, `order` | *w*, *S* and *K* of the paper |
| | `scales` | number of objects |
| IM4CD | `points`, `tau` | number of feature points, residual threshold |
| | `template`, `radius`, `scale` | size of the template, search radius, working scale |
| | `alpha`, `beta` | weights of the local and the nonlocal relationships in the random field |
| | `background`, `outline` | weight of the superpixels without feature points as unchanged samples; image that the superpixels follow (`both`, `first` or `second`) |
| SR-GCAE, FD-MCD, NPSG, INLPG, AMD-RF | `classes`, `close`, `open` | Otsu classes (2 or 3) and sizes of the morphological filters |
| IRG-McS, SCASC, VDF-HCD, AGSCC, SRF | `superpixels`, `balance` | number of superpixels; weight of the data in the segmentation (the smaller, the smoother the map) |
| NPSG, INLPG | `patch` | half width of the patches |
| NPSG | `search` | half width of the search window |
| FPMS, CICM, NACCL, M3CD | `min_region` | smallest region of the change map, in pixels |
| CICM, NACCL, M3CD | `side` | size to which large images are reduced |
| FPMS, NACCL, SCASC, AGSCC | `swap`, `backward` | which of the two images comes first |
| the methods of Sun et al. | `log`, `clip` | logarithm of SAR images; percent of the brightest and darkest pixels that are cut |

All parameters are explained in the `Config` class at the top of each file.
