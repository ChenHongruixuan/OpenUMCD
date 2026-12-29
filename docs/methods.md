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
| [SCCN](../umcd/methods/sccn.py) | Each image has a small network, which first learns to restore the image from noisy copies. One of the networks then learns to give the same features as the other one at the pixels that look unchanged. Pixels with a large distance between their features have changed. | Liu et al., [A Deep Convolutional Coupling Network for Change Detection Based on Heterogeneous Optical and Radar Images](https://doi.org/10.1109/TNNLS.2016.2636227), IEEE TNNLS 29, 2018 |
| [X-Net](../umcd/methods/xnet.py) | Two convolutional networks translate the images into each other. Pixels count less in the training the more likely they have changed, which affinity matrices tell at first. The translation errors, smoothed by a conditional random field, are the changes. | Luppino et al., [Deep Image Translation With an Affinity-Based Change Prior for Unsupervised Multimodal Change Detection](https://doi.org/10.1109/TGRS.2021.3056196), IEEE TGRS 60, 2022 |
| [ACE-Net](../umcd/methods/acenet.py) | From the same paper as X-Net. The translation goes through a code space that the autoencoders of both images share; a discriminator makes the codes alike. | Luppino et al., [Deep Image Translation With an Affinity-Based Change Prior for Unsupervised Multimodal Change Detection](https://doi.org/10.1109/TGRS.2021.3056196), IEEE TGRS 60, 2022 |
| [HPT](../umcd/methods/hpt.py) | The value that a pixel would have in the other image is the weighted mean of the values of the unchanged pixels that look most like it. The prediction errors are divided into two clusters, and the neighbours of a pixel count as evidence for its label. The unchanged pixels are chosen as in AMD-RF. | Liu et al., [Change Detection in Heterogenous Remote Sensing Images via Homogeneous Pixel Transformation](https://doi.org/10.1109/TIP.2017.2784560), IEEE TIP 27, 2018 |
| [AMD-RF](../umcd/methods/amdrf.py) | The pixels whose patches have the most similar affinity matrices in both images are taken as unchanged. They train a random forest that predicts each image from the other; the prediction errors, smoothed by a conditional random field, are the changes. | Luppino et al., [Unsupervised Image Regression for Heterogeneous Change Detection](https://doi.org/10.1109/TGRS.2019.2930348), IEEE TGRS 57, 2019 |
| [FPMS](../umcd/methods/fpms.py) | The first image is encoded by its own self-similarity (fractal coding) and decoded on the second one. The result is the second image without changes. | Mignotte, [A Fractal Projection and Markovian Segmentation-Based Approach for Multimodal Change Detection](https://doi.org/10.1109/TGRS.2020.2986239), IEEE TGRS 58, 2020 |
| [CICM](../umcd/methods/cicm.py) | A small filter with circular symmetry maps each image to the other one. It is estimated on the pixels that look unchanged; the mapping errors are the changes. | Touati et al., [A Circular Invariant Convolution Model-Based Mapping for Multimodal Change Detection](https://doi.org/10.25046/aj0505155), ASTES Journal 5, 2020 |
| [NACCL](../umcd/methods/naccl.py) | For every pixel, places with similar surroundings are searched in the first image. Their grey levels in the second image say what to expect there; unlikely values are changes. | Mignotte, [MRF Models Based on a Neighborhood Adaptive Class Conditional Likelihood For Multimodal Change Detection](https://doi.org/10.5772/acrt.02), AI, Computer Science and Robotics Technology, 2022 |
| [M3CD](../umcd/methods/m3cd.py) | Two pixels are as different in one image as in the other, unless one of them has changed. A Markov model on pairs of pixels finds the labels that fit best. | Touati et al., [Multimodal Change Detection in Remote Sensing Images Using an Unsupervised Pixel Pairwise-Based Markov Random Field Model](https://doi.org/10.1109/TIP.2019.2933747), IEEE TIP 29, 2020 |
| [NPSG](../umcd/methods/npsg.py) | The patches most similar to a patch in one image should be similar to it in the other image. The change levels are divided into two clusters. | Sun et al., [Nonlocal patch similarity based heterogeneous remote sensing change detection](https://doi.org/10.1016/j.patcog.2020.107598), Pattern Recognition 109, 2021 |
| [INLPG](../umcd/methods/inlpg.py) | NPSG with similar patches from the whole image. The change levels of both directions are fused by wavelets. | Sun et al., [Structure Consistency-Based Graph for Unsupervised Change Detection With Homogeneous and Heterogeneous Remote Sensing Images](https://doi.org/10.1109/TGRS.2021.3053571), IEEE TGRS 60, 2022 |
| [IRG-McS](../umcd/methods/irgmcs.py) | The same idea with superpixels. A Markov co-segmentation finds the changed ones, which are left out as neighbours in the next iteration. | Sun et al., [Iterative Robust Graph for Unsupervised Change Detection of Heterogeneous Remote Sensing Images](https://doi.org/10.1109/TIP.2021.3093766), IEEE TIP 30, 2021 |
| [SCASC](../umcd/methods/scasc.py) | A graph of similar superpixels describes the structure of one image. The other image is changed at as few superpixels as possible until it has this structure; what had to be changed is the change. | Sun et al., [Sparse-Constrained Adaptive Structure Consistency-Based Unsupervised Image Regression for Heterogeneous Remote-Sensing Change Detection](https://doi.org/10.1109/TGRS.2021.3110998), IEEE TGRS 60, 2022 |
| [GIR-MRF](../umcd/methods/girmrf.py) | Image regression as in SCASC. The graph is learned from the data: it links similar superpixels and also writes every superpixel as a combination of the linked ones. Gaussian mixtures and a Markov model give the labels. | Sun et al., [Structured graph based image regression for unsupervised multimodal change detection](https://doi.org/10.1016/j.isprsjprs.2022.01.004), ISPRS JPRS 185, 2022 |
| [VDF-HCD](../umcd/methods/vdfhcd.py) | An image is a signal on the graph of its superpixels. Each image is filtered with its own graph and with that of the other image; the results are equal where nothing has changed. | Sun et al., [Graph Signal Processing for Heterogeneous Change Detection](https://doi.org/10.1109/TGRS.2022.3221489), IEEE TGRS 60, 2022 |
| [SDA-HCD](../umcd/methods/sdahcd.py) | From the same paper as VDF-HCD. The second image is split into a part that is smooth on the graph of the first one and the changes, which are zero for most superpixels. | Sun et al., [Graph Signal Processing for Heterogeneous Change Detection](https://doi.org/10.1109/TGRS.2022.3221489), IEEE TGRS 60, 2022 |
| [AGSCC](../umcd/methods/agscc.py) | Image regression as in SCASC, with a graph that is learned together with the regression and a second regression back to the first image. | Sun et al., [Image Regression With Structure Cycle Consistency for Heterogeneous Change Detection](https://doi.org/10.1109/TNNLS.2022.3184414), IEEE TNNLS 35, 2024 |
| [SRF](../umcd/methods/srf.py) | Image regression in both directions at the same time. A superpixel that has changed in one direction is more likely to have changed in the other one. | Sun et al., [Structural Regression Fusion for Unsupervised Multimodal Change Detection](https://doi.org/10.1109/TGRS.2023.3294884), IEEE TGRS 61, 2023 |
| [LPEM](../umcd/methods/lpem.py) | Superpixels that are similar in one image are similar in the other one as well, unless one of them has changed. This becomes an energy of the labels, which is minimised directly, without a difference image. | Sun et al., [Locality Preservation for Unsupervised Multimodal Change Detection in Remote Sensing Imagery](https://doi.org/10.1109/TNNLS.2024.3401696), IEEE TNNLS 36, 2025 |
| [RIEM](../umcd/methods/riem.py) | An energy of the labels as in LPEM, with rules for the similar and for the dissimilar superpixels of both images. | Sun et al., [Detecting changes without comparing images: Rules induced change detection in heterogeneous remote sensing images](https://doi.org/10.1016/j.isprsjprs.2025.09.009), ISPRS JPRS 230, 2025 |
| [CPIT](../umcd/methods/cpit.py) | Image regression with two graphs per image: similar superpixels have to stay together, and dissimilar ones have to stay apart. Pairs of superpixels that have probably the same label, or different ones, are found in advance and guide the search for the changes. | Sun et al., [Change-Prior-Guided Unsupervised Change Detection of Heterogeneous Remote Sensing Images](https://doi.org/10.1109/TIP.2026.3707008), IEEE TIP 35, 2026 |
| [AOSG](../umcd/methods/aosg.py) | Similar patches as in NPSG, but their number is chosen for every patch, and they are searched among the unchanged patches only, which are found again in every round. | Han et al., [Unsupervised multimodal change detection based on adaptive optimization of structured graph](https://doi.org/10.1016/j.jag.2023.103630), JAG 126, 2024 |
| [GSGM](../umcd/methods/gsgm.py) | A block is compared with blocks from a large part of the scene. The order from the most to the least similar one should be the same in both images. | Han et al., [Global structure graph mapping for multimodal change detection](https://doi.org/10.1080/17538947.2024.2347457), International Journal of Digital Earth 17, 2024 |
| [USSD](../umcd/methods/ussd.py) | Every pixel is compared with the pixels at the same place in all other blocks of its image. These vectors of differences are compared between the images, in size (for the dark or for the bright pixels) and in direction. | Zhu et al., [Unsupervised spatial self-similarity difference-based change detection method for multi-source heterogeneous images](https://doi.org/10.1016/j.patcog.2023.110237), Pattern Recognition 149, 2024 |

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
| SR-GCAE, FD-MCD | `classes`, `close`, `open` | Otsu classes (2 or 3) and sizes of the morphological filters |
| SR-GCAE, SCCN, X-Net, ACE-Net | `device` | `cpu` or `cuda` |
| SCCN | `swap`, `threshold`, `looks` | which network learns the features of the other one; distance below which a pixel counts as unchanged (*λ* of the paper); number of looks of the SAR images |
| | `classes` | Otsu classes (2 or 3) |
| X-Net, ACE-Net | `training` | `full`: the training of the paper; `short`: about 120 times fewer pixels |
| | `steps`, `lr`, `translation`, `cycle` | training steps, learning rate, weights of the losses |
| HPT | `neighbours`, `gamma` | number of similar pixels; the larger `gamma`, the more the most similar ones count |
| | `window` | size of the neighbourhood that counts as evidence |
| HPT, AMD-RF | `patch`, `share` | size of the patches that are compared to find unchanged pixels; share of the pixels that are used for the training |
| the methods of Sun et al. except NPSG and INLPG | `superpixels` | number of superpixels |
| IRG-McS, SCASC, GIR-MRF, VDF-HCD, SDA-HCD, AGSCC, SRF, CPIT | `balance` | weight of the data in the segmentation (the smaller, the smoother the map) |
| LPEM, RIEM | `alpha`, `beta` | weights of the terms of the energy |
| CPIT | `beta1`, `beta2` | weights of the dissimilar superpixels in the two directions |
| NPSG, INLPG | `patch` | half width of the patches |
| | `block` | 3, 5 or 7: PCA and k-means with blocks of this size; 0: Otsu threshold |
| NPSG | `search` | half width of the search window |
| FPMS, CICM, NACCL, M3CD | `min_region` | smallest region of the change map, in pixels |
| CICM, NACCL, M3CD | `side` | size to which large images are reduced |
| FPMS, NACCL, SCASC, GIR-MRF, SDA-HCD, AGSCC | `swap`, `backward` | which of the two images comes first |
| AOSG | `patches`, `rounds` | number of patches; rounds with a new set of unchanged patches |
| | `fusion` | change levels of both images (`bayes`), or of one of them (`first`, `second`) |
| GSGM | `patch`, `lam` | half width of the blocks; the larger `lam`, the more the very similar and the very different blocks count |
| | `factor` | threshold, as a multiple of the mean change level |
| USSD | `blocks`, `keep` | blocks along each side of the image; the pixels whose difference in size counts (`dark` or `bright`) |
| X-Net, ACE-Net, AOSG, GSGM, USSD, the methods of Sun et al. | `log` | logarithm of SAR images |
| AOSG, GSGM, USSD, the methods of Sun et al. | `clip` | percent of the brightest and darkest pixels that are cut |
| FPMS, CICM, NACCL, M3CD, AOSG, GSGM, USSD, the methods of Sun et al. | `bands` | bands of the two images that are used |

All parameters are explained in the `Config` class at the top of each file.
