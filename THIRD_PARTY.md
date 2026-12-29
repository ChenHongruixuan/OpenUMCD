# Third-party code

Twenty-four methods in this repository are by other authors. They are Python versions of the released code or were written with reference to it; SCCN,
HPT, AMD-RF and RIEM are implemented from the papers.
Please cite the original papers when you use them (see [docs/methods.md](docs/methods.md)).

| File | Original | Licence of the original |
| :--- | :--- | :--- |
| `umcd/methods/npsg.py` | [NPSG](https://github.com/yulisun/NPSG) (MATLAB), Copyright (c) 2020 yulisun | MIT |
| `umcd/methods/scasc.py` | [SCASC](https://github.com/yulisun/SCASC) (MATLAB), Copyright (c) 2021 yulisun | MIT |
| `umcd/methods/girmrf.py` | [GIR-MRF](https://github.com/yulisun/GIR-MRF) (MATLAB), Copyright (c) 2021 yulisun | MIT |
| `umcd/methods/agscc.py` | [AGSCC](https://github.com/yulisun/AGSCC) (MATLAB), Copyright (c) 2021 yulisun | MIT |
| `umcd/methods/vdfhcd.py`, `umcd/methods/sdahcd.py` | [HCD-GSP](https://github.com/yulisun/HCD-GSP) (MATLAB), Copyright (c) 2022 yulisun | MIT |
| `umcd/methods/srf.py` | [SRF](https://github.com/yulisun/SRF) (MATLAB), Copyright (c) 2022 yulisun | MIT |
| `umcd/methods/lpem.py` | [LPEM](https://github.com/yulisun/LPEM) (MATLAB), Copyright (c) 2023 yulisun | MIT |
| `umcd/methods/cpit.py`, `umcd/core/relations.py` | [CPIT](https://github.com/yulisun/CPIT) (MATLAB), Copyright (c) 2025 yulisun | MIT |
| `umcd/methods/irgmcs.py` | [IRG-McS](https://github.com/yulisun/IRG-McS) (MATLAB), Yuli Sun | Apache-2.0, see [LICENSE](LICENSE) |
| `umcd/methods/inlpg.py` | [INLPG](https://github.com/yulisun/INLPG) (MATLAB), Yuli Sun | Apache-2.0, see [LICENSE](LICENSE) |
| `umcd/core/superpixels.py` | steps that the methods above share | MIT and Apache-2.0 |
| `umcd/methods/fpms.py` | [FPMSMCD](http://www-labs.iro.umontreal.ca/~mignotte/ResearchMaterial/index.html#FPMSMCD) (C++), Max Mignotte | BSD style, see below; no commercial use without the consent of the author |
| `umcd/methods/cicm.py` | [CICMMCD](http://www-labs.iro.umontreal.ca/~mignotte/ResearchMaterial/index.html#CICMMCD) (C++), Max Mignotte and Redha Touati | the same |
| `umcd/methods/naccl.py` | [NACCL](http://www-labs.iro.umontreal.ca/~mignotte/ResearchMaterial/index.html#NACCL) (C++), Max Mignotte | the same |
| `umcd/methods/m3cd.py` | [M3CD](http://www-labs.iro.umontreal.ca/~mignotte/ResearchMaterial/index.html#M3CD) (C++), Redha Touati and Max Mignotte | the same |
| `umcd/core/markov.py` | steps that the four methods above share | the same |
| `umcd/methods/xnet.py`, `umcd/methods/acenet.py`, `umcd/core/networks.py` | written in PyTorch with reference to the paper of Luppino et al. (2022) and to the [TensorFlow code](https://github.com/llu025/Heterogeneous_CD/tree/master/legacy/Deep_Image_Translation) by Luigi T. Luppino | no licence file; the authors welcome the use of their code and ask for a citation of the paper and of the repository |
| `umcd/methods/aosg.py`, `umcd/methods/gsgm.py` | written with reference to the papers of Han et al. (2024) and to the MATLAB code of [AOSG](https://github.com/rshante0426/AOSG) and [GSGM](https://github.com/rshante0426/GSGM) by Te Han | no licence file; please cite the papers |
| `umcd/methods/ussd.py` | written with reference to the paper of Zhu et al. (2024) and to the [MATLAB code](https://github.com/zhuzhu94854693/USSD) by Linye Zhu | no licence file; please cite the paper |
| `umcd/methods/amdrf.py`, `umcd/core/affinity.py`, `umcd/core/regression.py` | written from the paper of Luppino et al. (2019); the authors' own code is [here](https://github.com/llu025/Heterogeneous_CD/tree/master/legacy/Image_Regression) | - |
| `umcd/methods/sccn.py` | written from the paper of Jia Liu et al. (2018) | - |
| `umcd/methods/hpt.py` | written from the papers of Zhunga Liu et al. (2018) and Luppino et al. (2019) | - |
| `umcd/methods/riem.py` | written from the paper of Sun et al. (2025); the authors' own code is [here](https://github.com/yulisun/RIEM) | - |
| `umcd/core/graphcut.py` | `quadratic` is written from the paper of Gorelick et al., Submodularization for binary pairwise energies, CVPR 2014 | - |
| `umcd/core/crf.py` | written from the paper of Krähenbühl and Koltun, Efficient Inference in Fully Connected CRFs with Gaussian Edge Potentials, NeurIPS 2011 | - |

## MIT License (NPSG, SCASC, GIR-MRF, HCD-GSP, AGSCC, SRF, LPEM, CPIT)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the
following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE
OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Licence of FPMS, CICM, NACCL and M3CD

Copyright (c) 2011, Max Mignotte. All rights reserved. All the softwares are distributed under the terms of a BSD-style license, i.e.,
redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the
  documentation and/or other materials provided with the distribution.
* Neither the name of the Université de Montréal nor the names of its contributors may be used to endorse or promote products derived from this
  software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS AS IS AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
