# Third-Party Notices and Modification Statement

## VM-UNet

This repository contains code adapted from VM-UNet: Vision Mamba UNet for Medical Image Segmentation, by Jiacheng Ruan and co-authors.

- Upstream repository: https://github.com/JCruan519/VM-UNet
- License: Apache License, Version 2.0 (see `LICENSE`).

## VSS-UNet modifications

The VSS-UNet implementation extends VM-UNet for the study "VSS-UNet: A Feature-Enhanced Visual State Space Network for Medical Image Segmentation". The principal modifications include:

- Integration of an internal residual projection and channel-wise recalibration into the visual state space feature-processing pathway (VSS-FEM).
- Dataset-specific experimental configurations for ISIC2017, ISIC2018, and Synapse.
- An SDM-derived auxiliary regularizer for the complete Synapse model configuration, together with the dataset-specific evaluation implementation.

The original encoder-decoder topology is retained. This statement summarizes the main study-specific modifications; individual modified source files should carry their own modification notices. Existing upstream copyright, license, and attribution notices remain applicable.

## VMamba

VM-UNet builds on VMamba, and this repository retains VMamba-derived model code through VM-UNet.

- Upstream repository: https://github.com/MzeroMiko/VMamba
- License: MIT License

The following VMamba copyright and license notice is retained:

```text
MIT License

Copyright (c) 2024 MzeroMiko

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Other resources

We acknowledge Swin-Unet (https://github.com/HuCaoFighting/Swin-Unet) for the Synapse data preparation resources. Third-party software dependencies, datasets, and pretrained weights are subject to their respective licenses and access conditions. This notice does not grant additional rights to those resources or alter any upstream license terms.
