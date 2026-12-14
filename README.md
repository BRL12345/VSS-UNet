# VSS-UNet

Code for **VSS-UNet: A Feature-Enhanced Visual State Space Network for Medical Image Segmentation**, accepted for publication in IEEE Access.

VSS-UNet extends VM-UNet with a Visual State Space Feature Enhancement Module (VSS-FEM), which incorporates an internal residual projection and channel-wise recalibration while retaining the original encoder-decoder topology. The Synapse configuration additionally uses a class-specific SDM-derived auxiliary regularizer.

## Repository Structure

- `ISIC2017/`: binary skin lesion segmentation on ISIC2017.
- `ISIC2018/`: binary skin lesion segmentation on ISIC2018.
- `Synapse/`: multi-organ CT segmentation with the SDM-derived auxiliary loss.

Each directory contains its own model, training configuration, data-loading code, and training and evaluation utilities. Run the scripts from their corresponding directories.

## Experimental Environment

- Python: 3.12
- CUDA Toolkit: 12.1
- GPU: NVIDIA GeForce RTX 4080 SUPER
- Framework: PyTorch
- Training precision: FP32 (AMP disabled)

Historical installation records indicate PyTorch 2.5.1 (CUDA 12.1 build) and torchvision 0.20.1 as the intended versions. The exact installed package versions from the original training environment could not be fully recovered.

The main dependencies include `torch`, `torchvision`, `timm`, `einops`, `mamba-ssm`, `causal-conv1d`, `numpy`, `scipy`, `Pillow`, `h5py`, `opencv-python-headless`, `scikit-learn`, `matplotlib`, `SimpleITK`, `MedPy`, `thop`, `tqdm`, `tensorboardX`, and `ml-collections`. Use compatible PyTorch, CUDA, and Mamba packages. The reconstructed software environment has not been fully validated for exact numerical reproduction.

## Dataset Preparation

Follow the dataset preparation instructions of the original VM-UNet project and [Swin-Unet](https://github.com/HuCaoFighting/Swin-Unet), as applicable. Obtain the datasets in accordance with their respective access and use conditions, and use the same data partitions as those used in the paper. The datasets are not distributed with this repository.

For ISIC2017 and ISIC2018, place the training and validation images and masks in the corresponding subproject:

- `ISIC2017/data/isic2017/` or `ISIC2018/data/isic2018/`
  - `train/images/`
  - `train/masks/`
  - `val/images/`
  - `val/masks/`

For Synapse, use the following layout within `Synapse/data/Synapse/`:

- `train_npz/`: training slices (`.npz`).
- `test_vol_h5/`: evaluation volumes (`.npy.h5`).
- `lists/lists_Synapse/`: `train.txt` and `test_vol.txt`.

The Synapse list directory must match the path specified in `configs/config_setting_synapse.py`.

## Pretrained Weights

Obtain `vmamba_small_e238_ema.pth` from the [VMamba project](https://github.com/MzeroMiko/VMamba) or the weight download resources provided by the original VM-UNet project. Place the checkpoint in `pre_trained_weights/` within each subproject. Pretrained weights are not distributed with this repository.

## Training and Evaluation

From the repository root, run the appropriate commands in a terminal with the compatible GPU environment:

```bash
# ISIC2017
cd ISIC2017
python train.py
```

```bash
# ISIC2018 (start from the repository root)
cd ISIC2018
python train.py
```

```bash
# Synapse (start from the repository root)
cd Synapse
python train_synapse.py
```

The training scripts include evaluation of the selected checkpoint. Results, logs, and checkpoints are saved in the corresponding `results/` directory.

| Dataset | Input size | Initial learning rate | Batch size | Epochs |
| --- | --- | --- | --- | --- |
| ISIC2017 | 256 × 256 | 0.0008 | 32 | 400 |
| ISIC2018 | 256 × 256 | 0.001 | 32 | 300 |
| Synapse | 320 × 320 | 0.0005 | 48 | 800 |

All three configurations use AdamW and cosine annealing. The random seed is specified in `configs/config_setting.py` for ISIC2017 and ISIC2018, and in `configs/config_setting_synapse.py` for Synapse. The reported multi-seed experiments use seeds 42, 123, and 2026. Refer to the dataset-specific configurations for the remaining settings. The current code release focuses on the proposed complete model configurations.

## Acknowledgments and License

This implementation builds on [VM-UNet](https://arxiv.org/abs/2402.02491) and [VMamba](https://github.com/MzeroMiko/VMamba). We also acknowledge [Swin-Unet](https://github.com/HuCaoFighting/Swin-Unet) for the Synapse data preparation resources.

See the accompanying `LICENSE` files for the Apache License 2.0 terms. Applicable upstream copyright and attribution notices should be retained.
