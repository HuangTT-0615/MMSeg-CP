# MMSeg-CP

MMSeg-CP is a PyTorch implementation of a multi-task SegFormer framework for multimodal infant MRI analysis in periventricular white matter injury (PVWMI). The model jointly performs target-region segmentation on T1WI, lesion segmentation on T2WI, and slice-level CP-related classification.

## Main components

- Shared SegFormer/MiT encoder for registered T1WI and T2WI slices.
- Lightweight all-MLP decoder for dense target-region and lesion prediction.
- Multi-task outputs for five anatomical target regions, lesion masks, and slice classification.
- Subject-level five-fold split file for reproducible evaluation.

## Data and pretrained weights

The dataset (Infant-PWMl-CP.zip, 2.86GB) and dataset documentation are available for download at [Google Drive](https://drive.google.com/drive/folders/1yBVICW9lcDANth-RlwJy1C9M6QNXJ0L2?usp=sharing) or [Baidu Netdisk](https://pan.baidu.com/s/1XiwKp7Ayc81qefs3eu7pGg?pwd=fae8).

- **`pretrained_weight_path`**: The path to the SegFormer weights pretrained on ImageNet-1K (`mit_b1.pth`), which can be downloaded from  
  [Google Drive](https://drive.google.com/drive/folders/1yBVICW9lcDANth-RlwJy1C9M6QNXJ0L2?usp=sharing) or  [Baidu Netdisk](https://pan.baidu.com/s/1XiwKp7Ayc81qefs3eu7pGg?pwd=fae8).

Expected dataset layout:

```text
Infant-PWMl-CP/
  CP/
    01001/
      case_01001_T1.nii.gz
      case_01001_T1_seg.nii.gz
      case_01001_T2.nii.gz
      case_01001_T2_seg.nii.gz
  N_CP/
    02001/
      case_02001_T1.nii.gz
      case_02001_T1_seg.nii.gz
      case_02001_T2.nii.gz
      case_02001_T2_seg.nii.gz
  Normal/
    03001/
      case_03001_T1.nii.gz
      case_03001_T1_seg.nii.gz
      case_03001_T2.nii.gz
```

Normal cases do not require a T2 lesion mask; the dataloader automatically creates an empty lesion mask.

## Installation

Python 3.8, CUDA 11.3, PyTorch 1.10, and Ubuntu 20.04 were used in the original environment.

```bash
conda create -n mmsegcp python=3.8 -y
conda activate mmsegcp
pip install -r requirements.txt
```

## Training

Train one fold:

```bash
python train.py \
  --data_path /path/to/Infant-PWMl-CP \
  --pretrained_weight_path /path/to/pretrained_weights \
  --fold 0 \
  --num_epochs 100 \
  --batch_size 2
```

Run all five folds:

```bash
bash scripts/train_5fold.sh /path/to/Infant-PWMl-CP /path/to/pretrained_weights
```

To save validation prediction masks after training, add:

```bash
--save_predictions
```

## Outputs

Training writes files to:

```text
logs/      training curves and TensorBoard records
weights/   model checkpoints
results/   optional predicted masks and visual outputs
```

## Project structure

```text
MMSeg-CP/
  train.py                  main training and validation script
  data_new.py               slice-wise T1WI/T2WI dataloader
  encoder_decoder.py        MMSeg-CP model definition
  losses.py                 segmentation loss functions
  metrics.py                Dice metric utilities
  callbacks.py              loss and metric logging
  mmseg/                    local SegFormer/MMSeg modules
  k-fold-ID/                subject-level five-fold split file
  record_pixel_resolution/  pixel-resolution records for boundary metrics
  scripts/                  shell scripts for common runs
```

## Notes

The default model uses `mit_b1.pth`. If `pretrained_weight_path` is a directory, the script searches for `mit_b1.pth` inside that directory. If it is a file path, that file is loaded directly.
