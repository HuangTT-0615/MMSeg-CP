import os
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class MyDataset(Dataset):
    """Slice-wise T1WI/T2WI dataset used by MMSeg-CP.

    Expected subject folders:
        dataset_root/CP/<case_id>/case_<case_id>_T1.nii.gz
        dataset_root/CP/<case_id>/case_<case_id>_T1_seg.nii.gz
        dataset_root/CP/<case_id>/case_<case_id>_T2.nii.gz
        dataset_root/CP/<case_id>/case_<case_id>_T2_seg.nii.gz

    The same naming rule is used for N_CP and Normal. Normal cases do not need
    a T2 lesion mask; an empty mask is generated automatically.
    """

    def __init__(self, num_classes_T1, num_classes_T2, train, dataset_path, index):
        super().__init__()
        self.num_classes_T1 = num_classes_T1
        self.num_classes_T2 = num_classes_T2
        self.train = train
        self.dataset_path = Path(dataset_path)
        self.slice_infos = []

        for case_id in index:
            case_dir = self._case_dir(case_id)
            t2_path = case_dir / f'case_{case_id}_T2.nii.gz'
            if not t2_path.exists():
                raise FileNotFoundError(f'Missing T2WI file: {t2_path}')
            volume = nib.load(str(t2_path)).get_fdata()
            if volume.ndim != 3:
                raise ValueError(f'Expected a 3D volume for {t2_path}, got shape {volume.shape}')
            for slice_idx in range(volume.shape[2]):
                self.slice_infos.append((case_id, case_dir, slice_idx))

    def _case_dir(self, case_id):
        prefix = case_id[:2]
        if prefix == '01':
            group = 'CP'
        elif prefix == '02':
            group = 'N_CP'
        elif prefix == '03':
            group = 'Normal'
        else:
            raise ValueError(f'Unknown case prefix for case id: {case_id}')
        return self.dataset_path / group / case_id

    def __len__(self):
        return len(self.slice_infos)

    @staticmethod
    def _load_slice(case_dir, case_id, suffix, slice_idx):
        path = case_dir / f'case_{case_id}_{suffix}.nii.gz'
        if not path.exists():
            raise FileNotFoundError(f'Missing file: {path}')
        return nib.load(str(path)).get_fdata()[:, :, slice_idx]

    def __getitem__(self, index):
        case_id, case_dir, slice_idx = self.slice_infos[index]

        image_t1 = self._load_slice(case_dir, case_id, 'T1', slice_idx)
        target_t1 = self._load_slice(case_dir, case_id, 'T1_seg', slice_idx)
        image_t2 = self._load_slice(case_dir, case_id, 'T2', slice_idx)

        if case_id[:2] == '03':
            target_t2 = np.zeros_like(image_t1)
        else:
            target_t2 = self._load_slice(case_dir, case_id, 'T2_seg', slice_idx)

        # Binary slice label used during training:
        #   0: CP-positive slice, 1/2: non-CP or non-lesion slice.
        # Labels with value 2 are later merged into class 1 in train.py.
        if case_id[:2] == '01':
            label = 0 if target_t2.max() > 0 else 2
        elif case_id[:2] == '02':
            label = 1 if target_t2.max() > 0 else 2
        else:
            label = 2

        image_t1, target_t1, image_t2, target_t2 = self.get_random_data(
            image_t1, target_t1, image_t2, target_t2, random=self.train)

        image_t1 = np.asarray(image_t1, dtype=np.float32)
        image_t2 = np.asarray(image_t2, dtype=np.float32)
        target_t1 = np.asarray(target_t1, dtype=np.int64)
        target_t2 = np.asarray(target_t2, dtype=np.int64)

        img_t1 = np.repeat(image_t1[None, :, :], 3, axis=0)
        img_t2 = np.repeat(image_t2[None, :, :], 3, axis=0)

        h1, w1 = target_t1.shape
        h2, w2 = target_t2.shape
        seg_labels_t1 = np.eye(self.num_classes_T1, dtype=np.float32)[target_t1.reshape(-1)]
        seg_labels_t1 = seg_labels_t1.reshape(h1, w1, self.num_classes_T1)
        seg_labels_t2 = np.eye(self.num_classes_T2, dtype=np.float32)[target_t2.reshape(-1)]
        seg_labels_t2 = seg_labels_t2.reshape(h2, w2, self.num_classes_T2)

        return img_t1, target_t1, seg_labels_t1, img_t2, target_t2, seg_labels_t2, label, case_id

    @staticmethod
    def rand(a=0, b=1):
        return np.random.rand() * (b - a) + a

    def get_random_data(self, image_t1, label_t1, image_t2, label_t2, random=True):
        h, w = image_t1.shape
        image_t1 = Image.fromarray(np.asarray(image_t1))
        label_t1 = Image.fromarray(np.asarray(label_t1))
        image_t2 = Image.fromarray(np.asarray(image_t2))
        label_t2 = Image.fromarray(np.asarray(label_t2))

        if not random:
            return (np.asarray(image_t1, np.float32), np.asarray(label_t1, np.uint16),
                    np.asarray(image_t2, np.float32), np.asarray(label_t2, np.uint16))

        if self.rand() < 0.5:
            image_t1 = image_t1.transpose(Image.FLIP_LEFT_RIGHT)
            label_t1 = label_t1.transpose(Image.FLIP_LEFT_RIGHT)
            image_t2 = image_t2.transpose(Image.FLIP_LEFT_RIGHT)
            label_t2 = label_t2.transpose(Image.FLIP_LEFT_RIGHT)

        image_t1 = np.asarray(image_t1, np.float32)
        image_t2 = np.asarray(image_t2, np.float32)
        label_t1 = np.asarray(label_t1, np.uint16)
        label_t2 = np.asarray(label_t2, np.uint16)

        if self.rand() < 0.25:
            image_t1 = cv2.GaussianBlur(image_t1, (5, 5), 0)
            image_t2 = cv2.GaussianBlur(image_t2, (5, 5), 0)

        if self.rand() < 0.25:
            center = (w // 2, h // 2)
            rotation = np.random.randint(-10, 11)
            matrix = cv2.getRotationMatrix2D(center, -rotation, scale=1)
            image_t1 = cv2.warpAffine(image_t1, matrix, (w, h), flags=cv2.INTER_CUBIC, borderValue=0)
            label_t1 = cv2.warpAffine(label_t1, matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
            image_t2 = cv2.warpAffine(image_t2, matrix, (w, h), flags=cv2.INTER_CUBIC, borderValue=0)
            label_t2 = cv2.warpAffine(label_t2, matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)

        return image_t1, label_t1, image_t2, label_t2


def seg_dataset_collate(batch):
    images_t1, targets_t1, seg_labels_t1 = [], [], []
    images_t2, targets_t2, seg_labels_t2 = [], [], []
    labels, names = [], []

    for image_t1, target_t1, seg_label_t1, image_t2, target_t2, seg_label_t2, label, image_name in batch:
        images_t1.append(image_t1)
        targets_t1.append(target_t1)
        seg_labels_t1.append(seg_label_t1)
        images_t2.append(image_t2)
        targets_t2.append(target_t2)
        seg_labels_t2.append(seg_label_t2)
        labels.append(label)
        names.append(image_name)

    images_t1 = torch.as_tensor(np.asarray(images_t1), dtype=torch.float32)
    targets_t1 = torch.as_tensor(np.asarray(targets_t1), dtype=torch.long)
    seg_labels_t1 = torch.as_tensor(np.asarray(seg_labels_t1), dtype=torch.float32)
    images_t2 = torch.as_tensor(np.asarray(images_t2), dtype=torch.float32)
    targets_t2 = torch.as_tensor(np.asarray(targets_t2), dtype=torch.long)
    seg_labels_t2 = torch.as_tensor(np.asarray(seg_labels_t2), dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.long)

    return images_t1, targets_t1, seg_labels_t1, images_t2, targets_t2, seg_labels_t2, labels, names
