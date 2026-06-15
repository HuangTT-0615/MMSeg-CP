import argparse
import datetime
import os
import random
from functools import reduce
import operator
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from matplotlib import pylab as plt
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from callbacks import LossHistory
from data_new import MyDataset, seg_dataset_collate
from encoder_decoder import EncoderDecoder_T1_T2
from losses import Dice_loss
from metrics import dice


def parse_args():
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='Train and evaluate MMSeg-CP.')

    parser.add_argument('--project_root', type=str, default=str(project_root),
                        help='Root directory of this project.')
    parser.add_argument('--data_path', type=str, default=str(project_root / 'data' / 'Infant-PWMl-CP'),
                        help='Dataset root containing CP, N_CP, and Normal folders.')
    parser.add_argument('--pretrained_weight_path', type=str, default=str(project_root / 'pretrained_weights'),
                        help='Path to mit_b1.pth or to a directory containing mit_b1.pth.')
    parser.add_argument('--k_fold_file', type=str, default=str(project_root / 'k-fold-ID' / 'K-fold-ID.txt'),
                        help='Text file defining subject-level five-fold IDs.')
    parser.add_argument('--output_dir', type=str, default=str(project_root),
                        help='Directory used to write logs, weights, and prediction results.')

    parser.add_argument('--fold', type=int, default=0, choices=[0, 1, 2, 3, 4],
                        help='Fold index to run.')
    parser.add_argument('--phi', type=str, default='mit_b1',
                        help='SegFormer backbone name. The default uses mit_b1.pth.')
    parser.add_argument('--num_epochs', type=int, default=100, help='Number of training epochs.')
    parser.add_argument('--batch_size', type=int, default=2, help='Training batch size.')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of dataloader workers.')
    parser.add_argument('--seed', type=int, default=228, help='Random seed.')
    parser.add_argument('--threads', type=int, default=10, help='Number of CPU threads used by PyTorch.')

    parser.add_argument('--learn_rate', type=float, default=1.5e-5,
                        help='Learning rate for eigen-weight parameters.')
    parser.add_argument('--learn_rate2', type=float, default=5e-5,
                        help='Learning rate for the remaining parameters.')
    parser.add_argument('--gamma', type=float, default=0.9,
                        help='Exponential learning-rate decay factor.')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='AdamW weight decay.')

    parser.add_argument('--w1', type=float, default=0.2, help='Loss weight for T1 target-region segmentation.')
    parser.add_argument('--w2', type=float, default=0.5, help='Loss weight for T2 lesion segmentation.')
    parser.add_argument('--w3', type=float, default=0.1, help='Loss weight for slice classification.')
    parser.add_argument('--w4', type=float, default=0.2, help='Loss weight for auxiliary target-domain segmentation.')

    parser.add_argument('--save_predictions', action='store_true',
                        help='Save validation images and predicted masks after training.')
    parser.add_argument('--eval_only', action='store_true',
                        help='Skip training and evaluate a saved checkpoint.')
    parser.add_argument('--checkpoint', type=str, default='',
                        help='Checkpoint path used by --eval_only, or used to resume model weights before training.')
    parser.add_argument('--no_pretrained', action='store_true',
                        help='Disable ImageNet-pretrained SegFormer initialization.')

    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model):
    total = 0
    for p in model.parameters():
        total += reduce(operator.mul, list(p.size() + (2,) if p.is_complex() else p.size()))
    return total


def resolve_pretrained_path(path, phi):
    if path is None or path == '':
        return None
    p = Path(path)
    if p.is_dir():
        p = p / f'{phi}.pth'
    return str(p) if p.exists() else None


def load_folds(k_fold_file):
    namespace = {}
    with open(k_fold_file, 'r', encoding='utf-8') as f:
        exec(f.read(), {}, namespace)
    folds = []
    for i in range(5):
        folds.append({
            'train': namespace[f'train_id_fold_{i}'],
            'val': namespace[f'val_id_fold_{i}'],
        })
    return folds


def build_model(phi, pretrained_path, num_classes_t1=6, num_classes_t2=2):
    norm_cfg = dict(type='BN', requires_grad=True)
    model = EncoderDecoder_T1_T2(
        pretrained=pretrained_path,
        backbone=dict(type=phi, style='pytorch'),
        decode_head_T1=dict(
            type='SegFormerHead',
            in_channels=[64, 128, 320, 512],
            in_index=[0, 1, 2, 3],
            feature_strides=[4, 8, 16, 32],
            channels=128,
            dropout_ratio=0.1,
            num_classes=num_classes_t1,
            norm_cfg=norm_cfg,
            align_corners=False,
            decoder_params=dict(embed_dim=768),
            loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
        decode_head_T2=dict(
            type='BaseLineSegFormerHead',
            in_channels=[64, 128, 320, 512],
            in_index=[0, 1, 2, 3],
            feature_strides=[4, 8, 16, 32],
            channels=128,
            dropout_ratio=0.1,
            num_classes=num_classes_t2,
            norm_cfg=norm_cfg,
            align_corners=False,
            decoder_params=dict(embed_dim=768),
            loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
        train_cfg=dict(),
        test_cfg=dict(mode='whole'))
    return model


def make_optimizer(model, args):
    params = []
    for name, param in model.named_parameters():
        lr = args.learn_rate if 'eigen_weights' in name else args.learn_rate2
        params.append({'params': param, 'lr': lr})
    return optim.AdamW(params, args.learn_rate, betas=(0.9, 0.999), weight_decay=args.weight_decay)


def compute_loss(outputs, seg_labels_t1, seg_labels_t2, labels, ce_seg, ce_cls, args):
    t1_seg, t2_seg, t2_seg_target_domain, out_classi = outputs
    loss_t1 = Dice_loss(t1_seg, seg_labels_t1) + ce_seg(t1_seg, seg_labels_t1.permute(0, 3, 1, 2))
    loss_t2 = Dice_loss(t2_seg, seg_labels_t2) + ce_seg(t2_seg, seg_labels_t2.permute(0, 3, 1, 2))
    loss_t2_target = Dice_loss(t2_seg_target_domain, seg_labels_t1) + ce_seg(
        t2_seg_target_domain, seg_labels_t1.permute(0, 3, 1, 2))
    loss_cls = ce_cls(out_classi, labels)
    total_loss = args.w1 * loss_t1 + args.w2 * loss_t2 + args.w3 * loss_cls + args.w4 * loss_t2_target
    return total_loss, loss_t1, loss_t2, loss_cls


def save_prediction_images(save_path, names, images_t1, targets_t1, t1_seg, images_t2, targets_t2, t2_seg):
    for subdir in ['T1/image', 'T1/target', 'T1/pre_target', 'T2/image', 'T2/target', 'T2/pre_target']:
        (save_path / subdir).mkdir(parents=True, exist_ok=True)

    name = names[0]
    plt.imsave(save_path / 'T1' / 'image' / f'{name}.png', images_t1[0, 0].detach().cpu(), cmap='gray')
    plt.imsave(save_path / 'T1' / 'target' / f'{name}.png', targets_t1[0].detach().cpu(), cmap='gray')
    plt.imsave(save_path / 'T2' / 'image' / f'{name}.png', images_t2[0, 0].detach().cpu(), cmap='gray')
    plt.imsave(save_path / 'T2' / 'target' / f'{name}.png', targets_t2[0].detach().cpu(), cmap='gray')

    pr_t1 = F.softmax(t1_seg[0].permute(1, 2, 0), dim=-1).detach().cpu().numpy().argmax(axis=-1)
    colors_t1 = np.array([(0, 0, 0), (128, 0, 0), (0, 128, 0), (128, 128, 0), (0, 0, 128), (128, 0, 128)], np.uint8)
    seg_img_t1 = Image.fromarray(colors_t1[pr_t1])

    pr_t2 = F.softmax(t2_seg[0].permute(1, 2, 0), dim=-1).detach().cpu().numpy().argmax(axis=-1)
    colors_t2 = np.array([(0, 0, 0), (255, 255, 255)], np.uint8)
    seg_img_t2 = Image.fromarray(colors_t2[pr_t2])

    # Use the default PIL font to avoid relying on a local font file.
    font = ImageFont.load_default()
    ImageDraw.Draw(seg_img_t1).text((0, 0), 'target-region mask', font=font, fill='yellow')
    ImageDraw.Draw(seg_img_t2).text((0, 0), 'lesion mask', font=font, fill='yellow')
    seg_img_t1.save(save_path / 'T1' / 'pre_target' / f'{name}.png')
    seg_img_t2.save(save_path / 'T2' / 'pre_target' / f'{name}.png')


def run_one_epoch(model, loader, device, optimizer, ce_seg, ce_cls, args, train=True, save_path=None):
    model.train(train)
    num_classes_t1 = 6
    num_classes_t2 = 2
    batch_size_for_acc = args.batch_size if train else 1

    total_loss = 0.0
    total_loss_t1 = 0.0
    total_loss_t2 = 0.0
    total_loss_cls = 0.0
    total_score_t1 = 0.0
    total_score_t2 = 0.0
    total_acc = 0

    all_score_t1 = torch.zeros(num_classes_t1)
    all_class_t1 = torch.zeros(num_classes_t1)
    all_score_t2 = torch.zeros(num_classes_t2)
    all_class_t2 = torch.zeros(num_classes_t2)

    mode = 'Train' if train else 'Validation'
    pbar = tqdm(total=len(loader), desc=mode, postfix=dict, mininterval=0.3)

    for iteration, batch in enumerate(loader):
        images_t1, targets_t1, seg_labels_t1, images_t2, targets_t2, seg_labels_t2, labels, names = batch
        images_t1 = images_t1.to(device)
        targets_t1 = targets_t1.to(device)
        seg_labels_t1 = seg_labels_t1.to(device)
        images_t2 = images_t2.to(device)
        targets_t2 = targets_t2.to(device)
        seg_labels_t2 = seg_labels_t2.to(device)
        labels = torch.where(labels.to(device) == 2, 1, labels.to(device))

        if train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            outputs = model(images_t1, images_t2, img_metas=None)
            loss, loss_t1, loss_t2, loss_cls = compute_loss(
                outputs, seg_labels_t1, seg_labels_t2, labels, ce_seg, ce_cls, args)
            if train:
                loss.backward()
                optimizer.step()

        t1_seg, t2_seg, _, out_classi = outputs
        with torch.no_grad():
            score_t1, class_score_t1, classes_t1 = dice(t1_seg, seg_labels_t1, num_classes=num_classes_t1)
            score_t2, class_score_t2, classes_t2 = dice(t2_seg, seg_labels_t2, num_classes=num_classes_t2)
            pred = torch.max(out_classi, dim=1)[1]
            acc_num = (pred == labels).sum().item()

        total_loss += loss.item()
        total_loss_t1 += loss_t1.item()
        total_loss_t2 += loss_t2.item()
        total_loss_cls += loss_cls.item()
        total_score_t1 += score_t1.item()
        total_score_t2 += score_t2.item()
        total_acc += acc_num
        all_score_t1 += class_score_t1.cpu()
        all_class_t1 += classes_t1.cpu()
        all_score_t2 += class_score_t2.cpu()
        all_class_t2 += classes_t2.cpu()

        if (not train) and save_path is not None and iteration < 1000000:
            save_prediction_images(save_path, names, images_t1, targets_t1, t1_seg, images_t2, targets_t2, t2_seg)

        pbar.set_postfix(**{
            'loss': total_loss / (iteration + 1),
            'seg_t1': total_loss_t1 / (iteration + 1),
            'seg_t2': total_loss_t2 / (iteration + 1),
            'cls': total_loss_cls / (iteration + 1),
            'acc': total_acc / ((iteration + 1) * batch_size_for_acc),
        })
        pbar.update(1)
    pbar.close()

    denom = max(len(loader), 1)
    class_dice_t1 = all_score_t1 / torch.clamp(all_class_t1, min=1)
    class_dice_t2 = all_score_t2 / torch.clamp(all_class_t2, min=1)
    return {
        'loss': total_loss / denom,
        'loss_t1': total_loss_t1 / denom,
        'loss_t2': total_loss_t2 / denom,
        'loss_cls': total_loss_cls / denom,
        'score_t1': total_score_t1 / denom,
        'score_t2': total_score_t2 / denom,
        'class_dice_t1': class_dice_t1,
        'class_dice_t2': class_dice_t2,
        'acc': total_acc / max(denom * batch_size_for_acc, 1),
    }


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    set_seed(args.seed)

    project_root = Path(args.project_root).resolve()
    output_root = Path(args.output_dir).resolve()
    save_dir = output_root / 'logs'
    model_dir = output_root / 'weights'
    results_dir = output_root / 'results'
    for d in [save_dir, model_dir, results_dir]:
        d.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cudnn.benchmark = True

    pretrained_path = None if args.no_pretrained else resolve_pretrained_path(args.pretrained_weight_path, args.phi)
    if not args.no_pretrained and pretrained_path is None:
        print('Warning: pretrained weights were not found. The model will be initialized without them.')

    folds = load_folds(args.k_fold_file)
    ids = folds[args.fold]

    time_str = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    log_dir = save_dir / f'fold{args.fold}_{time_str}'
    model_path = model_dir / f'fold{args.fold}_{time_str}'
    save_path = results_dir / f'fold{args.fold}_{time_str}'
    model_path.mkdir(parents=True, exist_ok=True)
    save_path.mkdir(parents=True, exist_ok=True)

    model = build_model(args.phi, pretrained_path)
    print(f'Parameters: {count_params(model):,}')

    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint)
        print(f'Loaded checkpoint: {args.checkpoint}')

    model = model.to(device)
    optimizer = make_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.gamma, last_epoch=-1)
    ce_cls = nn.CrossEntropyLoss().to(device)
    ce_seg = nn.CrossEntropyLoss().to(device)

    train_dataset = MyDataset(num_classes_T1=6, num_classes_T2=2, train=True,
                              dataset_path=args.data_path, index=ids['train'])
    val_dataset = MyDataset(num_classes_T1=6, num_classes_T2=2, train=False,
                            dataset_path=args.data_path, index=ids['val'])
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, pin_memory=True,
        drop_last=True, collate_fn=seg_dataset_collate, num_workers=args.num_workers)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=1, shuffle=False, pin_memory=True,
        drop_last=False, collate_fn=seg_dataset_collate, num_workers=args.num_workers)

    loss_history = LossHistory(str(log_dir), model, input_shape=[512, 512])

    if not args.eval_only:
        for epoch in range(args.num_epochs):
            print(f'\nEpoch {epoch + 1}/{args.num_epochs}  Fold {args.fold}')
            train_metrics = run_one_epoch(model, train_loader, device, optimizer, ce_seg, ce_cls, args, train=True)
            scheduler.step()
            val_metrics = run_one_epoch(model, val_loader, device, optimizer, ce_seg, ce_cls, args, train=False)

            loss_history.append_loss(
                epoch + 1,
                train_metrics['loss'], train_metrics['loss_t1'], train_metrics['loss_t2'], train_metrics['loss_cls'],
                val_metrics['loss'], val_metrics['loss_t1'], val_metrics['loss_t2'], val_metrics['loss_cls'])
            loss_history.append_dice(
                epoch + 1,
                train_metrics['score_t1'], train_metrics['class_dice_t1'],
                val_metrics['score_t1'], val_metrics['class_dice_t1'],
                train_metrics['score_t2'], train_metrics['class_dice_t2'],
                val_metrics['score_t2'], val_metrics['class_dice_t2'],
                train_metrics['acc'], val_metrics['acc'])

            mean_train_t1 = train_metrics['class_dice_t1'][1:].mean().item()
            mean_val_t1 = val_metrics['class_dice_t1'][1:].mean().item()
            print(f'Train target-region Dice: {mean_train_t1:.4f} | Val target-region Dice: {mean_val_t1:.4f}')
            print(f'Train lesion Dice: {train_metrics["class_dice_t2"][1]:.4f} | Val lesion Dice: {val_metrics["class_dice_t2"][1]:.4f}')
            print(f'Train Acc: {train_metrics["acc"]:.4f} | Val Acc: {val_metrics["acc"]:.4f}')

            torch.save(model.state_dict(), model_path / 'last_epoch_weights.pth')

    loss_history.writer.close()

    print('\nFinal evaluation')
    eval_save_path = save_path if args.save_predictions else None
    final_metrics = run_one_epoch(model, val_loader, device, optimizer, ce_seg, ce_cls, args,
                                  train=False, save_path=eval_save_path)
    print('T1 class Dice:', final_metrics['class_dice_t1'])
    print('T2 class Dice:', final_metrics['class_dice_t2'])
    print('Five target-region mean Dice:', final_metrics['class_dice_t1'][1:].mean().item())
    print('Lesion Dice:', final_metrics['class_dice_t2'][1].item())
    print('Slice accuracy:', final_metrics['acc'])


if __name__ == '__main__':
    main()
