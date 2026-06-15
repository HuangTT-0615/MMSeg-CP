import torch
import torch.nn as nn
import torch.nn.functional as F

from mmseg.core import add_prefix
from mmseg.ops import resize
from mmseg.models import builder
from mmseg.models import SEGMENTORS
from mmseg.models.segmentors.base import BaseSegmentor


@SEGMENTORS.register_module()
class EncoderDecoder_T1_T2(BaseSegmentor):
    """Single-path SegFormer model for multimodal infant MRI analysis.

    Registered T1WI and T2WI slices are combined into a 3-channel input and
    processed by a shared MiT/SegFormer encoder. The model returns target-region
    segmentation logits, lesion segmentation logits, an auxiliary target-region
    output, and slice-level CP classification logits.
    """

    def __init__(self,
                 backbone,
                 decode_head_T1,
                 decode_head_T2,
                 neck=None,
                 auxiliary_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None):
        super(EncoderDecoder_T1_T2, self).__init__()

        # Single shared SegFormer/MiT encoder.
        # Keep the original 3-channel ImageNet-pretrained input format.
        self.backbone = builder.build_backbone(backbone)

        if neck is not None:
            self.neck = builder.build_neck(neck)

        self._init_decode_head_T1(decode_head_T1)
        self._init_decode_head_T2(decode_head_T2)

        # Keep the original fourth loss branch unchanged:
        # predict five target regions from the fused/single-path features.
        self._init_decode_head_T2_target_domain(decode_head_T1)

        self._init_auxiliary_head(auxiliary_head)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        self.init_weights(pretrained=pretrained)

    def _init_decode_head_T1(self, decode_head):
        """Initialize decode head for five target-region segmentation."""
        self.decode_head_T1 = builder.build_head(decode_head)
        self.align_corners = self.decode_head_T1.align_corners
        self.num_classes_T1 = self.decode_head_T1.num_classes

    def _init_decode_head_T2(self, decode_head):
        """Initialize decode head for lesion segmentation and classification."""
        self.decode_head_T2 = builder.build_head(decode_head)
        self.num_classes_T2 = self.decode_head_T2.num_classes

    def _init_decode_head_T2_target_domain(self, decode_head):
        """Initialize auxiliary target-region head.

        This branch is retained to keep the original loss definition and
        training script unchanged.
        """
        self.decode_head_T2_target_domain = builder.build_head(decode_head)
        self.align_corners = self.decode_head_T2_target_domain.align_corners

    def _init_auxiliary_head(self, auxiliary_head):
        """Initialize auxiliary head."""
        if auxiliary_head is not None:
            if isinstance(auxiliary_head, list):
                self.auxiliary_head = nn.ModuleList()
                for head_cfg in auxiliary_head:
                    self.auxiliary_head.append(builder.build_head(head_cfg))
            else:
                self.auxiliary_head = builder.build_head(auxiliary_head)

    def init_weights(self, pretrained=None):
        """Initialize backbone and heads."""
        super(EncoderDecoder_T1_T2, self).init_weights(pretrained)

        # Load ImageNet-pretrained 3-channel MiT directly.
        # No expansion of patch_embed1.proj is performed.
        self.backbone.init_weights(pretrained=pretrained)

        self.decode_head_T1.init_weights()
        self.decode_head_T2.init_weights()
        self.decode_head_T2_target_domain.init_weights()

        if self.with_auxiliary_head:
            if isinstance(self.auxiliary_head, nn.ModuleList):
                for aux_head in self.auxiliary_head:
                    aux_head.init_weights()
            else:
                self.auxiliary_head.init_weights()

    def _forward_single_backbone(self, img):
        """Forward the 3-channel fused T1WI/T2WI tensor through one MiT encoder."""
        B = img.shape[0]
        outs = []

        # stage 1
        x, H, W = self.backbone.patch_embed1(img)
        for i in range(len(self.backbone.block1)):
            x, _ = self.backbone.block1[i](x, H, W, opposite_kv=None, opposite=None)
        x = self.backbone.norm1(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(x)

        # stage 2
        x, H, W = self.backbone.patch_embed2(x)
        for i in range(len(self.backbone.block2)):
            x, _ = self.backbone.block2[i](x, H, W, opposite_kv=None, opposite=None)
        x = self.backbone.norm2(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(x)

        # stage 3
        x, H, W = self.backbone.patch_embed3(x)
        for i in range(len(self.backbone.block3)):
            x, _ = self.backbone.block3[i](x, H, W, opposite_kv=None, opposite=None)
        x = self.backbone.norm3(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(x)

        # stage 4
        x, H, W = self.backbone.patch_embed4(x)
        for i in range(len(self.backbone.block4)):
            x, _ = self.backbone.block4[i](x, H, W, opposite_kv=None, opposite=None)
        x = self.backbone.norm4(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(x)

        if self.with_neck:
            outs = self.neck(outs)

        return outs

    def extract_feat(self, img):
        """Extract features from a fused 3-channel image."""
        return self._forward_single_backbone(img)

    def _build_three_channel_fused_input(self, img_T1, img_T2):
        """Build a 3-channel fused input without changing the pretrained stem.

        Tensor channel layout:
            fused[:, 0:1, :, :] = img_T1[:, 0:1, :, :]
            fused[:, 1:3, :, :] = img_T2[:, 0:2, :, :]

        The dataset loader duplicates each grayscale slice into three channels,
        so any single T1 channel can be used for the first fused channel.
        """
        if img_T1.dim() != 4 or img_T2.dim() != 4:
            raise ValueError('img_T1 and img_T2 must be 4D tensors: [B, C, H, W].')
        if img_T1.size(1) < 1 or img_T2.size(1) < 2:
            raise ValueError(
                'The 3-channel fusion requires at least 1 T1 channel and 2 T2 channels. '
                f'Got img_T1 channels={img_T1.size(1)}, img_T2 channels={img_T2.size(1)}.'
            )

        img_fused = torch.empty(
            img_T1.size(0), 3, img_T1.size(2), img_T1.size(3),
            device=img_T1.device, dtype=img_T1.dtype
        )
        img_fused[:, 0:1, :, :] = img_T1[:, 0:1, :, :]
        img_fused[:, 1:3, :, :] = img_T2[:, 0:2, :, :]
        return img_fused

    def extract_feat_T1_T2(self, img_T1, img_T2):
        """Build 3-channel fused input, then extract single-path features."""
        img_fused = self._build_three_channel_fused_input(img_T1, img_T2)
        return self.extract_feat(img_fused)

    def encode_decode(self, img, img_metas):
        """Encode images and decode into a semantic segmentation map."""
        x = self.extract_feat(img)
        out = self._decode_head_forward_test_T1(x, img_metas)
        out = resize(
            input=out,
            size=img.shape[2:],
            mode='bilinear',
            align_corners=self.align_corners)
        return out

    def forward(self, img_T1, img_T2, img_metas):
        """Forward function used by the existing train/val/test script.

        Args:
            img_T1 (Tensor): T1WI tensor, shape [B, 3, H, W].
            img_T2 (Tensor): T2WI tensor, shape [B, 3, H, W].
            img_metas: kept for compatibility with MMSeg-style heads.

        Returns:
            T1_seg: segmentation logits for five target regions.
            T2_seg: segmentation logits for lesions.
            T2_seg_target_doamin: auxiliary segmentation logits for five
                target regions from fused features. The variable name keeps
                the original misspelling for compatibility with existing code.
            out_classi: CP/non-CP classification logits.
        """
        # Build a 3-channel fused input before the encoder.
        img_fused = self._build_three_channel_fused_input(img_T1, img_T2)

        # Single shared SegFormer encoder.
        outs = self._forward_single_backbone(img_fused)

        ###################### Decoder ############################################

        T1_seg = self._decode_head_forward_test_T1(outs, img_metas)
        T1_seg = resize(
            input=T1_seg,
            size=img_T1.shape[2:],
            mode='bilinear',
            align_corners=self.align_corners)

        T2_seg, out_classi = self._decode_head_forward_test_T2(outs, img_metas)
        T2_seg = resize(
            input=T2_seg,
            size=img_T2.shape[2:],
            mode='bilinear',
            align_corners=self.align_corners)

        T2_seg_target_doamin = self._decode_head_forward_test_T2_target_domain(outs, img_metas)
        T2_seg_target_doamin = resize(
            input=T2_seg_target_doamin,
            size=img_T1.shape[2:],
            mode='bilinear',
            align_corners=self.align_corners)

        return T1_seg, T2_seg, T2_seg_target_doamin, out_classi

    def _decode_head_forward_train(self, x, img_metas, gt_semantic_seg):
        """Run forward function and calculate loss for decode head in training."""
        losses = dict()
        loss_decode = self.decode_head.forward_train(
            x, img_metas, gt_semantic_seg, self.train_cfg)
        losses.update(add_prefix(loss_decode, 'decode'))
        return losses

    def _decode_head_forward_test_T1(self, x, img_metas):
        """Run T1/five-target-area decode head."""
        seg_logits = self.decode_head_T1.forward_test(x, img_metas, self.test_cfg)
        return seg_logits

    def _decode_head_forward_test_T2(self, x, img_metas):
        """Run T2/lesion decode head and classification head."""
        seg_logits = self.decode_head_T2.forward_test(x, img_metas, self.test_cfg)
        return seg_logits

    def _decode_head_forward_test_T2_target_domain(self, x, img_metas):
        """Run auxiliary target-region decode head."""
        seg_logits = self.decode_head_T2_target_domain.forward_test(
            x, img_metas, self.test_cfg)
        return seg_logits

    def _auxiliary_head_forward_train(self, x, img_metas, gt_semantic_seg):
        """Run forward function and calculate loss for auxiliary head."""
        losses = dict()
        if isinstance(self.auxiliary_head, nn.ModuleList):
            for idx, aux_head in enumerate(self.auxiliary_head):
                loss_aux = aux_head.forward_train(
                    x, img_metas, gt_semantic_seg, self.train_cfg)
                losses.update(add_prefix(loss_aux, f'aux_{idx}'))
        else:
            loss_aux = self.auxiliary_head.forward_train(
                x, img_metas, gt_semantic_seg, self.train_cfg)
            losses.update(add_prefix(loss_aux, 'aux'))

        return losses

    def forward_dummy(self, img):
        """Dummy forward function."""
        seg_logit = self.encode_decode(img, None)
        return seg_logit

    def forward_train(self, img, img_metas, gt_semantic_seg):
        """MMSeg-style forward_train retained for compatibility."""
        x = self.extract_feat(img)

        losses = dict()

        loss_decode = self._decode_head_forward_train(
            x, img_metas, gt_semantic_seg)
        losses.update(loss_decode)

        if self.with_auxiliary_head:
            loss_aux = self._auxiliary_head_forward_train(
                x, img_metas, gt_semantic_seg)
            losses.update(loss_aux)

        return losses

    # TODO refactor
    def slide_inference(self, img, img_meta, rescale):
        """Inference by sliding-window with overlap."""
        h_stride, w_stride = self.test_cfg.stride
        h_crop, w_crop = self.test_cfg.crop_size
        batch_size, _, h_img, w_img = img.size()
        num_classes = self.num_classes_T1
        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
        preds = img.new_zeros((batch_size, num_classes, h_img, w_img))
        count_mat = img.new_zeros((batch_size, 1, h_img, w_img))
        for h_idx in range(h_grids):
            for w_idx in range(w_grids):
                y1 = h_idx * h_stride
                x1 = w_idx * w_stride
                y2 = min(y1 + h_crop, h_img)
                x2 = min(x1 + w_crop, w_img)
                y1 = max(y2 - h_crop, 0)
                x1 = max(x2 - w_crop, 0)
                crop_img = img[:, :, y1:y2, x1:x2]
                crop_seg_logit = self.encode_decode(crop_img, img_meta)
                preds += F.pad(
                    crop_seg_logit,
                    (int(x1), int(preds.shape[3] - x2),
                     int(y1), int(preds.shape[2] - y2)))
                count_mat[:, :, y1:y2, x1:x2] += 1

        assert (count_mat == 0).sum() == 0
        if torch.onnx.is_in_onnx_export():
            count_mat = torch.from_numpy(
                count_mat.cpu().detach().numpy()).to(device=img.device)

        preds = preds / count_mat
        if rescale:
            preds = resize(
                preds,
                size=img_meta[0]['ori_shape'][:2],
                mode='bilinear',
                align_corners=self.align_corners,
                warning=False)
        return preds

    def whole_inference(self, img, img_meta, rescale):
        """Inference with full image."""
        seg_logit = self.encode_decode(img, img_meta)
        if rescale:
            seg_logit = resize(
                seg_logit,
                size=img_meta[0]['ori_shape'][:2],
                mode='bilinear',
                align_corners=self.align_corners,
                warning=False)

        return seg_logit

    def inference(self, img, img_meta, rescale):
        """Inference with slide/whole style."""
        assert self.test_cfg.mode in ['slide', 'whole']
        ori_shape = img_meta[0]['ori_shape']
        assert all(_['ori_shape'] == ori_shape for _ in img_meta)
        if self.test_cfg.mode == 'slide':
            seg_logit = self.slide_inference(img, img_meta, rescale)
        else:
            seg_logit = self.whole_inference(img, img_meta, rescale)

        output = F.softmax(seg_logit, dim=1)
        flip = img_meta[0]['flip']
        if flip:
            flip_direction = img_meta[0]['flip_direction']
            assert flip_direction in ['horizontal', 'vertical']
            if flip_direction == 'horizontal':
                output = output.flip(dims=(3,))
            elif flip_direction == 'vertical':
                output = output.flip(dims=(2,))

        return output

    def simple_test(self, img, img_meta, rescale=True):
        """Simple test with single image."""
        seg_logit = self.inference(img, img_meta, rescale)
        seg_pred = seg_logit.argmax(dim=1)
        if torch.onnx.is_in_onnx_export():
            seg_pred = seg_pred.unsqueeze(0)
            return seg_pred
        seg_pred = seg_pred.cpu().numpy()
        seg_pred = list(seg_pred)
        return seg_pred

    def aug_test(self, imgs, img_metas, rescale=True):
        """Test with augmentations."""
        assert rescale
        seg_logit = self.inference(imgs[0], img_metas[0], rescale)
        for i in range(1, len(imgs)):
            cur_seg_logit = self.inference(imgs[i], img_metas[i], rescale)
            seg_logit += cur_seg_logit
        seg_logit /= len(imgs)
        seg_pred = seg_logit.argmax(dim=1)
        seg_pred = seg_pred.cpu().numpy()
        seg_pred = list(seg_pred)
        return seg_pred
