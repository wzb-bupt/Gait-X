"""Gait-X: dual-branch gait recognition over PDCT-decomposed RGB.

The model fuses two complementary representations of each frame:
  - iPDCT branch: spatial reconstruction via inverse patch-based DCT.
  - Decomposition branch: quantized high-frequency DCT coefficients.

Both branches are silhouette-masked (with optional dilation) before being
encoded by independent backbones, then temporally pooled, fused along the
channel axis, and projected to part-based embeddings.
"""
import torch
import torch.nn.functional as F

from torchjpeg import dct
from einops import rearrange
from kornia import morphology as morph

from ..base_model import BaseModel
from ..modules import (
    SetBlockWrapper,
    HorizontalPoolingPyramid,
    PackSequenceWrapper,
    SeparateFCs,
    SeparateBNNecks,
)


# Standard JPEG luminance / chrominance quantization tables (zig-zag order).
_QUANT_Y = (
    16, 11, 10, 16,  24,  40,  51,  61,
    12, 12, 14, 19,  26,  58,  60,  55,
    14, 13, 16, 24,  40,  57,  69,  56,
    14, 17, 22, 29,  51,  87,  80,  62,
    18, 22, 37, 56,  68, 109, 103,  77,
    24, 35, 55, 64,  81, 104, 113,  92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103,  99,
)
_QUANT_CBCR = (
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
)


def pdct_decompose(x, upscale, kernel, q_y, q_cbcr, is_iPDCT=True, is_noDC=True):
    """Patch-based DCT → spatial (iPDCT) + frequency (decompose) branches.

    Args:
        x:        RGB tensor in [-1, 1] with shape (B, 3, H, W).
        upscale:  Upsampling factor before DCT; 1 disables upsampling.
        kernel:   DCT block size (e.g. 8).
        q_y:      Y-channel quantization scale; 0 disables quantization.
        q_cbcr:   CbCr-channel quantization scale.
        is_iPDCT: If True, reconstruct spatial RGB via inverse DCT.
        is_noDC:  If True, zero-out the DC coefficient before decomposition.

    Returns:
        (idct_rgb, dct_quant):
          - idct_rgb (B, 3, H, W) in [0, 1], or None when ``is_iPDCT`` is False.
          - dct_quant (B, 3*kernel*kernel, H/kernel, W/kernel) — quantized
            DCT coefficients flattened along the per-block frequency axis.
    """
    if upscale != 1:
        x = F.interpolate(x, scale_factor=upscale, mode='bilinear', align_corners=True)
    if x.shape[1] != 3:
        raise ValueError(f"Expected 3-channel RGB input, got {x.shape[1]}.")

    x = dct.to_ycbcr(x) - 128
    bs, ch, h, w = x.shape
    block_h, block_w = h // kernel, w // kernel

    x = x.view(bs * ch, 1, h, w)
    x = F.unfold(x, kernel_size=kernel, stride=kernel)
    x = x.transpose(1, 2).view(bs, ch, -1, kernel, kernel)
    blocks = dct.block_dct(x).view(bs, ch, block_h, block_w, kernel * kernel).permute(0, 1, 4, 2, 3)

    if is_noDC:
        blocks[:, :, 0, :, :] = 0

    if q_y != 0:
        device = blocks.device
        q_y_t = torch.tensor(_QUANT_Y, device=device).view(1, 1, kernel * kernel, 1, 1)
        q_cbcr_t = torch.tensor(_QUANT_CBCR, device=device).view(1, 1, kernel * kernel, 1, 1)
        q_y_t = q_y_t.expand(bs, 1, -1, block_h, block_w) / q_y
        q_cbcr_t = q_cbcr_t.expand(bs, 2, -1, block_h, block_w) / q_cbcr
        quant = torch.cat([q_y_t, q_cbcr_t], dim=1)
        blocks = torch.round(blocks / quant)

    dct_quant = blocks.reshape(bs, -1, block_h, block_w)

    if is_iPDCT:
        _, _, _, height, width = blocks.shape
        idct = blocks.permute(0, 1, 3, 4, 2).reshape(bs, ch, height * width, kernel, kernel)
        idct = dct.block_idct(idct).view(bs * ch, height * width, kernel * kernel).transpose(1, 2)
        idct = F.fold(
            idct,
            output_size=(kernel * height, kernel * width),
            kernel_size=kernel,
            stride=kernel,
        )
        idct = idct.view(bs, 3, kernel * height, kernel * width) + 128
        idct = dct.to_rgb(idct)
        idct = F.interpolate(idct, scale_factor=1 / upscale, mode='bilinear', align_corners=True)
        idct_rgb = (idct / 255).clamp(0.0, 1.0)
    else:
        idct_rgb = None

    return idct_rgb, dct_quant


class GaitX(BaseModel):
    """Dual-branch gait recognition model fusing iPDCT and decomposed DCT features."""

    def build_network(self, model_cfg):
        self.Backbone_iPDCT = SetBlockWrapper(self.get_backbone(model_cfg['backbone_cfg_iPDCT']))
        self.Backbone_decompose = SetBlockWrapper(self.get_backbone(model_cfg['backbone_cfg_decompose']))
        self.FCs = SeparateFCs(**model_cfg['SeparateFCs'])
        self.BNNecks = SeparateBNNecks(**model_cfg['SeparateBNNecks'])
        self.TP = PackSequenceWrapper(torch.max)
        self.HPP = HorizontalPoolingPyramid(bin_num=model_cfg['bin_num'])

        self.q_y = model_cfg['Quant']['q_y']
        self.q_cbcr = model_cfg['Quant']['q_cbcr']
        self.upscale = model_cfg['upscale']
        self.frekernel = model_cfg['frekernel']
        self.is_iPDCT = model_cfg['is_iPDCT']
        self.is_noDC = model_cfg['is_noDC']
        if not self.is_iPDCT:
            raise ValueError(
                "GaitX is a dual-branch model and requires `is_iPDCT: true` in the "
                "config. Disable iPDCT only by editing the model architecture."
            )

        self.dilate_flag = model_cfg['Dilate']['flag']
        self.dilate_kernel_size = model_cfg['Dilate']['kernel_size']
        self.dilate_kernel = torch.ones((self.dilate_kernel_size, self.dilate_kernel_size))

    def dilate_mask(self, sils):
        """Dilate silhouettes and binarize."""
        return morph.dilation(sils, self.dilate_kernel.to(sils.device)).detach() > 0.5

    def forward(self, inputs):
        ipts, labs, _, _, seqL = inputs
        rgb, sils = ipts[0], ipts[1]
        del ipts

        rgb = rgb.unsqueeze(1) if rgb.dim() == 4 else rearrange(rgb, 'n s c h w -> n c s h w')
        sils = sils.unsqueeze(1) if sils.dim() == 4 else rearrange(sils, 'n s c h w -> n c s h w')

        batch, _, frame, _, _ = sils.size()

        # PDCT decomposition over flattened frames.
        rgb_flat = rearrange(rgb, 'n c s h w -> (n s) c h w')
        idct, dct_quant = pdct_decompose(
            rgb_flat,
            upscale=self.upscale,
            kernel=self.frekernel,
            q_y=self.q_y,
            q_cbcr=self.q_cbcr,
            is_iPDCT=self.is_iPDCT,
            is_noDC=self.is_noDC,
        )
        idct = rearrange(idct, '(n s) c h w -> n c s h w', n=batch, s=frame)
        dct_quant = rearrange(dct_quant, '(n s) c h w -> n c s h w', n=batch, s=frame)

        # Silhouette masking (with optional dilation).
        if self.dilate_flag:
            if self.dilate_kernel_size != 0:
                sils_flat = rearrange(sils, 'n c s h w -> (n s) c h w')
                sils_flat = self.dilate_mask(sils_flat)
                sils = rearrange(sils_flat, '(n s) c h w -> n c s h w', n=batch, s=frame)
            mask = (sils > 0)
            idct_masked = mask * idct
            dct_quant_masked = mask * dct_quant
        else:
            idct_masked = idct
            dct_quant_masked = dct_quant

        # Independent backbones (no weight sharing).
        feat_decompose = self.Backbone_decompose(dct_quant_masked)
        feat_iPDCT = self.Backbone_iPDCT(idct_masked)
        feat_decompose_viz = feat_decompose.clone()

        # Temporal pooling, channel-wise concat, horizontal pooling.
        feat_decompose = self.TP(feat_decompose, seqL, options={"dim": 2})[0]
        feat_iPDCT = self.TP(feat_iPDCT, seqL, options={"dim": 2})[0]
        outs = torch.cat([feat_decompose, feat_iPDCT], dim=2)
        feat = self.HPP(outs)

        embed_1 = self.FCs(feat)
        _, logits = self.BNNecks(embed_1)

        if self.training:
            return {
                'training_feat': {
                    'triplet': {'embeddings': embed_1, 'labels': labs},
                    'softmax': {'logits': logits, 'labels': labs},
                },
                'visual_summary': {
                    'image/rgbs': rearrange(rgb, 'n c s h w -> (n s) c h w'),
                    'image/dct_block_idct': rearrange(idct, 'n c s h w -> (n s) c h w'),
                    'image/dct_block_idct_mask': rearrange(idct_masked, 'n c s h w -> (n s) c h w'),
                },
                'inference_feat': {'embeddings': embed_1},
            }
        return {
            'training_feat': {},
            'visual_summary': {},
            'inference_feat': {'embeddings': embed_1},
            'visual_feat': {
                'outs': feat_decompose_viz.contiguous(),
                'sils': rgb.contiguous(),
            },
        }
