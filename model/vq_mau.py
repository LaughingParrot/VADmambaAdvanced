"""VQ-MaU: the symmetric Mamba U-Net with a vector-quantised bottleneck (paper Fig. 2b).

Encoder: 4x4 patch embedding, then ``len(depths)`` stages of NVSS blocks with patch
merging between stages. Bottleneck: vector quantisation. Decoder: mirrored stages with
patch expanding before every stage but the first, element-wise skip additions, and a
final 4x patch expansion plus 1x1 projection to the output channels.
"""

import math

import torch
import torch.nn as nn
from timm.layers import trunc_normal_

from .blocks import Final_PatchExpand2D, PatchEmbed2D, PatchExpand2D, PatchMerging2D, VSSLayer, VSSLayer_up
from .quantizer import VectorQuantizer


class VSSM(nn.Module):
    """VQ-MaU network (class name kept from VMamba / VM-UNet for weight compatibility)."""

    def __init__(self, patch_size=4, in_chans=3, num_classes=1000, depths=(2, 2, 2), depths_decoder=(2, 2, 1),
                 dims=(1, 1, 1), dims_decoder=(1, 1, 1), num_embeddings=50, d_state=16, drop_rate=0.1,
                 attn_drop_rate=0.0, drop_path_rate=0.1, norm_layer=nn.LayerNorm, patch_norm=True,
                 use_checkpoint=False, recon=False, **kwargs):
        super().__init__()
        depths, depths_decoder = list(depths), list(depths_decoder)
        self.num_classes = num_classes
        self.num_layers = len(depths)
        if isinstance(dims, int):
            dims = [int(dims * 2 ** i_layer) for i_layer in range(self.num_layers)]
        dims, dims_decoder = list(dims), list(dims_decoder)
        self.embed_dim = in_chans
        self.num_features = num_classes
        self.dims = dims
        self.vq_layer = VectorQuantizer(num_embeddings=num_embeddings, embedding_dim=dims[-1], beta=0.25)
        self.recon = recon
        self.patch_embed = PatchEmbed2D(patch_size=patch_size, in_chans=in_chans, embed_dim=dims[0],
                                        norm_layer=norm_layer if patch_norm else None)
        self.ape = False  # no absolute position embedding
        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        dpr_decoder = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths_decoder))][::-1]
        stage_d_state = math.ceil(dims[0] / 6) if d_state is None else d_state

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            self.layers.append(VSSLayer(
                dim=dims[i_layer],
                depth=depths[i_layer],
                d_state=stage_d_state,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging2D if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
            ))

        self.layers_up = nn.ModuleList()
        for i_layer in range(self.num_layers):
            self.layers_up.append(VSSLayer_up(
                dim=dims_decoder[i_layer],
                depth=depths_decoder[i_layer],
                d_state=stage_d_state,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr_decoder[sum(depths_decoder[:i_layer]):sum(depths_decoder[:i_layer + 1])],
                norm_layer=norm_layer,
                upsample=PatchExpand2D if (i_layer != 0) else None,
                use_checkpoint=use_checkpoint,
            ))
        self.final_up = Final_PatchExpand2D(dim=dims_decoder[-1], dim_scale=4, norm_layer=norm_layer)
        self.final_conv = nn.Conv2d(dims_decoder[-1] // 4, num_classes, 1)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module):
        # Linear: truncated normal (std 0.02), zero bias; LayerNorm: unit weight, zero bias.
        # Convolutions keep PyTorch's default initialisation.
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        skip_list = []
        x = self.patch_embed(x)
        for layer in self.layers:
            skip_list.append(x)
            x = layer(x)
        return self.pos_drop(x), skip_list

    def forward_features_up(self, x, skip_list):
        for inx, layer_up in enumerate(self.layers_up):
            x = layer_up(x) if inx == 0 else layer_up(x + skip_list[-inx])
        return x

    def forward_final(self, x):
        x = self.final_up(x).permute(0, 3, 1, 2)
        return self.final_conv(x)

    def forward(self, x):
        """``x: (B, in_chans, H, W)`` -> ``(output (B, num_classes, H, W), vq loss)``."""
        encoded, skip_list = self.forward_features(x)
        quantized = self.vq_layer(encoded)
        decoded = self.forward_features_up(quantized["z"], skip_list)
        return self.forward_final(decoded), quantized["z_loss"]


class VQMaU(nn.Module):
    """Thin wrapper (``self.vqmau``) kept so parameter names match the released weights."""

    def __init__(self, input_channels=3, num_classes=1, depths=(1, 1, 1, 1), depths_decoder=(1, 1, 1, 1),
                 drop_path_rate=0.2, dims=None, dims_decoder=None, num_embeddings=50, recon=False):
        super().__init__()
        self.vqmau = VSSM(in_chans=input_channels, num_classes=num_classes, depths=depths,
                          depths_decoder=depths_decoder, drop_path_rate=drop_path_rate,
                          dims=dims, dims_decoder=dims_decoder, num_embeddings=num_embeddings, recon=recon)

    def forward(self, x):
        return self.vqmau(x)


VQMaUet = VQMaU  # name used by the released implementation

__all__ = ["VQMaU", "VQMaUet", "VSSM"]
