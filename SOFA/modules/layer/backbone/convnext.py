"""
ConvNeXt Backbone for SOFA.

This module provides ConvNeXtBackbone, which is essentially UNetBackbone
with ConvNeXt1DBlock as the default block type.
"""

import torch
import torch.nn as nn

from modules.layer.backbone.unet import UNetBackbone
from modules.layer.block.resnet_block import ConvNeXt1DBlock
from modules.layer.scaling.stride_conv import DownSampling, UpSampling


class ConvNeXtBackbone(UNetBackbone):
    """
    ConvNeXt-based U-Net Backbone.
    
    This is a UNetBackbone that uses ConvNeXt1DBlock instead of ResidualBasicBlock.
    All other architecture (up/downsampling, skip connections) remains the same.
    
    Args:
        input_dims (int): Input feature dimension (e.g., n_mels).
        output_dims (int): Output feature dimension.
        hidden_dims (int): Base hidden dimension.
        down_sampling_factor (int): Factor for each downsampling step. Defaults to 3.
        down_sampling_times (int): Number of downsampling stages. Defaults to 7.
        channels_scaleup_factor (float): Channel multiplier per stage. Defaults to 1.5.
        intermediate_dim_ratio (int): Ratio for ConvNeXt intermediate dim. Defaults to 4.
        kernel_size (int): Kernel size for depthwise conv. Defaults to 7.
        layer_scale_init_value (float): Initial value for layer scale. Defaults to 1e-6.
    """
    
    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        hidden_dims: int,
        down_sampling_factor: int = 3,
        down_sampling_times: int = 7,
        channels_scaleup_factor: float = 1.5,
        # ConvNeXt-specific parameters
        intermediate_dim_ratio: int = 4,
        kernel_size: int = 7,
        layer_scale_init_value: float = 1e-6,
        **kwargs
    ):
        # Call parent constructor with ConvNeXt1DBlock as the block type
        super().__init__(
            input_dims=input_dims,
            output_dims=output_dims,
            hidden_dims=hidden_dims,
            block=ConvNeXt1DBlock,
            down_sampling=DownSampling,
            up_sampling=UpSampling,
            down_sampling_factor=down_sampling_factor,
            down_sampling_times=down_sampling_times,
            channels_scaleup_factor=channels_scaleup_factor,
            # Pass ConvNeXt-specific kwargs to ConvNeXt1DBlock
            intermediate_dim_ratio=intermediate_dim_ratio,
            kernel_size=kernel_size,
            layer_scale_init_value=layer_scale_init_value,
        )


if __name__ == "__main__":
    # Test the ConvNeXt backbone
    model = ConvNeXtBackbone(
        input_dims=128,  # e.g., n_mels
        output_dims=512, 
        hidden_dims=64,
        down_sampling_factor=3,
        down_sampling_times=5,
        channels_scaleup_factor=1.5,
    )
    print(model)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    x = torch.randn(4, 320, 128)  # (B, T, C)
    out = model(x)
    print(f"Input shape: {x.shape}, Output shape: {out.shape}")
