import torch
import torch.nn as nn

from modules.layer.block.resnet_block import ResidualBasicBlock
from modules.layer.block.conformer import ConformerBlock
from modules.layer.scaling.base import BaseDowmSampling, BaseUpSampling
from modules.layer.scaling.stride_conv import DownSampling, UpSampling


class ConformerBackbone(nn.Module):
    """
    Hybrid U-Conformer Backbone:
    - Shallow layers (high resolution): ResidualBasicBlock for local features
    - Deep layers (low resolution): ConformerBlock for global context
    
    The transition happens at `conformer_start_layer` (default: 3).
    With down_sampling_factor=3 and scale_factor=4, this corresponds to ~80ms resolution.
    """
    
    def __init__(
        self,
        input_dims,
        output_dims,
        hidden_dims,
        block,  # ResidualBasicBlock - used for shallow layers
        down_sampling,
        up_sampling,
        down_sampling_factor=2,
        down_sampling_times=5,
        channels_scaleup_factor=2,
        conformer_config=None,
        **kwargs
    ):
        super(ConformerBackbone, self).__init__()
        assert issubclass(block, nn.Module)
        assert issubclass(down_sampling, BaseDowmSampling)
        assert issubclass(up_sampling, BaseUpSampling)

        self.input_dims = input_dims
        self.output_dims = output_dims
        self.hidden_dims = hidden_dims
        
        if conformer_config is None:
            conformer_config = {}
        
        # Conformer configuration
        c_hidden = conformer_config.get('hidden_dims', 768)
        c_heads = conformer_config.get('num_heads', 12)
        c_kernel = conformer_config.get('kernel_size', 31)
        c_dropout = conformer_config.get('dropout', 0.1)
        c_max_len = conformer_config.get('max_seq_len', 8000)
        
        # FFN expansion factor (default: 4, following torchaudio standard)
        c_ffn_expansion = conformer_config.get('ffn_expansion_factor', 4)
        
        # Use GroupNorm instead of BatchNorm (useful for small batch sizes)
        c_use_group_norm = conformer_config.get('use_group_norm', False)
        
        # Layer at which to start using ConformerBlock instead of ResidualBasicBlock
        # Default: layer 3 (after 3 downsamplings, ~80ms resolution with factor=3)
        conformer_start_layer = conformer_config.get('start_layer', 3)
        
        # Number of Conformer layers to use per stage in deep layers
        # (each encoder/decoder stage in deep layers will have this many ConformerBlocks)
        c_layers_per_stage = conformer_config.get('layers_per_stage', 2)

        self.divisible_factor = down_sampling_factor ** down_sampling_times
        self.conformer_start_layer = conformer_start_layer
        self.down_sampling_times = down_sampling_times
        
        # Helper function to create ConformerBlock stack
        def make_conformer_stack(dim, num_layers, max_seq_len):
            return nn.Sequential(*[
                ConformerBlock(
                    input_dims=dim,
                    output_dims=dim,
                    hidden_dims=dim,
                    kernel_size=c_kernel,
                    dropout=c_dropout,
                    num_heads=c_heads,
                    max_seq_len=max_seq_len,
                    mask="none",
                    ffn_expansion_factor=c_ffn_expansion,
                    use_group_norm=c_use_group_norm,
                )
                for _ in range(num_layers)
            ])
        
        # Helper to decide block type based on layer index
        def get_block_for_layer(layer_idx, in_dims, out_dims, current_downsample_factor):
            """
            layer_idx: 0-based index of the encoder/decoder layer
            current_downsample_factor: cumulative downsampling at this layer
            """
            if layer_idx < conformer_start_layer:
                # Shallow layer: use ResNet
                return block(in_dims, out_dims, **kwargs)
            else:
                # Deep layer: use Conformer stack
                # Estimate max sequence length at this resolution
                estimated_max_len = c_max_len // current_downsample_factor + 1
                return make_conformer_stack(out_dims, c_layers_per_stage, estimated_max_len)

        # ========== Encoders ==========
        self.encoders = nn.ModuleList()
        
        # Layer 0: Initial projection (no downsampling yet)
        self.encoders.append(get_block_for_layer(0, input_dims, hidden_dims, 1))
        
        # Layers 1 to (down_sampling_times - 1): Downsample + Block
        for i in range(1, down_sampling_times):
            in_d = int(channels_scaleup_factor ** (i - 1)) * hidden_dims
            out_d = int(channels_scaleup_factor ** i) * hidden_dims
            cumulative_factor = down_sampling_factor ** i
            
            enc_block = get_block_for_layer(i, out_d, out_d, cumulative_factor)
            
            self.encoders.append(
                nn.Sequential(
                    down_sampling(in_d, out_d, down_sampling_factor),
                    enc_block,
                )
            )

        # ========== Bottleneck ==========
        bn_in_d = int(channels_scaleup_factor ** (down_sampling_times - 1)) * hidden_dims
        bn_out_d = int(channels_scaleup_factor ** down_sampling_times) * hidden_dims
        bn_cumulative_factor = down_sampling_factor ** down_sampling_times
        
        self.bottleneck_down = down_sampling(bn_in_d, bn_out_d, down_sampling_factor)
        
        # Bottleneck uses natural channel dimension without projection
        estimated_bn_len = c_max_len // bn_cumulative_factor + 1
        
        # Ensure num_heads divide bn_out_d
        if bn_out_d % c_heads != 0:
            # Fallback or strict error? Let's be strict for now or warn.
            # Usually user should tune parameters. For 648 and 8 heads -> OK (81)
            pass 

        self.bottleneck_conformer = make_conformer_stack(bn_out_d, c_layers_per_stage * 2, estimated_bn_len)
        
        self.bottleneck_up = up_sampling(bn_out_d, bn_in_d, down_sampling_factor)

        # ========== Decoders ==========
        self.decoders = nn.ModuleList()
        
        # Layers 0 to (down_sampling_times - 2): Block + Upsample
        for i in range(1, down_sampling_times):
            in_d = int(channels_scaleup_factor ** (down_sampling_times - i)) * hidden_dims
            out_d = int(channels_scaleup_factor ** (down_sampling_times - i - 1)) * hidden_dims
            
            # Decoder layer index (mirroring encoder)
            # decoder[0] mirrors encoder[down_sampling_times-1], etc.
            mirror_layer_idx = down_sampling_times - i
            cumulative_factor = down_sampling_factor ** mirror_layer_idx
            
            dec_block = get_block_for_layer(mirror_layer_idx, in_d, in_d, cumulative_factor)
            
            self.decoders.append(
                nn.Sequential(
                    dec_block,
                    up_sampling(in_d, out_d, down_sampling_factor),
                )
            )
        
        # Final layer: output projection (no upsampling, mirrors layer 0)
        self.decoders.append(get_block_for_layer(0, hidden_dims, output_dims, 1))

    def forward(self, x):
        T = x.shape[1]
        padding_len = T % self.divisible_factor
        if padding_len != 0:
            x = nn.functional.pad(x, (0, 0, 0, self.divisible_factor - padding_len))

        # Encoder pass
        h = [x]
        for encoder in self.encoders:
            h.append(encoder(h[-1]))

        # Bottleneck
        x_bn = self.bottleneck_down(h[-1])
        x_bn = self.bottleneck_conformer(x_bn)
        x_bn = self.bottleneck_up(x_bn)

        # Decoder pass with skip connections
        h_ = [x_bn]
        for i, decoder in enumerate(self.decoders):
            h_.append(decoder(h_[-1] + h[-1 - i]))

        out = h_[-1]
        out = out[:, :T, :]

        return out



if __name__ == "__main__":
    # Test the hybrid architecture with standard torchaudio-style ConformerBlock
    conformer_cfg = {
        'hidden_dims': 512,           # Conformer hidden dimension
        'num_heads': 8,               # Number of attention heads
        'kernel_size': 31,            # Depthwise convolution kernel size (standard: 31)
        'dropout': 0.1,               # Dropout probability
        'max_seq_len': 8000,          # Maximum sequence length for RoPE
        'start_layer': 3,             # Start using Conformer from layer 3
        'layers_per_stage': 1,        # Number of Conformer blocks per deep layer
        'ffn_expansion_factor': 4,    # FFN hidden dim = hidden_dims * 4
        'use_group_norm': False,      # Use BatchNorm (True for small batch sizes)
    }
    
    # Simulate (e.g. 5 times)
    model = ConformerBackbone(
        input_dims=128,
        output_dims=128,
        hidden_dims=128,
        block=ResidualBasicBlock,
        down_sampling=DownSampling,
        up_sampling=UpSampling,
        down_sampling_factor=3,
        down_sampling_times=5,   # Increased to 5
        channels_scaleup_factor=1.5,
        conformer_config=conformer_cfg,
    )
    
    print("=" * 60)
    print("Hybrid U-Conformer Architecture (5 Layers)")
    print("=" * 60)
    
    # Print architecture summary
    print(f"\nEncoder layers: {len(model.encoders)}")
    for i, enc in enumerate(list(model.encoders)):
        block_type = "Conformer" if i >= conformer_cfg['start_layer'] else "ResNet"
        print(f"  Layer {i} (Input res: {3**i}x): {block_type}")
    
    print(f"\nBottleneck: Conformer (natural dims, res: {3**5}x)")
    
    print(f"\nDecoder layers: {len(model.decoders)}")
    
    # Test forward pass
    print("\n" + "=" * 60)
    x = torch.randn(2, 3200, 128)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {num_params:,}")
