"""
Conformer Block implementation following torchaudio's standard design.
Reference: https://docs.pytorch.org/audio/stable/_modules/torchaudio/models/conformer.html

Key improvements over previous implementation:
1. Convolution module follows the standard bottleneck structure:
   LayerNorm -> Pointwise Conv (2x expansion) -> GLU -> Depthwise Conv -> BatchNorm -> SiLU -> Pointwise Conv -> Dropout
2. Keeps RoPE-based MultiHeadSelfAttention (advantage over torchaudio's absolute position)
3. Keeps flexible input/output dimensions for U-Net backbone compatibility
4. Uses Macaron-style FFN with 0.5 residual factor
"""

import torch
import torch.nn as nn
from einops import rearrange
from .attention import MultiHeadSelfAttention
from .func_module import FuncModule
from .residual import Residual


class ConvolutionModule(nn.Module):
    """
    Conformer Convolution Module following torchaudio's implementation.
    
    Structure:
        LayerNorm -> Pointwise Conv (1x1, 2x expansion) -> GLU -> 
        Depthwise Conv -> BatchNorm -> SiLU (Swish) -> 
        Pointwise Conv (1x1, projection) -> Dropout
    
    Args:
        input_dim: Input dimension
        num_channels: Number of channels for depthwise convolution (usually same as input_dim)
        depthwise_kernel_size: Kernel size for depthwise convolution
        dropout: Dropout probability
        use_group_norm: Use GroupNorm instead of BatchNorm (useful for small batch sizes)
    """
    def __init__(
        self,
        input_dim: int,
        num_channels: int = None,
        depthwise_kernel_size: int = 31,
        dropout: float = 0.1,
        use_group_norm: bool = False,
    ):
        super().__init__()
        
        if num_channels is None:
            num_channels = input_dim
            
        if (depthwise_kernel_size - 1) % 2 != 0:
            raise ValueError("depthwise_kernel_size must be odd to achieve 'SAME' padding.")
        
        self.layer_norm = nn.LayerNorm(input_dim)
        
        self.sequential = nn.Sequential(
            # Pointwise Conv with 2x expansion for GLU
            nn.Conv1d(
                input_dim,
                2 * num_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True,
            ),
            # GLU activation (halves the channels)
            nn.GLU(dim=1),
            # Depthwise Convolution
            nn.Conv1d(
                num_channels,
                num_channels,
                depthwise_kernel_size,
                stride=1,
                padding=(depthwise_kernel_size - 1) // 2,
                groups=num_channels,
                bias=True,
            ),
            # BatchNorm or GroupNorm
            nn.GroupNorm(num_groups=1, num_channels=num_channels)
            if use_group_norm
            else nn.BatchNorm1d(num_channels),
            # SiLU (Swish) activation
            nn.SiLU(),
            # Pointwise Conv for projection
            nn.Conv1d(
                num_channels,
                input_dim,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True,
            ),
            nn.Dropout(dropout),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor with shape (B, T, D)
        Returns:
            Output tensor with shape (B, T, D)
        """
        x = self.layer_norm(x)
        x = x.transpose(1, 2)  # (B, T, D) -> (B, D, T)
        x = self.sequential(x)
        x = x.transpose(1, 2)  # (B, D, T) -> (B, T, D)
        return x


class FeedForwardModule(nn.Module):
    """
    Conformer Feed Forward Module following torchaudio's implementation.
    
    Structure:
        LayerNorm -> Linear -> SiLU (Swish) -> Dropout -> Linear -> Dropout
    
    Args:
        input_dim: Input dimension
        hidden_dim: Hidden layer dimension (typically 4x input_dim)
        output_dim: Output dimension (typically same as input_dim)
        dropout: Dropout probability
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        if output_dim is None:
            output_dim = input_dim
            
        self.sequential = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim, bias=True),
            nn.SiLU(),  # Swish activation
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim, bias=True),
            nn.Dropout(dropout),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor with shape (*, D)
        Returns:
            Output tensor with shape (*, D)
        """
        return self.sequential(x)


class ConformerBlock(nn.Module):
    """
    Conformer Block following the Macaron-style architecture.
    
    Structure:
        x = x + 0.5 * FFN1(x)
        x = x + MHSA(x)
        x = x + Conv(x)
        x = x + 0.5 * FFN2(x)
        x = LayerNorm(x)
    
    This implementation:
    - Follows torchaudio's standard convolution module design
    - Keeps RoPE-based MultiHeadSelfAttention (advantage over torchaudio)
    - Supports flexible input/output dimensions for U-Net backbone
    
    Args:
        input_dims: Input dimension
        output_dims: Output dimension
        hidden_dims: Hidden dimension for attention and convolution
        kernel_size: Kernel size for depthwise convolution (should be odd, e.g., 31)
        dropout: Dropout probability
        num_heads: Number of attention heads
        max_seq_len: Maximum sequence length for RoPE
        mask: Attention mask type ("none", "upper", "lower")
        ffn_expansion_factor: Expansion factor for FFN hidden dimension (default: 4)
        use_group_norm: Use GroupNorm instead of BatchNorm in convolution module
    """
    def __init__(
            self,
            input_dims: int = 128,
            output_dims: int = 128,
            hidden_dims: int = 128,
            kernel_size: int = 31,
            dropout: float = 0.1,
            num_heads: int = 8,
            max_seq_len: int = 3200,
            mask: str = "none",
            ffn_expansion_factor: int = 4,
            use_group_norm: bool = False,
    ):
        super(ConformerBlock, self).__init__()
        
        # FFN hidden dimension
        ffn_hidden_dim = hidden_dims * ffn_expansion_factor
        
        # Feed Forward Module 1 (input_dims -> hidden_dims)
        self.feed_forward_1 = FeedForwardModule(
            input_dim=input_dims,
            hidden_dim=ffn_hidden_dim,
            output_dim=hidden_dims,
            dropout=dropout,
        )
        
        # Multi-Head Self Attention with RoPE
        self.self_attn_layer_norm = nn.LayerNorm(hidden_dims)
        self.self_attn = MultiHeadSelfAttention(
            model_dim=hidden_dims,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            dropout=dropout,
            mask=mask,
        )
        self.self_attn_dropout = nn.Dropout(dropout)
        
        # Convolution Module (standard torchaudio design)
        self.conv_module = ConvolutionModule(
            input_dim=hidden_dims,
            num_channels=hidden_dims,
            depthwise_kernel_size=kernel_size,
            dropout=dropout,
            use_group_norm=use_group_norm,
        )
        
        # Feed Forward Module 2 (hidden_dims -> output_dims)
        self.feed_forward_2 = FeedForwardModule(
            input_dim=hidden_dims,
            hidden_dim=ffn_hidden_dim,
            output_dim=output_dims,
            dropout=dropout,
        )
        
        # Final Layer Normalization
        self.final_layer_norm = nn.LayerNorm(output_dims)
        
        # Residual connections with dimension projection
        self.residual_i_h = Residual(input_dims, hidden_dims)
        self.residual_h_h = Residual(hidden_dims, hidden_dims)
        self.residual_h_o = Residual(hidden_dims, output_dims)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor with shape (B, T, input_dims)
        Returns:
            Output tensor with shape (B, T, output_dims)
        """
        # FFN1 with half-step residual (Macaron style)
        x = self.residual_i_h(x, 0.5 * self.feed_forward_1(x))
        
        # Multi-Head Self Attention
        residual = x
        x_attn = self.self_attn_layer_norm(x)
        x_attn = self.self_attn(x_attn)
        x_attn = self.self_attn_dropout(x_attn)
        x = self.residual_h_h(residual, x_attn)
        
        # Convolution Module
        x = self.residual_h_h(x, self.conv_module(x))
        
        # FFN2 with half-step residual (Macaron style)
        x = self.residual_h_o(x, 0.5 * self.feed_forward_2(x))
        
        # Final Layer Normalization
        x = self.final_layer_norm(x)
        
        return x


class ForwardBackwardConformerBlock(nn.Module):
    """
    Bidirectional Conformer Block using forward and backward masking.
    
    This creates a block that processes the sequence in both directions:
    - Forward block: Uses upper triangular mask (causal)
    - Backward block: Uses lower triangular mask (anti-causal)
    
    Args:
        input_dims: Input dimension
        output_dims: Output dimension
        hidden_dims: Hidden dimension
        kernel_size: Kernel size for depthwise convolution
        dropout: Dropout probability
        num_heads: Number of attention heads
        max_seq_len: Maximum sequence length for RoPE
    """
    def __init__(
            self,
            input_dims: int = 128,
            output_dims: int = 128,
            hidden_dims: int = 128,
            kernel_size: int = 31,
            dropout: float = 0.1,
            num_heads: int = 8,
            max_seq_len: int = 3200,
    ):
        super(ForwardBackwardConformerBlock, self).__init__()
        
        self.forward_block = ConformerBlock(
            input_dims=input_dims,
            output_dims=hidden_dims,
            hidden_dims=hidden_dims,
            kernel_size=kernel_size,
            dropout=dropout,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            mask='upper',
        )
        
        self.backward_block = ConformerBlock(
            input_dims=hidden_dims,
            output_dims=output_dims,
            hidden_dims=hidden_dims,
            kernel_size=kernel_size,
            dropout=dropout,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            mask='lower',
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_block(x)
        x = self.backward_block(x)
        return x


if __name__ == "__main__":
    # Test the ConformerBlock
    print("Testing ConformerBlock...")
    
    batch_size, seq_len, input_dim = 4, 320, 128
    hidden_dim = 256
    output_dim = 128
    
    # Test basic ConformerBlock
    model = ConformerBlock(
        input_dims=input_dim,
        output_dims=output_dim,
        hidden_dims=hidden_dim,
        kernel_size=31,
        dropout=0.1,
        num_heads=8,
        max_seq_len=3200,
        mask="none",
    )
    
    x = torch.randn(batch_size, seq_len, input_dim)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Number of parameters: {num_params:,}")
    
    # Test ForwardBackwardConformerBlock
    print("\nTesting ForwardBackwardConformerBlock...")
    fb_model = ForwardBackwardConformerBlock(
        input_dims=input_dim,
        output_dims=output_dim,
        hidden_dims=hidden_dim,
        kernel_size=31,
        dropout=0.1,
        num_heads=8,
        max_seq_len=3200,
    )
    
    y_fb = fb_model(x)
    print(f"ForwardBackward Output shape: {y_fb.shape}")
    
    fb_params = sum(p.numel() for p in fb_model.parameters())
    print(f"ForwardBackward Number of parameters: {fb_params:,}")
    
    print("\nAll tests passed!")
