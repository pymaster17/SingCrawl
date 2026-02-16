import torch.nn as nn


class ResidualBasicBlock(nn.Module):
    def __init__(self, input_dims, output_dims, hidden_dims=None, n_groups=16):
        super(ResidualBasicBlock, self).__init__()

        self.input_dims = input_dims
        self.output_dims = output_dims
        self.hidden_dims = (
            hidden_dims
            if hidden_dims is not None
            else max(n_groups * (output_dims // n_groups), n_groups)
        )
        self.n_groups = n_groups

        self.block = nn.Sequential(
            nn.Conv1d(
                self.input_dims,
                self.hidden_dims,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(self.n_groups, self.hidden_dims),
            nn.Hardswish(),
            nn.Conv1d(
                self.hidden_dims,
                self.output_dims,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
        )

        self.shortcut = nn.Sequential(
            nn.Linear(self.input_dims, self.output_dims, bias=False)
            if self.input_dims != self.output_dims
            else nn.Identity()
        )

        self.out = nn.Sequential(
            nn.LayerNorm(self.output_dims),
            nn.Hardswish(),
        )

    def forward(self, x):
        x = self.block(x.transpose(1, 2)).transpose(1, 2) + self.shortcut(x)
        x = self.out(x)
        return x


class ResidualBottleNeckBlock(nn.Module):
    def __init__(self, input_dims, output_dims, hidden_dims=None, n_groups=16):
        super(ResidualBottleNeckBlock, self).__init__()

        self.input_dims = input_dims
        self.output_dims = output_dims
        self.hidden_dims = (
            hidden_dims
            if hidden_dims is not None
            else max(n_groups * ((output_dims // 4) // n_groups), n_groups)
        )
        self.n_groups = n_groups

        self.input_proj = nn.Linear(self.input_dims, self.hidden_dims, bias=False)
        self.conv = nn.Sequential(
            nn.GroupNorm(self.n_groups, self.hidden_dims),
            nn.Hardswish(),
            nn.Conv1d(
                self.hidden_dims,
                self.hidden_dims,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(self.n_groups, self.hidden_dims),
            nn.Hardswish(),
        )
        self.output_proj = nn.Linear(self.hidden_dims, self.output_dims, bias=False)

        self.shortcut = nn.Sequential(
            nn.Linear(self.input_dims, self.output_dims)
            if self.input_dims != self.output_dims
            else nn.Identity()
        )

        self.out = nn.Sequential(
            nn.LayerNorm(self.output_dims),
            nn.Hardswish(),
        )

    def forward(self, x):
        h = self.input_proj(x)
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.output_proj(h)
        return self.out(h + self.shortcut(x))


class ConvNeXt1DBlock(nn.Module):
    """
    ConvNeXt Block adapted to 1D audio/sequence processing.
    
    This block has the same interface as ResidualBasicBlock, so it can be used
    as a drop-in replacement in UNetBackbone.
    
    Structure:
        DepthwiseConv (7x1) -> LayerNorm -> Pointwise Expand -> GELU -> Pointwise Project
        With residual connection and Layer Scale.
    
    Args:
        input_dims (int): Number of input channels.
        output_dims (int): Number of output channels.
        intermediate_dim_ratio (int): Expansion ratio for intermediate dim. Defaults to 4.
        kernel_size (int): Kernel size for depthwise conv. Defaults to 7.
        layer_scale_init_value (float): Initial value for layer scale. Defaults to 1e-6.
    """
    
    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        intermediate_dim_ratio: int = 4,
        kernel_size: int = 7,
        layer_scale_init_value: float = 1e-6,
        **kwargs  # Accept extra kwargs for compatibility with UNetBackbone
    ):
        super().__init__()
        import torch
        
        self.input_dims = input_dims
        self.output_dims = output_dims
        intermediate_dim = input_dims * intermediate_dim_ratio
        
        # Depthwise convolution (groups=input_dims means each channel processed separately)
        self.dwconv = nn.Conv1d(
            input_dims, input_dims, 
            kernel_size=kernel_size, 
            padding=kernel_size // 2, 
            groups=input_dims
        )
        self.norm = nn.LayerNorm(input_dims, eps=1e-6)
        
        # Inverted bottleneck: expand then project
        self.pwconv1 = nn.Linear(input_dims, intermediate_dim)  # Pointwise expand
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, output_dims)  # Pointwise project
        
        # Layer Scale
        if layer_scale_init_value is not None and layer_scale_init_value > 0:
            self.gamma = nn.Parameter(
                layer_scale_init_value * torch.ones(output_dims), 
                requires_grad=True
            )
        else:
            self.gamma = None
        
        # Shortcut for dimension mismatch
        self.shortcut = (
            nn.Linear(input_dims, output_dims, bias=False)
            if input_dims != output_dims
            else nn.Identity()
        )
    
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, T, C)
        Returns:
            Output tensor of shape (B, T, C')
        """
        residual = self.shortcut(x)
        
        # Depthwise conv expects (B, C, T)
        x = x.transpose(1, 2)
        x = self.dwconv(x)
        x = x.transpose(1, 2)  # Back to (B, T, C)
        
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        
        if self.gamma is not None:
            x = self.gamma * x
        
        x = residual + x
        return x

