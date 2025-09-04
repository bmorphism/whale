"""
Diffusion model implementation for whale vocalization synthesis.

This module implements diffusion probabilistic models for generating
synthetic whale vocalizations based on mel spectrograms.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict, Any, List, Tuple

class SinusoidalPositionEmbeddings(nn.Module):
    """
    Sinusoidal position embeddings for diffusion model timesteps.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = np.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class UNet(nn.Module):
    """
    U-Net architecture for diffusion model.
    
    This implementation follows a simplified version of the U-Net
    architecture commonly used in diffusion models.
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        model_channels: int = 64,
        out_channels: int = 1,
        channel_multipliers: List[int] = [1, 2, 4, 8],
        num_res_blocks: int = 2,
        time_embedding_dim: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        self.time_embedding = nn.Sequential(
            SinusoidalPositionEmbeddings(time_embedding_dim // 4),
            nn.Linear(time_embedding_dim // 4, time_embedding_dim),
            nn.SiLU(),
            nn.Linear(time_embedding_dim, time_embedding_dim),
        )
        
        # Define input convolutional layer
        self.input_conv = nn.Conv2d(in_channels, model_channels, kernel_size=3, padding=1)
        
        # Define down blocks
        self.down_blocks = nn.ModuleList()
        channels = [model_channels]
        
        for i, mult in enumerate(channel_multipliers):
            for _ in range(num_res_blocks):
                self.down_blocks.append(
                    ResBlock(
                        channels[-1],
                        model_channels * mult,
                        time_embedding_dim,
                        dropout
                    )
                )
                channels.append(model_channels * mult)
            
            # Add downsampling except for the last block
            if i != len(channel_multipliers) - 1:
                self.down_blocks.append(DownSample(channels[-1]))
                channels.append(channels[-1])
        
        # Define bottleneck blocks
        self.bottleneck = nn.ModuleList([
            ResBlock(channels[-1], channels[-1], time_embedding_dim, dropout),
            ResBlock(channels[-1], channels[-1], time_embedding_dim, dropout),
        ])
        
        # Define up blocks
        self.up_blocks = nn.ModuleList()
        
        for i, mult in list(enumerate(channel_multipliers))[::-1]:
            for _ in range(num_res_blocks + 1):
                self.up_blocks.append(
                    ResBlock(
                        channels.pop() + channels[-1],
                        model_channels * mult,
                        time_embedding_dim,
                        dropout
                    )
                )
            
            # Add upsampling except for the last block
            if i != 0:
                self.up_blocks.append(UpSample(model_channels * mult))
        
        # Define output layers
        self.output_layers = nn.Sequential(
            nn.GroupNorm(8, model_channels),
            nn.SiLU(),
            nn.Conv2d(model_channels, out_channels, kernel_size=3, padding=1),
        )
    
    def forward(self, x: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        # Embed time
        time_emb = self.time_embedding(timestep)
        
        # Apply input convolution
        h = self.input_conv(x)
        
        # Store skip connections
        skips = [h]
        
        # Down blocks
        for layer in self.down_blocks:
            if isinstance(layer, ResBlock):
                h = layer(h, time_emb)
            else:
                h = layer(h)
            skips.append(h)
        
        # Bottleneck
        for layer in self.bottleneck:
            h = layer(h, time_emb)
        
        # Up blocks
        for layer in self.up_blocks:
            if isinstance(layer, ResBlock):
                h = torch.cat([h, skips.pop()], dim=1)
                h = layer(h, time_emb)
            else:
                h = layer(h)
        
        # Output
        return self.output_layers(h)

class ResBlock(nn.Module):
    """
    Residual block with time embedding.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        dropout: float
    ):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.act2 = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_channels)
        )
        
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.norm1(x))
        h = self.conv1(h)
        
        # Add time embedding
        h = h + self.time_mlp(t)[:, :, None, None]
        
        h = self.act2(self.norm2(h))
        h = self.dropout(h)
        h = self.conv2(h)
        
        return h + self.shortcut(x)

class DownSample(nn.Module):
    """
    Downsampling layer using strided convolution.
    """
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

class UpSample(nn.Module):
    """
    Upsampling layer using transposed convolution.
    """
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.ConvTranspose2d(channels, channels, kernel_size=4, stride=2, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

class DiffusionModel:
    """
    Diffusion model for whale vocalization synthesis.
    
    Implements the diffusion process and sampling for generating
    synthetic whale vocalizations.
    """
    
    def __init__(
        self,
        model: nn.Module,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        num_diffusion_steps: int = 1000,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.model = model.to(device)
        self.device = device
        self.num_diffusion_steps = num_diffusion_steps
        
        # Define beta schedule
        self.betas = torch.linspace(beta_start, beta_end, num_diffusion_steps).to(device)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), self.alphas_cumprod[:-1]])
        
        # Calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)
        
    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward diffusion process: q(x_t | x_0).
        
        Args:
            x_0: Initial data
            t: Timesteps
            noise: Optional noise to add
            
        Returns:
            Noisy samples at timesteps t
        """
        if noise is None:
            noise = torch.randn_like(x_0)
            
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        
        return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
    
    def p_losses(self, x_0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Training loss calculation.
        
        Args:
            x_0: Initial data
            t: Timesteps
            noise: Optional noise to add
            
        Returns:
            Loss value
        """
        if noise is None:
            noise = torch.randn_like(x_0)
            
        x_t = self.q_sample(x_0, t, noise)
        predicted_noise = self.model(x_t, t)
        
        return torch.nn.functional.mse_loss(noise, predicted_noise)
    
    @torch.no_grad()
    def p_sample(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Single step of reverse diffusion sampling process.
        
        Args:
            x_t: Sample at timestep t
            t: Current timestep
            
        Returns:
            Sample at timestep t-1
        """
        betas_t = self.betas[t].reshape(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        sqrt_recip_alphas_t = self.sqrt_recip_alphas[t].reshape(-1, 1, 1, 1)
        
        # Equation 11 in the paper
        # Use model to predict the mean
        model_output = self.model(x_t, t)
        
        # Get the predicted x0
        pred_x0 = sqrt_recip_alphas_t * (x_t - sqrt_one_minus_alphas_cumprod_t * model_output)
        
        # Add noise for t > 0
        if t[0] > 0:
            noise = torch.randn_like(x_t)
            variance = torch.sqrt(self.posterior_variance[t]).reshape(-1, 1, 1, 1)
            return pred_x0 + variance * noise
        else:
            return pred_x0
    
    @torch.no_grad()
    def sample(self, shape: Tuple[int, ...], num_steps: Optional[int] = None) -> torch.Tensor:
        """
        Generate samples using the reverse diffusion process.
        
        Args:
            shape: Shape of samples to generate (batch_size, channels, height, width)
            num_steps: Optional parameter to use fewer sampling steps than training
            
        Returns:
            Generated samples
        """
        if num_steps is None:
            num_steps = self.num_diffusion_steps
            
        # Start from pure noise
        x = torch.randn(shape, device=self.device)
        
        # Iterate over diffusion steps
        for t in reversed(range(0, self.num_diffusion_steps, self.num_diffusion_steps // num_steps)):
            x = self.p_sample(x, torch.full((shape[0],), t, device=self.device, dtype=torch.long))
            
        return x