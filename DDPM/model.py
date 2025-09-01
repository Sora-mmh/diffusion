import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.optim import Adam
from tqdm import tqdm

class DDPM:
    def __init__(self, model, beta_start=0.0001, beta_end=0.02, T=1000, device='cuda'):
        self.model = model
        self.T = T
        self.device = device
        
        # Linear variance schedule
        self.betas = torch.linspace(beta_start, beta_end, T).to(device)
        self.alphas = 1 - self.betas
        self.alphas_bar = torch.cumprod(self.alphas, dim=0)
        self.alphas_bar_prev = F.pad(self.alphas_bar[:-1], (1, 0), value=1.0)
        
        # Pre-compute terms for sampling
        self.sqrt_alphas_bar = torch.sqrt(self.alphas_bar)
        self.sqrt_one_minus_alphas_bar = torch.sqrt(1 - self.alphas_bar)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        
        # Posterior variance
        self.posterior_variance = self.betas * (1 - self.alphas_bar_prev) / (1 - self.alphas_bar)
        
    def q_sample(self, x_0, t, noise=None):
        """Forward process: add noise to x_0"""
        if noise is None:
            noise = torch.randn_like(x_0)
        
        sqrt_alphas_bar_t = self.sqrt_alphas_bar[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alphas_bar_t = self.sqrt_one_minus_alphas_bar[t].view(-1, 1, 1, 1)
        
        return sqrt_alphas_bar_t * x_0 + sqrt_one_minus_alphas_bar_t * noise
    
    def p_sample(self, x_t, t):
        """Reverse process: denoise x_t"""
        with torch.no_grad():
            # Predict noise
            pred_noise = self.model(x_t, t)
            
            # Calculate mean
            coeff = (1 - self.alphas[t]) / self.sqrt_one_minus_alphas_bar[t]
            mean = self.sqrt_recip_alphas[t] * (x_t - coeff * pred_noise)
            
            # Add noise (except for t=0)
            if t > 0:
                noise = torch.randn_like(x_t)
                std = torch.sqrt(self.posterior_variance[t])
                return mean + std * noise
            else:
                return mean
    
    def sample(self, batch_size, img_shape):
        """Generate samples from noise"""
        x = torch.randn(batch_size, *img_shape).to(self.device)
        
        for t in reversed(range(self.T)):
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            x = self.p_sample(x, t_batch)
        
        return x
    
    def train_step(self, x_0):
        """One training step"""
        batch_size = x_0.shape[0]
        
        # Sample random timesteps
        t = torch.randint(0, self.T, (batch_size,), device=self.device)
        
        # Sample noise
        noise = torch.randn_like(x_0)
        
        # Forward process
        x_t = self.q_sample(x_0, t, noise)
        
        # Predict noise
        pred_noise = self.model(x_t, t)
        
        # Calculate loss
        loss = F.mse_loss(pred_noise, noise)
        
        return loss

# Simple UNet for noise prediction
class SimpleUNet(nn.Module):
    def __init__(self, in_channels=3, time_dim=256):
        super().__init__()
        self.time_dim = time_dim
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim * 4),
        )
        
        # Encoder
        self.conv1 = nn.Conv2d(in_channels, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(128, 256, 3, stride=2, padding=1)
        
        # Bottleneck
        self.bottleneck = nn.Conv2d(256, 256, 3, padding=1)
        
        # Decoder
        self.upconv3 = nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1)
        self.upconv2 = nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1)
        self.final = nn.Conv2d(64, in_channels, 3, padding=1)
        
    def forward(self, x, t):
        # Time embedding
        t_emb = self.get_time_embedding(t)
        t_emb = self.time_mlp(t_emb)
        
        # Encoder
        h1 = F.relu(self.conv1(x))
        h2 = F.relu(self.conv2(h1))
        h3 = F.relu(self.conv3(h2))
        
        # Bottleneck
        h = F.relu(self.bottleneck(h3))
        
        # Decoder
        h = F.relu(self.upconv3(h))
        h = F.relu(self.upconv2(h))
        out = self.final(h)
        
        return out
    
    def get_time_embedding(self, t):
        half_dim = self.time_dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        return emb

