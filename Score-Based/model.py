import numpy as np
import torch


class ScoreBasedModel:
    def __init__(self, model, sigma_min=0.01, sigma_max=50, N=1000, device='cuda'):
        self.model = model
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.N = N
        self.device = device
        
        # Geometric progression of noise levels
        self.sigmas = torch.exp(torch.linspace(
            np.log(sigma_max), np.log(sigma_min), N
        )).to(device)
    
    def perturb_data(self, x_0, sigma):
        """Add Gaussian noise with standard deviation sigma"""
        noise = torch.randn_like(x_0)
        return x_0 + sigma * noise, noise
    
    def score_matching_loss(self, x_0):
        """Denoising score matching loss"""
        batch_size = x_0.shape[0]
        
        # Sample random noise levels
        idx = torch.randint(0, self.N, (batch_size,), device=self.device)
        sigma = self.sigmas[idx].view(-1, 1, 1, 1)
        
        # Perturb data
        x_t, noise = self.perturb_data(x_0, sigma)
        
        # Predict score
        score_pred = self.model(x_t, sigma.squeeze())
        
        # Target score
        score_target = -noise / sigma
        
        # Loss
        loss = torch.mean((score_pred - score_target)**2)
        
        return loss
    
    def langevin_sampling(self, batch_size, img_shape, n_steps=100):
        """Sample using Langevin dynamics"""
        x = torch.randn(batch_size, *img_shape).to(self.device)
        
        for i, sigma in enumerate(reversed(self.sigmas)):
            sigma_batch = torch.full((batch_size,), sigma, device=self.device)
            
            for _ in range(n_steps):
                score = self.model(x, sigma_batch)
                noise = torch.randn_like(x)
                
                # Langevin dynamics step
                step_size = (sigma / self.sigmas[-1]) ** 2
                x = x + step_size * score + torch.sqrt(2 * step_size) * noise
        
        return x