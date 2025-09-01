
import numpy as np
import torch
from DDPM.model import DDPM

class DDIM(DDPM):
    def __init__(self, model, beta_start=0.0001, beta_end=0.02, T=1000, device='cuda'):
        super().__init__(model, beta_start, beta_end, T, device)
        
    def ddim_sample(self, x_t, t, t_prev, eta=0.0):
        """DDIM sampling step"""
        with torch.no_grad():
            # Predict noise
            pred_noise = self.model(x_t, t)
            
            # Predict x_0
            alpha_bar_t = self.alphas_bar[t]
            alpha_bar_t_prev = self.alphas_bar[t_prev] if t_prev >= 0 else 1.0
            
            pred_x0 = (x_t - torch.sqrt(1 - alpha_bar_t) * pred_noise) / torch.sqrt(alpha_bar_t)
            
            # Direction pointing to x_t
            dir_xt = torch.sqrt(1 - alpha_bar_t_prev - eta**2 * (1 - alpha_bar_t_prev) / (1 - alpha_bar_t) * (1 - alpha_bar_t / alpha_bar_t_prev)) * pred_noise
            
            # Random noise
            noise = eta * torch.randn_like(x_t) * torch.sqrt((1 - alpha_bar_t / alpha_bar_t_prev))
            
            # x_{t-1}
            x_prev = torch.sqrt(alpha_bar_t_prev) * pred_x0 + dir_xt + noise
            
            return x_prev
    
    def sample_ddim(self, batch_size, img_shape, steps=50, eta=0.0):
        """Fast sampling with DDIM"""
        # Select subset of timesteps
        c = self.T // steps
        timesteps = np.asarray(list(range(0, self.T, c)))
        
        x = torch.randn(batch_size, *img_shape).to(self.device)
        
        for i in reversed(range(len(timesteps))):
            t = torch.full((batch_size,), timesteps[i], device=self.device, dtype=torch.long)
            t_prev = timesteps[i-1] if i > 0 else -1
            x = self.ddim_sample(x, t, t_prev, eta)
        
        return x