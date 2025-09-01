import torch

from DDPM.model import DDPM


class LatentDiffusion:
    def __init__(self, vae, unet, beta_start=0.0001, beta_end=0.02, T=1000, device='cuda'):
        self.vae = vae
        self.unet = unet
        self.device = device
        
        # Initialize DDPM in latent space
        self.ddpm = DDPM(unet, beta_start, beta_end, T, device)
    
    def encode(self, x):
        """Encode images to latent space"""
        with torch.no_grad():
            latent = self.vae.encode(x).latent_dist.sample()
            # Scale latent (following Stable Diffusion)
            latent = latent * 0.18215
        return latent
    
    def decode(self, z):
        """Decode latents to images"""
        with torch.no_grad():
            # Unscale latent
            z = z / 0.18215
            image = self.vae.decode(z).sample
        return image
    
    def train_step(self, x):
        """Training step for latent diffusion"""
        # Encode to latent space
        z = self.encode(x)
        
        # Train diffusion model in latent space
        loss = self.ddpm.train_step(z)
        
        return loss
    
    def sample(self, batch_size, latent_shape):
        """Generate samples"""
        # Sample in latent space
        z = self.ddpm.sample(batch_size, latent_shape)
        
        # Decode to image space
        x = self.decode(z)
        
        return x

# Conditional Latent Diffusion
class ConditionalLatentDiffusion(LatentDiffusion):
    def __init__(self, vae, unet, text_encoder, beta_start=0.0001, beta_end=0.02, T=1000, device='cuda'):
        super().__init__(vae, unet, beta_start, beta_end, T, device)
        self.text_encoder = text_encoder
    
    def encode_text(self, text):
        """Encode text to embeddings"""
        with torch.no_grad():
            text_embeddings = self.text_encoder(text)
        return text_embeddings
    
    def train_step(self, x, text):
        """Training step with text conditioning"""
        # Encode image and text
        z = self.encode(x)
        text_emb = self.encode_text(text)
        
        batch_size = z.shape[0]
        
        # Sample timesteps
        t = torch.randint(0, self.ddpm.T, (batch_size,), device=self.device)
        
        # Sample noise
        noise = torch.randn_like(z)
        
        # Forward process
        z_t = self.ddpm.q_sample(z, t, noise)
        
        # Predict noise with conditioning
        pred_noise = self.unet(z_t, t, text_emb)
        
        # Calculate loss
        loss = F.mse_loss(pred_noise, noise)
        
        return loss
    
    def sample_conditional(self, text, batch_size, latent_shape, cfg_scale=7.5):
        """Generate samples with text conditioning"""
        # Encode text
        text_emb = self.encode_text(text)
        
        # Also get unconditional embedding (empty text)
        uncond_emb = self.encode_text([""] * batch_size)
        
        # Start from noise
        z = torch.randn(batch_size, *latent_shape).to(self.device)
        
        for t in reversed(range(self.ddpm.T)):
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            
            # Predict noise for both conditional and unconditional
            with torch.no_grad():
                noise_pred_uncond = self.unet(z, t_batch, uncond_emb)
                noise_pred_text = self.unet(z, t_batch, text_emb)
                
                # Classifier-free guidance
                noise_pred = noise_pred_uncond + cfg_scale * (noise_pred_text - noise_pred_uncond)
            
            # Denoise
            z = self.ddpm.p_sample_with_pred_noise(z, t_batch, noise_pred)
        
        # Decode to image
        x = self.decode(z)
        
        return x