# Complete Guide to Diffusion Methods: Theory, Math, and Implementation

## Table of Contents
1. Introduction to Diffusion Models
2. DDPM (Denoising Diffusion Probabilistic Models)
3. DDIM (Denoising Diffusion Implicit Models)
4. Score-Based Generative Models
5. LDM (Latent Diffusion Models)
6. Stable Diffusion
8. Recent Advances

---

## 0. Introduction to Diffusion Models

Diffusion models are a class of generative models that learn to generate data by reversing a gradual noising process. The core idea is to slowly add noise to data until it becomes pure noise, then learn to reverse this process.

### Key Concepts:
- **Forward Process**: Gradually adds Gaussian noise to data
- **Reverse Process**: Learns to denoise, recovering the original data
- **Markov Chain**: Both processes are Markov chains with learned transition kernels


## 1. Recent Advances

### 1.1 DALL-E 2

Uses CLIP to create a joint embedding space for text and images, then uses a diffusion prior and decoder.

### 1.2 Imagen

Google's text-to-image model using a frozen T5 text encoder and cascaded diffusion models.

### 1.3 Flow Matching

Generalizes diffusion to arbitrary probability paths, not just Gaussian.

```python
class FlowMatching:
    def __init__(self, model, sigma_min=0.001):
        self.model = model
        self.sigma_min = sigma_min
    
    def conditional_flow(self, x_0, x_1, t):
        """Linear interpolation flow"""
        return (1 - t) * x_0 + t * x_1
    
    def train_step(self, x_0, x_1):
        """Train flow matching model"""
        batch_size = x_0.shape[0]
        
        # Sample time uniformly
        t = torch.rand(batch_size, 1, 1, 1).to(x_0.device)
        
        # Compute interpolation
        x_t = self.conditional_flow(x_0, x_1, t)
        
        # Target velocity
        v_target = x_1 - x_0
        
        # Predict velocity
        v_pred = self.model(x_t, t.squeeze())
        
        # Loss
        loss = F.mse_loss(v_pred, v_target)
        
        return loss
```

### 1.4 Consistency Models

Learn to map any point on the ODE trajectory directly to the data distribution.

### 1.5 EDM (Elucidating Diffusion Models)

Provides theoretical analysis and improved training/sampling techniques.

---

## Practical Training Tips

1. **Data Preprocessing**:
   - Normalize images to [-1, 1]
   - Use data augmentation carefully
   - Consider aspect ratio preservation

2. **Architecture Choices**:
   - Use attention at lower resolutions (16x16, 32x32)
   - Group normalization instead of batch norm
   - Sinusoidal positional embeddings for time

3. **Training Strategies**:
   - Use EMA (Exponential Moving Average) of model weights
   - Gradient clipping
   - Learning rate warmup
   - Mixed precision training

4. **Sampling Optimizations**:
   - DDIM for faster sampling
   - Use fewer steps with better schedulers
   - Implement ancestral sampling for diversity

## Complete Training Example

```python
def train_diffusion_model(
    model,
    dataset,
    num_epochs=100,
    batch_size=32,
    learning_rate=1e-4,
    device='cuda'
):
    # Initialize diffusion
    diffusion = DDPM(model, device=device)
    
    # Setup optimizer
    optimizer = Adam(model.parameters(), lr=learning_rate)
    
    # Setup dataloader
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4
    )
    
    # EMA for stable generation
    ema = ExponentialMovingAverage(model.parameters(), decay=0.995)
    
    # Training loop
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{num_epochs}')
        
        for batch_idx, (images, _) in enumerate(pbar):
            images = images.to(device)
            
            # Normalize to [-1, 1]
            images = images * 2 - 1
            
            # Forward pass
            loss = diffusion.train_step(images)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            # Update EMA
            ema.update()
            
            # Logging
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
            # Generate samples periodically
            if batch_idx % 100 == 0:
                model.eval()
                with ema.average_parameters():
                    samples = diffusion.sample(4, images.shape[1:])
                    # Save or visualize samples
                model.train()
        
        avg_loss = total_loss / len(dataloader)
        print(f'Epoch {epoch+1}, Average Loss: {avg_loss:.4f}')
        
        # Save checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'ema_state_dict': ema.state_dict(),
                'loss': avg_loss,
            }, f'checkpoint_epoch_{epoch+1}.pt')
    
    return model

class ExponentialMovingAverage:
    def __init__(self, parameters, decay=0.995):
        self.parameters = list(parameters)
        self.decay = decay
        self.shadow_params = [p.clone().detach() for p in self.parameters]
    
    def update(self):
        for param, shadow_param in zip(self.parameters, self.shadow_params):
            shadow_param.mul_(self.decay).add_(param.data, alpha=1 - self.decay)
    
    @contextlib.contextmanager
    def average_parameters(self):
        saved_params = [p.clone() for p in self.parameters]
        for param, shadow_param in zip(self.parameters, self.shadow_params):
            param.data.copy_(shadow_param)
        yield
        for param, saved_param in zip(self.parameters, saved_params):
            param.data.copy_(saved_param)
```

---

## Resources and References

### Papers
- **DDPM**: [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- **DDIM**: [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502)
- **Score-Based**: [Score-Based Generative Modeling through SDEs](https://arxiv.org/abs/2011.13456)
- **LDM/Stable Diffusion**: [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)
- **Classifier-Free Guidance**: [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598)
- **EDM**: [Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364)

### Implementations
- [CompVis/stable-diffusion](https://github.com/CompVis/stable-diffusion)
- [openai/guided-diffusion](https://github.com/openai/guided-diffusion)
- [lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch)
- [huggingface/diffusers](https://github.com/huggingface/diffusers)

### Tutorials
- [The Annotated Diffusion Model](https://huggingface.co/blog/annotated-diffusion)
- [Understanding Diffusion Models: A Unified Perspective](https://arxiv.org/abs/2208.11970)
- [Lil'Log - What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)

This guide provides a comprehensive foundation for understanding and implementing diffusion models. Each method builds upon previous concepts, and the implementations are designed to be educational while remaining functional.