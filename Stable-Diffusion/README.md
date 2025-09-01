## 6. Stable Diffusion

### Theory

Stable Diffusion is a specific implementation of LDM with:
- VAE for encoding/decoding (factor 8 downsampling)
- UNet with cross-attention for text conditioning
- CLIP text encoder
- Classifier-free guidance

### Architecture Components

1. **VAE**: KL-regularized autoencoder
2. **Text Encoder**: CLIP ViT-L/14 or OpenCLIP
3. **UNet**: With ResNet blocks and cross-attention layers
4. **Scheduler**: DDPM, DDIM, or other variants
