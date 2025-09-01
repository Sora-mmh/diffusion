## 5. LDM (Latent Diffusion Models)

### Theory

LDMs perform diffusion in a learned latent space rather than pixel space, making training and sampling more efficient. They use:
1. An encoder $\mathcal{E}$ to map images to latents
2. A diffusion model in latent space
3. A decoder $\mathcal{D}$ to map latents back to images

### Mathematics

**Encoding:**
$$z = \mathcal{E}(x)$$

**Latent Diffusion:**
Same as DDPM but applied to $z$ instead of $x$

**Decoding:**
$$\hat{x} = \mathcal{D}(z)$$
