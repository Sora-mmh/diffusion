## 3. DDIM (Denoising Diffusion Implicit Models) 

### Theory

DDIM is a deterministic variant of DDPM that allows for faster sampling by skipping timesteps. It uses the same training objective but modifies the sampling process.

### Mathematics

**Deterministic Sampling:**
$$x_{t-1} = \sqrt{\bar{\alpha}_{t-1}} \left( \frac{x_t - \sqrt{1-\bar{\alpha}_t}\epsilon_\theta(x_t, t)}{\sqrt{\bar{\alpha}_t}} \right) + \sqrt{1-\bar{\alpha}_{t-1}-\sigma_t^2} \epsilon_\theta(x_t, t)$$

When $\sigma_t = 0$, the process becomes deterministic.

