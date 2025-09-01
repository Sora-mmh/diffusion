## 4. Score-Based Generative Models {#score-based}

### Theory

Score-based models learn the score function (gradient of log probability) and use it for sampling via Langevin dynamics or SDE solvers.

### Mathematics

**Score Function:**
$$s_\theta(x, t) = \nabla_x \log p_t(x)$$

**Training Objective (Denoising Score Matching):**
$$L = \mathbb{E}_{t, x_0, x_t} \left[ \lambda(t) \|s_\theta(x_t, t) - \nabla_{x_t} \log q(x_t | x_0)\|^2 \right]$$

**Sampling via Langevin Dynamics:**
$$x_{t-1} = x_t + \epsilon s_\theta(x_t, t) + \sqrt{2\epsilon} z$$
