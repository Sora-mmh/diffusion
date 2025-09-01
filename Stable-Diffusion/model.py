import torch


class StableDiffusionPipeline:
    def __init__(self, vae, text_encoder, unet, scheduler, device='cuda'):
        self.vae = vae.to(device)
        self.text_encoder = text_encoder.to(device)
        self.unet = unet.to(device)
        self.scheduler = scheduler
        self.device = device
        
    @torch.no_grad()
    def encode_prompt(self, prompt, negative_prompt="", batch_size=1):
        """Encode text prompts"""
        # Tokenize
        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        
        # Get embeddings
        text_embeddings = self.text_encoder(text_inputs.input_ids.to(self.device))[0]
        
        # Encode negative prompt
        uncond_inputs = self.tokenizer(
            negative_prompt,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        uncond_embeddings = self.text_encoder(uncond_inputs.input_ids.to(self.device))[0]
        
        # Concatenate for classifier-free guidance
        text_embeddings = torch.cat([uncond_embeddings, text_embeddings])
        
        return text_embeddings
    
    @torch.no_grad()
    def __call__(
        self,
        prompt,
        negative_prompt="",
        height=512,
        width=512,
        num_inference_steps=50,
        guidance_scale=7.5,
        seed=None,
    ):
        """Generate images from text prompt"""
        
        if seed is not None:
            torch.manual_seed(seed)
        
        batch_size = 1
        
        # Encode prompt
        text_embeddings = self.encode_prompt(prompt, negative_prompt, batch_size)
        
        # Prepare latents
        latents_shape = (batch_size, 4, height // 8, width // 8)
        latents = torch.randn(latents_shape, device=self.device)
        
        # Scale initial noise
        latents = latents * self.scheduler.init_noise_sigma
        
        # Set timesteps
        self.scheduler.set_timesteps(num_inference_steps)
        
        # Denoising loop
        for t in self.scheduler.timesteps:
            # Expand latents for classifier-free guidance
            latent_model_input = torch.cat([latents] * 2)
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
            
            # Predict noise
            noise_pred = self.unet(
                latent_model_input,
                t,
                encoder_hidden_states=text_embeddings,
            ).sample
            
            # Classifier-free guidance
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
            
            # Compute previous noisy sample
            latents = self.scheduler.step(noise_pred, t, latents).prev_sample
        
        # Decode latents
        latents = 1 / 0.18215 * latents
        image = self.vae.decode(latents).sample
        
        # Post-process
        image = (image / 2 + 0.5).clamp(0, 1)
        
        return image