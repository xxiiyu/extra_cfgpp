## Technical Details

Basically for implementation, I did the following derivation and applied it.

In general for both diffusion and RF, $x_t = \alpha_t \hat x_0+\sigma_t \hat \epsilon$. Note that $\hat x_0$ is simply the clean estimate, or the $denoised$ estimate.

Now the key of CFG++ is ["keeping the renoising components equivalent to unconditional sampling."](https://openreview.net/pdf?id=E77uvbOTtp#page=5) As in, for guided generation, instead of letting the noisy latent be $x_{t,\color{coral}cfg}=\alpha_t\hat x_{0,cond}+\sigma_t{\color{coral}\epsilon_{cond}},$ let it be $x_{t,\color{teal}cfg++}=\alpha_t\hat x_{0,cond}+\sigma_t{\color{teal}\epsilon_\varnothing}.$ (e.g. [Figure 2.](https://openreview.net/pdf?id=E77uvbOTtp#page=3))

What does that imply for implementation? First, I can write the unguided generation noisy latent as $x_{t,\color{dodgerblue}\varnothing}=\alpha_t\hat x_{0,\color{dodgerblue}\varnothing}+\sigma_t{\color{dodgerblue}\epsilon_\varnothing}.$ Then:

$$x_{t,\color{teal}cfg++} - x_{t,\color{dodgerblue}\varnothing} = \alpha_t \left( \hat x_{0,\color{teal}cond} - \hat x_{0,\color{dodgerblue}\varnothing} \right) + \sigma_t \left( \cancel{\color{teal}\epsilon_\varnothing} - \cancel{\color{dodgerblue}\epsilon_\varnothing} \right)$$

Rearrange:

$$x_{t,\color{teal}cfg++} = x_{t,\color{dodgerblue}\varnothing} + \alpha_t \left( \hat x_{0,\color{teal}cond} - \hat x_{0,\color{dodgerblue}\varnothing} \right)$$

So basically in this extension, to turn any sampler into cfg++, I just made the sampler work to get an unconditional, then shift it by the second term. Pretty simple, and seems to work well.

## Checking Empirically

I compared the output of mine vs. vanilla comfy's `gradient_estimation_cfg_pp` on an eps-pred model - the output is nearly the same, with very minute differences that I think can be chalked up to small float imprecisions.  

![](./.assets/comparison_gradient_est.webp)

I chose to check using this combination specifically because the ones I added either lack a vanilla implementation (so I can't compare to vanilla, cause there is no vanilla), or that the vanilla one is broken on RF. So the only choice is to compare something on eps- models. That leaves `dpmpp_2m`, `dpmpp_2s_ancestral`, `res_multistep_ancestral`, `res_multistep`, and `gradient_estimation`.  

However, the former 4 are not suitable. They actually do not follow the "keep renoising unconditional" rule in comfy's implementation, meaning that differences are 'expected' so to speak given my assumptions. That leaves `gradient_estimation` as the only good candidate.

---

**`dpmpp_2s_ancestral`** I believe follows authors' **DPM++ (2S)** which has it inverted; primary denoising term is uncond and higher order terms are cond:

$$x_{t_i} = \underbrace{\mathbf{\color{teal}\hat{x}_\varnothing(x_{t_{i-1}})}}_{\text{should be cond}} - e^{-h_i} \mathbf{\hat{x}_\varnothing(x_{t_{i-1}})} + \frac{1-e^{-h_i}}{2r_i} \left( \underbrace{\mathbf{\color{dodgerblue}\hat{x}_c^\lambda(u_i)}}_{\text{ should be unc}} - \mathbf{\hat{x}_\varnothing(x_{t_{i-1}})} \right) + e^{-h_i} x_{t_{i-1}}$$

---

**`dpmpp_2m`** mixes a conditional `denoised` into the higher order update:

```python

@torch.no_grad()
def sample_dpmpp_2m_cfg_pp(model, x, sigmas, extra_args=None, callback=None, disable=None):
    ...
            denoised_mix = -torch.exp(-h) * uncond_denoised - torch.expm1(-h) * (1 / (2 * r)) * (denoised - old_uncond_denoised)
            #                                                    maybe should be uncond_denoised ^^^^^^^^ 
```

---

**`res_multistep(_ancestral)`** has the guidance term `denoised - uncond_denoised` get multiplied by `sigma(h)` = $e^h<1 (h=\sigma-\sigma_{next}<0).$ The effect of this becomes most apparent when comparing in the low step regime, where comfy's is more desaturated and messy due to damped guidance. (Below is `GITS` at 8 steps)

![](./.assets/comparison_res.webp)

```python
@torch.no_grad()
def res_multistep(model, x, sigmas, extra_args=None, callback=None, disable=None, s_noise=1., noise_sampler=None, eta=1., cfg_pp=False):
    ...
            if cfg_pp:
                x = x + (denoised - uncond_denoised)
                x = sigma_fn(h) * x + h * (b1 * uncond_denoised + b2 * old_denoised)
                # ^^^ maybe should flip these 2 lines
```
