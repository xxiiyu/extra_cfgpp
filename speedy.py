from functools import partial
from comfy.k_diffusion.sampling import (
    default_noise_sampler,
    ei_h_phi_1,
    ei_h_phi_2,
    half_log_snr_to_sigma,
    offset_first_sigma_for_snr,
    sigma_to_half_log_snr,
    to_d,
)
import comfy.model_patcher
import comfy.model_sampling
from comfy.utils import model_trange as trange

import typing
import torch


class DisableCFG1:
    def __init__(self, model_options: dict[str, typing.Any]):
        self.model_options = model_options
        self.is_disabled = model_options.get("disable_cfg1_optimization", False)

    def __enter__(self):
        self.model_options["disable_cfg1_optimization"] = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.model_options["disable_cfg1_optimization"] = self.is_disabled


class CondsHook:
    """Helper to extract unconditional denoised"""

    def __init__(self):
        self.uncond_denoised: torch.Tensor | None = None
        self.cond_denoised: torch.Tensor | None = None

    def __call__(self, args: typing.Any):
        self.uncond_denoised = args["uncond_denoised"]
        self.cond_denoised = args["cond_denoised"]
        return args["denoised"]

    def apply(self, extra_args: dict[str, typing.Any]):
        model_options = extra_args.get("model_options", {}).copy()
        extra_args["model_options"] = (
            comfy.model_patcher.set_model_options_post_cfg_function(model_options, self)
        )
        return self


class CondOutput:
    """Helper to hijack model to only output 1 cond to save NFE"""

    def __init__(
        self,
        model: "KSamplerX0Inpaint",
        cond_type: typing.Literal["positive", "negative"] = "negative",
    ):
        self.guider: "CFGGuider" = model.inner_model
        self.cond_type: typing.Literal["positive", "negative"] = cond_type
        self.orig_conds: dict[str, typing.Any]
        self.orig_original_conds: dict[str, typing.Any]
        self.orig_cfg: float
        self.orig_patcher: comfy.model_patcher.ModelPatcher

    def __enter__(self):
        self.orig_conds = self.guider.conds.copy()
        self.orig_original_conds = self.guider.original_conds.copy()
        self.orig_cfg = self.guider.cfg
        self.orig_patcher = self.guider.model_patcher

        self.guider.set_cfg(1)
        self.guider.conds["positive"] = self.orig_conds[self.cond_type]
        self.guider.original_conds["positive"] = self.orig_original_conds[
            self.cond_type
        ]
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.guider.set_cfg(self.orig_cfg)
        self.guider.conds["positive"] = self.orig_conds["positive"]
        self.guider.conds["negative"] = self.orig_conds["negative"]
        self.guider.original_conds["positive"] = self.orig_original_conds["positive"]
        self.guider.original_conds["negative"] = self.orig_original_conds["negative"]
        self.guider.model_patcher = self.orig_patcher



@torch.no_grad()
def sample_heun_cfg_pp(model, x, sigmas, extra_args=None, callback=None, disable=None, s_churn=0., s_tmin=0., s_tmax=float('inf'), s_noise=1.):
    """Implements Algorithm 2 (Heun steps) from Karras et al. (2022)."""
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])

    # cfg++ (catch uncond path)
    hook = CondsHook().apply(extra_args)

    for i in trange(len(sigmas) - 1, disable=disable):
        if s_churn > 0:
            gamma = min(s_churn / (len(sigmas) - 1), 2 ** 0.5 - 1) if s_tmin <= sigmas[i] <= s_tmax else 0.
            sigma_hat = sigmas[i] * (gamma + 1)
        else:
            gamma = 0
            sigma_hat = sigmas[i]

        sigma_hat = sigmas[i] * (gamma + 1)
        if gamma > 0:
            eps = torch.randn_like(x) * s_noise
            x = x + eps * (sigma_hat ** 2 - sigmas[i] ** 2) ** 0.5
        with DisableCFG1(extra_args["model_options"]):
            denoised = model(x, sigma_hat * s_in, **extra_args)
        u1 = hook.uncond_denoised
        d = to_d(x, sigma_hat, u1)
        if callback is not None:
            callback({'x': x, 'i': i, 'sigma': sigmas[i], 'sigma_hat': sigma_hat, 'denoised': denoised})
        dt = sigmas[i + 1] - sigma_hat
        if sigmas[i + 1] == 0:
            # Euler method
            x = x + d * dt
        else:
            # Heun's method
            x_2 = x + d * dt
            with CondOutput(model, 'negative'):
                u2 = model(x_2, sigmas[i + 1] * s_in, **extra_args)
            d_2 = to_d(x_2, sigmas[i + 1], u2)
            d_prime = (d + d_2) / 2
            x = x + d_prime * dt
        alpha = 1 - sigmas[i + 1] if isinstance(model.inner_model.inner_model.model_sampling, comfy.model_sampling.CONST) else 1
        x += alpha * (denoised - u1)  # cfg++
    return x



@torch.no_grad()
def sample_dpmpp_2s_ancestral_RF_cfg_pp(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=None,
    eta=1.0,
    s_noise=1.0,
    noise_sampler=None,
):
    """Ancestral sampling with DPM-Solver++(2S) second-order steps."""
    extra_args = {} if extra_args is None else extra_args
    seed = extra_args.get("seed", None)
    noise_sampler = default_noise_sampler(x, seed=seed) if noise_sampler is None else noise_sampler
    s_noise = s_noise * getattr(model.inner_model.model_patcher.get_model_object('model_sampling'), "noise_scale", 1.0)
    s_in = x.new_ones([x.shape[0]])
    sigma_fn = lambda lbda: (lbda.exp() + 1) ** -1
    lambda_fn = lambda sigma: ((1-sigma)/sigma).log()    # logged_x = x.unsqueeze(0)

    hook = CondsHook().apply(extra_args)

    for i in trange(len(sigmas) - 1, disable=disable):
        with DisableCFG1(extra_args["model_options"]):
            denoised = model(x, sigmas[i] * s_in, **extra_args)
        u1 = hook.uncond_denoised
        downstep_ratio = 1 + (sigmas[i + 1] / sigmas[i] - 1) * eta
        sigma_down = sigmas[i + 1] * downstep_ratio
        alpha_ip1 = 1 - sigmas[i + 1]
        alpha_down = 1 - sigma_down
        renoise_coeff = (
            sigmas[i + 1] ** 2 - sigma_down**2 * alpha_ip1**2 / alpha_down**2
        ) ** 0.5
        # sigma_down, sigma_up = get_ancestral_step(sigmas[i], sigmas[i + 1], eta=eta)
        if callback is not None:
            callback(
                {
                    "x": x,
                    "i": i,
                    "sigma": sigmas[i],
                    "sigma_hat": sigmas[i],
                    "denoised": denoised,
                }
            )
        if sigmas[i + 1] == 0:
            # Euler method
            d = to_d(x, sigmas[i], u1)
            dt = sigma_down - sigmas[i]
            x = x + d * dt
        else:
            # DPM-Solver++(2S)
            if sigmas[i] == 1.0:
                sigma_s = 0.9999
            else:
                t_i, t_down = lambda_fn(sigmas[i]), lambda_fn(sigma_down)
                r = 1 / 2
                h = t_down - t_i
                s = t_i + r * h
                sigma_s = sigma_fn(s)
            # sigma_s = sigmas[i+1]
            sigma_s_i_ratio = sigma_s / sigmas[i]
            u = sigma_s_i_ratio * x + (1 - sigma_s_i_ratio) * u1
            with CondOutput(model, "negative"):
                u2 = model(u, sigma_s * s_in, **extra_args)
            sigma_down_i_ratio = sigma_down / sigmas[i]
            x = sigma_down_i_ratio * x + (1 - sigma_down_i_ratio) * u2
            # print("sigma_i", sigmas[i], "sigma_ip1", sigmas[i+1],"sigma_down", sigma_down, "sigma_down_i_ratio", sigma_down_i_ratio, "sigma_s_i_ratio", sigma_s_i_ratio, "renoise_coeff", renoise_coeff)
        # Noise addition
        if sigmas[i + 1] > 0 and eta > 0:
            x = (alpha_ip1 / alpha_down) * x + noise_sampler(
                sigmas[i], sigmas[i + 1]
            ) * s_noise * renoise_coeff
        # logged_x = torch.cat((logged_x, x.unsqueeze(0)), dim=0)
        x += (1 - sigmas[i + 1]) * (denoised - u1)
    return x



@torch.no_grad()
def sample_seeds_2_cfg_pp(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=None,
    eta=1.0,
    s_noise=1.0,
    noise_sampler=None,
    r=0.5,
    solver_type="phi_1",
):
    """SEEDS-2 - Stochastic Explicit Exponential Derivative-free Solvers (VP Data Prediction) stage 2.
    arXiv: https://arxiv.org/abs/2305.14267 (NeurIPS 2023)
    """
    if solver_type not in {"phi_1", "phi_2"}:
        raise ValueError("solver_type must be 'phi_1' or 'phi_2'")

    extra_args = {} if extra_args is None else extra_args
    seed = extra_args.get("seed", None)
    noise_sampler = (
        default_noise_sampler(x, seed=seed) if noise_sampler is None else noise_sampler
    )
    s_in = x.new_ones([x.shape[0]])
    inject_noise = eta > 0 and s_noise > 0

    model_sampling = model.inner_model.model_patcher.get_model_object("model_sampling")
    sigma_fn = partial(half_log_snr_to_sigma, model_sampling=model_sampling)
    lambda_fn = partial(sigma_to_half_log_snr, model_sampling=model_sampling)
    sigmas = offset_first_sigma_for_snr(sigmas, model_sampling)

    fac = 1 / (2 * r)

    # cfg++ (catch uncond path)
    hook = CondsHook().apply(extra_args)

    for i in trange(len(sigmas) - 1, disable=disable):
        with DisableCFG1(extra_args["model_options"]):
            denoised = model(x, sigmas[i] * s_in, **extra_args)
        u1 = typing.cast(torch.Tensor, hook.uncond_denoised)
        if callback is not None:
            callback(
                {
                    "x": x,
                    "i": i,
                    "sigma": sigmas[i],
                    "sigma_hat": sigmas[i],
                    "denoised": denoised,
                }
            )

        if sigmas[i + 1] == 0:
            x = u1
            alpha = 1 - sigmas[i + 1] if isinstance(model_sampling, comfy.model_sampling.CONST) else 1
            x += alpha * (denoised - u1)  # cfg++
            continue

        lambda_s, lambda_t = lambda_fn(sigmas[i]), lambda_fn(sigmas[i + 1])
        h = lambda_t - lambda_s
        h_eta = h * (eta + 1)
        lambda_s_1 = torch.lerp(lambda_s, lambda_t, r)
        sigma_s_1 = sigma_fn(lambda_s_1)

        alpha_s_1 = sigma_s_1 * lambda_s_1.exp()
        alpha_t = sigmas[i + 1] * lambda_t.exp()

        # Step 1
        x_2 = (
            sigma_s_1 / sigmas[i] * (-r * h * eta).exp() * x
            - alpha_s_1 * ei_h_phi_1(-r * h_eta) * u1
        )
        if inject_noise:
            sde_noise = (-2 * r * h * eta).expm1().neg().sqrt() * noise_sampler(
                sigmas[i], sigma_s_1
            )
            x_2 = x_2 + sde_noise * sigma_s_1 * s_noise
        with CondOutput(model, "negative"):
            u2 = model(x_2, sigma_s_1 * s_in, **extra_args)

        # Step 2
        if solver_type == "phi_1":
            denoised_d = torch.lerp(u1, u2, fac)
            x = (
                sigmas[i + 1] / sigmas[i] * (-h * eta).exp() * x
                - alpha_t * ei_h_phi_1(-h_eta) * denoised_d
            )
        elif solver_type == "phi_2":
            b2 = ei_h_phi_2(-h_eta) / r
            b1 = ei_h_phi_1(-h_eta) - b2
            x = sigmas[i + 1] / sigmas[i] * (-h * eta).exp() * x - alpha_t * (
                b1 * u1 + b2 * u2
            )

        if inject_noise:
            segment_factor = (r - 1) * h * eta
            sde_noise = sde_noise * segment_factor.exp()
            sde_noise = sde_noise + segment_factor.mul(
                2
            ).expm1().neg().sqrt() * noise_sampler(sigma_s_1, sigmas[i + 1])
            x = x + sde_noise * sigmas[i + 1] * s_noise

        alpha = 1 - sigmas[i + 1] if isinstance(model_sampling, comfy.model_sampling.CONST) else 1
        x += alpha * (denoised - u1)  # cfg++

    return x

@torch.no_grad()
def sample_exp_heun_2_x0_cfg_pp(
    model, x, sigmas, extra_args=None, callback=None, disable=None, solver_type="phi_2"
):
    """Deterministic exponential Heun second order method in data prediction (x0) and logSNR time."""
    return sample_seeds_2_cfg_pp(
        model,
        x,
        sigmas,
        extra_args=extra_args,
        callback=callback,
        disable=disable,
        eta=0.0,
        s_noise=0.0,
        noise_sampler=None,
        r=1.0,
        solver_type=solver_type,
    )

@torch.no_grad()
def sample_exp_heun_2_x0_sde_cfg_pp(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=None,
    eta=1.0,
    s_noise=1.0,
    noise_sampler=None,
    solver_type="phi_2",
):
    """Stochastic exponential Heun second order method in data prediction (x0) and logSNR time."""
    return sample_seeds_2_cfg_pp(
        model,
        x,
        sigmas,
        extra_args=extra_args,
        callback=callback,
        disable=disable,
        eta=eta,
        s_noise=s_noise,
        noise_sampler=noise_sampler,
        r=1.0,
        solver_type=solver_type,
    )



@torch.no_grad()
def sample_seeds_3_cfg_pp(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=None,
    eta=1.0,
    s_noise=1.0,
    noise_sampler=None,
    r_1=1.0 / 3,
    r_2=2.0 / 3,
):
    """SEEDS-3 - Stochastic Explicit Exponential Derivative-free Solvers (VP Data Prediction) stage 3.
    arXiv: https://arxiv.org/abs/2305.14267 (NeurIPS 2023)
    """
    extra_args = {} if extra_args is None else extra_args
    seed = extra_args.get("seed", None)
    noise_sampler = default_noise_sampler(x, seed=seed) if noise_sampler is None else noise_sampler
    s_in = x.new_ones([x.shape[0]])

    model_sampling = model.inner_model.model_patcher.get_model_object('model_sampling')
    s_noise = s_noise * getattr(model_sampling, "noise_scale", 1.0)
    inject_noise = eta > 0 and s_noise > 0
    sigma_fn = partial(half_log_snr_to_sigma, model_sampling=model_sampling)
    lambda_fn = partial(sigma_to_half_log_snr, model_sampling=model_sampling)
    sigmas = offset_first_sigma_for_snr(sigmas, model_sampling)

    # cfg++ (catch uncond path)
    hook = CondsHook().apply(extra_args)

    for i in trange(len(sigmas) - 1, disable=disable):
        with DisableCFG1(extra_args["model_options"]):
            denoised = model(x, sigmas[i] * s_in, **extra_args)
        u1 = hook.uncond_denoised
        if callback is not None:
            callback(
                {
                    "x": x,
                    "i": i,
                    "sigma": sigmas[i],
                    "sigma_hat": sigmas[i],
                    "denoised": denoised,
                }
            )

        if sigmas[i + 1] == 0:
            x = u1
            alpha = 1 - sigmas[i + 1] if isinstance(model_sampling, comfy.model_sampling.CONST) else 1
            x += alpha * (denoised - u1)  # cfg++
            continue

        lambda_s, lambda_t = lambda_fn(sigmas[i]), lambda_fn(sigmas[i + 1])
        h = lambda_t - lambda_s
        h_eta = h * (eta + 1)
        lambda_s_1 = torch.lerp(lambda_s, lambda_t, r_1)
        lambda_s_2 = torch.lerp(lambda_s, lambda_t, r_2)
        sigma_s_1, sigma_s_2 = sigma_fn(lambda_s_1), sigma_fn(lambda_s_2)

        alpha_s_1 = sigma_s_1 * lambda_s_1.exp()
        alpha_s_2 = sigma_s_2 * lambda_s_2.exp()
        alpha_t = sigmas[i + 1] * lambda_t.exp()

        # Step 1
        x_2 = (
            sigma_s_1 / sigmas[i] * (-r_1 * h * eta).exp() * x
            - alpha_s_1 * ei_h_phi_1(-r_1 * h_eta) * u1
        )
        if inject_noise:
            sde_noise = (-2 * r_1 * h * eta).expm1().neg().sqrt() * noise_sampler(
                sigmas[i], sigma_s_1
            )
            x_2 = x_2 + sde_noise * sigma_s_1 * s_noise
        with CondOutput(model, "negative"):
            u2 = model(x_2, sigma_s_1 * s_in, **extra_args)

        # Step 2
        a3_2 = r_2 / r_1 * ei_h_phi_2(-r_2 * h_eta)
        a3_1 = ei_h_phi_1(-r_2 * h_eta) - a3_2
        x_3 = sigma_s_2 / sigmas[i] * (-r_2 * h * eta).exp() * x - alpha_s_2 * (
            a3_1 * u1 + a3_2 * u2
        )
        if inject_noise:
            segment_factor = (r_1 - r_2) * h * eta
            sde_noise = sde_noise * segment_factor.exp()
            sde_noise = sde_noise + segment_factor.mul(
                2
            ).expm1().neg().sqrt() * noise_sampler(sigma_s_1, sigma_s_2)
            x_3 = x_3 + sde_noise * sigma_s_2 * s_noise
        with CondOutput(model, "negative"):
            u3 = model(x_3, sigma_s_2 * s_in, **extra_args)

        # Step 3
        b3 = ei_h_phi_2(-h_eta) / r_2
        b1 = ei_h_phi_1(-h_eta) - b3
        x = sigmas[i + 1] / sigmas[i] * (-h * eta).exp() * x - alpha_t * (
            b1 * u1 + b3 * u3
        )

        if inject_noise:
            segment_factor = (r_2 - 1) * h * eta
            sde_noise = sde_noise * segment_factor.exp()
            sde_noise = sde_noise + segment_factor.mul(
                2
            ).expm1().neg().sqrt() * noise_sampler(sigma_s_2, sigmas[i + 1])
            x = x + sde_noise * sigmas[i + 1] * s_noise

        alpha = 1 - sigmas[i + 1] if isinstance(model_sampling, comfy.model_sampling.CONST) else 1
        x += alpha * (denoised - u1)  # cfg++

    return x
