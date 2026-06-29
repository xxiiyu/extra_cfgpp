# pyright: reportUnknownVariableType=false, reportUnknownParameterType=false, reportMissingParameterType=false
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
from functools import partial

import torch
from comfy.k_diffusion.sampling import (
    to_d,
    default_noise_sampler,
    offset_first_sigma_for_snr,
    sigma_to_half_log_snr,
    half_log_snr_to_sigma,
)
from tqdm import trange

from .base import CondsHook, CondOutput, DisableCFG1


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
    noise_sampler = (
        default_noise_sampler(x, seed=seed) if noise_sampler is None else noise_sampler
    )
    s_in = x.new_ones([x.shape[0]])

    model_sampling = model.inner_model.model_patcher.get_model_object("model_sampling")
    sigma_fn = partial(half_log_snr_to_sigma, model_sampling=model_sampling)
    lambda_fn = partial(sigma_to_half_log_snr, model_sampling=model_sampling)

    def alpha_fn(sigma: torch.Tensor):
        return sigma * lambda_fn(sigma).exp()

    hook = CondsHook().apply(extra_args)
    # logged_x = x.unsqueeze(0)

    for i in trange(len(sigmas) - 1, disable=disable):
        with DisableCFG1(extra_args["model_options"]):
            denoised = model(x, sigmas[i] * s_in, **extra_args)
        u1 = hook.uncond_denoised
        downstep_ratio = 1 + (sigmas[i + 1] / sigmas[i] - 1) * eta
        sigma_down = sigmas[i + 1] * downstep_ratio
        alpha_ip1 = alpha_fn(sigmas[i + 1])
        alpha_down = alpha_fn(sigma_down)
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
        if sigmas[i + 1] > 0:  # cfg++
            x += alpha_ip1 * (denoised - u1)
    return x


@torch.no_grad()
def sample_dpmpp_2m_cfg_pp(
    model, x, sigmas, extra_args=None, callback=None, disable=None
):
    """DPM-Solver++(2M)."""
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    t_fn = lambda sigma: sigma.log().neg()
    old_denoised = None

    hook = CondsHook().apply(extra_args)
    model_sampling = model.inner_model.model_patcher.get_model_object("model_sampling")

    def alpha_fn(sigma: torch.Tensor):
        return sigma * sigma_to_half_log_snr(sigma, model_sampling=model_sampling).exp()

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
        t, t_next = t_fn(sigmas[i]), t_fn(sigmas[i + 1])
        h = t_next - t
        if old_denoised is None or sigmas[i + 1] == 0:
            x = (sigmas[i + 1] / sigmas[i]) * x - (-h).expm1() * u1
        else:
            h_last = t - t_fn(sigmas[i - 1])
            r = h_last / h
            denoised_d = (1 + 1 / (2 * r)) * u1 - (1 / (2 * r)) * old_denoised
            x = (sigmas[i + 1] / sigmas[i]) * x - (-h).expm1() * denoised_d
            x += alpha_fn(sigmas[i + 1]) * (denoised - u1)  # cfg++
        old_denoised = u1
    return x


@torch.no_grad()
def sample_gradient_estimation_cfg_pp(
    model, x, sigmas, extra_args=None, callback=None, disable=None, ge_gamma=2.0
):
    """Gradient-estimation sampler. Paper: https://openreview.net/pdf?id=o2ND9v0CeK"""
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    old_d = None

    model_sampling = model.inner_model.model_patcher.get_model_object("model_sampling")
    sigmas = offset_first_sigma_for_snr(sigmas, model_sampling)
    lambdas = sigma_to_half_log_snr(sigmas, model_sampling=model_sampling)
    alphas = sigmas * lambdas.exp()

    hook = CondsHook().apply(extra_args)
    u1 = None

    for i in trange(len(sigmas) - 1, disable=disable):
        with DisableCFG1(extra_args["model_options"]):
            denoised = model(x, sigmas[i] * s_in, **extra_args)
        u1 = hook.uncond_denoised
        d = to_d(x, sigmas[i], u1)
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
        dt = sigmas[i + 1] - sigmas[i]
        if sigmas[i + 1] == 0:
            # Denoising step
            x = denoised
            break
        else:
            # Euler method
            x = x + d * dt

            if i >= 1:
                # Gradient estimation
                d_bar = (ge_gamma - 1) * (d - old_d)
                x = x + d_bar * dt
            x += alphas[i + 1] * (denoised - u1)  # cfg++
        old_d = d
    return x


@torch.no_grad()
def res_multistep_RF(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=None,
    s_noise=1.0,
    noise_sampler=None,
    eta=1.0,
    cfg_pp=False,
):
    extra_args = {} if extra_args is None else extra_args
    seed = extra_args.get("seed", None)
    noise_sampler = (
        default_noise_sampler(x, seed=seed) if noise_sampler is None else noise_sampler
    )
    s_in = x.new_ones([x.shape[0]])
    sigma_fn = lambda t: t.neg().exp()
    t_fn = lambda sigma: sigma.log().neg()
    phi1_fn = lambda t: torch.expm1(t) / t
    phi2_fn = lambda t: (phi1_fn(t) - 1.0) / t

    old_sigma_down = None
    old_denoised = None
    u1 = None

    hook = None
    if cfg_pp:
        hook = CondsHook().apply(extra_args)
    model_sampling = model.inner_model.model_patcher.get_model_object("model_sampling")

    def alpha_fn(sigma: torch.Tensor):
        return sigma * sigma_to_half_log_snr(sigma, model_sampling=model_sampling).exp()

    for i in trange(len(sigmas) - 1, disable=disable):
        if cfg_pp:
            with DisableCFG1(extra_args["model_options"]):
                denoised = model(x, sigmas[i] * s_in, **extra_args)
        else:
            denoised = model(x, sigmas[i] * s_in, **extra_args)
        u1 = None if not cfg_pp else hook.uncond_denoised  # pyright: ignore[reportOptionalMemberAccess]
        denoised_base = u1 if cfg_pp else denoised
        downstep_ratio = 1 + (sigmas[i + 1] / sigmas[i] - 1) * eta
        sigma_down = sigmas[i + 1] * downstep_ratio
        alpha_ip1 = alpha_fn(sigmas[i + 1])
        alpha_down = alpha_fn(sigma_down)
        renoise_coeff = (
            sigmas[i + 1] ** 2 - sigma_down**2 * alpha_ip1**2 / alpha_down**2
        ) ** 0.5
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

        if sigma_down == 0 or old_denoised is None:
            # Euler method
            d = to_d(x, sigmas[i], denoised_base)
            dt = sigma_down - sigmas[i]
            x = x + d * dt
        else:
            # Second order multistep method in https://arxiv.org/pdf/2308.02157
            t, t_old, t_next, t_prev = (
                t_fn(sigmas[i]),
                t_fn(old_sigma_down),
                t_fn(sigma_down),
                t_fn(sigmas[i - 1]),
            )
            h = t_next - t
            c2 = (t_prev - t_old) / h

            phi1_val, phi2_val = phi1_fn(-h), phi2_fn(-h)
            b1 = torch.nan_to_num(phi1_val - phi2_val / c2, nan=0.0)
            b2 = torch.nan_to_num(phi2_val / c2, nan=0.0)

            x = sigma_fn(h) * x + h * (b1 * denoised_base + b2 * old_denoised)

        # Noise addition
        if sigmas[i + 1] > 0 and eta > 0:
            x = (alpha_ip1 / alpha_down) * x + noise_sampler(
                sigmas[i], sigmas[i + 1]
            ) * s_noise * renoise_coeff

        if sigmas[i + 1] > 0 and cfg_pp:
            x += alpha_ip1 * (denoised - u1)  # cfg++
        old_denoised = denoised_base
        old_sigma_down = sigma_down

    return x
