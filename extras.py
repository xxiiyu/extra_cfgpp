# pyright: reportUnknownVariableType=false, reportUnknownParameterType=false, reportMissingParameterType=false
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
import typing
from functools import partial

import torch
from comfy.k_diffusion.sampling import (
    default_noise_sampler,
    offset_first_sigma_for_snr,
    sigma_to_half_log_snr,
    half_log_snr_to_sigma,
    ei_h_phi_1,
    ei_h_phi_2,
    sa_solver,
)
from tqdm import trange

from .base import CondsHook, CondOutput, DisableCFG1


@torch.no_grad()
def sample_er_sde_cfg_pp(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=None,
    s_noise=1.0,
    noise_sampler=None,
    noise_scaler=None,
    max_stage=3,
):
    """Extended Reverse-Time SDE solver (VP ER-SDE-Solver-3). arXiv: https://arxiv.org/abs/2309.06169.
    Code reference: https://github.com/QinpengCui/ER-SDE-Solver/blob/main/er_sde_solver.py.
    """
    extra_args = {} if extra_args is None else extra_args
    seed = extra_args.get("seed", None)
    noise_sampler = (
        default_noise_sampler(x, seed=seed) if noise_sampler is None else noise_sampler
    )
    s_in = x.new_ones([x.shape[0]])

    def default_er_sde_noise_scaler(x):
        return x * ((x**0.3).exp() + 10.0)

    noise_scaler = default_er_sde_noise_scaler if noise_scaler is None else noise_scaler
    num_integration_points = 200.0
    point_indice = torch.arange(
        0, num_integration_points, dtype=torch.float32, device=x.device
    )

    model_sampling = model.inner_model.model_patcher.get_model_object("model_sampling")
    sigmas = offset_first_sigma_for_snr(sigmas, model_sampling)
    half_log_snrs = sigma_to_half_log_snr(sigmas, model_sampling)
    er_lambdas = half_log_snrs.neg().exp()  # er_lambda_t = sigma_t / alpha_t

    old_denoised = None
    old_denoised_d = None

    # cfg++ (catch uncond path)
    hook = CondsHook().apply(extra_args)

    for i in trange(len(sigmas) - 1, disable=disable):
        with DisableCFG1(extra_args["model_options"]):
            denoised = model(x, sigmas[i] * s_in, **extra_args)
        u1 = hook.uncond_denoised
        er_lambda_s, er_lambda_t = er_lambdas[i], er_lambdas[i + 1]
        alpha_s = sigmas[i] / er_lambda_s
        alpha_t = sigmas[i + 1] / er_lambda_t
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
        stage_used = min(max_stage, i + 1)
        if sigmas[i + 1] == 0:
            x = denoised
        else:
            r_alpha = alpha_t / alpha_s
            r = noise_scaler(er_lambda_t) / noise_scaler(er_lambda_s)

            # Stage 1 Euler
            x = r_alpha * r * x + alpha_t * (1 - r) * hook.uncond_denoised

            if stage_used >= 2:
                dt = er_lambda_t - er_lambda_s
                lambda_step_size = -dt / num_integration_points
                lambda_pos = er_lambda_t + point_indice * lambda_step_size
                scaled_pos = noise_scaler(lambda_pos)

                # Stage 2
                s = torch.sum(1 / scaled_pos) * lambda_step_size
                denoised_d = (u1 - old_denoised) / (er_lambda_s - er_lambdas[i - 1])  # pyright: ignore[reportOperatorIssue]
                x = x + alpha_t * (dt + s * noise_scaler(er_lambda_t)) * denoised_d

                if stage_used >= 3:
                    # Stage 3
                    s_u = (
                        torch.sum((lambda_pos - er_lambda_s) / scaled_pos)
                        * lambda_step_size
                    )
                    denoised_u = (denoised_d - old_denoised_d) / (
                        (er_lambda_s - er_lambdas[i - 2]) / 2
                    )
                    x = (
                        x
                        + alpha_t
                        * ((dt**2) / 2 + s_u * noise_scaler(er_lambda_t))
                        * denoised_u
                    )
                old_denoised_d = denoised_d

            if s_noise > 0:
                x = x + alpha_t * noise_sampler(sigmas[i], sigmas[i + 1]) * s_noise * (
                    er_lambda_t**2 - er_lambda_s**2 * r**2
                ).sqrt().nan_to_num(nan=0.0)
            x += alpha_t * (denoised - u1)  # cfg++
        old_denoised = u1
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
            x = denoised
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
            sde_noise = sde_noise * segment_factor.exp()  # pyright: ignore[reportPossiblyUnboundVariable]
            sde_noise = sde_noise + segment_factor.mul(
                2
            ).expm1().neg().sqrt() * noise_sampler(sigma_s_1, sigmas[i + 1])
            x = x + sde_noise * sigmas[i + 1] * s_noise

        x += alpha_t * (denoised - u1)  # cfg++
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
    noise_sampler = (
        default_noise_sampler(x, seed=seed) if noise_sampler is None else noise_sampler
    )
    s_in = x.new_ones([x.shape[0]])
    inject_noise = eta > 0 and s_noise > 0

    model_sampling = model.inner_model.model_patcher.get_model_object("model_sampling")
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
            x = denoised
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
        )  # pyright: ignore[reportOperatorIssue]
        if inject_noise:
            segment_factor = (r_1 - r_2) * h * eta
            sde_noise = sde_noise * segment_factor.exp()  # pyright: ignore[reportPossiblyUnboundVariable]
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
        )  # pyright: ignore[reportOperatorIssue]
        if inject_noise:
            segment_factor = (r_2 - 1) * h * eta
            sde_noise = sde_noise * segment_factor.exp()  # pyright: ignore[reportPossiblyUnboundVariable]
            sde_noise = sde_noise + segment_factor.mul(
                2
            ).expm1().neg().sqrt() * noise_sampler(sigma_s_2, sigmas[i + 1])
            x = x + sde_noise * sigmas[i + 1] * s_noise

        x += alpha_t * (denoised - u1)  # cfg++
    return x


@torch.no_grad()
def sample_sa_solver_cfg_pp(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=False,
    tau_func=None,
    s_noise=1.0,
    noise_sampler=None,
    predictor_order=3,
    corrector_order=4,
    use_pece=False,
    simple_order_2=False,
):
    """Stochastic Adams Solver with predictor-corrector method (NeurIPS 2023)."""
    if len(sigmas) <= 1:
        return x
    extra_args = {} if extra_args is None else extra_args
    seed = extra_args.get("seed", None)
    noise_sampler = (
        default_noise_sampler(x, seed=seed) if noise_sampler is None else noise_sampler
    )
    s_in = x.new_ones([x.shape[0]])

    model_sampling = model.inner_model.model_patcher.get_model_object("model_sampling")
    sigmas = offset_first_sigma_for_snr(sigmas, model_sampling)
    lambdas = sigma_to_half_log_snr(sigmas, model_sampling=model_sampling)
    alphas = torch.nan_to_num(sigmas * lambdas.exp(), nan=1)

    if tau_func is None:
        # Use default interval for stochastic sampling
        start_sigma = model_sampling.percent_to_sigma(0.2)
        end_sigma = model_sampling.percent_to_sigma(0.8)
        tau_func = sa_solver.get_tau_interval_func(start_sigma, end_sigma, eta=1.0)

    max_used_order = max(predictor_order, corrector_order)
    x_pred = x  # x: current state, x_pred: predicted next state

    h = 0.0
    tau_t = 0.0
    noise = 0.0
    pred_list = []

    # Lower order near the end to improve stability
    lower_order_to_end = sigmas[-1].item() == 0

    # cfg++ (catch uncond path)
    hook = CondsHook().apply(extra_args)

    for i in trange(len(sigmas) - 1, disable=disable):
        # Evaluation
        with DisableCFG1(extra_args["model_options"]):
            denoised = model(x_pred, sigmas[i] * s_in, **extra_args)
        if callback is not None:
            callback(
                {
                    "x": x_pred,
                    "i": i,
                    "sigma": sigmas[i],
                    "sigma_hat": sigmas[i],
                    "denoised": denoised,
                }
            )
        pred_list.append(hook.uncond_denoised)  # keep sampler on an uncond branch
        pred_list = pred_list[-max_used_order:]

        predictor_order_used = min(predictor_order, len(pred_list))
        if i == 0 or (sigmas[i + 1] == 0 and not use_pece):
            corrector_order_used = 0
        else:
            corrector_order_used = min(corrector_order, len(pred_list))

        if lower_order_to_end:
            predictor_order_used = min(predictor_order_used, len(sigmas) - 2 - i)
            corrector_order_used = min(corrector_order_used, len(sigmas) - 1 - i)

        # Corrector
        if corrector_order_used == 0:
            # Update by the predicted state
            x = x_pred
        else:
            curr_lambdas = lambdas[i - corrector_order_used + 1 : i + 1]
            b_coeffs = sa_solver.compute_stochastic_adams_b_coeffs(
                sigmas[i],
                curr_lambdas,
                lambdas[i - 1],
                lambdas[i],
                tau_t,
                simple_order_2,
                is_corrector_step=True,
            )
            pred_mat = torch.stack(
                pred_list[-corrector_order_used:], dim=1
            )  # (B, K, ...)
            corr_res = torch.tensordot(
                pred_mat, b_coeffs, dims=([1], [0])
            )  # (B, ...)  # pyright: ignore[reportArgumentType]
            x = sigmas[i] / sigmas[i - 1] * (-(tau_t**2) * h).exp() * x + corr_res  # pyright: ignore[reportAttributeAccessIssue]

            if tau_t > 0 and s_noise > 0:
                # The noise from the previous predictor step
                x = x + noise

            if use_pece:
                # Evaluate the corrected state
                with DisableCFG1(extra_args["model_options"]):
                    denoised = model(
                        x + alphas[i] * (denoised - hook.uncond_denoised),
                        sigmas[i] * s_in,
                        **extra_args,
                    )
                pred_list[-1] = hook.uncond_denoised

            # cfg++ shift
            x += alphas[i] * (denoised - hook.uncond_denoised)

        # Predictor
        if sigmas[i + 1] == 0:
            # Denoising step
            x_pred = denoised
        else:
            tau_t = tau_func(sigmas[i + 1])
            curr_lambdas = lambdas[i - predictor_order_used + 1 : i + 1]
            b_coeffs = sa_solver.compute_stochastic_adams_b_coeffs(
                sigmas[i + 1],
                curr_lambdas,
                lambdas[i],
                lambdas[i + 1],
                tau_t,
                simple_order_2,
                is_corrector_step=False,
            )
            pred_mat = torch.stack(
                pred_list[-predictor_order_used:], dim=1
            )  # (B, K, ...)
            pred_res = torch.tensordot(
                pred_mat, b_coeffs, dims=([1], [0])
            )  # (B, ...)  # pyright: ignore[reportArgumentType]
            h = lambdas[i + 1] - lambdas[i]
            x_pred = sigmas[i + 1] / sigmas[i] * (-(tau_t**2) * h).exp() * x + pred_res

            if tau_t > 0 and s_noise > 0:
                noise = (
                    noise_sampler(sigmas[i], sigmas[i + 1])
                    * sigmas[i + 1]
                    * (-2 * tau_t**2 * h).expm1().neg().sqrt()
                    * s_noise
                )
                x_pred = x_pred + noise

            # cfg++ shift
            x_pred += alphas[i + 1] * (denoised - hook.uncond_denoised)
    return x_pred
