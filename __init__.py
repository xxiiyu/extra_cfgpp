# pyright: reportUnknownMemberType=false
from functools import partial
from . import extras, fixes


# add samplers
def add_samplers():
    from comfy.samplers import SAMPLER_NAMES, k_diffusion_sampling

    extra_samplers = {
        ### cfg++
        "exp_heun_2_x0": extras.sample_exp_heun_2_x0_cfg_pp,
        "exp_heun_2_x0_sde": extras.sample_exp_heun_2_x0_sde_cfg_pp,
        "er_sde": extras.sample_er_sde_cfg_pp,
        "seeds_2": extras.sample_seeds_2_cfg_pp,
        "seeds_3": extras.sample_seeds_3_cfg_pp,
        "sa_solver": extras.sample_sa_solver_cfg_pp,
        "sa_solver_pece": partial(extras.sample_sa_solver_cfg_pp, use_pece=True),
        "dpmpp_2s_ancestral_RF": fixes.sample_dpmpp_2s_ancestral_RF_cfg_pp,
        "dpmpp_2m_RF": fixes.sample_dpmpp_2m_cfg_pp,
        "res_multistep_RF": partial(fixes.res_multistep_RF, eta=0, cfg_pp=True),
        "res_multistep_ancestral_RF": partial(fixes.res_multistep_RF, cfg_pp=True),
        "gradient_estimation_RF": fixes.sample_gradient_estimation_cfg_pp,
    }
    extra_samplers = {f"extra_cfg_pp/{k}": v for k, v in extra_samplers.items()}
    for name, fn in extra_samplers.items():
        if name not in SAMPLER_NAMES:
            SAMPLER_NAMES.append(name)
            setattr(k_diffusion_sampling, f"sample_{name}", fn)


# maybe not dilute the samplerselect and move to my own
add_samplers()

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]

print("[Extra CFG++] More CFG++ samplers have been added to your KSampler!")
__author__ = """xxiiyu"""
__email__ = ""
