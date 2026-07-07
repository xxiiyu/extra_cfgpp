# pyright: reportUnknownMemberType=false
from functools import partial

from . import extras
from . import fixes
from . import speedy
from . import test

# add samplers
def add_samplers():
    from comfy.samplers import SAMPLER_NAMES, k_diffusion_sampling

    samplers_extra = {
        f"extras/{name.removeprefix('sample_')}": fn
        for name, fn in vars(extras).items()
        if name.startswith("sample_") and name.endswith('cfg_pp')
    }
    samplers_fixes = {
        f"fixes/{name.removeprefix('sample_')}": fn
        for name, fn in vars(fixes).items()
        if name.startswith('sample_') and name.endswith('cfg_pp') and "RF" not in name
    }
    samplers_speedy = {
        f"speedy/{name.removeprefix('sample_')}": fn
        for name, fn in vars(speedy).items()
        if name.startswith('sample_') and name.endswith('cfg_pp') 
    }
    samplers_test = {
        f"test/{name.removeprefix('sample_')}": fn
        for name, fn in vars(test).items()
        if name.startswith('sample_') and name.endswith('cfg_pp') and "RF" not in name
    }

    extra_samplers = samplers_extra | samplers_fixes | samplers_speedy | samplers_test
    extra_samplers = {f"extra_cfg_pp/{k}": v for k, v in extra_samplers.items()}
    extra_samplers.pop('extra_cfg_pp/fixes/res_multistep_ancestral_cfg_pp')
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
