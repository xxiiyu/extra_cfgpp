import comfy.model_patcher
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
