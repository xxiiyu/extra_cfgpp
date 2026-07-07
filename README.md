## Extra CFG++

![](./.assets/select.png)

*Find your new samplers directly selectable in KSampler! (Folder display from rgthree; otherwise find them as `extra_cfg_pp/er_sde`, etc.)*

![](./.assets/comparison_rf.webp)

*Works with your favorite RF models too! (Above comparison done in Anima Base v1.0)*

[CFG++](https://cfgpp-diffusion.github.io/) variants missing in Comfy Core, and/or fixed implementations compatible with modern models such as ZIT, FLUX.2 [klein], Krea, etc.

**Lower your CFG scale!** Try e.g. `cfg = 1.2` and tweak from there. Anything above `cfg = 0` can make sense. 

Due to taking different implementation approaches, there are observable differences between these and Comfy's `cfg_pp` samplers, if both exist.

It also includes experimental `speedy/` implementations that **are faster than their original versions**, since subsequent correction stages / higher-order evaluation points only need unconditional model calls. More concretely:

- `seeds_2`, `exp_heun_2_x0(_sde)`: only 1.5x slower than `euler` compared to 2x for their originals
- `seeds_3`: only 2x slower compared to 3x

Or more generally/hypothetically, a CFG++ $k$-stage RK-like sampler will only be $(k+1)/2$ times slower than `euler`, compared to $k$ times for their non-CFG++ versions.

Unfortunately I can't get `sa_solver_pece` to quite work with this without hurting quality, so that one's stuck at the same speed.

There will be small differences in output between `speedy/` implementations vs. normal ones, I believe due to float imprecisions / batching differences.

Additionally, **CFG++ requires the negative prompt even at `cfg = 1`.** This means you won't enjoy the 2x speed if you do set `cfg = 1`, like you might expect with other normal samplers.

### Notes (Mostly For Other Devs)

- [`fixes`](./fixes.py) fixes existing CFG++ samplers to work with RF. 
  - Some additionally fix math problems present in current implementations, resulting in different outputs even on non-RF models. These include `dpmpp_2s_ancestral_cfg_pp`, `dpmpp_2m_cfg_pp`, `res_multistep_cfg_pp`, `res_multistep_ancestral_cfg_pp`.
    - They can be made to match the old behavior on non-RF models too, see comments in the code that start with `BEHAVIOR_MATCH:`.
      - For `dpmpp_2s_ancestral_cfg_pp` it's broken to the point I see no merit in keeping old behavior. See [[ramble#results-comparisons]].
  - `res_multistep_ancestral_cfg_pp` (unexposed) is not fixed for RF, as its noising logic assumes non-RF. It's kept like this for now as [PR #9542](https://github.com/Comfy-Org/ComfyUI/pull/9542) seems to imply `dpmpp_2m_sde_heun` is supposed to be the replacement for ancestral res on RF. I can either copy RF ancestral logic to it, or add `dpmpp_2m_sde_heun_cfg_pp`. Unsure which to do.

- [`extras`](./extras.py) adds CFG++ samplers that weren't in vanilla comfy. These all use the same logic discussed in [[ramble#technical-details]]. 
  - Specifically, most follow `res_multistep`'s approach. `sample_X` is renamed to `X`, with an extra `cfg_pp: bool` parameter. `sample_X` and `sample_X_cfg_pp` call this function with different `cfg_pp` bool value.
  - A wide variety of them were implemented, from "normal" samplers like `heun` and `lms` to exponential integrators like `deis` to stochastic `er_sde` and `seeds` to predictor-corrector like `sa_solver(_pece)`, demonstrating the approach taken here to convert normal samplers to CFG++ is widely applicable.

- [`speedy`](./speedy.py) builds on `fixes` / `extras` in that it requires higher order components to be unconditional. It skips calculating the conditional output whenever possible, resulting in speed ups for certain high stage samplers. To my knowledge there's no nice interface in Comfy to only get the unconditional output, so I introduced hacky components to do it. Examples of speed ups:
  - `dpmpp_2s_ancestral_cfg_pp` (2-stage) is 1.33x faster than `dpmpp_2s_ancestral`, because the former only runs 3 NFE (excluding high order conditional) vs. the latter's 4.
  - `seeds_3_cfg_pp` (3-stage) is 1.5x faster than `seeds_3`, only needing 4 NFE vs. the latter's 6.

- [`test`](./test.py) includes cfg++ `euler` and `euler_ancestral` under the same formulation as how others were built in this extension (Specifically they're exact copies of the normal `euler` and `euler_ancestral`, just with cfg++ logic added). They're mathematically equivalent to comfy's, and exist mostly to demonstrate that results are nearly identical (float imprecisions do cause slight output deviations).
