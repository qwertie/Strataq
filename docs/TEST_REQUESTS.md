# Test requests and hardware wanted

Strata is built and measured on a few machines. Results from other hardware are welcome and are used: they tell us
what a setup really does and show where the engine picks something wrong. Write a report as described in
[COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md): the build, the card and PCIe width, the CPU and RAM speed, the
model file, the exact command, three runs per size, and what you did not test. Post it in an issue, or on the pull
request it is about.

This list is edited by the maintainers. An item stays until a report answers it.

| Wanted | Why | Example of an earlier answer |
|---|---|---|
| Two NVIDIA cards of different sizes (a large and a small one), in both card orders, with `--layer-split auto` | There is no unequal pair here to check the split planner; the card order and the small card's free memory changed the split | #880, #1238 |
| Three or four NVIDIA GPUs | No multi-GPU NVIDIA rig of that size here | #880 |
| Pascal (sm_61: Tesla P40, P100, GTX 10 series) | Older cards run on the fp32 path and can behave differently from newer ones | #875, #876 |
| A Linux host with 32 GB of RAM or less | The expert file tier and the resident mode depend on how much of the model fits in RAM | #1194 |
| A long soak (an hour or more of back-to-back requests) on a split or resident setup | Shows crashes, drift and heat that a short run does not | #848 |
| AMD RX 7000 series (RX 7900 XTX, 7900 XT, 7800 XT and similar, RDNA 3) on Linux or Windows | The RX 7000 builds have not been run on a real RX 7000 card by us; the Docker image for them is also untested on a card | none yet |
| A discrete NVIDIA card that cannot hold every Qwen3.8 expert (RTX 3060, 3080 or similar), [GPU's plan against the pool's](#the-gpus-own-plan-on-a-discrete-card) | Since 2026-12-04 one card plans its own experts and PCIe share; it was measured only on the Strix Halo's integrated GPU | none yet |
| Windows with an AMD card: the app or the Terminal, one model, one picture sent | The Windows AMD build has not been run on a real card, and neither has its picture reader (CPU under 24 GB, GPU from 24 GB) | none yet |

To add a request, open a pull request that adds a row, or tell the maintainers in an issue.

## The GPU's own plan on a discrete card

Until 2026-12-04 a discrete card had the CPU plan, each layer, which missing experts the GPU reads over PCIe (the
pool's plan). Now the GPU plans them itself, as the integrated GPU did, and no longer waits in each layer for the
CPU's plan. On the Strix Halo both plans gave the same tokens and the same speed. On a discrete card the GPU's plan
may be faster or slower; this is what to measure:

1. Start strata-q38 on one card with a model that does not fit in VRAM (Qwen3.8 IQ3_S on 10-12 GB), one conversation,
   your usual settings plus `--stats --step-profile on`. Write down the start's `PCIe probe ... -> pcie_frac` line
   and any later `PCIe share:` line.
2. In that one engine, switch between the plans with `CHANGE_SETTINGS gpu_expert_plan=1` and `gpu_expert_plan=0`,
   each time also giving the same `pcie_frac=<the share from step 1>` and `expert_skip_hack=<your value>`. Run the
   arms in the order 1, 0, 0, 1, 1, 0, 0, 1, each time two prompts of 256 tokens, greedy, and note the tok/s of each
   answer (the DONE line) and the `verify=` milliseconds of the `step-profile` lines.
3. With `gpu_expert_plan=1`, run `pcie_frac` 0, 0.25, the probe's share, 0.75 and 1 in the same way.
4. Tokens: start again with `--adapt-every 0`, so that no expert moves between arms, and run both plans with
   `pcie_frac=0.25` and the skip on. Their answers should be the same tokens. Say if they are not.

Report the card, its PCIe generation and width, the CPU and RAM, `--gpu-mib` and `--ram-mib`, and whether the RAM
pool held all the experts the GPU lacked (`GET_MEMORY_USE`). While the GPU reads experts from the RAM pool, the pool
takes in the experts read from the SSD only after each step, with one more copy each, so a small RAM may make the
GPU's plan slower.
