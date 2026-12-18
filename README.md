<p align="center">
  <img src="assets/readme/logo.svg" width="560" alt="DiffusionART">
</p>

<p align="center"><strong>Efficient, stable and scalable reinforcement of diffusion models</strong><br><strong>ICLR 2027</strong></p>
<p align="center">Text-to-image &nbsp;&middot;&nbsp; Text-to-video &nbsp;&middot;&nbsp; Image-to-video &nbsp;&middot;&nbsp; Omni</p>

<a id="paper"></a>

<p align="center">
  <a href="https://arxiv.org/abs/2610.12572"><img src="https://img.shields.io/badge/arXiv-2610.12572-b31b1b?style=flat-square" alt="arXiv paper"></a>
  <a href="https://github.com/vanzll/DiffusionART"><img src="https://img.shields.io/badge/GitHub-24292f?style=flat-square&amp;logo=github&amp;logoColor=white" alt="GitHub"></a>
  <a href="https://x.com/Vanzllll/status/2109578565893210580"><img src="https://img.shields.io/badge/Release_Tweet-000000?style=flat-square&amp;logo=x&amp;logoColor=white" alt="Release Tweet on X"></a>
  <a href="https://mp.weixin.qq.com/s/i7VJo2lvycS6jppsJMcWjQ"><img src="https://img.shields.io/badge/%E6%9C%BA%E5%99%A8%E4%B9%8B%E5%BF%83-Media_Coverage-0f766e?style=flat-square" alt="机器之心报道"></a>
  <a href="https://huggingface.co/papers/2610.12572"><img src="https://img.shields.io/badge/HF_Paper-ffd21e?style=flat-square&amp;logo=huggingface&amp;logoColor=black" alt="Hugging Face Paper"></a>
  <a href="https://huggingface.co/collections/vanzl/diffusionart-6acc498d285b7e7c4dbd16b7"><img src="https://img.shields.io/badge/Hugging_Face_Models-ffd21e?style=flat-square&amp;logo=huggingface&amp;logoColor=black" alt="Hugging Face Models"></a>
  <a href="https://vanzll.github.io/diffusionart-project/"><img src="https://img.shields.io/badge/Project_Page-2588a6?style=flat-square" alt="Project Page"></a>
  <a href="https://vanzll.github.io/diffusionart-project/demo.html"><img src="https://img.shields.io/badge/Demo-d73958?style=flat-square" alt="Demo"></a>
</p>

<p align="center">
  <a href="#method">Method</a> &nbsp;/&nbsp;
  <a href="#training-recipes-by-gpu-count">Training Recipes</a> &nbsp;/&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;/&nbsp;
  <a href="docs/faq.md">FAQ</a> &nbsp;/&nbsp;
  <a href="docs/README.md">Documentation</a>
</p>

## News
- 🎉 **[2026.12.17]** [DiffusionART](https://arxiv.org/abs/2610.12572) has been accepted to **ICLR 2027**!

- **[2026.12.17]** We released our [insight and recipe report](https://arxiv.org/abs/2612.26994) and [blog](https://vanzll.github.io/blog/diffusion-rl/) on scaling diffusion RL for visual generation. We hope these insights and recipes could inspire future research and help with industrial applications.

- 📰 **[2026.12.16]** DiffusionART and DiffusionART-Flash are now integrated by [verl-omni](https://github.com/verl-project/verl-omni/blob/main/docs/algo/diffusionart.md). [UniRL](https://github.com/Tencent-Hunyuan/UniRL/blob/main/unirl/algorithms/README.md#diffusionart), [RLinf](https://github.com/RLinf/RLinf), and [Flow-Factory](https://github.com/X-GenGroup/Flow-Factory) also support DiffusionART.

- 📰 **[2026.10.30]** Diffusion-ART is reported by [机器之心](https://mp.weixin.qq.com/s/i7VJo2lvycS6jppsJMcWjQ).

- 🎉 **[2026.10.22]** [MiniMax-H3](#minimax-h3) is now supported for **text-to-audio/video (omni)** training, with [DiffusionART-Flash post-training recipes](#training-recipes-by-gpu-count).
  
- ⚡ **[2026.10.22]** **[Diffusion-ART-Flash](#diffusionart-flash) is supported and recommended for video RL.** Training only extremely high-noise timesteps achieves comparable performance to all-timesteps training with substantially less training time cost.

- 🥇 **[2026.10.12]** DiffusionART ranked **#1 on [Hugging Face Daily Papers](#paper)**!

<details>
<summary><strong>Changelog</strong></summary>

- **2026.12.07:** UniRL added support for DiffusionART and DiffusionART-Pairwise.

- **2026.10.17:** ART now splits each prompt's trajectories evenly between its
  two update windows, retaining all prompts in each update to reduce gradient variance. Guidance still uses the full K-sample group.

- **2026.10.14:** Fixed Hunyuan recipes that defaulted to rollout/update
  microbatches of 1 instead of 8 (ReFL remains 1/1). Microbatch size can strongly
  affect GPU utilization and training throughput. Use
  [commit `0fb23a7`](https://github.com/vanzll/DiffusionART/commit/0fb23a703358958b68c5f6c41798e04933f6001b)
  or a later version containing this fix. Smaller microbatches remain supported
  for memory-constrained devices; see [batch-size guidance](#implementation-notes-and-discussion).

</details>

---

**DiffusionART** is an on-policy diffusion RL algorithm via **Aggregation-First Reward
Tilting with Adaptive Restoration**. It combines the advantages of forward-process and
reverse-process reinforcement learning while avoiding their limitations.
DiffusionART is **highly efficient, stable and simple**, requires minimal hyperparameter
tuning and no differentiable reward model, naturally supports pairwise
feedback, and is robust to small rollout groups for scalable diffusion reinforcement learning.

This repository provides a comprehensive framework for fine-tuning visual
generation models, supporting widely used open-source **base models, reward
models and state-of-the-art algorithms** across text-to-image, text-to-video,
image-to-video, and text-to-audio/video generation.

<p align="center">
  <img src="assets/readme/efficiency-comparison.png" width="900" alt="Side-by-side T2V and I2V comparisons: DiffusionART, Flow-GRPO-Fast and DiffusionNFT; matched-reward GPU-hours ratios on T2V only">
</p>

<p align="center"><em>
Fine-tuning <a href="https://huggingface.co/tencent/HunyuanVideo">HunyuanVideo (13B)</a> (left) and
<a href="https://huggingface.co/lightx2v/Wan2.1-I2V-14B-480P-StepDistill-CfgDistill-Lightx2v">Wan2.1-I2V-14B-480P, CFG/step-distilled (14B)</a> (right)
using <a href="https://huggingface.co/KlingTeam/VideoReward">VideoReward</a>, with <strong>Visual Quality (VQ):Motion Quality (MQ) = 1:1</strong>.
Mean train reward is the mean of raw VQ and MQ. T2V ratios compare GPU hours to reach each baseline's final reward level.
</em></p>

## Method

### Motivations and Insights

1. NFT-style forward-process RL contains a hidden **forward-reverse
   consistency force** in its objective, slowing and destabilizing training.
2. Off-policy strategies stabilize NFT-style diffusion RL through a **strong restoration force**. Even a small output-space
   restoration MSE can produce a large aggregated parameter gradient.

### Aggregation-First Guidance and Adaptive Restoration

DiffusionART is simple: roll out **K samples per prompt** with an ODE solver,
compute the reward-endpoint covariance as **guidance**, apply it to the visited
states and actions, then perform **two disjoint minibatch updates**.
We call this reward-improving direction **guidance**, bringing
a classifier-free guidance (CFG)-like idea into diffusion RL: the model learns
to internalize reward guidance, much like distilling CFG. For a reward-tilted
endpoint distribution with tilt strength eta,

<p align="center"><img src="assets/readme/guidance-formula.png" width="820" alt="p_eta(x_0 given c) is proportional to p_old(x_0 given c) exp(eta R); the derivative at eta=0 of its mean endpoint equals Cov_old(R, x_0)"></p>

Here c is a prompt, x₀ is a clean latent endpoint, and R is its reward.
DiffusionART systematically removes the self-consistency force: it aggregates reward evidence **before**
applying the normalized guidance to reverse-process rollout states, without
relying on an ideal forward-process velocity field. The second update retains
guidance while adaptively restoring velocity drift toward the rollout policy,
without an EMA off-policy strategy.

<table>
  <tr>
    <th width="50%">Guidance geometry and state assignment</th>
    <th width="50%">Pseudocode</th>
  </tr>
  <tr>
    <td align="center" valign="middle">
      <img src="assets/readme/method-overview.png" width="460" alt="Two stacked paper diagrams: reward guidance geometry above, covariance guidance assigned to ODE rollout states below">
    </td>
    <td valign="middle">
      <img src="assets/readme/paper-algorithm.png" width="460" alt="Algorithm: ODE sampling, covariance guidance, frozen targets, and two disjoint MSE updates">
      <p>Implementation: <a href="src/visual_rl/algorithms/covariance.py">covariance guidance</a>, <a href="src/visual_rl/algorithms/art.py">ART loss</a>, and <a href="src/visual_rl/training/objectives.py">disjoint update objectives</a>.</p>
    </td>
  </tr>
</table>

### DiffusionART-Pairwise

**DiffusionART-Pairwise** is a variant in which the reward model gives preference
scores for two visual outputs: **1** for the winner, **0** for the loser, and
**0.5** for a tie. It accommodates pairwise feedback by simply replacing scalar
rewards with these labels when computing the shared guidance.
See the [preference-label and pairwise-guidance implementation](src/visual_rl/algorithms/covariance.py).

<p align="center">
  <img src="assets/readme/pairwise-comparison.png" width="900" alt="Pairwise K=2 versus K=8 training curves; final evaluation VQ and GPU hours for pairwise K=2, K=4, K=8 and scalar K=8">
</p>

<p align="center"><em>Pairwise T2V with <strong>K = 2 or 8</strong> videos per prompt.
Left: VQ train reward versus GPU hours. Right: final evaluation VQ and total GPU hours
for pairwise K = 2, 4, 8 and scalar K = 8, each trained for 400 updates.
</em></p>

<a id="diffusionart-flash"></a>


### DiffusionART-Flash
**DiffusionART-Flash** trains on high-noise timesteps. For video tasks, *Our recommended recipe is to randomly select 2 timestep transitions for noise level between 0.95 to 1 (very high-noise region) at training stage*. For our Hunyuan-Video experiment, we **randomly selects two of the first four
timesteps** for each rollout. It processes far fewer sample–timestep pairs during
policy updates while achieving comparable performance to training across the
full denoising schedule. Rollout stage still follows the complete trajectory to guarantee the sample quality. Results:

<p align="center"><img src="assets/readme/art-flash-comparison.svg" width="900" alt="Original DiffusionART and DiffusionART-Flash: VQ and MQ versus training step"></p>

<p align="center"><em>HunyuanVideo, VQ:MQ = 1:1. Raw training scores. Training only two timesteps reduces the training time cost by 8x compared with training 16 timesteps.</em></p>

Enable with `training.timestep_selection: high_noise`.
See the [Flash guide and example configs](docs/art-flash.md).

**Note**: The idea of high-noise selection is similar to Flow-GRPO-Fast vs Flow-GRPO. However, we found that DiffusionART-Flash is not sensitive to the timestep selection, while Flow-GRPO-Fast does, in video tasks. This is because DiffusionART significantly mitigates the credit-assignment issue, compared with conventional reverse-process RL. To the extreme case, only training the first timestep (t=1) in DiffusionART-Flash is already sufficient in terms of the convergence speed and stability.

### Key Advantages

- ✅ **ODE solver:** deterministic rollouts, with no reverse-transition likelihood.
- ✅ **Rollout efficiency:** reuse rollout states and cached predictions, without
  adding noise again or recomputing predictions on newly noised states.
- ✅ **Sample efficiency:** fewer samples per prompt with minimal performance loss
  and lower GPU-hour cost.
- ✅ **Training efficiency:** remove forward-process RL's unstable self-consistency
  force and address reverse-process RL's inefficient credit assignment.
- ✅ **Simple and scalable:** minimal hyperparameter tuning, no differentiable
  rewards required, and natural support for pairwise reward models.

## Visualization Results

<p align="center"><img src="assets/readme/qualitative-comparison.png" width="900" alt="Square text-to-image and text-to-video comparison: four image prompts and three video prompts, pre-trained versus DiffusionART, with four frames per video"></p>

<p align="center"><em>Pre-trained versus DiffusionART. Video strips show four frames.</em></p>

## Released Models

| Task | Model | Release |
| --- | --- | --- |
| Text-to-image | SD3.5-M · Multi-Reward | [Hugging Face](https://huggingface.co/vanzl/DiffusionART-SD35M-MultiReward) |
| Text-to-video | HunyuanVideo-13B | [Hugging Face](https://huggingface.co/vanzl/DiffusionART-HunyuanVideo) |

Each model card includes its inference setup, base-model requirements and examples.

## Quick Feature Summary

| Feature Category | Supported Capabilities |
| --- | --- |
| **Tasks** | ✅ Text-to-image<br>✅ Text-to-video<br>✅ Image-to-video<br>✅ Text-to-audio/video |
| **Algorithms** | ✅ DiffusionART / [DiffusionART-Flash](docs/art-flash.md)<br>✅ DiffusionNFT (EMA / on-policy)<br>✅ Flow-GRPO / Flow-GRPO-Fast<br>✅ Flow-DPPO<br>✅ DanceGRPO<br>✅ ReFL (video) |
| **Base Models** | ✅ [SD3.5-M](docs/sd3-runner.md)<br>✅ [FLUX.1-dev](docs/flux-runner.md)<br>✅ [HunyuanVideo-13B](docs/hunyuan-runner.md)<br>✅ [Wan2.1-I2V-14B (CFG/step-distilled)](docs/wan-runner.md)<br>✅ [MiniMax-H3 (audio/video)](docs/minimax-h3.md) |
| **Reward Models** | ✅ GenEval / PickScore / OCR<br>✅ CLIPScore / Aesthetic<br>✅ [VideoReward (TA / VQ / MQ)](docs/video-installation.md)<br>✅ [VideoAlign / HPSv3 / AudioBox / CLAP / DeSync](docs/minimax-h3.md#prompt-data-and-native-scorer-assets)<br>✅ [ImageBind + AV post-training](docs/minimax-h3.md#480p-ten-step-art-post-training)<br>✅ [Configurable reward weights](docs/composite-rewards.md) |
| **Feedback** | ✅ Scalar rewards<br>✅ Pairwise preferences (Hunyuan ART)<br>✅ Configurable rollout groups: K = 2, 4, 8 |
| **Training** | ✅ LoRA / full-parameter tuning<br>✅ DDP / FSDP<br>✅ Checkpoint resume / local evaluation artifacts |

## Training recipes by GPU count

Choose a row for your hardware and task. **Each recipe link opens the YAML you pass to `visual-rl --config`.** The YAML sets the model, reward, sampler and optimizer. The launcher sets the number of GPUs and nodes.

| GPUs | Model and task | Training setup | Recipe YAML |
| --- | --- | --- | --- |
| 1 | SD3.5-M or FLUX.1-dev · image | LoRA · PickScore starter | [SD3.5-M ART](configs/examples/sd3_pickscore.yaml) · [FLUX ART](configs/examples/flux_pickscore.yaml) |
| 8 (1 × 8) | SD3.5-M · image | LoRA · ART on four reward settings | [PickScore](configs/paper/image/sd3_pickscore_art.yaml) · [OCR](configs/paper/image/sd3_ocr_art.yaml) · [GenEval](configs/paper/image/sd3_geneval_art.yaml) · [Multi-reward](configs/paper/image/sd3_multireward_art.yaml) |
| 8 (1 × 8) | FLUX.1-dev · image | LoRA · GenEval | [ART](configs/paper/image/flux_geneval_art.yaml) · [NFT](configs/paper/image/flux_geneval_nft_ema.yaml) · [Flow-GRPO-Fast](configs/paper/image/flux_geneval_fast.yaml) · [Flow-DPPO](configs/paper/image/flux_geneval_dppo.yaml) |
| **8 (1 × 8)** | **HunyuanVideo-13B · text to video** | LoRA r64 · 1280×720, 5 frames · first-frame PickScore | [ART](configs/examples/hunyuan_art_lora_8gpu.yaml) · [NFT](configs/examples/hunyuan_nft_lora_8gpu.yaml) · [Flow-GRPO-Fast](configs/examples/hunyuan_fast_lora_8gpu.yaml) |
| 8 (1 × 8) | MiniMax-H3 · text to audio/video | LoRA r32 · 480p, 124 frames · six rewards | [ART-Flash](configs/examples/minimax_h3_art_posttrain_lora_8gpu.yaml) |
| 32 (4 × 8) | HunyuanVideo-13B · text to video | Full · 480×480, 53 frames · VideoReward | [ART](configs/paper/video/hunyuan_art_721.yaml) · [NFT](configs/paper/video/hunyuan_nft_ema_721.yaml) · [Flow-GRPO-Fast](configs/paper/video/hunyuan_fast_721.yaml) · [DanceGRPO](configs/paper/video/hunyuan_dance_721.yaml) |
| 32 (4 × 8) | HunyuanVideo-13B · preference training | Full · visual quality · K samples per prompt | [Scalar K=8](configs/paper/video/hunyuan_scalar_vq_k8.yaml) · Pairwise [K=2](configs/paper/video/hunyuan_pairwise_vq_k2.yaml) / [K=4](configs/paper/video/hunyuan_pairwise_vq_k4.yaml) / [K=8](configs/paper/video/hunyuan_pairwise_vq_k8.yaml) |
| 32 (4 × 8) | Wan2.1-I2V-14B · image to video | Full · 640×400, 53 frames · VideoReward · generated evaluation references | [ART](configs/examples/wan_art_online_eval.yaml) · [NFT](configs/examples/wan_nft_online_eval.yaml) · [Flow-GRPO-Fast](configs/examples/wan_fast_online_eval.yaml) · [DanceGRPO](configs/examples/wan_dance_online_eval.yaml) · [ReFL](configs/examples/wan_refl_online_eval.yaml) |
| 32 (4 × 8) | MiniMax-H3 · text to audio/video | Full · 480p, 124 frames · six rewards | [ART-Flash](configs/examples/minimax_h3_art_posttrain_full_32gpu.yaml) · [Flow-GRPO-Fast](configs/examples/minimax_h3_fast_routed_480p_full_32gpu.yaml) |
| 64 (8 × 8) | MiniMax-H3 · text to audio/video | Full · context parallelism 2 · 480p, 124 frames · six rewards | [ART-Flash](configs/examples/minimax_h3_art_posttrain_full_64gpu_cp2.yaml) |

GPU counts describe launch layouts. Check per-GPU memory for the listed resolution, clip length and microbatch size. All three 8-GPU HunyuanVideo recipes completed a full rollout and optimizer updates on 8×H800. For model-specific setup, see [HunyuanVideo](docs/hunyuan-runner.md#single-node-hunyuanvideo-lora), [Wan](docs/wan-runner.md) and [MiniMax-H3](docs/minimax-h3.md#480p-ten-step-art-post-training). Additional baselines and ablations are listed in the [image](docs/paper-image.md) and [video](docs/paper-video.md) guides.

## Quick Start

### 1. Install

Use Python 3.10+ and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Pretrained training requires Linux and CUDA.

```bash
git clone https://github.com/vanzll/DiffusionART.git
cd DiffusionART
uv sync --locked --python 3.10 --extra diffusers
```

<details>
<summary><strong>Optional: four-update CPU installation check</strong></summary>

No GPU, model downloads or W&B account needed:

```bash
uv run --locked visual-rl --config configs/examples/cpu_smoke.yaml --validate
uv run --locked visual-rl --config configs/examples/cpu_smoke.yaml
```

`outputs/cpu-smoke/status.json` should report `completed` and four optimizer
steps. To repeat, pass `--output-dir outputs/cpu-smoke-2`.

</details>

### 2. Configure Access

Accept the model license on Hugging Face, then configure `HF_TOKEN` and
`WANDB_API_KEY`, or use existing Hub/W&B logins. Paper recipes enable W&B by
default. Set `VISUAL_RL_ASSET_ROOT` to choose a writable asset cache.
Videos use the [pinned video environment](docs/video-installation.md).

### 3. Train

Run the complete SD3 PickScore experiment on eight GPUs:

```bash
uv run --locked --extra diffusers visual-rl \
  --config configs/paper/image/sd3_pickscore_art.yaml --nproc-per-node 8
```

The command prepares pinned models and prompt data before starting **1000
training updates**. Missing models are downloaded from Hugging Face automatically;
existing assets are reused. No manual model download is required for this recipe.
GenEval and OCR also download benchmark prompts from
[our HF dataset](https://huggingface.co/datasets/vanzl/DiffusionART-Prompts).
First complete the [GenEval scorer setup](docs/geneval.md) or
[OCR scorer setup](docs/sd3-ocr.md), then use the full training command in that
guide. See [all image recipes](docs/paper-image.md) for other algorithms.

Resume the latest complete checkpoint, optionally extending the total budget:

```bash
uv run --locked --extra diffusers visual-rl \
  --config configs/paper/image/sd3_pickscore_art.yaml --nproc-per-node 8 \
  --resume latest --max-updates 1500
```

For video, activate the model's environment and pass its recipe to the same command. This example runs ART on one 8-GPU node.

```bash
visual-rl --config configs/examples/hunyuan_art_lora_8gpu.yaml --nproc-per-node 8
```

For a multi-node run, launch once per node. Set `NODE_RANK` per node and share `MASTER_ADDR`, the asset/output directories and a fresh `PREPARATION_RUN_ID` across nodes. Generate the ID once with `python -c 'import uuid; print(uuid.uuid4().hex)'`. This example runs HunyuanVideo on four 8-GPU nodes.

```bash
visual-rl --config configs/paper/video/hunyuan_art_721.yaml \
  --nproc-per-node 8 --nnodes 4 --node-rank "$NODE_RANK" \
  --master-addr "$MASTER_ADDR" --preparation-run-id "$PREPARATION_RUN_ID" \
  --rendezvous-timeout-seconds 7200
```

Use `--prepare-only` to stage assets or `--validate` to check a configuration offline. See [distributed execution](docs/distributed-execution.md) and [checkpoint/resume](docs/checkpoint-resume.md).

#### MiniMax-H3

We provide a recipe for fine-tuning MiniMax-H3 to support future research, using six rewards for audio/video post-training at **480P, ~5 seconds, 10 denoising steps**. Although the official model release recommends 50 denoising steps, we have found 10 steps sufficient for training. However, resolutions below 480P significantly degrade rollout quality and training performance. With sufficient computational resources, we recommend the official 768P resolution.

We use DiffusionART-Flash to accelerate training by randomly selecting **2 of the first 4 video steps** (noise level σ ≈ 0.966–1)
and **2 of the first 3 audio steps** (σ ≈ 0.923–1) for training in each rollout.

Each reward is centered and divided by its own prompt-group standard deviation, then routed:

- **Video:** VideoAlign + 1.5 HPSv3 + DeSync + 0.5 ImageBind.
- **Audio:** 0.5 AudioBox + CLAP + DeSync + 0.5 ImageBind.

<p align="center">
  <img src="assets/readme/minimax-h3-rewards.svg" width="100%" alt="MiniMax-H3 training reward curves for VideoAlign, HPSv3, AudioBox, CLAP, DeSync and ImageBind, arranged in two rows of three">
</p>

<p align="center"><em>Full-parameter training. Six individual reward components before prompt-group normalization.</em></p>

The curves above use **Full64 (CP2)**.

**Note:** Open-source reward models cannot fully capture human preferences for visual outputs. As a result, reward scores can improve even when the generated videos remain visually unsatisfactory. For research purposes, we suggest using reward scores as the primary evaluation metric; for industrial applications, we recommend using higher-quality reward models.

<a id="minimax-h3-recipes"></a>

Choose the 8-, 32- or 64-GPU YAML in [Training recipes by GPU count](#training-recipes-by-gpu-count). Rollout/update microbatches are 1/1 for LoRA8, 8/4 for Full32 and 8/8 for Full64. [MiniMax-H3 setup and launch instructions](docs/minimax-h3.md#480p-ten-step-art-post-training)

## Configure Your Experiment

Extend an [example](configs/examples/) or [paper recipe](configs/paper/).
Save this as `configs/my-pickscore.yaml`:

```yaml
extends: examples/sd3_pickscore.yaml
name: my-pickscore
training:
  max_updates: 1000
runtime:
  output_dir: outputs/my-pickscore
  checkpoint_keep: 2
```

```bash
uv run --locked --extra diffusers visual-rl --config configs/my-pickscore.yaml
```

Select components through `model.name`, `algorithm.name` and `reward.name`;
compose objectives with `reward.weights`. Sampling, microbatches, evaluation
and checkpoint cadence live in the same file. Required asset paths use `${ENV_VAR}`.

Metrics are saved to `metrics.jsonl`; evaluation images, videos and scores stay
on disk. Set `runtime.log: wandb` for [scalar logging](docs/logging.md).

## Implementation Notes and Discussion

**Rollout diversity and sampler compatibility.** ART's frozen-target regression
also applies to SDE transition means. For an affine mean a·vθ + b, where a is
nonzero and a and b are independent of θ, matching cached states and corresponding
frozen targets gives the same per-transition gradient direction, with magnitude
scaled by a². Dividing each mean-space MSE by a² recovers the velocity-space
gradient when timestep weights, restoration and masks match. Without normalization, timestep-dependent
scaling can also change the aggregate gradient direction. SDE sampling changes
rollout diversity and distribution; current public ART recipes use ODE rollouts.

**Covariance normalization.** Normalize the aggregated covariance before
constructing the regression target. This controls the guidance scale independently
of the raw covariance magnitude. For multiple rewards, combine their weighted
contributions before normalization; normalizing each contribution separately
changes their relative influence.

**Prompt diversity and batch size.** When compute allows, we recommend covering
more distinct prompts per rollout. In our experience, broader prompt coverage
often reduces gradient variance and improves training stability. Increase
`sampling.prompts_per_rollout` to adjust this budget; keep the intended number
of samples per prompt and optimizer updates per rollout explicit.

ART computes guidance from each complete group of K trajectories before splitting
the training data. Both disjoint update batches contain K/2 trajectories from
every prompt: for example, two batches of 32 prompts with K/2 trajectories each,
rather than 16 prompts with K trajectories each. Two-update ART requires even K.
Each trajectory keeps all its selected training timesteps; zero-guidance and
masked rows remain in the original loss denominator. Images and the 8-GPU HunyuanVideo LoRA recipe shuffle within each prompt.
The full-parameter video paper recipes retain trajectory order. This changes older image
splits and multi-prompt-per-rank video splits, not the historical video split
with one prompt per rank. It is not a claim that this split is empirically optimal.

With limited memory, reduce **microbatch size, not the logical update batch**.
Lower `sampling.microbatch` to generate the same rollout samples in more
sequential chunks. Lower `training.microbatch` to accumulate gradients over
more chunks within the same update window; the runner handles this automatically
without changing the loss denominator or adding optimizer steps. Use the largest
microbatches that fit comfortably for better GPU utilization and throughput.
Shrinking the **minibatch/update window** instead creates more optimizer updates
per rollout and additional opportunities for off-policy restoration, changing
the algorithm's training dynamics rather than merely saving memory.

**Reuse rollout predictions.** ART trains on cached ODE trajectory states and
reuses their old-policy predictions, avoiding the additional old-policy forward
pass on re-noised states required by our NFT implementation. Current-policy
forward and backward passes are still required. This reduces per-rollout compute;
the overall speedup also depends on the number of updates needed to reach a
target reward.

**Reward quality matters.** As with ReFL and other reward-based fine-tuning
methods, DiffusionART depends on how well the reward model captures the desired
behavior. Our experiments use open-source reward models. For practical
applications, we recommend higher-quality reward models better aligned with
the intended use case: DiffusionART improves rewards quickly, which can also
expose weaknesses in the reward model and lead to reward hacking sooner.

In our experiments, when different algorithms reach a comparable score on an
optimized dimension, they tend to exhibit similar levels of degradation in
other dimensions. This suggests a shared limitation of the reward model
rather than a failure unique to DiffusionART.

## Learn More

[FAQ: models, black-box rewards, pairwise feedback and on-policy training](docs/faq.md)

[Documentation](docs/README.md) &nbsp;/&nbsp;
[Development](docs/development.md) &nbsp;/&nbsp;
[Model interfaces](docs/model-contract.md) &nbsp;/&nbsp;
[Reward interfaces](docs/reward-contract.md)

## Acknowledgements

Thanks to the authors of [Flow-GRPO](https://github.com/yifan123/flow_grpo),
[DiffusionNFT](https://github.com/NVlabs/DiffusionNFT),
[DanceGRPO](https://github.com/XueZeyue/DanceGRPO) and
[UniRL](https://github.com/Tencent-Hunyuan/UniRL) for open-sourcing their work.

## License

The code is released under the [Apache License 2.0](LICENSE). Third-party code,
model weights and datasets retain their respective licenses; see
[Third-Party Notices](THIRD_PARTY_NOTICES.md).

## Citation

If you find DiffusionART inspiring or useful for your projects, please consider starring this repository and citing our paper:

```bibtex
@misc{wan2026diffusionartefficientstablescalable,
  title={DiffusionART: Efficient, Stable and Scalable Reinforcement of Diffusion Models},
  author={Zhenglin Wan and Jiayu Chen and Zhengfeiyang Zhang and Pengfei Zhou and Wangbo Zhao and Fangyuan Kong and Pengfei Wan and Kun Gai and Yang You},
  year={2026},
  eprint={2610.12572},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2610.12572},
}
```

If you find our insights useful, please consider citing our [blog](https://vanzll.github.io/blog/diffusion-rl/) and [insight paper](https://arxiv.org/abs/2612.26994):

```bibtex
@misc{wan2026scalingdiffusionrl,
  author = {Zhenglin Wan},
  title = {Scaling Diffusion Reinforcement Learning: Observations, Insights, and Recipes},
  year = {2026},
  publisher = {Zenodo},
  version = {1.1},
  doi = {10.5281/zenodo.25287949},
  url = {https://vanzll.github.io/blog/diffusion-rl/}
}
```

```bibtex
@misc{wan2026superchargingvisualgenerationobservations,
  title={Supercharging Visual Generation: Observations, Insights, and Recipes for Scaling Diffusion Reinforcement Learning},
  author={Zhenglin Wan and Jiayu Chen and Weijia Mao and Pengfei Zhou and Wangbo Zhao and Fangyuan Kong and Pengfei Wan and Kun Gai and Yang You},
  year={2026},
  eprint={2612.26994},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2612.26994},
}
```

## Star History

<a href="https://www.star-history.com/#vanzll/DiffusionART&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vanzll/DiffusionART/star-history/star-history-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/vanzll/DiffusionART/star-history/star-history-light.svg">
    <img alt="DiffusionART stars since October 12, 2026" src="https://raw.githubusercontent.com/vanzll/DiffusionART/star-history/star-history-light.svg" width="800">
  </picture>
</a>
