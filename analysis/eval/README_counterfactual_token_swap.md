# Counterfactual Token Swap

Offline action-analysis experiment for testing whether SmolVLA latent condition tokens
causally switch the action distribution between normal-demonstration-like and
failure-correction-like behavior.

## Script

`analysis/eval/counterfactual_token_swap.py`

The script uses cached stage1 rollout samples. It does not run the simulator or online
rollout. It builds matched normal/correction pairs, predicts condition tokens from the
checkpoint's latent predictor, then forwards the same observation/qpos with swapped and
control tokens through SmolVLA's existing `external_prefix_tokens` path.

## Minimal Command

```bash
source /data/miniconda3/etc/profile.d/conda.sh
conda activate smolvla_cosmos

python analysis/eval/counterfactual_token_swap.py \
  --combined-ckpt policy/SmolVLA/outputs/stage1_ablation_from_base65k_25k/20260612_102338-combined_routed_from_base65k_25k/stage1_step_022000.pt \
  --latent-only-ckpt policy/SmolVLA/outputs/stage1_ablation_from_base65k_25k/20260612_052649-latent_only_from_base65k_25k/stage1_step_025000.pt \
  --cache-root /data/users/yujie/wm-latentcorr-vla-cache/latest_stage1_wmrollout \
  --output-dir analysis/counterfactual_token_swap/combined22_vs_latent25_full \
  --max-normal-per-task 256 \
  --max-correction-per-task 256 \
  --num-pairs-per-task 50 \
  --batch-size 4
```

## Outputs

At the output root:

- `matched_pairs.csv`: normal/correction pair metadata and matching distances.
- `metadata.json`: command/config, candidate counts, output directories.
- `summary_all_checkpoints.json`: combined and optional latent-only summaries.

Per checkpoint, for example `combined/`:

- `token_swap_actions.npz`: action chunks and token arrays for all pair/condition combinations.
- `token_swap_metrics.csv`: per-pair switch metrics.
- `summary.json`: means, medians, bootstrap confidence intervals, task/pattern summaries.
- `plots/`: histograms and grouped-bar plots.

## Core Metrics

`S_corr(a) = d(a, a_N) - d(a, a_F)`.

Positive `S_corr` means the predicted action is closer to the correction target.

- `delta_F = S_corr(pi(x_F, c_F)) - S_corr(pi(x_F, c_N))`
- `delta_N = S_corr(pi(x_N, c_F)) - S_corr(pi(x_N, c_N))`
- `correction_direction_cosine_* = cos(pi(x, c_F)-pi(x,c_N), a_F-a_N)`

The main evidence for the hypothesis is:

- `mean(delta_F) > 0` and `pct_delta_F_gt_0 > 0.5`
- `mean(delta_N) > 0` and `pct_delta_N_gt_0 > 0.5`
- correction-direction cosines are positive
- correction-token effects exceed random/shuffled controls
- combined effects exceed latent-only effects when latent-only is provided

If random/shuffled tokens match the correction-token effect, or cosines are near zero,
the result should not be interpreted as semantic normal/correction switching.
