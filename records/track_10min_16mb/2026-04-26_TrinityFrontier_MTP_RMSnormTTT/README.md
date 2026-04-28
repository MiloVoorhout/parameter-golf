# Record: PR #1813 + MTP + RMSNorm gain-only TTT

Two additions on top of PR #1813's stack (Scylla + Full GPTQ + XSA-all + FA3 + 3-layer depth recurrence + QK-Gain 5.25). PR #1813 reports val_bpb 0.94166 (3-seed mean, std 0.00067). Target: ≤ 0.937.

## Additions

### 1. Multi-Token Prediction (training-only)

Per-horizon low-rank residual head `out = x + B(A(x))` with A: D→R, B: R→D, B zero-init. Auxiliary CE on tokens t+2..t+H added to main loss with `MTP_AUX_WEIGHT=0.1`. Gated by `self.training`; eval skips it and reports the canonical t+1 BPB. Default `MTP_RANK=32` (per-head ~32K fp16 params). Sized so the artifact stays under the 16MB cap; see compression note below.

Reference: Gloeckle et al., *Better & Faster Large Language Models via Multi-token Prediction*, arXiv 2404.19737.

### 2. RMSNorm gain-only TTT

Every RMSNorm gets a learnable `rms_gain` (model_dim fp32). When `TTT_ENABLED=1 TTT_RMS_GAIN_ONLY=1`, the existing score-first `eval_val_sliding_ttt` SGD inner loop runs on `rms_gain` parameters only. Trunk weights stay frozen. MTP aux is muted during the inner loop so the gradient is pure t+1 CE.

PR #1184's broad-TTT was reported neutral after Full GPTQ; this is a much smaller param surface (~12K params total) targeting per-feature activation drift, which GPTQ doesn't address.

## Env vars

| Variable | Default | Meaning |
|---|---|---|
| `USE_MTP` | `0` | Enable MTP aux loss |
| `MTP_HORIZON` | `2` | Predict t+1..t+H |
| `MTP_AUX_WEIGHT` | `0.1` | Multiplier on aux CE |
| `MTP_RANK` | `32` | D→R→D bottleneck |
| `USE_RMSNORM_GAIN` | `0` | Add learnable RMSNorm gain |
| `TTT_RMS_GAIN_ONLY` | `0` | Restrict TTT to rms_gain only |

All flags off → byte-identical to PR #1813.

## Compression

PR #1813 artifact: 15,860,133 bytes (3-seed mean). Trinity addition measured via the full `_unbank_state_dict → mixed_quantize_int6 → torch.save → lzma.compress` pipeline on a noise-perturbed full-Scylla model:

| MTP_RANK | Δ vs bare | Projected total | Margin under 16MB |
|---:|---:|---:|---:|
| 16 | +30,156 | 15,890,289 | +109,711 |
| **32 (default)** | **+73,092** | **15,933,225** | **+66,775** |
| 48 | +83,464 | 15,943,597 | +56,403 |
| 64 | +140,540 | 16,000,673 | −673 |

The non-linearity at R=64 is from LZMA being less effective on the larger fp16-passthrough payload. R=32 leaves ~67KB margin. Verify in the `Total submission size int6+lzma:` log line on every run.

## Compliance (Issue #1017)

- Score-first per-chunk: every token's CE accumulated before any gradient touches its data. Inherited from PR #1184's `eval_val_sliding_ttt`.
- Causal sliding-window eval, stride 64.
- Single pass over validation tokens.
- Trunk frozen during TTT; only `rms_gain` mutates.
- No external data, no PPM/n-gram cache, no tokenizer changes.

## Reproduction

Requires Scylla data + tokenizer files from PR #1184's submission folder (`candidate.vocab`, `candidate.meta.npz`).

```bash
DATA_PATH=/workspace/parameter-golf/data/datasets/fineweb10B_scylla
TOKENIZER_PATH=/workspace/parameter-golf/records/track_10min_16mb/2026-03-31_Scylla_FullGPTQ_XSA11_FA3_0.9485/candidate.vocab
TOKENIZER_META_PATH=/workspace/parameter-golf/records/track_10min_16mb/2026-03-31_Scylla_FullGPTQ_XSA11_FA3_0.9485/candidate.meta.npz

VOCAB_SIZE=998 QK_GAIN_INIT=5.25 NUM_LOOPS=2 LOOP_START=3 LOOP_END=5 \
BIGRAM_DIM=40 USE_GPTQ=1 \
USE_MTP=1 MTP_HORIZON=2 MTP_AUX_WEIGHT=0.1 MTP_RANK=32 \
USE_RMSNORM_GAIN=1 TTT_ENABLED=1 TTT_RMS_GAIN_ONLY=1 TTT_LR=0.001 TTT_EPOCHS=1 \
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

## Attribution

- @clarkkev (PR #1394, #1184) — Scylla + Full GPTQ + XSA stack
- @bigbag (PR #1493) — QK-Gain 5.25, depth recurrence framing
- @dexhunter (PR #1331) — 3-layer depth recurrence
- PR #1813 author — depth recurrence on Scylla base
- @stukenov (PR #1364) — score-first TTT scaffolding

This PR's contribution: low-rank residual MTP heads + gain-only restriction of the existing TTT inner loop.
