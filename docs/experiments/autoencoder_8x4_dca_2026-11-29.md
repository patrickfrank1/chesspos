# 8:4 autoencoder with DCA — aborted at 12.6k steps (2026-11-29)

**Decision:** aborted `run_ae_d512l8d4_100k` at step ~12 600 and relaunched the
same recipe **without DCA**. On the only metric the previous 100k run shares
(full-sequence reconstruction loss), the new architecture was consistently
behind from the first evaluation and the gap was widening, while it burned
1.6× the wall clock per token.

## Setup

| item | value |
|---|---|
| model | 8 enc + 4 dec, `d_model 512`, `d_ff 1024`, latent **256**, 26.56M params |
| DCA | on, `dca_locations="both"`, `k=2` |
| batch | micro 64 × accumulation 4 = **effective 256** (524 288 padded tokens/step) |
| schedule | lr 2e-4, warmup 2000, 100k-step cosine, wd 0.01, grad-clip 1.0 |
| data | `patrickfrank1/chess-positions`, streamed shards, 34 % rect / 66 % skip-gram |
| kernels | bf16 autocast, FlashAttention varlen, `torch.compile(dynamic=True)` |
| memory | chunked CE (8), `--memory-fraction 0.95`, gradient checkpointing **off** |
| box | RTX 6000 Ada 48 GB, torch 2.8.0+cu128, flash-attn 2.8.3.post2, $0.565/h |

`b256` does not fit this GPU: the compiled step OOMs above ~47.6 GB at
micro-batch 128 even with checkpointing, hence the 64 × 4 accumulation.

## Trajectory vs the 6:3 baseline

`run_ae_d512l6h8_100k`: 6 enc + 3 dec, latent 512, 20.4M params, batch 240,
otherwise the same data/masking/schedule. Tokens per step differ by 6.7 %.

| step | 6:3 val_loss | 6:3 val_acc | 8:4+DCA val_loss | 8:4+DCA val_acc |
|---:|---:|---:|---:|---:|
| 2 000 | **0.5917** | 0.8198 | 0.6902 | **0.8350** |
| 4 000 | **0.4291** | 0.8522 | 0.5757 | **0.8590** |
| 6 000 | **0.3838** | 0.8623 | 0.5416 | **0.8695** |
| 8 000 | **0.3619** | 0.8689 | 0.5256 | **0.8768** |
| 10 000 | **0.3466** | 0.8724 | 0.5048 | **0.8853** |
| 12 000 | **0.3277** | 0.8788 | 0.5129 | **0.8868** |
| 20 000 | **0.2800** | 0.8966 | — | — |
| 30 000 | **0.2634** | 0.9006 | — | — |
| 100 000 | **0.2128** | 0.9160 | — | — |

Training loss at 10k: 6:3 **0.403**, 8:4+DCA **0.364**.
Throughput: 6:3 **437k** padded tok/s, 8:4+DCA **270k**.

## Reading

- **Reconstruction loss: behind at every checkpoint**, 0.10 nats at 2k rising to
  0.16 at 10k. The regression is present before any warmup difference could
  matter.
- **Masked-token accuracy: ahead** by 1.3-1.5 pt throughout.
- **Lower train loss but higher val loss.** The 6:3 run's validation loss sat
  *below* its (weighted) training loss; this run's sits well above it. That is
  a widening fit/transfer gap, not just a harder bottleneck.
- The last eval moved the wrong way (0.5048 → 0.5129 at 12k), which is the
  point at which continuing to 100k stopped being defensible at ~$30 and 45 h.

Three caveats, none of which point the other way:

1. `evaluate()` stops after `--eval-batches 20`, so at b64 it scores 1280
   windows while the b240 baseline scored 4800 — nested but different slices of
   the val pool. Worth fixing (fixed window count or seeded shuffle) before the
   next long run.
2. Train loss is `balanced-v1` weighted (pieces 2-4, empty 1, state 2, CLS/SEP
   0); val loss is unweighted. The weighted metric emphasizes the hard tokens,
   so a like-for-like val number would put this run *further* behind, not closer.
3. Latent 256 vs 512 is a deliberately harder reconstruction target, which
   accounts for some of the level difference — but not for a train/val gap that
   the 512 baseline did not have.

## Hardware facts worth keeping

| shape | micro-batch | peak VRAM | s/step | padded tok/s |
|---|---:|---:|---:|---:|
| 8:4 + DCA + checkpointing | 32 | 12.4 GB | — | — |
| 8:4 + DCA + checkpointing | 64 | 24.6 GB | 0.81 | 162k |
| 8:4 + DCA + checkpointing | 128 | OOM (>47.6 GB) | — | — |
| 8:4 + DCA, no checkpointing | 64 | 37.5 GB | 0.63 | 207k |
| 8:4, no DCA, checkpointing | 64 | 16.1 GB | 0.66 | 200k |
| 8:4, no DCA, no checkpointing | 64 | 25.2 GB | 0.51 | 256k |
| 6:3 baseline @ b128 (control) | 128 | 39.7 GB | 0.82 | 319k |

DCA is the memory hog at equal micro-batch (+8.5 GB with checkpointing,
+12.3 GB without): each `GRNv3` composes `S` slots into three full-width
tensors per block. Checkpointing costs ~25 % throughput. Neither is needed at
micro-batch 64, which is why the run used `--no-grad-checkpointing`.

## What runs next

`run_ae_d512l8d4_nodca_100k`, identical in every respect except `--no-dca`:
same 8 enc + 4 dec, latent 256, 64 × 4 accumulation, lr 2e-4, warmup 2000,
chunked CE, flash + compile, masking mixture and token weights. Expected
throughput ~256k padded tok/s (~7 % faster than the DCA arm) and ~25 GB VRAM.

This replaces the plan's short A0-A2 DCA ablation with a long, matched-token
A/B: the two 100k runs then differ only in DCA (and in the 6.7 % token/step
difference inherited from the baseline's b240).

## Reproduction

```bash
python3 -m src.run.train_masked_transformer \
  --model-arch attention_autoencoder \
  --token-weight-preset balanced-v1 --p-rect 0.34 --p-skip-gram 0.66 \
  --data-repo patrickfrank1/chess-positions --data-cache data/hf-cache \
  --stream-shards --streaming --stream-shard-cache data/hf-shards \
  --num-workers 16 --steps 100000 --batch-size 64 --grad-accum-steps 4 \
  --lr 2e-4 --warmup 2000 --max-seq-len 2048 --max-segments 30 --seed 17 \
  --log-every 50 --eval-every 2000 --eval-batches 20 --save-every 500 \
  --bf16 --compile --require-flash --no-grad-checkpointing \
  --no-resume-data-skip --no-dca \
  --checkpoint-dir data/models/ae_d512l8d4_nodca_100k \
  --log-file data/models/ae_d512l8d4_nodca_100k/train.log \
  --upload-bucket patrickfrank1/chesspos-checkpoints \
  --upload-prefix run_ae_d512l8d4_nodca_100k
```

## Artifacts

- aborted run (logs, `best.pt` at 10k, `last.pt` at 12.6k, eval history):
  `hf://buckets/patrickfrank1/chesspos-checkpoints/run_ae_d512l8d4_100k_logs/`
- checkpoints as uploaded during the run:
  `hf://buckets/patrickfrank1/chesspos-checkpoints/run_ae_d512l8d4_100k/`
- baseline: `hf://buckets/patrickfrank1/chesspos-checkpoints/run_ae_d512l6h8_100k/`
