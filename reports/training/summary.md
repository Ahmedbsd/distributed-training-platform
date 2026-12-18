# Phase 3 training results

Machine: Intel i7-10610U (4 cores / 8 threads), 16 GB RAM, CPU only, PyTorch 2.15.0+cpu. ResNet-50 pretrained on ImageNet, full fine-tuning, 128px input, 10 Food-101 classes (1,600 train / 400 val images).

## Scaling (same global batch of 16, one epoch)

| Run | Workers | Batch/worker | Threads/worker | Train img/s | Epoch time (s) | Wall time (s) | Val acc | Peak RSS all workers (GB) | Peak RSS per worker (GB) | Avg CPU (% machine) | Param sync |
|---|---|---|---|---|---|---|---|---|---|---|---|
| single-1w | 1 | 16 | 4 | 10.01 | 159.82 | 179.3 | 0.720 | 1.06 | 1.06 | 47.8 | 0.0 |
| ddp-2w | 2 | 8 | 2 | 9.04 | 176.96 | 196.23 | 0.700 | 1.92 | 0.962 | 49.1 | 0.0 |
| ddp-4w | 4 | 4 | 1 | 8.53 | 187.47 | 208.49 | 0.620 | 3.355 | 0.844 | 54.0 | 0.0 |

## Resume from checkpoint (second launch with `--epochs 2`)

- Resumed from: `{'checkpoint': 'step_00000020.pt', 'epoch': 1, 'step_in_epoch': 0, 'global_step': 20}`
- Epoch history: epoch 1: train loss 2.204, val acc 0.312; epoch 2: train loss 1.980, val acc 0.458

## Worker failure and recovery (2 workers, rank 1 crashes at step 25)

| Attempt | Status | Seconds | Error |
|---|---|---|---|
| 0 | failed | 51.17 | process 1 terminated with exit code 17 |
| 1 | completed | 38.11 |  |

- Resumed from: `{'checkpoint': 'step_00000020.pt', 'epoch': 0, 'step_in_epoch': 20, 'global_step': 20}`
- Final global step: 30
- Final weights vs. an uninterrupted reference run: max abs difference 0.0 (identical: True)

## FSDP2 (`fully_shard`) on CPU / Gloo, ResNet-50, 2 workers

- Status: completed, 6 steps, losses (rank 0): [2.3161, 2.2868, 2.381, 2.3888, 2.0964, 2.3262]
- Mean step time: 3.546 s, throughput 4.51 img/s
- Parameters held per rank: 44.9 MB of 89.8 MB
- Peak RSS all workers: 1.501 GB
