# Katib HPO: random search vs Bayesian optimization vs TPE

Generated 2026-12-17T22:34:34.
Fixed target (set before the runs): validation accuracy >= 0.70.
Relative target: 90% of the best accuracy any strategy found (= 0.538); the same threshold for all three.

| Strategy             |   Trials |   Best val acc |   Duration (min) |   Trial time (min) |   CPU-min used |   CPU-min reserved | Min to target   | Min to 90% best   | Trials to 90% best   | CPU-min to 90% best   |   Early-stopped |   Unsuccessful |
|----------------------|----------|----------------|------------------|--------------------|----------------|--------------------|-----------------|-------------------|----------------------|-----------------------|-----------------|----------------|
| random               |       10 |          0.44  |             26.6 |               46.1 |           55.7 |               92.2 | not reached     | not reached       | -                    | -                     |               5 |              0 |
| bayesianoptimization |       10 |          0.598 |             42.6 |               73   |           94.1 |              145.9 | not reached     | 14.7              | 4                    | 36.3                  |               1 |              0 |
| tpe                  |       10 |          0.325 |             22.9 |               39.9 |           44.9 |               79.7 | not reached     | not reached       | -                    | -                     |               6 |              0 |

* = some trials reported no CPU measurement (for example a trial that failed before
its first epoch); their cost appears only in the reserved column.

**CPU only.** Every number was measured on this laptop's CPU (Intel i7-10610U,
trial pods limited to 2 cores). No GPU was used, and no GPU-minutes are reported
or estimated. *CPU-min used* is the CPU time the trial containers really consumed
(cgroup counter); *CPU-min reserved* is trial wall time x 2 reserved cores.

**Host standby left out.** The laptop went into standby during the runs (Windows Kernel-Power events 506/507), which froze the cluster. These intervals (UTC) are subtracted from every wall-clock figure; timestamps in `trials.csv` are as recorded:
- 2026-12-17 21:25:42 to 22:01:47

Best overall: `food101-bayesian-qk2twx6f` (bayesianoptimization), validation accuracy 0.598, with {'learning_rate': 0.0008833222208260297, 'batch_size': 32, 'weight_decay': 0.00035564031888178714, 'optimizer': 'adamw'}.

![convergence](convergence.png)
![comparison](comparison.png)
![trial_outcomes](trial_outcomes.png)
![search_space](search_space.png)
