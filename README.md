# ATLAS

[Interactive simulation showcase](https://saatwik-ss.github.io/ATLAS/)

**When a divergent load fills a GPU's miss tracking table, which warp should issue next?**

ATLAS models the interaction between warp issue, partial memory requests, block synchronization and cache contention. It includes an executable timing model, a JSON trace interface, nine synthetic workload families, paired policy sweeps and two CUDA experiments. The GPU experiments characterize the available device. Scheduling interventions run exclusively inside the model.

![Measured stride trend and follow-up scheduling test](results/figure.svg)

## Run from this directory

The simulation and analysis use Python 3.11 and its standard library. Run with assertions enabled. No CUDA installation is needed to replay the included GPU results.

```sh
python -m unittest -v
python study.py one --workload phase --variant base --policy joint --log events.json
python study.py one --trace configs/tiny.json
python study.py sweep
python followup.py
python analyze.py
python study.py trend
```

The tiny trace should take 244 model ticks. The full sweeps replace the corresponding tables in **results/**. A single run needs no setup. For a distinct primary sweep use **--config file.json --output another_directory**. The follow-up has its own fixed protocol in **followup.py**. To regenerate the chart install matplotlib 3.10.1 and run **python plot.py**.

### Run on CUDA

Use a separate Python environment with a working CUDA 12 installation, NVRTC and a writable CuPy cache. Select the matching CuPy distribution for another runtime. The default gather allocates 128 MiB for the source on the GPU plus output and working space. The two commands below overwrite the recorded device runs, so use a clean checkout for new measurements.

```sh
python -m pip install -r requirements-gpu.txt
python gpu.py --device 0 --fixed
python gpu.py --device 0
python study.py trend
```

**--blocks**, **--rounds**, **--repeats** and **--seed** change the workload. Device choice is independent of model parameters. The physical probes use 32-lane NVIDIA warps. The simulator supports other widths. See [the model contract](docs/model.md) for extension points.

## Findings

- **Hardware.** On an RTX 4050 Laptop GPU, compute capability 8.9, 20 SMs, CuPy 13.4.1, CUDA runtime 12.8 and driver API 12.9, the median gather rose from 0.160672 ms to 1.019392 ms between strides 1 and 8. All results were compared with NumPy. Five full warmup sweeps preceded 15 randomized rounds. CUDA events bracket the kernel only. Each of 1,024 blocks has 128 threads and each thread accumulates 32 words. The 256-word pitch per warp stays fixed. Stride affects the transaction footprint. Timings include indexing, accumulation and output writes.
- **Model check.** On a smaller representative grid the duration ratios for stride 8 versus 1 were 7.784 in simulation and 6.345 on the GPU. Mean absolute relative discrepancy over strides 2–8 was 18.15% after anchoring both sequences at stride 1. Both trends are monotonic. The model overstates the penalty. Launch geometry, overlap, cache policies and fixed costs differ. No absolute cycle calibration was performed.
- **Negative control.** A dependent random permutation chase initially gave about 231 clock ticks per step at all three sizes. Starting at zero repeated a short part of the 32 MiB permutation. In a separate run, advancing by 32,768 links each repetition gave medians of 230.9, 231.0 and 400.9 ticks at 16 KiB, 1 MiB and 32 MiB. Two warmups preceded 15 samples. Each chain ends at a checked index. This is single-thread clock64 elapsed time including loop and scheduling effects. It does not identify a cache boundary. The original fixed-start kernel initialized its index to literal zero, now exposed as a kernel argument.
- **Discovery sweep.** The hypothesis was that avoiding large predicted requests under pressure and rescuing stragglers at barriers would shorten execution. Across 925 simulated runs, the joint policy regressed on base scatter by 4.46% and base phase by 1.36% relative to round robin. Even pressure-only scheduling lost 4.46% on scatter. These exploratory results argue against a general preference for small loads.
- **Follow-up.** A separate 432-run experiment prioritized finishing partially issued loads before admitting new requests, with an age override. In the barrier case with 96 miss entries, mean cycles saved versus round robin were **1.97%** (marginal bootstrap interval 1.44–2.46%, Holm-adjusted sign-flip p = 0.01172). Mean accumulated barrier waiting fell from 18,736 to 16,620 warp-ticks while retries increased from 1,369 to 1,520. This is consistent with faster progress by stragglers. At 32 entries the mean saving was 0.004%. At 96 entries scatter lost 1.18% and did not pass the family correction. Only one of twelve cells passed 0.05. No physical scheduler gain is inferred.

## Evidence and interpretation

**runs.csv** and **paired.csv** hold primary measurements and paired differences. Each of five organizations ran five policies on nine workloads. Seeded families use eight matched draws. Deterministic families run once and their identical endpoints are point estimates only. **followup.csv** and **holdout.csv** compare rr, joint and drain on four stochastic families at three MSHR sizes with seeds 401–412. The sign-flip family covers only drain versus rr. Relative saving is 100 times one minus candidate cycles divided by matched baseline cycles. The experimental unit is one generated grid, never a warp or tick. Percentile intervals resample paired differences 2,000 times. The exact two-sided sign-flip test enumerates all 4,096 signs under a symmetric zero-centered null. Holm adjustment controls the twelve follow-up comparisons under those assumptions. Shared workload generators and small synthetic samples limit external validity.

The JSON files contain the two raw CUDA runs and the normalized trend check. **figure.svg** plots the second run and follow-up. No profiling counters, thermal lock, independent device sessions, production traces or real GPU policy changes are claimed. A stronger test would capture replay and stall counters from real kernels and use distinct applications for calibration and evaluation.

## Research context

[Accel-Sim](https://engineering.purdue.edu/tgrogers/publication/khairy-isca-2020/) motivates separating trace generation from timing and checking model error. [CCWS](https://engineering.purdue.edu/tgrogers/publication/rogers-micro-2012/) and [DAWS](https://engineering.purdue.edu/tgrogers/publication/rogers-micro-2013/) connect scheduling to locality and divergence. [OAWS](https://www.cs.fsu.edu/~yuw/pubs/2016-oaws.pdf) already studies MSHR pressure. ATLAS isolates a different decision in this model, whether to finish an admitted request when blocked peers approach a barrier. The policies are local experiments, with no claim to replicate those systems or establish priority. The sector abstraction follows [NVIDIA's CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/).
