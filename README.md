# Tuple partitioning on a CPU and GPU

**When does a GPU beat a single CPU thread at grouping records by key?** I built this C++17 and CUDA benchmark to include the cost of copying data to the GPU and bringing the result back.

At **10 million tuples**, the CPU finished first at 16 and 256 partitions. The GPU won at 4,096 and 65,536. CPU time rose from about 30 to 92 ms across the sweep, while the CUDA pipeline took about 45 to 49 ms throughout.

![Mean time for 10 million tuples. CPU time rises from about 30 to 92 ms as partitions increase from 16 to 65,536. GPU time stays near 47 ms.](docs/figures/runtime-by-partitions.png)

*May 2026 experiment · Intel Core i7-12700KF and NVIDIA GeForce RTX 3080 under WSL · Uniform keys · Error bars show one standard deviation.*

At 256 partitions the [CPU stayed ahead](docs/figures/speedup-by-input-size.png) at all four input sizes (100,000, 1 million, 10 million and 50 million tuples). For 10 million tuples and 256 partitions, [copying the input and output](docs/figures/phase-breakdown.png) took roughly **39 of the CUDA pipeline’s 49 ms**. Those two transfers alone took longer than the CPU needed for partitioning (about 34 ms).

## What the benchmark measures

Each tuple has a 64-bit key and a 64-bit payload. The lowest `b` key bits select one of `2^b` partitions. The [benchmark](src/bench_partition.cu) groups tuples into contiguous ranges in three steps.

| Step | Single CPU thread | CUDA pipeline |
| --- | --- | --- |
| Count | Increment a counter per partition | GPU threads increment counters atomically |
| Compute offsets | CPU prefix sum | Copy counts to the CPU, compute offsets and send them back |
| Scatter | Advance a write position per partition | GPU threads reserve slots atomically |

GPU time includes device allocation, all four transfers, CPU work and cleanup. The count and scatter timers include buffer clearing and synchronization. Both modes exclude input generation and validation. After each repeat, the benchmark checks partition membership. Order within a partition can vary.

## Run a small comparison

From the repository root, build with Make, the CUDA Toolkit (`nvcc`), a C++17 host compiler and a compatible NVIDIA GPU. The [Makefile](Makefile) targets `sm_86`. Adjust `-arch` for your GPU before building. Even CPU mode uses the CUDA-built executable.

```bash
make
./bench_partition cpu 100000 8 6 uniform
./bench_partition gpu 100000 8 6 uniform
```

The arguments are mode, tuple count, bits (1 to 20), repeats and distribution. These commands use the same seeded input and print six CSV rows each. Columns 7 and 8 give milliseconds and millions of tuples per second. Try `skewed` to send roughly 80% of keys directly to partition zero and generate the rest uniformly.

## Run the full experiment

Use Python 3.11 or newer with `venv` for the [plotting dependencies](requirements.txt). The [runner](scripts/run_benchmark.sh) uses uniform input and replaces `results/results.csv`. The largest case needs about 1.6 GB of host memory and 1.6 GB of GPU memory for tuple arrays alone.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
make && bash scripts/run_benchmark.sh && python3 scripts/plot_results.py
```

The [plotter](scripts/plot_results.py) drops the first of six repeats in both modes. The input-size and partition-count sweeps overlap at 10 million tuples and 256 partitions. That case pools ten observations per mode. Each other case uses five.

Speedup is mean CPU time divided by mean GPU time. Values above 1 favor the GPU.

Find plots in `figures/`, overall timings in `results/summary.csv` and GPU phase timings in `results/timing_summary.csv`.

Related experiment · [How CPU threads share partition buffers](https://github.com/freyfromearth/cmp-partitioning)
