# Finding the Wall: Where vLLM Concurrency Breaks on a Single GPU

> Every time a number moves, answer one question:
> **What limits concurrent tokens right now: weights, KV cache, compute, interconnect, or the scheduler?**

This repo is a hands-on lab in LLM inference capacity. I serve a small model with vLLM on one GPU, predict its KV-cache capacity on paper, check that prediction against what the engine actually allocates, and then push it with increasing load to see which resource gives out first.

**Key findings**

- The paper estimate of KV capacity was **within 5%** of what vLLM allocated (152 vs 159.6 concurrent sequences at `max_len=2048`).
- Batching is nearly free during decode: **8× the requests cost +18% latency and gave 6.8× the throughput.**
- A static batch is **not** a serving SLO. Under a 200-request burst, median TTFT went from **19 ms to 7,076 ms**, while the static batch of 8 finished in 514 ms.
- **The KV cache was not the limiter in these runs:** 0 preemptions and at most about 39% of the KV pool needed.
- Two measurement problems turned up and are documented below: **prefix-cache contamination** between runs (96.9% hit rate) and **gauges sampled after the run** instead of during it.

---

## 1. Setup

| Item | Value |
|---|---|
| GPU | 1× NVIDIA A10 (24 GB, `sm_86`), Lambda Cloud |
| Driver / CUDA | 580.105.08 / CUDA 13.0 |
| vLLM | 0.31.0 |
| PyTorch | 2.13.0 |
| Model | `Qwen/Qwen2.5-0.5B-Instruct` (FP16) |
| Server | `--max-model-len 2048 --gpu-memory-utilization 0.25` |

`--gpu-memory-utilization 0.25` is set on purpose. At the default of 0.9, a 0.5B model on 24 GB has a KV pool of about 1.5 M tokens, far more than this workload could ever fill. Shrinking the pool makes the concurrency limit reachable in a lab.

For a 0.5B model, sampling is a negligible share of each step, so the results are not materially affected. The proper fix is to pin `nvidia-cuda-nvcc` to the same minor version as the rest of the CUDA stack and clear `~/.cache/flashinfer`.

---

## 2. KV capacity on paper vs measured

### Model shape (from `config.json`)

| Field | Value |
|---|---|
| Layers | 24 |
| Query heads | 14 |
| KV heads (GQA) | 2 |
| Hidden size | 896 |
| head_dim | 896 / 14 = 64 |
| MLP intermediate | 4,864 |
| Vocab | 151,936 |

### KV bytes per token

```
per layer = 2 (K and V) × 2 kv_heads × 64 head_dim × 2 bytes (FP16) = 512 B
per token = 512 B × 24 layers = 12,288 B ≈ 12 KiB
```

Grouped-query attention matters here. With 14 KV heads instead of 2, the cache would be **7× larger** (about 84 KiB per token), and the same memory would hold 7× fewer users.

A request in this workload (512 prompt + 128 output tokens) peaks at 640 × 12 KiB = **7.5 MiB**, which is **40 blocks** of 16 tokens.

### Weights

| Component | Parameters |
|---|---|
| Embedding (151,936 × 896, tied with LM head) | 136.1 M |
| Per layer: Q/K/V/O projections | 1.84 M |
| Per layer: MLP (3 × 896 × 4,864) | 13.07 M |
| 24 layers | 357.9 M |
| **Total** | **≈ 494 M** |

```
weights = 494 M × 2 B ≈ 0.92 GiB
```

### Capacity

```
max_concurrent_seqs ≈ (HBM_budget − weights − activations) / (kv_bytes_per_token × max_len)
```

| | Paper estimate | vLLM measured |
|---|---|---|
| HBM budget | 0.25 × 24 GB = 6 GB | — |
| Activations + overhead | 1.5 GB (placeholder) | **≈ 0.95 GiB** (back-calculated, assuming 22.5 GiB usable) |
| KV pool | 3.57 GiB ≈ 312k tokens | **20,426 blocks × 16 = 326,816 tokens ≈ 3.74 GiB** |
| Max seqs @ `max_len=512` | **609** | **638** |
| Max seqs @ `max_len=2048` | **152** | **159.6** (`kv_cache_max_concurrency`) |

**Which term moves first as concurrency rises? The KV term.** Weights are fixed. Activations are bounded per step by `max_num_batched_tokens`, no matter how many users there are. KV grows linearly with every token of every active request.

### Paged vs contiguous reservation

The formula above is the **pessimistic** case, where each request reserves a full `max_len` slot up front. vLLM's PagedAttention allocates 16-token blocks only as a request grows. For this workload (640 tokens per request) on a `max_len=2048` server:

```
contiguous reservation: 326,816 / 2,048 ≈ 159 requests
paged allocation:       326,816 /   640 ≈ 510 requests   (≈ 3.2× more)
```

**Lesson: contiguous KV reservation kills concurrency.**

---

## 3. Isolated batch latency (not a serving SLO)

```bash
vllm bench latency --model Qwen/Qwen2.5-0.5B-Instruct \
  --input-len 512 --output-len 128 --batch-size {1,8}
```

| Batch | Avg latency | p50 | p99 | Output tok/s |
|---|---|---|---|---|
| 1 | 0.435 s | 0.435 s | 0.437 s | 128 / 0.435 ≈ **294** |
| 8 | 0.514 s | 0.514 s | 0.517 s | 1,024 / 0.514 ≈ **1,993** |

**Observations**

- **8× the work for +18% latency, giving 6.8× the throughput.** Each decode step has to read all ~0.93 GB of weights from HBM whether it serves 1 sequence or 8, so at small batch sizes decode is limited by memory bandwidth and extra sequences come almost free.
- **Time per token at batch=1 is about 3.4 ms**, roughly 2× the theoretical floor of 0.93 GB ÷ 600 GB/s ≈ 1.6 ms. For a model this small, kernel-launch, sampling and scheduler overheads make up about half of each step.
- **The percentiles are extremely tight** (p99 − p10 ≈ 3 ms). There is no queue, no arrival randomness and no competition for KV, so nothing spreads the distribution.

**Why it matters:** `bench latency` puts all 8 requests in at the same instant with identical lengths and no queue, so it measures a best-case batch time. Real users arrive randomly and are continuously batched. Their TTFT includes queue wait and other requests' prefill, and their ITL changes as requests join and leave. A static-batch latency is a hardware capability number, not an SLO.

---

## 4. Serving under concurrent load

```bash
# Terminal A
vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000 \
  --max-model-len 2048 --gpu-memory-utilization 0.25

# Terminal B: rate ∈ {1, 8, inf}
vllm bench serve --backend vllm --model Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 --port 8000 --dataset-name random \
  --random-input-len 512 --random-output-len 128 \
  --num-prompts 200 --request-rate <rate>
```

Each run is 200 requests × (512 in + 128 out). `--request-rate` is the **average** arrival rate with Poisson (random) spacing; `inf` sends all 200 at once.

### Running-note table

| Workload | Concurrency / rate | TTFT / ITL / tok/s | GPU mem + KV cache usage |
|---|---|---|---|
| `bench latency` 512/128 | static batch 1 | — / ~3.4 ms per token / 294 out tok/s | — |
| `bench latency` 512/128 | static batch 8 | — / — / 1,993 out tok/s (0.514 s per batch) | — |
| `bench serve` random 512/128 | rate 1 (peak 6 concurrent) | TTFT p50 **19 ms** / p99 2,043 ms · ITL p50 3.3 / p99 4.4 ms · **128** out tok/s | budget fixed at ~5.6 GiB · KV usage not captured* · preemptions 0 · prefix hits 0% |
| `bench serve` random 512/128 | rate 8 (peak 64 concurrent) | TTFT p50 **17 ms** / p99 5,552 ms · ITL p50 3.9 / p99 10.6 ms · **1,005** out tok/s | KV usage not captured* · preemptions 0 · prefix hits **96.9%**† |
| `bench serve` random 512/128 | rate inf (200 concurrent) | TTFT p50 **7,076 ms** / p99 7,096 ms · ITL p50 11.4 / p99 25.4 ms · **2,987** out tok/s (peak **16,359**) | est. peak KV need ≤ **39%** · preemptions 0 · prefix hits **96.9%**† |

\* See data-quality note B. † See data-quality note A.

### Full benchmark summaries

| Metric | Rate 1 | Rate 8 | Rate inf |
|---|---|---|---|
| Duration (s) | 200.44 | 25.48 | 8.57 |
| Request throughput (req/s) | 1.00 | 7.85 | 23.33 |
| Output tok/s | 127.72 | 1,004.91 | 2,986.55 |
| Peak output tok/s | 698 | 6,003 | 16,359 |
| Total tok/s | 638.61 | 5,024.53 | 14,932.74 |
| Peak concurrent requests | 6 | 64 | 200 |
| TTFT mean / p50 / p99 (ms) | 69.97 / 18.87 / 2,042.55 | 761.96 / 16.98 / 5,552.48 | 6,869.07 / 7,076.17 / 7,096.26 |
| TPOT mean / p50 / p99 (ms) | 3.70 / 3.36 / 4.02 | 6.37 / 3.67 / 50.60 | 13.07 / 11.43 / 63.57 |
| ITL mean / p50 / p99 (ms) | 3.70 / 3.31 / 4.43 | 6.37 / 3.89 / 10.61 | 13.08 / 11.37 / 25.39 |
| Mean E2E latency (s, server histogram) | 0.54 | 1.57 | 8.39 |

### E2E latency distribution per run (server histogram, de-accumulated)

| Bucket | Rate 1 | Rate 8 | Rate inf |
|---|---|---|---|
| ≤ 0.5 s | 194 | 136 | 0 |
| 0.5 – 2.5 s | 2 | 16 | 0 |
| 2.5 – 5 s | 4 | 28 | 0 |
| 5 – 10 s | 0 | 20 | **200** |

### Observations by scenario

**Rate 1: the server is mostly idle.**
- Output throughput (128 tok/s) is exactly 1 req/s × 128 tokens. At low load, throughput equals demand and says nothing about capacity.
- Median ITL (3.3 ms) matches `bench latency` batch=1 (3.4 ms per token): one user on a quiet server gets static-benchmark speed.
- Little's Law: 1 req/s × 0.54 s ≈ 0.5 requests in flight on average.
- A few outliers (4 requests between 2.5 and 5 s) push TTFT p99 to 2 s. That is unexpected on an almost idle server; see open question C.

**Rate 8: keeping up, with a tail.**
- Output (1,005 tok/s) is still about the 1,024 demanded, so the server keeps pace on average.
- Median TTFT stays about 17 ms, but **p99 is 5.5 s** and 48 of 200 requests took more than 2.5 s end to end. A brief stall plus random bursts piled up to **64** concurrent requests.

**Rate inf: the limit.**
- **All 200 requests waited about 7 s for their first token.** p50 and p99 TTFT are only 20 ms apart, so the whole burst was held up together, and every E2E latency landed between 5 and 10 s.
- ITL rose from 3.3 to 11.4 ms. Each decode step now serves about 200 sequences, so each user's next token arrives more slowly.
- In exchange, **peak throughput reached 16,359 tok/s, about 55× the single-user rate.** This is the latency-for-throughput trade of Part 2, now under real traffic.
- At 200 × ~600 tokens, each decode step reads about **1.5 GB of KV cache, more than the weights (0.93 GB)**. At high concurrency, reading the KV dominates memory traffic, which helps explain the ITL increase.

**KV was not the limiter.**
- `vllm:num_preemptions_total` = **0** across all runs.
- Peak KV need at `inf`: 200 × 640 = 128,000 tokens out of a 326,816-token pool, **≤ 39%**.

### Data-quality notes (lessons in measurement)

**A. Prefix-cache contamination between runs.**
`prefix_cache_hits_total` is a cumulative counter:

| After run | Queries (cumulative) | Hits (cumulative) | Hit rate in that run |
|---|---|---|---|
| Rate 1 | 102,400 | 0 | 0% |
| Rate 8 | 204,800 | 99,200 | **96.9%** |
| Rate inf | 307,200 | 198,400 | **96.9%** |

The random dataset uses a fixed default seed, so runs 2 and 3 sent the same 200 prompts as run 1. Their KV blocks were still cached and were reused: 99,200 = 200 prompts × 496 tokens, which is 31 of 32 blocks per prompt, with only the last block recomputed. **Prefill was mostly skipped in the rate 8 and inf runs, so their TTFT is optimistic.**

**B. KV usage gauge not captured.**
- The original grep (`gpu_cache`) matched nothing. In current vLLM the metric is `vllm:kv_cache_usage_perc`.
- `num_requests_running`, `num_requests_waiting` and `kv_cache_usage_perc` are **gauges**. Scraped after a run finishes, they read 0, so the peak has to be sampled live during the run.
- `nvidia-smi` memory is not a substitute, because vLLM preallocates its whole budget at startup and the reading stays flat.

**C. Open question: the 7-second TTFT at `inf`.**
A rough estimate is that prefilling 200 × 512 tokens on a 0.5B model should take about 1–2 s, and close to 0 with 96.9% prefix hits. The observed ~7 s, and the 2 s outliers at rate 1, suggest a **one-time warm-up cost** the first time the engine sees a new, larger batch shape. That is a hypothesis to test, not a conclusion (see §6).

---

**5. Four production alerts**

| Alert | Example rule (PromQL) | Why |
|---|---|---|
| **Queue building** | `vllm:num_requests_waiting > 0` for 2m | Leading indicator: users are waiting to start before TTFT SLOs break |
| **TTFT p95 SLO breach** | `histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[5m]))) > 2` | What users feel first; captured this trace's real failure (7 s) |
| **KV pool near full** | `vllm:kv_cache_usage_perc > 0.9` for 5m | Early warning before the KV limit: next comes preemption and recompute |
| **Preemptions occurring** | `rate(vllm:num_preemptions_total[5m]) > 0` | Proof of KV thrash: wasted compute and latency spikes; the clearest sign of a KV limit |

Also worth dashboarding: ITL p95 (decode health) and prefix-cache hit rate (a sudden drop means prefill cost jumps).

---

## 6. Request timeline
 sent ──► [queue wait] ──► [prefill] ──► tok1 ──► tok2 ──► ... ──► tok128
       └─────────── TTFT ───────────┘   └ ITL ┘
```

- Throughput at low load = demand. Only overload reveals capacity.
- Static batch latency ≠ SLO. Arrivals and queues create the tail.
- Measure the limiter before choosing the knob: KV → more pool or replicas; queue or compute → replicas; weights don't fit → TP; prefill hurting decode → P/D split.


