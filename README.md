# llama-efficient-inference

Why naive INT4 weight quantization makes Llama 3.2-1B decode **slower** than FP16, and what it takes to make it faster. PyTorch + Triton, measured on an A100-40GB.

## Results at a glance

All numbers: input 256 tokens, output 32 tokens, greedy, median of 10 runs after 3 warmups, timed with CUDA events (`bench.py`).

| | Decode, eager, bs=1 (ms/step) | Decode, CUDA Graph, bs=1 / 8 / 16 (ms/step) | Static GPU memory (MB) |
|---|---:|---:|---:|
| FP16 | 15.15 | 3.745 / 6.089 / 8.134 | 2869 |
| INT4 v1: dequantize the whole layer, then `F.linear` | 40.28 | – | 1137 |
| INT4 v2: PyTorch rewrite of the dequant | 29.78 | 26.374 / 28.502 / 30.549 | 1137 |
| INT4 v3: `torch.compile`-fused dequant | 32.67 | 7.641 / 9.801 / 11.949 | 1137 |
| INT4 v4: Triton kernel, dequant fused into the GEMV | 26.21 | 3.310 / 6.053 / 8.677 | 1137 |
| INT4 v4, per-shape tuned kernel config | – | **2.924** (bs=1) | 1137 |

What the measurements show:

1. **INT4 saves memory but starts out 2.7x slower.** Group-wise asymmetric INT4 (group size 128, two weights per byte) cuts static memory by 60%, but batch-1 decode goes from 15.15 to 40.28 ms/step.
2. **The cause is memory traffic, not arithmetic.** Dequantizing to FP16 before each matmul moves about 34 bytes per weight through GPU memory, against 2 bytes for FP16. Nsight Compute counters agree with the estimate (34.3 B measured).
3. **Fusing the dequant into the GEMV removes the traffic.** DRAM bytes per weight: v1 34.3, v2 18.6, v3 4.8, v4 0.57.
4. **Decode is launch-bound, so the kernel only pays off under CUDA Graph.** In eager mode every INT4 version is still slower than FP16. With CUDA Graph, FP16 drops to 3.75 ms/step and v4 to 3.31 ms/step; with a per-shape tuned config v4 reaches 2.92 ms/step, 22% faster than FP16 at batch 1.

## Limits

- **Batch size.** v4 matches FP16 at bs=8 and is slower at bs=16 (8.68 vs 8.13 ms/step).
- **Prefill.** v4 only covers decode; prefill falls back to v3 and takes 38.3 ms against 18.1 ms for FP16. At 256 in / 32 out, end to end is 140.9 ms for v4 against 134.3 ms for FP16 (default kernel config). Break-even is about 47 output tokens, or about 25 with the tuned config.
- **Gap to vLLM.** vLLM 0.16 with GPTQ weights and the Marlin kernel decodes at 1.885 ms/step on the same GPU, against 2.924 ms/step here.
- **Counters.** The A100 container had no performance-counter permission, so the Nsight Compute byte counts were taken on an RTX 5070 Laptop.

## Accuracy

Seven zero-shot lm-eval tasks, compared per question with a 95% paired bootstrap.

| | 7-task average | Change vs FP16 | BoolQ change |
|---|---:|---:|---:|
| FP16 (this repo's model code) | 60.83 | – | – |
| INT4, round-to-nearest, g128 | 54.97 | -5.86 | -15.72 |
| INT4, GPTQ weights, same format and kernel | 58.15 | -2.68 | -6.70 |

GPTQ weights are converted into this repo's packed format (`convert_ct.py`) and run on the same v4 kernel at the same speed (3.319 vs 3.313 ms/step).

## Reproduce

```bash
pip install -r requirements.txt

# Weights (requires access to meta-llama/Llama-3.2-1B on Hugging Face)
huggingface-cli download meta-llama/Llama-3.2-1B --include "original/*" --local-dir ./hf
mkdir -p ckpt && mv hf/original/* ckpt/

python check_impl.py                                          # correctness checks
python bench.py --mode fp16 --bs 1 8 16 --cuda-graph          # FP16 baseline
python bench.py --mode int4 --impl v4 --bs 1 8 16 --cuda-graph  # Triton kernel
python int4_gemv_bench.py --e2e --cuda-graph                  # per-shape kernel config sweep
python dequant_traffic.py --impl v4 --ncu                     # bytes per weight (run under Nsight Compute)
python eval_tasks.py --name r2_int4_g128 --group-size 128     # lm-eval, INT4
python eval_tasks.py --compare r1_fp16 r2_int4_g128           # paired bootstrap
```

Paths default to `./ckpt` and `./data`; override with `LLAMA_CKPT_DIR` and `DATA_DIR` (see `llama/config.py`). Some scripts default to paths on the machine the experiments ran on; pass `--hf-path` and similar flags to change them.

## Layout

| Path | What it is |
|---|---|
| `llama/quantize.py` | INT4 quantization, packing, and dequant versions v1 to v3 |
| `llama/int4_gemv.py` | v4: Triton kernel that dequantizes in registers and accumulates the GEMV |
| `bench.py` | Prefill / decode / memory benchmark, with CUDA Graph and Nsight Systems support |
| `int4_gemv_bench.py`, `dequant_traffic.py` | Per-layer kernel sweep and memory-traffic measurement |
| `eval_tasks.py`, `eval_ppl.py` | lm-eval adapter with paired comparison; perplexity |
| `convert_ct.py`, `quant_llmc.py`, `awq.py` | GPTQ / AWQ weights and conversion to this repo's INT4 format |
| `vllm_bench.py` | vLLM reference numbers |
| `EXPERIMENTS.md` | Full experiment log, in Chinese: every run, with commands, raw tables and logs |
| `results/` | CSVs and logs behind every number above |
| `llama/moe.py`, `train_moe.py`, `eval_moe.py` | A separate course exercise on mixture-of-experts FFNs; not part of the main line |

Model code is based on Meta's [Llama 3 reference implementation](https://github.com/meta-llama/llama3).
