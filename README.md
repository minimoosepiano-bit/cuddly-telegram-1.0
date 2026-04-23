# tinychat

A ~1.5M parameter decoder-only transformer chatbot built from scratch in
[MLX](https://github.com/ml-explore/mlx), trained on TinyStories. Ships with
KV-cache generation, `mx.compile` hot paths, int4/int8 post-training
quantization, and bf16 training with RoPE + SwiGLU + RMSNorm.

Targets Apple Silicon (MLX requirement). CPU backend works for unit tests.

## Install

```bash
pip install -e .
# or: pip install -r requirements.txt
```

## Quickstart

```bash
# 1. Download a small TinyStories shard (~20 MB).
python -m scripts.download_tinystories

# 2. Train the 1.5M-param model (~10-20 min on an M-series chip).
python -m tinychat.train --steps 3000 --batch 32

# 3. Chat with it.
python -m tinychat.chat

# 4. Quantize to int4 and chat with the smaller model.
python -m tinychat.quantize --bits 4
python -m tinychat.chat --quantized weights/model-int4.safetensors

# 5. Compare optimizations.
python -m tinychat.benchmark
```

## Model

| setting     | value |
|-------------|-------|
| vocab       | 128 (char-level ASCII) |
| d_model     | 192   |
| n_heads     | 6     |
| n_layers    | 4     |
| mlp_hidden  | 512 (SwiGLU) |
| context     | 256   |
| params      | ~1.5M |
| dtype       | bfloat16 |

## Optimizations

| technique            | where                    |
|----------------------|--------------------------|
| KV cache             | `tinychat/kv_cache.py`   |
| `mx.compile`         | `train.py`, `generate.py`|
| Int4/Int8 quantize   | `tinychat/quantize.py`   |
| bf16 + RoPE + SwiGLU + RMSNorm | `tinychat/model.py` |

Expect `int4 + kv-cache + compile` to be several times faster than the fp
baseline with no cache, and about half the memory footprint.

## Layout

```
tinychat/      model + training + generation + quantize + bench
scripts/       tinystories downloader
tests/         pytest-based unit tests (run on CPU backend)
```

## Tests

```bash
pytest -q
```
