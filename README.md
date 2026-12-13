# parakeet-tdt-lora

Small, tested tools for fine-tuning NVIDIA **Parakeet TDT** speech models (e.g. `nvidia/parakeet-tdt-0.6b-v3`):

1. **`tdt_vec.py`** — a vectorised pure-PyTorch **TDT (Token-and-Duration Transducer) loss**. Runs on CPU, CUDA
   and Apple Silicon (MPS). ~60 lines, no custom kernels.
2. **`NUMBA_FIX.md`** — why NeMo's own fast (numba) TDT loss can segfault in the cloud, and a working install.
3. **`lora_parakeet.py`** — a minimal **LoRA** for NeMo Parakeet that is **merged back before saving**, so the
   saved model has the original architecture and runs unchanged in any runtime (e.g. C++ ports).

Training data and models are private and not included.

## Why this exists

I was fine-tuning Parakeet TDT 0.6B v3 to understand my own whispered Polish and English for a local Mac
dictation app. The app runs Parakeet through a C++ port (NeMo-Speech.cpp), not through Python. Three problems got
in the way:

1. **NeMo's fast loss crashed.** On a rented cloud GPU, NeMo's default TDT loss (numba CUDA kernels) died with a
   segfault and no traceback. The cause turned out to be two CUDA runtimes in one environment → `NUMBA_FIX.md`.
2. **The fallback was unusably slow and expensive.** Until I found that cause, the only working option was
   NeMo's pure-PyTorch TDT loss (`tdt_pytorch`): four nested Python loops over clip × frame × token × duration,
   ~1.3 million tiny GPU ops per batch, ~42 s per batch. A cheaper GPU was exactly as slow as an H100: the GPU
   was waiting for Python. One run hit its 3-hour limit inside the first epoch and saved nothing; the next hit
   my cloud spending limit after half an epoch (~$19 for no model). I also wanted to train small experiments
   on my MacBook, where numba CUDA kernels don't exist at all.
   → **`tdt_vec.py`**: a vectorised loss that runs anywhere PyTorch runs. The next full training run took
   ~1 min per epoch and cost $1.15.
3. **NeMo has no LoRA that keeps the model's shape.** With ~12 minutes of my voice, full fine-tuning memorised
   my sentences, so I needed LoRA. NeMo offers adapters, which add new blocks and change the architecture: the
   C++ runtime can't load that. PEFT doesn't support NeMo models.
   → **`lora_parakeet.py`**: LoRA on existing linear layers, folded into the weights before saving, so the saved
   model is architecturally identical to the original and the app needs no changes.

The same vectorisation idea had already been used elsewhere (see below), but I didn't find a version that
handled every duration set, was tested against NeMo's reference, and worked on Apple Silicon, so I'm sharing
mine with tests and honest benchmarks.

## 1. `tdt_vec`: TDT loss without Python loops over the lattice

The TDT loss sums the probability of all paths through a T×U lattice where each step emits a token or blank
**and jumps 0..max frames ahead**. NeMo's pure-PyTorch fallback (`TDTLossPytorch`) loops over
batch × frame × token × duration in Python: correct, but ~1.3 million tiny GPU ops per batch.

`tdt_vec` loops **over frames only** and computes all utterances and label positions at once. The awkward part is
duration-0 arcs (several tokens in the same frame): a linear recurrence along U in the log semiring. It is solved
in closed form:

```
alpha_t = W + logcumsumexp(c_t - W),   W = cumsum(same-frame label arc weights)
```

where `c_t` collects all arcs arriving from earlier frames. Gradients come from autograd.

```python
from tdt_vec import tdt_vec
# acts:  (B, T, U+1, V)  label log-probs (log_softmax applied, sigma subtracted)
# dacts: (B, T, U+1, D)  duration log-probs (log_softmax applied)
loglik = tdt_vec(acts, dacts, labels, act_lens, label_lens, blank, durations=[0, 1, 2, 3, 4])
loss = -loglik.mean()
```

**Tests** (`python tests/test_tdt_vec.py`, all pass):
- same values and gradients as NeMo's reference loop for 9 duration sets, including unusual ones
  (`[0,2,3]`, `[1,2]`, `[0,2,4]`, `[2,4]`, `[1]`) and cases where the end of the lattice is unreachable;
- no NaN/inf gradients; `torch.autograd.gradcheck` in float64;
- MPS matches CPU;
- matches Hugging Face transformers' `tdt_loss` for Parakeet's durations.

**Speed — honest numbers** (`bench/`):

| Setting | tdt_vec | NeMo `tdt_pytorch` | HF transformers `tdt_loss` |
|---|---|---|---|
| Loss fwd+bwd, CPU, B8 T400 U80 | **1.75 s** | — | 4.30 s |
| Loss fwd+bwd, MPS, B8 T400 U80 | **1.38 s** | — | 4.78 s |
| Loss only, 4 real clips, CPU (fwd / bwd) | **0.13 / 0.15 s** | 1.54 / 8.50 s | — |
| Full Parakeet training step, CPU, 2 short clips | 4.02 s | — | 4.30 s (1.07×) |
| Full Parakeet training step, MPS, 2 × ~14 s clips | **2.77 s** | — | 4.92 s (1.78×) |

- In our training run on an H100, switching from NeMo's `tdt_pytorch` to `tdt_vec` took an epoch from
  **~45 min to ~1 min**.
- **On NVIDIA GPUs, NeMo's numba kernel is faster still** (~18 ms/batch, see `NUMBA_FIX.md`). `tdt_vec` is
  for where that doesn't run: CPU, Apple Silicon, or a broken CUDA setup.
- In a full training step the loss is only part of the time, so gains over HF's vectorised loss are 1.1–1.8×.
- **Precision:** in float32, HF's anti-diagonal version is more precise (relative gradient error ~2e-6 vs ~2e-4
  for `tdt_vec`, vs a float64 reference). Computing the duration-0 recurrence row in float64 closes the gap
  (`bench/float32_precision.txt`).
- **Not a new idea:** the same time-loop + closed-form trick appears in
  [audioforge](https://github.com/maxmelichov/audioforge/blob/main/audioforge/losses/transducer.py) and
  [voiceio](https://github.com/Hugo0/voiceio/blob/main/voiceio/learn/parakeet.py). Differences we
  measured: both require duration 1 in the set (fail on e.g. `[0,2,3]`); HF's version gave NaN gradients for
  duration sets without 0 or 1 in our tests (see also
  [transformers#51468](https://github.com/huggingface/transformers/issues/51468)).

## 2. NeMo's numba TDT loss segfault

See [`NUMBA_FIX.md`](NUMBA_FIX.md): two CUDA runtimes in one environment (numba 0.61's bundled CUDA 12.4 next to
a PyTorch built for CUDA 13). Fix: `pip install "numba-cuda[cu12]" "cuda-bindings>=12.9.8,<13"`, no numba pin.

## 3. LoRA for Parakeet, merged before saving

NeMo has adapters (extra blocks), not LoRA; PEFT doesn't support NeMo models. `lora_parakeet.py` wraps the
encoder's attention and feed-forward linears (`linear_q/k/v/out`, `linear1/2`; 192 layers in the 0.6B model,
11M trainable weights at rank 16), optionally the joint network, and folds `B·A` into `W` before saving.

```python
from lora_parakeet import add_lora, lora_parameters, set_train_mode, merge, tdt_training_loss
from tdt_vec import tdt_vec
loras = add_lora(model, encoder_rank=16, joint_rank=8)
opt = torch.optim.AdamW(lora_parameters(loras), lr=1e-3, weight_decay=1e-3)
set_train_mode(model)                       # BatchNorm frozen, decoder/joint in eval
loss = tdt_training_loss(model, signal, signal_len, transcript, transcript_len, tdt_vec)
...
merge(loras); model.save_to("merged.nemo")  # original architecture, original speed
```

Lessons from use: freeze BatchNorm (small batches wreck its statistics); leave the prediction network frozen
(it memorises a small dataset); LoRA matched or beat fine-tuning the whole encoder on held-out data.
`tests/test_lora.py` checks that the model is unchanged at start and that merge/unmerge are exact.

## License

Apache 2.0. `tests/reference/` contains copies of NVIDIA NeMo's and Hugging Face transformers' TDT loss code
(both Apache 2.0), used only as test references.
