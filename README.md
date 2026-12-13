# parakeet-tdt-lora

Two small, tested tools for fine-tuning NVIDIA **Parakeet TDT** speech models (e.g. `nvidia/parakeet-tdt-0.6b-v3`):

1. **`tdt_vec.py`** — a vectorised pure-PyTorch **TDT (Token-and-Duration Transducer) loss**. Runs on CPU, CUDA
   and Apple Silicon (MPS). about 60 lines, no custom kernels.
2. **`lora_parakeet.py`** — a minimal **LoRA** for NeMo Parakeet that is **merged back before saving**, so the
   saved model has the original architecture and runs unchanged in any runtime (e.g. C++ ports).

Training data and models are private and not included.

## Why this exists

I was fine-tuning Parakeet TDT 0.6B v3 to understand my own whispered Polish and English for a local Mac
dictation app. The app runs Parakeet through [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp), NVIDIA's C++ (ggml) runtime, not through Python. Two problems got
in the way:

1. **Training was far too slow and expensive.** Parakeet is trained with the TDT (Token-and-Duration Transducer)
   loss: the negative log-likelihood of the transcript, summed over all alignments of audio frames to tokens.
   NeMo has a fast version of this calculation, but in my cloud setup it crashed. The only other option
   was NeMo's slow backup version, written as plain Python loops: it checks every clip, every moment of audio,
   every word piece and every possible jump one by one. One batch of clips took about 42 seconds, and a cheaper
   GPU was just as slow as an expensive one, because the GPU spent most of its time waiting for Python.
   My first training run hit its 3-hour limit before finishing one pass over the data and saved nothing.
   The second ran out of my cloud budget halfway through. About $19 was spent with no model to show for it.
   I also wanted to try small experiments on my MacBook, where NeMo's fast version doesn't run at all.

   → **`tdt_vec.py`** computes the same loss, but does the work for all clips and all word pieces at once
   instead of one by one. It runs anywhere PyTorch runs (NVIDIA GPU, Apple Silicon, CPU). With it, one pass
   over my data took about 1 minute instead of about 45, and a full training run cost $1.15.
2. **NeMo has no LoRA that keeps the model's shape.** With about 12 minutes of my voice, full fine-tuning memorised
   my sentences, so I needed LoRA. NeMo offers adapters, which add new blocks and change the architecture: the
   [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) runtime my app uses can't load that. PEFT doesn't support NeMo models.
   → **`lora_parakeet.py`**: LoRA on existing linear layers, folded into the weights before saving, so the saved
   model is architecturally identical to the original and the app needs no changes.

The same vectorisation idea had already been used elsewhere (see below), but I didn't find a version that
handled every duration set, was tested against NeMo's reference, and worked on Apple Silicon, so I'm sharing
mine with tests and honest benchmarks.

## 1. `tdt_vec`: TDT loss without Python loops over the lattice

![NeMo's slow fallback fills the lattice one cell at a time; tdt_vec fills a whole frame for every clip at once](docs/tdt_race.gif)

*Same loss, same numbers. Left: NeMo's pure-PyTorch fallback, four nested Python loops. Right: `tdt_vec`, one loop over
frames. Toy size (3 clips, 10 frames, 4 tokens): 750 Python steps vs 40. Interactive version:
[`docs/tdt_explainer.html`](docs/tdt_explainer.html) (download and open in a browser).*

### The idea in plain terms

**1. What the loss does.** It is a score that tells the model how wrong it was. It is computed in a table:
columns are pieces of audio, rows are pieces of words. Each box is computed from boxes to its left and below.
The answer is in the top-right box.

<img src="docs/step1_table.svg" alt="A table: each box is computed from boxes to its left and below; the answer is top-right" width="420">

**2. Why the old version is slow.** It fills the boxes one by one. Each box is sent to the GPU separately, and
sending takes longer than computing. A real batch has about 90,000 boxes.

<img src="docs/step2_old.svg" alt="The old version fills one box at a time" width="420">

**3. The trick.** Almost every box needs only finished columns on its left. So `tdt_vec` fills a whole column at
once.

<img src="docs/step3_new.svg" alt="tdt_vec fills a whole column at once" width="420">

**4. The catch.** Sometimes a box also needs the box below it. That is the same pattern as a running total
(1, 1+2, 1+2+3, ...), and PyTorch computes a running total for a whole column in one call.

<img src="docs/step4_running_total.svg" alt="A box that needs the box below it is a running total" width="420">

**5. Result.** About 375 steps instead of about 90,000, with exactly the same answer.

### Usage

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
| Full Parakeet training step, MPS, 2 clips of about 14 s | **2.77 s** | — | 4.92 s (1.78×) |

- In our training run on an H100, switching from NeMo's `tdt_pytorch` to `tdt_vec` took an epoch from
  **about 45 min to about 1 min**.
- **On NVIDIA GPUs, NeMo's numba kernel is faster still** (about 18 ms per batch on an L4, when it runs). `tdt_vec` is
  for where that doesn't run: CPU, Apple Silicon, or a broken CUDA setup.
- In a full training step the loss is only part of the time, so gains over HF's vectorised loss are 1.1–1.8×.
- **Precision:** in float32, HF's anti-diagonal version is more precise (relative gradient error about 2e-6 vs about 2e-4
  for `tdt_vec`, vs a float64 reference). Computing the duration-0 recurrence row in float64 closes the gap
  (`bench/float32_precision.txt`).
- **Not a new idea:** the same time-loop + closed-form trick appears in
  [audioforge](https://github.com/maxmelichov/audioforge/blob/main/audioforge/losses/transducer.py) and
  [voiceio](https://github.com/Hugo0/voiceio/blob/main/voiceio/learn/parakeet.py). Differences we
  measured: both require duration 1 in the set (fail on e.g. `[0,2,3]`); HF's version gave NaN gradients for
  duration sets without 0 or 1 in our tests (see also
  [transformers#51468](https://github.com/huggingface/transformers/issues/51468)).

## 2. LoRA for Parakeet, merged before saving

### The idea in plain terms

**1. The problem.** A model is mostly big tables of numbers. Parakeet has about 600 million of them. If you
change all of them using only a few minutes of one person's voice, the model just memorises those sentences.

**2. LoRA.** Keep the big tables frozen. Next to each one, learn a small correction made from two thin tables,
B and A. Multiplied together, they give a correction the size of the big table. Only about 11 million numbers
learn.

<img src="docs/lora1_idea.svg" alt="W stays frozen; two thin tables B and A learn a small correction" width="560">

**3. Why not NeMo's own adapters.** Adapters add new blocks between the layers, so the model changes shape.
My app runs Parakeet with NeMo-Speech.cpp, which only knows the original shape, so it can't load such a model.
LoRA only sits beside layers that already exist.

<img src="docs/lora2_adapter_vs_lora.svg" alt="An adapter inserts a new block; LoRA adds a correction beside existing layers" width="480">

**4. Merge before saving.** After training, add the correction into the big table once: W + B×A. The saved
model has exactly the same shape and size as the original, so the app runs it unchanged, at the same speed.

<img src="docs/lora3_merge.svg" alt="W plus B times A gives W prime, the same size as W" width="440">

### Usage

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

Lessons from use:
- Freeze BatchNorm: with small batches, its running statistics get wrecked.
- Leave the prediction network (the small decoder) frozen: with a small dataset it memorises sentences.
- LoRA matched or beat fine-tuning the whole encoder on held-out data.

Details: LoRA is applied to the encoder's attention and feed-forward layers (`linear_q/k/v/out`, `linear1/2`;
192 layers in the 0.6B model, rank 16), and optionally to the joint network.
`tests/test_lora.py` checks that the model is unchanged at start and that merge/unmerge are exact.

## License

Apache 2.0. `tests/reference/` contains copies of NVIDIA NeMo's and Hugging Face transformers' TDT loss code
(both Apache 2.0), used only as test references.
