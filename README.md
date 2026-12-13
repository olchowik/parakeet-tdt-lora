# parakeet-tdt-lora

Two small, tested tools for fine-tuning NVIDIA **Parakeet TDT** speech-to-text models (e.g.
[`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)), which are built and trained with
NVIDIA's [NeMo](https://github.com/NVIDIA/NeMo) toolkit:

1. **`tdt_vec.py`** — a vectorised pure-PyTorch **TDT (Token-and-Duration Transducer) loss**. Runs on CPU, CUDA
   and Apple Silicon GPUs (MPS, PyTorch's Mac GPU backend). About 60 lines, no custom GPU code.
2. **`lora_parakeet.py`** — a minimal **LoRA** (a cheap way to fine-tune a big model by learning a small correction; see section 2) for NeMo Parakeet that is **merged back before saving**, so the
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
   [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) runtime my app uses can't load that. [PEFT](https://github.com/huggingface/peft), Hugging Face's popular LoRA library, doesn't support NeMo models.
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

### Is it correct?

Yes. Run `python tests/test_tdt_vec.py`; all checks pass.

| We checked that `tdt_vec`... | Result |
|---|---|
| gives the same numbers as NeMo's original code | 🟢 same, for 9 different settings |
| gives the same numbers as Hugging Face's version | 🟢 same |
| never produces NaN (broken numbers) | 🟢 never |
| gives the same result on a Mac GPU and on a CPU | 🟢 same |

### Is it fast?

| Compared with | How much faster `tdt_vec` is |
|---|---|
| NeMo's slow backup version | 🟢 **about 36× faster** (10 s → 0.28 s on 4 real clips) |
| In my real training run (cloud GPU) | 🟢 one pass over the data: **about 45 min → about 1 min** |
| Hugging Face's version, loss only | 🟢 2.5× faster on CPU, 3.5× on a Mac GPU |
| Hugging Face's version, whole training step | 🟡 1.1–1.8× faster (the loss is only part of the work) |
| NeMo's fast version (NVIDIA GPUs only) | 🔴 **slower**: if that one runs for you, use it |

### Good to know

- **Precision:** with normal 32-bit numbers, Hugging Face's version is a bit more precise. In our training
  the difference made no visible change.
- **Not a new idea:** the same trick is also used in
  [audioforge](https://github.com/maxmelichov/audioforge/blob/main/audioforge/losses/transducer.py) and
  [voiceio](https://github.com/Hugo0/voiceio/blob/main/voiceio/learn/parakeet.py). In our tests they don't
  support every skip setting, and Hugging Face's version gave NaN for some unusual ones (see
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

### Where LoRA goes in Parakeet

<img src="docs/parakeet_architecture.svg" alt="Parakeet TDT: encoder with 24 FastConformer layers, prediction network, joint network; LoRA layers in red, frozen parts in blue" width="560">

Click a part to read what it does:

<details><summary><b>Audio → Mel spectrogram · unchanged</b></summary>

<img src="docs/arch_mel.svg" alt="A spectrogram: voice shows stripes low down, s a bright patch high up, a whisper only breath noise" width="620">

The model doesn't work on raw sound. It first turns the sound into a picture:

- **across:** time, one column every 10 ms;
- **up:** pitch, in 128 bands, with more detail for low pitches (like human hearing);
- **brightness:** how loud that pitch is at that moment.

Example: an "s" shows up as a bright patch high up; a vowel like "a" shows up as stripes lower down. A whisper has almost no stripes, because there is no voice in it, only breath. That is one reason whispers are hard.

</details>
<details><summary><b>Subsampling ×8 · unchanged</b></summary>

<img src="docs/arch_subsampling.svg" alt="16 spectrogram columns are mixed by conv layers into two 80 ms frames" width="640">

Squeezes 8 columns of the picture into one, so one frame = 80 ms instead of 10 ms. It is not a simple join: a few small learned convolution layers mix the 8 columns into 1024 numbers. After this step the rows no longer mean pitch; they are features the model learned.

Example: 1 second of speech = 100 columns → about 13 frames. Fewer frames means the 24 layers above have much less work.

</details>
<details><summary><b>Feed-forward ½, twice in each layer · trained with LoRA</b></summary>

<img src="docs/arch_feedforward.svg" alt="One frame of 1024 numbers spread to 4096 and squeezed back to 1024" width="480">

Looks at **one frame at a time** and transforms it, without looking at its neighbours. Two big layers: the frame (1024 numbers) is spread out to 4096 numbers and squeezed back to 1024.

Think of it as: "these sound features" → "this sounds a bit like an a, or an o". Each of the 24 layers has two of these, one at the start and one at the end, each added at half strength (hence ½).

LoRA on: `linear1`, `linear2`.

</details>
<details><summary><b>Self-attention · trained with LoRA</b></summary>

<img src="docs/arch_attention.svg" alt="One frame looks at every other frame, more strongly at nearby ones" width="480">

Lets **every frame look at every other frame** and decide which ones matter for it.

Example: to tell "kota" from "kosa", the frame at the middle sound can look at the frames around it and at the rest of the word. The 8 "heads" are 8 such looks done at the same time, each free to focus on something different. The model knows how far apart two frames are, not their absolute position.

LoRA on: `linear_q`, `linear_k`, `linear_v`, `linear_out` (the parts that decide who looks at whom and what gets passed on).

</details>
<details><summary><b>Convolution · its BatchNorm frozen</b></summary>

<img src="docs/arch_conv.svg" alt="Convolution looks at 9 neighbouring frames" width="480">

Looks only at **close neighbours**: 9 frames, about 0.7 s around each frame. Good for short local patterns, like where a syllable starts and ends.

It contains a BatchNorm: it remembers the average and spread of the numbers it saw during NVIDIA's training (thousands of hours of speech) and uses them to rescale. I kept it frozen: in my training each batch had only 4–8 quiet whispers, and updating those averages from so little data would break the model.

</details>
<details><summary><b>Prediction network · frozen</b></summary>

<img src="docs/arch_prediction.svg" alt="After ala ma the prediction network expects kota most" width="560">

A tiny language model: it remembers **what has been written so far** and suggests what may come next. It never hears the audio.

Example: after "ala ma", it expects "kota" more than "kosa".

I kept it frozen: with only a few hundred training sentences, it would simply learn those sentences by heart.

</details>
<details><summary><b>Joint network · trained with LoRA</b></summary>

<img src="docs/arch_joint.svg" alt="Joint network combines what it hears and what was written; kota wins" width="600">

Puts the two sides together: **"what I hear now"** (one encoder frame) + **"what I have written"** (the prediction network). From that it scores every possible next word piece and every possible jump.

Example: it hears something like "ko…" and has already written "ala ma", so "kota" gets the highest score.

A small LoRA here (rank 8) helped my best version a little.

</details>
<details><summary><b>Next token + how far to jump</b></summary>

<img src="docs/arch_token_jump.svg" alt="Write ala move 3, write ma move 2, write kota move 4, blank move 4" width="560">

At every step the model makes two choices:

- **What to write:** one word piece, for example "ala", or nothing (called "blank"). There are 8192 word pieces to choose from.
- **How far to move forward in the audio:** 0 to 4 frames (one frame = 80 ms). Moving 0 means "stay here and write another piece".

Example for "ala ma kota": write "ala" and move 3 frames, write "ma" and move 2, write "kota" and move 4, then on silence write nothing and move 4.

Older models of this kind could only move 1 frame at a time. Moving several frames at once is what TDT (Token-and-Duration Transducer) adds, and it makes the model fast. During training nobody knows the right moves, so the loss adds up every possible way of moving through the audio: that is the table from section 1.

</details>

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
