"""Minimal LoRA for NVIDIA NeMo Parakeet TDT models, merged back before saving.

NeMo ships adapters (extra blocks between layers), not LoRA. Adapters change the model's architecture, so
runtimes that load the original layer layout (e.g. C++ ports) can't run the result. This LoRA wraps existing
nn.Linear layers and is folded into their weights before saving: the saved .nemo has exactly the original
architecture, size and speed.

Usage (sketch):
    model = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v3")
    loras = add_lora(model, encoder_rank=16, joint_rank=8)   # freezes everything else
    params = lora_parameters(loras)
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-3)
    ... train with set_train_mode(model) ...
    merge(loras); model.save_to("parakeet-lora-merged.nemo")

Notes from use (fine-tuning on about 12 min of one speaker's whispered speech + a few hours of extra data):
  * Freeze BatchNorm (set_train_mode does it): with 4-8 clips per batch, updating its running statistics
    wrecks the model.
  * The prediction network ("decoder") is left frozen: with a few hundred sentences it memorises them.
  * LoRA (11M trainable weights) matched or beat fine-tuning the whole 609M-weight encoder on held-out data.
  * Encoder + joint LoRA was about 1 word better than encoder-only on a 139-word test: treat it as a tie.
"""
import torch

ENCODER_TARGETS = ("linear_q", "linear_k", "linear_v", "linear_out", "linear1", "linear2")


class LoRALinear(torch.nn.Module):
    """y = W x + scale * B A x. W is frozen; B starts at zero, so training starts from the original model."""

    def __init__(self, base: torch.nn.Linear, r: int, scale: float = 2.0, dropout: float = 0.05):
        super().__init__()
        self.base, self.scale = base, scale          # scale = alpha / r; alpha = 2r here
        dev = base.weight.device
        self.A = torch.nn.Parameter(torch.empty(r, base.in_features, device=dev))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=dev))
        torch.nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.A.t().to(x.dtype) @ self.B.t().to(x.dtype)) * self.scale

    def delta(self):
        return (self.B @ self.A).float() * self.scale


def _wrap(root, pick, r, out):
    for _, parent in list(root.named_modules()):
        for attr, child in list(parent.named_children()):
            if pick(attr) and isinstance(child, torch.nn.Linear):
                w = LoRALinear(child, r)
                setattr(parent, attr, w)
                out.append((parent, attr, w))


def add_lora(model, encoder_rank=16, joint_rank=0, encoder_targets=ENCODER_TARGETS):
    """Freeze the model and wrap encoder attention/feed-forward linears (and optionally all joint linears)."""
    for p in model.parameters():
        p.requires_grad = False
    loras = []
    _wrap(model.encoder, lambda a: a in encoder_targets, encoder_rank, loras)
    if joint_rank:
        _wrap(model.joint, lambda a: True, joint_rank, loras)
    return loras


def lora_parameters(loras):
    return [p for _, _, w in loras for p in (w.A, w.B)]


def set_train_mode(model):
    """Train mode for the encoder, but keep decoder/joint in eval (no dropout) and BatchNorm frozen."""
    model.train()
    model.decoder.eval()
    model.joint.eval()
    for m in model.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            m.eval()


@torch.no_grad()
def merge(loras):
    """Fold B A into W and put the original nn.Linear back (call before model.save_to / evaluation)."""
    for parent, attr, w in loras:
        w.base.weight += w.delta().to(w.base.weight.dtype)
        setattr(parent, attr, w.base)


@torch.no_grad()
def unmerge(loras):
    """Undo merge() to continue training."""
    for parent, attr, w in loras:
        w.base.weight -= w.delta().to(w.base.weight.dtype)
        setattr(parent, attr, w)


def tdt_training_loss(model, signal, signal_len, transcript, transcript_len, tdt_fn, durations=(0, 1, 2, 3, 4),
                      sigma=0.02):
    """One TDT training loss with any loss function `tdt_fn` (e.g. tdt_vec), bypassing NeMo's fused joint+loss.

    Only the label and blank columns of the vocabulary are used by the loss, so we keep just those: same maths,
    much less memory.
    """
    blank = model.decoder.blank_idx              # 8192 for parakeet-tdt-0.6b-v3
    feats, flen = model.preprocessor(input_signal=signal, length=signal_len)
    enc, enc_len = model.forward(processed_signal=feats, processed_signal_length=flen)
    dec, _, _ = model.decoder(targets=transcript, target_length=transcript_len)
    acts = model.joint.joint(enc.float().transpose(1, 2), dec.float().transpose(1, 2))   # (B,T,U+1,V+1+D)
    lse = torch.logsumexp(acts[..., :blank + 1], -1, keepdim=True)
    dacts = torch.log_softmax(acts[..., blank + 1:], -1)
    ids = torch.unique(transcript)
    keep = torch.cat([ids[ids != blank], torch.tensor([blank], device=ids.device)])
    remap = torch.zeros(blank + 1, dtype=torch.long, device=ids.device)
    remap[keep] = torch.arange(len(keep), device=ids.device)
    small = acts[..., keep] - lse - sigma
    lp = tdt_fn(small, dacts, remap[transcript], enc_len, transcript_len, len(keep) - 1, list(durations))
    return -lp.mean()
