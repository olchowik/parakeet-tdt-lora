"""Fast pure-PyTorch TDT (Token-and-Duration Transducer) loss: log P(labels | acts).

Loop over time frames only; batch and label positions are vectorised. Label arcs with duration 0
(several tokens in one frame) form a linear recurrence along U in the log semiring, solved in closed
form: alpha = W + logcumsumexp(c - W), W = cumsum(arc weights). Gradients come from autograd.
Works on CPU, CUDA and Apple MPS. Matches NeMo's TDTLossPytorch (see test_tdt_vec.py).

acts:   (B, T, U+1, V)  label log-probs (log_softmax already applied, sigma already subtracted)
dacts:  (B, T, U+1, D)  duration log-probs (log_softmax applied)
labels: (B, >=U) int, act_lens (B,), label_lens (B,), durations: list of ints (any set, e.g. [0,2,3])
Returns per-utterance log-likelihood (B,). Loss = -result.
"""
import torch

NEG = -1e4   # finite "minus infinity": keeps gradients free of NaN


def tdt_vec(acts, dacts, labels, act_lens, label_lens, blank, durations):
    B, T, U, _ = acts.shape
    durations = list(durations)
    lab = torch.nn.functional.pad(labels[:, :U - 1].long(), (0, 1))                         # (B,U)
    lp_blank = acts[..., blank]                                                             # (B,T,U)
    lp_label = acts.gather(3, lab[:, None, :, None].expand(B, T, U, 1)).squeeze(3)          # (B,T,U)
    neg = acts.new_full((B, U), NEG)
    alphas = []
    for t in range(T):
        if t == 0:
            c = torch.cat([acts.new_zeros(B, 1), neg[:, 1:]], 1)                           # start at (0,0)
        else:
            terms = []
            for n, l in enumerate(durations):
                if l == 0 or t - l < 0:
                    continue
                a = alphas[t - l]
                terms.append(a + lp_blank[:, t - l] + dacts[:, t - l, :, n])                # blank: stay at u
                nb = a + lp_label[:, t - l] + dacts[:, t - l, :, n]                         # label: u-1 -> u
                terms.append(torch.cat([neg[:, :1], nb[:, :-1]], 1))
            # no arc can reach frame t (e.g. durations without 1 and t < min duration): unreachable
            c = torch.logsumexp(torch.stack(terms), 0) if terms else neg
        if 0 in durations:                                                                  # same-frame label arcs
            n0 = durations.index(0)
            w = lp_label[:, t] + dacts[:, t, :, n0]                                         # (t,u) -> (t,u+1)
            W = torch.cat([acts.new_zeros(B, 1), torch.cumsum(w[:, :-1], 1)], 1)
            c = W + torch.logcumsumexp(c - W, 1)
        alphas.append(c)
    la = torch.stack(alphas, 1)                                                             # (B,T,U)
    bi = torch.arange(B, device=acts.device)
    outs = []
    for n, l in enumerate(durations):
        if l == 0:
            continue
        t = act_lens - l
        tc = t.clamp(min=0)
        v = la[bi, tc, label_lens] + lp_blank[bi, tc, label_lens] + dacts[bi, tc, label_lens, n]
        outs.append(torch.where(t >= 0, v, torch.full_like(v, NEG)))
    if not outs:
        raise ValueError("durations must contain at least one value > 0")
    return torch.logsumexp(torch.stack(outs), 0)
