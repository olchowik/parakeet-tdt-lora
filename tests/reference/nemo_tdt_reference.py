"""Reference TDT forward pass from NVIDIA NeMo (TDTLossPytorch.compute_forward_prob), used only by the tests.
Copied from NeMo 3.0 (Apache License 2.0, Copyright NVIDIA CORPORATION), verbatim except .cuda() removed.
https://github.com/NVIDIA/NeMo
"""
import torch

class TDTRef:
    """NeMo 3.0 TDTLossPytorch.compute_forward_prob, verbatim except .cuda() removed."""
    def __init__(s, blank, durations): s.blank, s.durations = blank, durations
    def lse(s, a, b): return torch.logsumexp(torch.stack([a, b]), dim=0)
    def __call__(s, acts, dacts, labels, act_lens, label_lens):
        B, T, U, _ = acts.shape
        la = torch.zeros(B, T, U)
        for b in range(B):
            for t in range(T):
                for u in range(U):
                    if u == 0:
                        if t == 0: la[b, t, u] = 0.0
                        else:
                            la[b, t, u] = -1000.0
                            for n, l in enumerate(s.durations):
                                if t - l >= 0 and l > 0:
                                    tmp = la[b, t-l, u] + acts[b, t-l, u, s.blank] + dacts[b, t-l, u, n]
                                    la[b, t, u] = s.lse(tmp, 1.0 * la[b, t, u])
                    else:
                        la[b, t, u] = -1000.0
                        for n, l in enumerate(s.durations):
                            if t - l >= 0:
                                if l > 0:
                                    tmp = la[b, t-l, u] + acts[b, t-l, u, s.blank] + dacts[b, t-l, u, n]
                                    la[b, t, u] = s.lse(tmp, 1.0 * la[b, t, u])
                                tmp = la[b, t-l, u-1] + acts[b, t-l, u-1, labels[b, u-1]] + dacts[b, t-l, u-1, n]
                                la[b, t, u] = s.lse(tmp, 1.0 * la[b, t, u])
        out = []
        for b in range(B):
            tt = torch.tensor(-1000.0)
            for n, l in enumerate(s.durations):
                if act_lens[b] - l >= 0 and l > 0:
                    bb = la[b, act_lens[b]-l, label_lens[b]] + acts[b, act_lens[b]-l, label_lens[b], s.blank] + dacts[b, act_lens[b]-l, label_lens[b], n]
                    tt = s.lse(bb, 1.0 * tt)
            out.append(tt)
        return torch.stack(out)

