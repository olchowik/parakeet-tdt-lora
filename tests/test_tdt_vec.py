"""Tests for tdt_vec. Run: python tests/test_tdt_vec.py   (or: pytest tests)
1. Same log-likelihood and gradients as the NeMo reference (TDTLossPytorch loops, copied in tests/reference)
   for many duration sets, including unusual ones ([0,2,3], [1,2], [0,2,4], [2,4], [1]).
2. No NaN/inf gradients, also when the end is unreachable (e.g. durations [2,4] and odd length).
3. torch.autograd.gradcheck in float64.
4. Same results on Apple MPS (if available).
5. Same results as Hugging Face transformers' tdt_loss (copy in tests/reference/hf_tdt.py) for Parakeet's [0,1,2,3,4].
"""
import os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "reference"))
from tdt_vec import tdt_vec, NEG
from nemo_tdt_reference import TDTRef   # NeMo's pure-PyTorch loop (copied, Apache 2.0)

DURATION_SETS = [[0, 1, 2, 3, 4], [0, 1, 2], [0, 1], [1, 2], [0, 2, 3], [0, 2, 4], [2, 4], [1], [0, 3]]


def batch(B, T, U, V, D, seed, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    tok = torch.randn(B, T, U, V, generator=g, dtype=dtype)
    dur = torch.randn(B, T, U, D, generator=g, dtype=dtype)
    labels = torch.randint(0, V - 1, (B, U - 1), generator=g)
    act_lens = torch.randint(max(1, T // 2), T + 1, (B,), generator=g); act_lens[0] = T
    label_lens = torch.randint(0, U, (B,), generator=g); label_lens[0] = U - 1
    return tok, dur, labels, act_lens, label_lens


def both(tok, dur, labels, al, ll, blank, durs, fn):
    t = tok.clone().requires_grad_(True); d = dur.clone().requires_grad_(True)
    lp = fn(torch.log_softmax(t, -1), torch.log_softmax(d, -1), labels, al, ll)
    lp.sum().backward()
    return lp.detach(), t.grad, d.grad


def test_matches_nemo_reference():
    for k, durs in enumerate(DURATION_SETS):
        V = 9; blank = V - 1
        tok, dur, labels, al, ll = batch(3, 9, 5, V, len(durs), seed=k)
        a = both(tok, dur, labels, al, ll, blank, durs, lambda *x: tdt_vec(*x, blank, durs))
        b = both(tok, dur, labels, al, ll, blank, durs, lambda *x: TDTRef(blank, durs)(*x))
        reach = b[0] > -500          # NeMo's reference uses -1000 for "impossible"; we use -1e4
        assert torch.allclose(a[0][reach], b[0][reach], atol=1e-4), (durs, a[0], b[0])
        assert torch.all(a[0][~reach] < -500), (durs, a[0])
        if reach.all():
            assert torch.allclose(a[1], b[1], atol=1e-4), durs
            assert torch.allclose(a[2], b[2], atol=1e-4), durs
        print("  reference ok", durs, "reachable", reach.tolist())
    # even-only durations: make the end reachable (even lengths) and check values + gradients too
    for k, durs in enumerate(([0, 2, 4], [2, 4])):
        V = 9; blank = V - 1
        tok, dur, labels, al, ll = batch(3, 8, 4, V, len(durs), seed=50 + k)
        al[:] = torch.tensor([8, 6, 4]); ll[:] = torch.tensor([3, 2, 1])   # each label needs a 2+ frame arc without duration 0
        a = both(tok, dur, labels, al, ll, blank, durs, lambda *x: tdt_vec(*x, blank, durs))
        b = both(tok, dur, labels, al, ll, blank, durs, lambda *x: TDTRef(blank, durs)(*x))
        assert (b[0] > -500).all() and torch.allclose(a[0], b[0], atol=1e-4), (durs, a[0], b[0])
        assert torch.allclose(a[1], b[1], atol=1e-4) and torch.allclose(a[2], b[2], atol=1e-4), durs
        print("  reference ok (even lengths)", durs)


def test_no_nan_gradients():
    for k, durs in enumerate(DURATION_SETS):
        V = 9; blank = V - 1
        tok, dur, labels, al, ll = batch(4, 7, 4, V, len(durs), seed=100 + k)
        lp, gt, gd = both(tok, dur, labels, al, ll, blank, durs, lambda *x: tdt_vec(*x, blank, durs))
        assert torch.isfinite(lp).all() and torch.isfinite(gt).all() and torch.isfinite(gd).all(), durs
    print("  no NaN/inf ok")


def test_gradcheck_float64():
    for durs in ([0, 1, 2], [0, 2, 3], [1, 2]):
        V = 5; blank = V - 1
        tok, dur, labels, al, ll = batch(2, 5, 3, V, len(durs), seed=7, dtype=torch.float64)
        al[:] = 5
        f = lambda t, d: tdt_vec(torch.log_softmax(t, -1), torch.log_softmax(d, -1), labels, al, ll, blank, durs)
        assert torch.autograd.gradcheck(f, (tok.requires_grad_(), dur.requires_grad_()), eps=1e-6, atol=1e-5), durs
    print("  gradcheck ok")


def test_mps_matches_cpu():
    if not torch.backends.mps.is_available():
        print("  mps not available, skipped"); return
    durs = [0, 1, 2, 3, 4]; V = 33; blank = V - 1
    tok, dur, labels, al, ll = batch(4, 30, 10, V, len(durs), seed=3)
    a = both(tok, dur, labels, al, ll, blank, durs, lambda *x: tdt_vec(*x, blank, durs))
    m = both(tok.to("mps"), dur.to("mps"), labels.to("mps"), al.to("mps"), ll.to("mps"), blank, durs,
             lambda *x: tdt_vec(*x, blank, durs))
    assert torch.allclose(a[0], m[0].cpu(), atol=1e-3) and torch.allclose(a[1], m[1].cpu(), atol=1e-4)
    print("  mps ok")


def test_matches_huggingface():
    from hf_tdt import tdt_loss   # transformers' tdt_loss (copied, Apache 2.0)
    durs = [0, 1, 2, 3, 4]; V = 17; blank = V - 1; sigma = 0.02
    tok, dur, labels, al, ll = batch(3, 12, 6, V, len(durs), seed=11)
    ours = -tdt_vec(torch.log_softmax(tok, -1) - sigma, torch.log_softmax(dur, -1), labels, al, ll, blank, durs)
    hf = tdt_loss(tok, dur, labels.int(), al.int(), ll.int(), blank, durs, sigma=sigma, reduction="none")
    assert torch.allclose(ours, hf, atol=1e-3), (ours, hf)
    print("  huggingface ok")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name); fn()
    print("ALL PASSED")
