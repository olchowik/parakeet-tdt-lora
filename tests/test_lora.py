"""LoRA wrapper: starts as the original model, merge() gives the same outputs as the wrapped model, unmerge() restores."""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lora_parakeet import add_lora, lora_parameters, merge, unmerge, LoRALinear


class Block(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.linear_q = torch.nn.Linear(8, 8); s.linear1 = torch.nn.Linear(8, 8); s.other = torch.nn.Linear(8, 8)
    def forward(s, x): return s.other(s.linear1(s.linear_q(x)))


class Toy(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.encoder = torch.nn.Sequential(Block(), Block()); s.joint = torch.nn.Sequential(torch.nn.Linear(8, 4))
    def forward(s, x): return s.joint(s.encoder(x))


def test_lora_roundtrip():
    torch.manual_seed(0)
    m = Toy(); x = torch.randn(3, 8); y0 = m(x)
    loras = add_lora(m, encoder_rank=2, joint_rank=2)
    assert len(loras) == 5                                  # 2 x (linear_q, linear1) + joint
    assert all(not p.requires_grad for n, p in m.named_parameters() if not n.endswith((".A", ".B")))
    m.eval(); assert torch.allclose(m(x), y0)               # B = 0: identical at start
    for p in lora_parameters(loras):
        p.data.normal_()                                     # pretend we trained
    y1 = m(x)
    merge(loras)
    assert not any(isinstance(c, LoRALinear) for c in m.modules())   # original layer types back
    assert torch.allclose(m(x), y1, atol=1e-5)
    unmerge(loras); assert torch.allclose(m(x), y1, atol=1e-5)
    print("  lora ok")


if __name__ == "__main__":
    test_lora_roundtrip(); print("ALL PASSED")
