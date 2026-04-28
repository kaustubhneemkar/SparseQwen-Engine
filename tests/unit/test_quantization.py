"""Unit tests — W4A8 quantization."""
import sys, os, pytest, torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"../../pipeline"))
from quantization.w4a8 import (W4A8Config, W4A8Quantizer, QuantizedLinear,
                                 quantize_weight_4bit, dequantize_weight_4bit)

class TestWeightQuant:
    def test_round_trip(self):
        W = torch.randn(32, 64)
        qw, s, z = quantize_weight_4bit(W, 64)
        W2 = dequantize_weight_4bit(qw, s, z, 64)
        err = (W-W2).abs().mean() / W.abs().max()
        assert err < 0.06, f"MAE too large: {err:.4f}"

    def test_packed_shape(self):
        qw, s, z = quantize_weight_4bit(torch.randn(16, 64), 32)
        assert qw.shape == (16, 32) and qw.dtype == torch.uint8

    def test_values_in_range(self):
        qw, _, _ = quantize_weight_4bit(torch.randn(8, 64)*10, 32)
        lo=(qw&0x0F).float(); hi=((qw>>4)&0x0F).float()
        assert lo.min()>=0 and lo.max()<=15 and hi.min()>=0 and hi.max()<=15

class TestQuantizedLinear:
    def test_from_linear_forward(self):
        lin = nn.Linear(64, 32, bias=False)
        ql = QuantizedLinear.from_linear(lin, 32)
        x = torch.randn(2, 8, 64)
        assert ql(x).shape == (2, 8, 32)

    def test_accuracy_vs_fp(self):
        torch.manual_seed(0)
        lin = nn.Linear(128, 64, bias=False)
        ql = QuantizedLinear.from_linear(lin, 64)
        x = torch.randn(4, 128)
        with torch.no_grad():
            err = ((lin(x)-ql(x)).abs()/(lin(x).abs()+1e-6)).mean().item()
        assert err < 0.10, f"Relative error: {err:.4f}"

class TestQuantizer:
    def test_replaces_linears(self):
        model = nn.Sequential(nn.Linear(32,16), nn.ReLU(), nn.Linear(16,8))
        W4A8Quantizer(W4A8Config(weight_group_size=16)).quantize(model)
        assert len([m for m in model.modules() if isinstance(m,nn.Linear)]) == 0
        assert len([m for m in model.modules() if isinstance(m,QuantizedLinear)]) == 2

    def test_skip_lm_head(self):
        class M(nn.Module):
            def __init__(self): super().__init__(); self.fc=nn.Linear(16,8); self.lm_head=nn.Linear(8,4)
            def forward(self,x): return self.lm_head(self.fc(x))
        m=M()
        W4A8Quantizer(W4A8Config(weight_group_size=8)).quantize(m)
        assert isinstance(m.fc, QuantizedLinear)
        assert isinstance(m.lm_head, nn.Linear)  # skipped
