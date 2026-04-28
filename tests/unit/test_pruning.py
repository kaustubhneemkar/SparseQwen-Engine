"""Unit tests — Wanda pruner and utils."""
import sys, os, pytest, torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"../../pipeline"))
from pruning.wanda import WandaConfig, WandaPruner, ActivationCollector
from pruning.utils import verify_sparsity, apply_2_4_sparsity_mask, compute_layer_sparsity

class TestActivationCollector:
    def test_accumulates(self):
        c = ActivationCollector()
        c.add_batch(torch.randn(4, 8, 16))
        assert c.scaler_row.shape == (16,) and c.nsamples == 32

    def test_norm_positive(self):
        c = ActivationCollector()
        c.add_batch(torch.ones(2, 4))
        assert (c.norm >= 0).all()

    def test_empty_raises(self):
        with pytest.raises(RuntimeError): ActivationCollector().norm

class TestNMMask:
    def test_shape(self):
        s = torch.randn(8, 16)
        m = WandaPruner._nm_mask(s, 2, 4)
        assert m.shape == (8, 16)

    def test_exactly_half_nonzero(self):
        s = torch.randn(8, 16)
        m = WandaPruner._nm_mask(s, 2, 4)
        assert m.reshape(-1, 4).sum(dim=-1).eq(2).all()

    def test_top2_kept(self):
        s = torch.tensor([[4.,3.,2.,1.]])
        m = WandaPruner._nm_mask(s, 2, 4)
        assert m[0,0]==1 and m[0,1]==1 and m[0,2]==0 and m[0,3]==0

    def test_padding(self):  # in_features not divisible by 4
        m = WandaPruner._nm_mask(torch.randn(4, 10), 2, 4)
        assert m.shape == (4, 10)

class TestPruneLinear:
    def test_50pct_sparsity(self):
        cfg = WandaConfig(); pruner = WandaPruner(cfg)
        lin = nn.Linear(64, 32, bias=False)
        col = ActivationCollector(); col.add_batch(torch.randn(8, 64))
        pruner._prune_linear("l", lin, col)
        sp = (lin.weight.data==0).float().mean().item()
        assert abs(sp - 0.5) < 0.02

    def test_shape_preserved(self):
        cfg = WandaConfig(); pruner = WandaPruner(cfg)
        lin = nn.Linear(32, 16, bias=False); orig = lin.weight.shape
        col = ActivationCollector(); col.add_batch(torch.randn(4, 32))
        pruner._prune_linear("l", lin, col)
        assert lin.weight.shape == orig

class TestUtils:
    def test_verify_sparsity_pass(self):
        m = nn.Linear(100, 50, bias=False)
        m.weight.data[:25] = 0
        assert verify_sparsity(m, 0.5, 0.02)

    def test_verify_sparsity_fail(self):
        assert not verify_sparsity(nn.Linear(10,5,bias=False), 0.5, 0.02)

    def test_apply_2_4(self):
        w = torch.randn(8, 16)
        apply_2_4_sparsity_mask(w)
        assert abs((w==0).float().mean().item() - 0.5) < 0.01
