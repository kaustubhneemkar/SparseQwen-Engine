import torch, torch.nn as nn
class Echo(nn.Module):
    def forward(self, x): return torch.zeros(1, x.shape[1], 151936)
traced = torch.jit.trace(Echo(), torch.zeros(1,5,dtype=torch.long))
traced._save_for_lite_interpreter("echo_test.ptl")
