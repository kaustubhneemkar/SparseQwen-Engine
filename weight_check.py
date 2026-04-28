import torch

ckpt = torch.load("qwen_w4a8_sparse.pt", map_location="cpu")
sd = ckpt.get("state_dict", ckpt)

# Print sample keys to find out what the qweight key actually is
keys = list(sd.keys())
print("Sample keys:", keys[:10])

qweight_keys = [k for k in keys if "qw" in k]
print("Keys with qw:", qweight_keys[:5])

if not qweight_keys:
    print("No qweight keys found!")
    exit()

k = qweight_keys[0]
qw = sd[k]
scales_k = k.replace(".qw", ".s")
zeros_k  = k.replace(".qw", ".z")

print(f"qweight dtype: {qw.dtype}, shape: {qw.shape}")
print(f"scales dtype:  {sd[scales_k].dtype}, shape: {sd[scales_k].shape}, range: {sd[scales_k].min():.4f} ~ {sd[scales_k].max():.4f}")
print(f"zeros  dtype:  {sd[zeros_k].dtype}, shape: {sd[zeros_k].shape},  range: {sd[zeros_k].min():.4f} ~ {sd[zeros_k].max():.4f}")

# The scales and zeros are expected to be (out_f, in_f // group_size)
print(f"Expected scales shape for group_size=64: ({qw.shape[0]}, {qw.shape[1]*2 // 64})")

# If scales are uint8, we might need a different dequantization, but let's check what export_real_qwen does.
# Dequantize and check if sane
try:
    from export_real_qwen import dequantize_weight_4bit
    W = dequantize_weight_4bit(qw, sd[scales_k], sd[zeros_k], 64)
    print(f"Dequantized W range: {W.min():.4f} ~ {W.max():.4f}")
    print(f"W has NaN: {W.isnan().any()}, Inf: {W.isinf().any()}")
except Exception as e:
    print(f"Dequantization failed: {e}")

