import torch, json

# 1. Check weights
ckpt = torch.load("qwen_w4a8_sparse.pt", map_location="cpu")
sd = ckpt.get("state_dict", ckpt)
print(f"Total keys: {len(sd)}")
print("Sample keys:", list(sd.keys())[:10])

# Check a qweight for non-zero
qw_keys = [k for k in sd if "qweight" in k or ".qw" in k]
print(f"\nQuantized weight keys found: {len(qw_keys)}")
if qw_keys:
    sample = sd[qw_keys[0]]
    print(f"  {qw_keys[0]}: shape={sample.shape}, nonzero={sample.count_nonzero().item()}")
else:
    print("  !! No quantized keys found. Printing all key suffixes to help diagnose:")
    for k in list(sd.keys())[:20]:
        print(f"    {k}")

# 2. Check tokenizer
with open("tokenizer.json") as f:
    tok = json.load(f)
vocab = tok.get("model", {}).get("vocab", {})
print(f"\nVocab size: {len(vocab)}")
# Check a known Qwen token
hello_id = vocab.get("Hello") or vocab.get("ĠHello") or vocab.get("hello")
print(f"'Hello' token id: {hello_id}")  # Should be ~13225, not None
print("First 5 vocab entries:", list(vocab.items())[:5])

# 3. Check tokenizer.json on device
import subprocess
result = subprocess.run(
    [r"C:\Users\Kaustusbh\AppData\Local\Android\Sdk\platform-tools\adb.exe",
     "shell", "ls", "-la", "/data/local/tmp/edge_llm/"],
    capture_output=True, text=True
)
print("\nadb shell ls -la /data/local/tmp/edge_llm/:")
print(result.stdout or result.stderr)
