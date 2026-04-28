# Quickstart — Samsung Galaxy M12

## Step 1: Run the pipeline (on a PC, not the phone)
You need a PC with at least 8 GB RAM. GPU optional but saves hours.

```bash
git clone <this-repo> && cd edge-llm-m12
pip install -r requirements.txt

# Get a HuggingFace token (free): https://huggingface.co/settings/tokens
export HF_TOKEN=hf_your_token

python pipeline/run_pipeline.py
# Takes: ~20 min (GPU) or ~2 hrs (CPU-only)
# Output: artifacts/qwen_w4a8_sparse.pte (~420 MB)
#         artifacts/tokenizer.json
```

## Step 2: Push to phone
```bash
# Connect M12 via USB, enable USB Debugging in Developer Options
adb devices                    # should show your phone

./scripts/push_to_device.sh    # pushes model + tokenizer
```

## Step 3: Build and install app
```bash
# Install Android Studio + NDK 26.1.10909125 first
# Then:
cd android
./gradlew installDebug
```

## Step 4: Launch EdgeLLM on your M12
- Open the app — it will load the model (~3–5 seconds)
- Type a message and tap Send
- Expected: 1–2 sec first token, ~6–8 tokens/sec

## Realistic performance on M12
| | |
|--|--|
| First message TTFT | ~1.5–2.5 sec |
| Tokens/sec | ~5–8 t/s |
| 50-word reply time | ~8–12 sec |
| RAM used | ~900 MB |

## Troubleshooting
**"Model not found"** → check `adb shell ls /data/local/tmp/edge_llm/`  
**OOM crash** → close background apps, try rebooting  
**Very slow** → normal for Exynos 850, runs ~6 t/s max  
**Build fails** → check NDK path in `android/local.properties`
