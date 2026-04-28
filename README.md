# EdgeLLM Fix — No ExecuTorch, No NDK Build Required

## What changed and why

| Old (broken) | New (fixed) |
|---|---|
| ExecuTorch C++ JNI | **PyTorch Android Lite (pure Java/Kotlin)** |
| Needed `libxnnpack_backend.a` | **No .a files needed** |
| Required NDK + CMake build | **No NDK required** |
| Needed `.pte` model file | **Works with `.pt` from Colab** |

## Setup (3 steps)

### Step 1 — Push model files to phone
```
adb shell mkdir -p /data/local/tmp/edge_llm

adb push qwen_w4a8_sparse.pt   /data/local/tmp/edge_llm/qwen_w4a8_sparse.pt
adb push tokenizer.json         /data/local/tmp/edge_llm/tokenizer.json
```

### Step 2 — Open android/ in Android Studio
- Open this `android/` folder in Android Studio
- No local.properties changes needed
- No NDK installation needed

### Step 3 — Build & Run
```
Build > Make Project    (should succeed with 0 errors)
Run > Run 'app'
```

## Files in this project

```
android/
├── app/build.gradle.kts          ← No externalNativeBuild block
├── app/src/main/kotlin/com/edgellm/
│   ├── ModelRunner.kt            ← PyTorch Android Lite inference (pure Kotlin)
│   ├── SimpleTokenizer.kt        ← Loads tokenizer.json
│   ├── LLMViewModel.kt           ← State management
│   └── MainActivity.kt           ← Basic chat UI
└── gradle/libs.versions.toml     ← pytorch_android_lite dependency
```

## Expected performance on M12 (Exynos 850)

| | |
|--|--|
| Model load | ~5–8 seconds |
| TTFT | ~2–4 seconds |
| Speed | ~4–7 tokens/sec |
| RAM | ~950 MB |

## If model output looks garbled
The bundled tokenizer is a simplified BPE. For perfect output quality,
integrate `com.github.nicktindall:tokenizers:0.13.0` (HuggingFace tokenizers JNI binding).
