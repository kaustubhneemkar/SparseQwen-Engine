#!/usr/bin/env bash
# Push model artifacts to Samsung Galaxy M12 via ADB
set -euo pipefail

MODEL="./artifacts/qwen_w4a8_sparse.pte"
TOK="./artifacts/tokenizer.json"
DEST="/data/local/tmp/edge_llm"
ADB="${ADB_SERIAL:+adb -s $ADB_SERIAL}"; ADB="${ADB:-adb}"

echo "Checking device..."
$ADB get-state || { echo "No device found."; exit 1; }
echo "Device: $($ADB shell getprop ro.product.model | tr -d '\r')"

$ADB shell mkdir -p "$DEST"

if [ -f "$MODEL" ]; then
    echo "Pushing model ($(du -h "$MODEL" | cut -f1))..."
    $ADB push "$MODEL" "$DEST/model.pte"
else
    echo "WARNING: $MODEL not found. Run pipeline first."; fi

if [ -f "$TOK" ]; then
    echo "Pushing tokenizer..."
    $ADB push "$TOK" "$DEST/tokenizer.json"
else
    echo "WARNING: $TOK not found."; fi

echo ""
echo "Files on device:"
$ADB shell ls -lh "$DEST/"
echo ""
echo "Install APK: adb install android/app/build/outputs/apk/debug/app-debug.apk"
