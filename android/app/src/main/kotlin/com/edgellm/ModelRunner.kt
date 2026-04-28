package com.edgellm

import android.content.Context
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.pytorch.LiteModuleLoader
import org.pytorch.Module
import org.pytorch.Tensor
import org.pytorch.IValue
import java.io.File

private const val TAG = "ModelRunner"

class ModelRunner(private val context: Context) {

    companion object {
        const val MODEL_FILE = "/data/local/tmp/edge_llm/model.ptl"
        const val TOKEN_FILE = "/data/local/tmp/edge_llm/tokenizer.json"
        const val EOS_ID     = 151645
        const val IM_END_ID  = 151645
        const val SEQ_LEN    = 128
        const val MAX_NEW_TOKENS = 200
    }

    private var module:    Module?          = null
    private var tokenizer: SimpleTokenizer? = null
    private var loaded = false

    data class GenResult(
        val text: String,
        val tokensGenerated: Int,
        val prefillMs: Long,
        val decodeMs: Long,
    ) {
        val tokensPerSec get() = if (decodeMs > 0) tokensGenerated * 1000.0 / decodeMs else 0.0
        val summary get() = "${tokensGenerated}tok | TTFT:${prefillMs}ms | ${"%.1f".format(tokensPerSec)}t/s"
    }

    suspend fun load(): Boolean = withContext(Dispatchers.IO) {
        if (loaded) return@withContext true
        if (!File(MODEL_FILE).exists()) {
            Log.e(TAG, "Model not found: $MODEL_FILE")
            return@withContext false
        }
        return@withContext try {
            module    = LiteModuleLoader.load(MODEL_FILE)
            tokenizer = SimpleTokenizer().also { it.load(TOKEN_FILE) }
            loaded    = true
            Log.i(TAG, "Model loaded ✅")
            true
        } catch (e: Exception) {
            Log.e(TAG, "Load failed: ${e.message}", e); false
        }
    }

    suspend fun generate(
        prompt: String,
        onToken: (String, Boolean) -> Unit = { _, _ -> },
        stopFlag: () -> Boolean = { false },
    ): GenResult = withContext(Dispatchers.Default) {
        val tok = tokenizer ?: return@withContext GenResult("Not loaded", 0, 0, 0)
        val mod = module    ?: return@withContext GenResult("Not loaded", 0, 0, 0)

        val promptIds = tok.encode(prompt)
        Log.i(TAG, "Token IDs (first 10): ${promptIds.take(10)}")
        // Correct: should start with 151644 (<|im_start|>)
        // Wrong:   starts with 60, 124, etc (ASCII = tokenizer broken)

        val t0 = System.currentTimeMillis()
        var logits = runForward(mod, promptIds)
        val prefillMs = System.currentTimeMillis() - t0

        val output   = StringBuilder()
        val sequence = promptIds.toMutableList()
        var genCount = 0
        val td = System.currentTimeMillis()

        var nextId = sample(logits)

        repeat(MAX_NEW_TOKENS) {
            if (stopFlag()) return@repeat
            if (nextId == EOS_ID || nextId == IM_END_ID) { onToken("", true); return@repeat }

            val word = tok.decode(nextId)
            output.append(word)
            genCount++
            onToken(word, false)

            sequence.add(nextId)
            logits = runForward(mod, sequence)
            nextId = sample(logits)
        }

        val decodeMs = System.currentTimeMillis() - td
        GenResult(output.toString(), genCount, prefillMs, decodeMs)
    }

    private fun runForward(mod: Module, tokenIds: List<Int>): FloatArray {
        return try {
            // Left-pad to SEQ_LEN
            val ids  = LongArray(SEQ_LEN)
            val mask = LongArray(SEQ_LEN)
            val start = (SEQ_LEN - tokenIds.size).coerceAtLeast(0)
            tokenIds.takeLast(SEQ_LEN).forEachIndexed { i, id ->
                ids[start + i]  = id.toLong()
                mask[start + i] = 1L
            }

            val idsTensor   = Tensor.fromBlob(ids,  longArrayOf(1, SEQ_LEN.toLong()))
            val maskTensor  = Tensor.fromBlob(mask, longArrayOf(1, SEQ_LEN.toLong()))

            // Model returns [vocab_size] directly (last real token only)
            val out = mod.forward(IValue.from(idsTensor), IValue.from(maskTensor))
            val tensor = if (out.isTensor) out.toTensor()
            else out.toTuple()[0].toTensor()

            tensor.dataAsFloatArray
        } catch (e: Exception) {
            Log.e(TAG, "Forward failed: ${e.message}")
            FloatArray(151936) { 0f }
        }
    }

    private fun sample(
        logits: FloatArray,
        temperature: Float = 0.7f,
        topK: Int = 40,
        topP: Float = 0.9f,
    ): Int {
        if (temperature <= 0f) return logits.indices.maxByOrNull { logits[it] } ?: 0
        val scaled = FloatArray(logits.size) { logits[it] / temperature }
        val maxVal = scaled.max()!!
        val exp    = FloatArray(scaled.size) { Math.exp((scaled[it] - maxVal).toDouble()).toFloat() }
        val sum    = exp.sum()
        val probs  = FloatArray(exp.size) { exp[it] / sum }

        val sorted = probs.indices.sortedByDescending { probs[it] }.take(topK)
        var cumsum = 0f
        val nucleus = mutableListOf<Int>()
        for (idx in sorted) { cumsum += probs[idx]; nucleus.add(idx); if (cumsum >= topP) break }

        val nucSum = nucleus.sumOf { probs[it].toDouble() }.toFloat()
        var cum = 0f
        val u = Math.random().toFloat()
        for (idx in nucleus) { cum += probs[idx] / nucSum; if (u < cum) return idx }
        return nucleus.last()
    }

    fun isLoaded() = loaded
    fun destroy()  { module?.destroy(); module = null; loaded = false }
}