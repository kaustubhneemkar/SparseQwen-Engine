package com.edgellm

import android.util.Log
import org.json.JSONObject
import java.io.File

private const val TAG = "Tokenizer"

class SimpleTokenizer {

    private val vocab  = mutableMapOf<String, Int>()
    private val ivocab = mutableMapOf<Int, String>()
    private var loaded = false

    companion object {
        val SPECIAL_TOKENS = mapOf(
            "<|endoftext|>" to 151643,
            "<|im_start|>"  to 151644,
            "<|im_end|>"    to 151645,
        )

        // GPT-2 byte-to-unicode table — must match Qwen2.5 tokenizer exactly
        val BYTE_TO_TOKEN: Array<String> = run {
            val bs = mutableListOf<Int>()
            val cs = mutableListOf<Char>()
            (('!'.code..'~'.code) + ('¡'.code..'¬'.code) + ('®'.code..'ÿ'.code)).forEach {
                bs.add(it); cs.add(it.toChar())
            }
            var n = 0
            (0..255).forEach { b ->
                if (b !in bs) { bs.add(b); cs.add((256 + n++).toChar()) }
            }
            val map = Array(256) { "" }
            bs.forEachIndexed { i, b -> map[b] = cs[i].toString() }
            map
        }
    }

    fun load(path: String): Boolean {
        val file = File(path)
        if (!file.exists()) {
            Log.e(TAG, "tokenizer.json not found at $path")
            initFallback(); return false
        }
        return try {
            // UTF-8 REQUIRED — Ġ (U+0120) and Ċ (U+010A) corrupt on default charset
            val json = JSONObject(file.readText(Charsets.UTF_8))
            vocab.clear(); ivocab.clear()

            val vocabObj = json.optJSONObject("model")?.optJSONObject("vocab")
            vocabObj?.keys()?.forEach { k ->
                val v = vocabObj.getInt(k)
                vocab[k] = v; ivocab[v] = k
            }

            // Added/special tokens — must override base vocab
            val added = json.optJSONArray("added_tokens")
            if (added != null) {
                for (i in 0 until added.length()) {
                    val obj = added.getJSONObject(i)
                    val content = obj.getString("content")
                    val id      = obj.getInt("id")
                    vocab[content] = id; ivocab[id] = content
                }
            }

            // Hard-wire critical special tokens — never let JSON override these
            SPECIAL_TOKENS.forEach { (k, v) -> vocab[k] = v; ivocab[v] = k }

            Log.i(TAG, "Loaded ${vocab.size} tokens ✅")
            loaded = true; true
        } catch (e: Exception) {
            Log.e(TAG, "Parse failed: ${e.message}"); initFallback(); false
        }
    }

    private fun initFallback() {
        SPECIAL_TOKENS.forEach { (k, v) -> vocab[k] = v; ivocab[v] = k }
        Log.w(TAG, "Using fallback tokenizer — output will be poor")
    }

    fun encode(text: String, addBos: Boolean = false): List<Int> {
        val ids = mutableListOf<Int>()
        if (addBos) ids.add(151643)
        var i = 0
        while (i < text.length) {
            // 1. Special tokens FIRST — longest match
            val special = SPECIAL_TOKENS.keys
                .filter { text.startsWith(it, i) }
                .maxByOrNull { it.length }
            if (special != null) {
                ids.add(SPECIAL_TOKENS[special]!!)
                i += special.length
                continue
            }
            // 2. Greedy BPE vocab match up to 20 chars
            var matched = false
            for (len in minOf(20, text.length - i) downTo 1) {
                val sub = text.substring(i, i + len)
                vocab[sub]?.let { ids.add(it); i += len; matched = true }
                if (matched) break
            }
            if (!matched) {
                // 3. Byte-level fallback using GPT-2 encoding
                text[i].toString().toByteArray(Charsets.UTF_8).forEach { b ->
                    val tok = BYTE_TO_TOKEN[b.toInt() and 0xFF]
                    ids.add(vocab[tok] ?: (b.toInt() and 0xFF))
                }
                i++
            }
        }
        return ids
    }

    fun decode(id: Int): String {
        if (id in SPECIAL_TOKENS.values) return ""
        val token = ivocab[id] ?: return ""
        return when {
            token.startsWith("Ġ") -> " " + token.substring(1)
            token.startsWith("Ċ") -> "\n"
            else -> token
        }
    }
}