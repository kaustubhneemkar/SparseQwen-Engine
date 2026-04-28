package com.edgellm

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class Msg(val role: String, val text: String, val streaming: Boolean = false)

data class UiState(
    val loading: Boolean     = false,
    val ready: Boolean       = false,
    val error: String?       = null,
    val messages: List<Msg>  = emptyList(),
    val streaming: String    = "",
    val stats: String?       = null,
    val generating: Boolean  = false,
)

class LLMViewModel(app: Application) : AndroidViewModel(app) {

    private val runner = ModelRunner(app)
    private val _ui = MutableStateFlow(UiState())
    val ui: StateFlow<UiState> = _ui.asStateFlow()
    private var genJob: Job? = null
    private var stopRequested = false

    init { loadModel() }

    private fun loadModel() {
        viewModelScope.launch {
            _ui.update { it.copy(loading = true, error = null) }
            val ok = runner.load()
            _ui.update {
                it.copy(
                    loading = false,
                    ready = ok,
                    error = if (!ok)
                        "Model not found.\n\nPush these files to your phone:\n\n" +
                        "adb push qwen_w4a8_sparse.pt\n  /data/local/tmp/edge_llm/model.pt\n\n" +
                        "adb push tokenizer.json\n  /data/local/tmp/edge_llm/tokenizer.json"
                    else null
                )
            }
        }
    }

    fun send(text: String) {
        if (!_ui.value.ready || text.isBlank() || _ui.value.generating) return
        stopRequested = false

        _ui.update {
            it.copy(
                messages = it.messages + Msg("user", text),
                streaming = "", generating = true, stats = null,
            )
        }

        genJob = viewModelScope.launch {
            val result = runner.generate(
                prompt = buildPrompt(text),
                onToken = { tok, fin ->
                    _ui.update { it.copy(streaming = it.streaming + tok) }
                },
                stopFlag = { stopRequested },
            )

            val reply = _ui.value.streaming
            _ui.update {
                it.copy(
                    messages = it.messages + Msg("assistant", reply.ifEmpty { "(empty)" }),
                    streaming = "",
                    generating = false,
                    stats = result.summary,
                )
            }
        }
    }

    fun stop() {
        stopRequested = true
        genJob?.cancel()
        val partial = _ui.value.streaming
        _ui.update {
            it.copy(
                messages = if (partial.isNotEmpty())
                    it.messages + Msg("assistant", "$partial…") else it.messages,
                streaming = "", generating = false,
            )
        }
    }

    fun clear() {
        _ui.update { it.copy(messages = emptyList(), streaming = "", stats = null) }
    }

    // Qwen2.5 chat template
    private fun buildPrompt(userMsg: String): String = buildString {
        append("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n")
        // Last 4 messages for context window budget on M12
        for (m in _ui.value.messages.takeLast(4)) {
            val role = if (m.role == "user") "user" else "assistant"
            append("<|im_start|>$role\n${m.text}<|im_end|>\n")
        }
        append("<|im_start|>user\n$userMsg<|im_end|>\n")
        append("<|im_start|>assistant\n")
    }

    override fun onCleared() {
        super.onCleared()
        runner.destroy()
    }
}
