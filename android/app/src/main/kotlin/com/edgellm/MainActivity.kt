package com.edgellm

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.runtime.collectAsState
// import androidx.lifecycle.compose.collectAsStateWithLifecycle

class MainActivity : ComponentActivity() {
    private val vm: LLMViewModel by viewModels()
    override fun onCreate(s: Bundle?) {
        super.onCreate(s)
        setContent { MaterialTheme(colorScheme = darkColorScheme()) { ChatScreen(vm) } }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(vm: LLMViewModel) {
    val ui by vm.ui.collectAsState()
    val listState = rememberLazyListState()
    var input by remember { mutableStateOf("") }

    LaunchedEffect(ui.messages.size, ui.streaming) {
        val n = ui.messages.size + if (ui.streaming.isNotEmpty()) 1 else 0
        if (n > 0) listState.animateScrollToItem(n - 1)
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("EdgeLLM", style = MaterialTheme.typography.titleMedium)
                        Text(
                            if (ui.loading) "Loading…"
                            else if (ui.ready) "Qwen2.5-1.5B • W4A8 • Ready"
                            else "Model not loaded",
                            fontSize = 11.sp,
                            color = if (ui.ready) Color(0xFF4CAF50) else Color.Gray,
                            fontFamily = FontFamily.Monospace,
                        )
                    }
                },
                actions = {
                    if (ui.messages.isNotEmpty() && !ui.generating) {
                        TextButton(onClick = vm::clear) { Text("Clear") }
                    }
                }
            )
        },
        bottomBar = {
            Column(Modifier.navigationBarsPadding()) {
                ui.stats?.let {
                    Text(
                        it, fontSize = 11.sp, color = Color(0xFF888888),
                        fontFamily = FontFamily.Monospace,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 2.dp)
                    )
                }
                Row(
                    Modifier.padding(horizontal = 8.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.Bottom,
                ) {
                    OutlinedTextField(
                        value = input,
                        onValueChange = { input = it },
                        modifier = Modifier.weight(1f),
                        placeholder = {
                            Text(
                                when {
                                    ui.loading  -> "Loading model…"
                                    !ui.ready   -> "Model not loaded"
                                    ui.generating -> "Generating…"
                                    else        -> "Ask anything…"
                                },
                                color = Color.Gray, fontSize = 14.sp,
                            )
                        },
                        enabled = ui.ready && !ui.generating,
                        maxLines = 4,
                        shape = RoundedCornerShape(20.dp),
                    )
                    Spacer(Modifier.width(6.dp))
                    Button(
                        onClick = {
                            if (ui.generating) vm.stop()
                            else if (input.isNotBlank()) { vm.send(input); input = "" }
                        },
                        enabled = ui.ready,
                        modifier = Modifier.height(56.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = if (ui.generating) Color(0xFFD32F2F)
                                             else MaterialTheme.colorScheme.primary
                        ),
                    ) { Text(if (ui.generating) "Stop" else "Send") }
                }
            }
        }
    ) { pad ->
        Box(Modifier.fillMaxSize().padding(pad)) {
            when {
                ui.loading -> {
                    Column(
                        Modifier.align(Alignment.Center),
                        horizontalAlignment = Alignment.CenterHorizontally,
                    ) {
                        CircularProgressIndicator()
                        Spacer(Modifier.height(12.dp))
                        Text("Loading Qwen2.5-1.5B…")
                        Text("~5 seconds", color = Color.Gray, fontSize = 12.sp)
                    }
                }
                ui.error != null -> {
                    Card(
                        modifier = Modifier.align(Alignment.Center).padding(20.dp),
                        colors = CardDefaults.cardColors(containerColor = Color(0xFF1A0000)),
                    ) {
                        Column(Modifier.padding(16.dp)) {
                            Text("⚠  Error", color = Color(0xFFEF5350),
                                 style = MaterialTheme.typography.titleMedium)
                            Spacer(Modifier.height(8.dp))
                            Text(ui.error!!, fontSize = 13.sp,
                                 fontFamily = FontFamily.Monospace,
                                 color = MaterialTheme.colorScheme.onSurface)
                        }
                    }
                }
                ui.messages.isEmpty() -> {
                    Column(
                        Modifier.align(Alignment.Center),
                        horizontalAlignment = Alignment.CenterHorizontally,
                    ) {
                        Text("⚡", fontSize = 40.sp)
                        Text("EdgeLLM", style = MaterialTheme.typography.headlineSmall)
                        Text("Offline AI on Samsung M12",
                             color = Color.Gray, fontSize = 13.sp)
                    }
                }
                else -> {
                    LazyColumn(
                        state = listState,
                        modifier = Modifier.fillMaxSize(),
                        contentPadding = PaddingValues(12.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        items(ui.messages) { Bubble(it) }
                        if (ui.streaming.isNotEmpty()) {
                            item { Bubble(Msg("assistant", ui.streaming, streaming = true)) }
                        }
                    }
                }
            }
        }
    }
}

@Composable
fun Bubble(msg: Msg) {
    Row(
        Modifier.fillMaxWidth(),
        horizontalArrangement = if (msg.role == "user") Arrangement.End else Arrangement.Start,
    ) {
        Box(
            Modifier
                .widthIn(max = 280.dp)
                .background(
                    if (msg.role == "user") MaterialTheme.colorScheme.primaryContainer
                    else MaterialTheme.colorScheme.surfaceVariant,
                    RoundedCornerShape(12.dp),
                )
                .padding(horizontal = 12.dp, vertical = 8.dp)
        ) {
            Text(
                text = msg.text + if (msg.streaming) "▍" else "",
                fontSize = 14.sp, lineHeight = 21.sp,
                color = if (msg.role == "user") MaterialTheme.colorScheme.onPrimaryContainer
                        else MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}
