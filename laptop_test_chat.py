import os
import torch
from flask import Flask, request, jsonify, render_template_string
from transformers import AutoModelForCausalLM, AutoTokenizer
import threading

app = Flask(__name__)

# Global variables for model and tokenizer
model = None
tokenizer = None
device = "cuda" if torch.cuda.is_available() else "cpu"

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>EdgeLLM - Laptop Test Chat</title>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #1e1e1e; color: #fff; margin: 0; padding: 20px; display: flex; flex-direction: column; align-items: center; }
        #chat-container { width: 100%; max-width: 800px; background-color: #2d2d2d; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); display: flex; flex-direction: column; height: 80vh; }
        #header { padding: 20px; background-color: #3f51b5; border-radius: 10px 10px 0 0; text-align: center; }
        #header h2 { margin: 0; }
        #messages { flex: 1; padding: 20px; overflow-y: auto; display: flex; flex-direction: column; gap: 15px; }
        .message { max-width: 80%; padding: 12px 16px; border-radius: 8px; line-height: 1.4; }
        .user-message { background-color: #3f51b5; align-self: flex-end; border-bottom-right-radius: 0; }
        .bot-message { background-color: #424242; align-self: flex-start; border-bottom-left-radius: 0; white-space: pre-wrap; }
        #input-container { display: flex; padding: 20px; background-color: #252525; border-radius: 0 0 10px 10px; }
        #user-input { flex: 1; padding: 15px; border: none; border-radius: 5px; background-color: #424242; color: white; font-size: 16px; outline: none; }
        #send-btn { padding: 0 25px; margin-left: 10px; border: none; border-radius: 5px; background-color: #3f51b5; color: white; font-size: 16px; cursor: pointer; transition: background 0.2s; }
        #send-btn:hover { background-color: #5c6bc0; }
        #send-btn:disabled { background-color: #555; cursor: not-allowed; }
        .loading { font-style: italic; color: #aaa; }
    </style>
</head>
<body>
    <div id="chat-container">
        <div id="header">
            <h2>EdgeLLM (Qwen2.5-1.5B) - Local Test</h2>
            <p style="margin: 5px 0 0 0; font-size: 14px; color: #ddd;">Frontend & Backend running on your laptop</p>
        </div>
        <div id="messages">
            <div class="message bot-message">Hello! I am Qwen2.5-1.5B. Send a message to test my responses before you deploy to the Samsung M12!</div>
        </div>
        <div id="input-container">
            <input type="text" id="user-input" placeholder="Type your message here..." autocomplete="off">
            <button id="send-btn">Send</button>
        </div>
    </div>

    <script>
        const messagesDiv = document.getElementById('messages');
        const userInput = document.getElementById('user-input');
        const sendBtn = document.getElementById('send-btn');

        function appendMessage(sender, text) {
            const msgDiv = document.createElement('div');
            msgDiv.className = `message ${sender}-message`;
            msgDiv.textContent = text;
            messagesDiv.appendChild(msgDiv);
            messagesDiv.scrollTop = messagesDiv.scrollHeight;
            return msgDiv;
        }

        async function sendMessage() {
            const text = userInput.value.trim();
            if (!text) return;

            // Add user message
            appendMessage('user', text);
            userInput.value = '';
            
            // Disable input while generating
            userInput.disabled = true;
            sendBtn.disabled = true;

            // Add loading message
            const loadingMsg = appendMessage('bot', 'Generating reply...');
            loadingMsg.classList.add('loading');

            try {
                const response = await fetch('/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ message: text })
                });
                
                const data = await response.json();
                
                // Remove loading and show actual response
                messagesDiv.removeChild(loadingMsg);
                if (data.error) {
                    appendMessage('bot', `Error: ${data.error}`);
                } else {
                    appendMessage('bot', data.reply);
                }
            } catch (err) {
                messagesDiv.removeChild(loadingMsg);
                appendMessage('bot', `Connection error: ${err.message}`);
            }

            // Re-enable input
            userInput.disabled = false;
            sendBtn.disabled = false;
            userInput.focus();
        }

        sendBtn.addEventListener('click', sendMessage);
        userInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') sendMessage();
        });
    </script>
</body>
</html>
"""

def load_model():
    global model, tokenizer
    print(f"Loading Qwen2.5-1.5B-Instruct on {device}...")
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
            low_cpu_mem_usage=True
        )
        if device == "cpu":
            model = model.to(device)
        print("Model loaded successfully! Ready for requests.")
    except Exception as e:
        print(f"Error loading model: {e}")

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/chat", methods=["POST"])
def chat():
    if model is None or tokenizer is None:
        return jsonify({"error": "Model is still loading, please wait..."}), 503

    data = request.json
    user_message = data.get("message", "")
    
    if not user_message:
        return jsonify({"error": "No message provided"}), 400

    try:
        # Create a simple prompt template
        messages = [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": user_message}
        ]
        
        # Format the chat using tokenizer's built-in chat template
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(device)
        
        # Generate response
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
            
        # Extract the generated part (ignoring the prompt)
        generated_ids = outputs[0][inputs.input_ids.shape[1]:]
        reply = tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        return jsonify({"reply": reply.strip()})
        
    except Exception as e:
        print(f"Error generating response: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Start model loading in background so the server can start immediately
    threading.Thread(target=load_model, daemon=True).start()
    
    print("\n" + "="*50)
    print("Starting Laptop Test Server...")
    print("Open http://127.0.0.1:5000 in your browser to test!")
    print("="*50 + "\n")
    
    app.run(host="127.0.0.1", port=5000)
