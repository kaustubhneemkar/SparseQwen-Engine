import json

# Read tokenizer.json with UTF-8 encoding (critical fix)
with open('tokenizer.json', encoding='utf-8') as f:
    tok = json.load(f)
vocab = tok.get('model', {}).get('vocab', {})
print(f'Vocab size: {len(vocab)}')

# Check known Qwen tokens
hello_id = vocab.get('Hello') or vocab.get('\u0120Hello') or vocab.get('hello')
print(f"'Hello' token id: {hello_id}")  # Should be ~13225, not None
print('First 5 vocab entries:', list(vocab.items())[:5])
