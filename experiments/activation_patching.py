"""Patch final-token residual activations between paired factual prompts."""
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = 'Qwen/Qwen3-4B'
PAIRS = [('France', 'Italy', 'Paris', 'Rome'), ('Japan', 'Germany', 'Tokyo', 'Berlin'), ('Spain', 'Portugal', 'Madrid', 'Lisbon')]
torch.manual_seed(0)
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to('cuda').eval()
layers = model.model.layers

def encode(country):
    return tokenizer(f'The capital of {country} is', return_tensors='pt').to('cuda')

def target(word):
    ids = tokenizer.encode(' ' + word, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f'{word} is not a single token: {ids}')
    return ids[0]

results = []
with torch.inference_mode():
    for clean_country, corrupt_country, clean_city, corrupt_city in PAIRS:
        clean, corrupt = encode(clean_country), encode(corrupt_country)
        a, b = target(clean_city), target(corrupt_city)
        cached = {}
        handles = []
        for i, layer in enumerate(layers):
            def capture(module, args, output, i=i):
                hidden = output[0] if isinstance(output, tuple) else output
                cached[i] = hidden[:, -1, :].detach().clone()
            handles.append(layer.register_forward_hook(capture))
        clean_logits = model(**clean).logits[0, -1]
        for handle in handles: handle.remove()
        corrupt_logits = model(**corrupt).logits[0, -1]
        score = lambda logits: (logits[a] - logits[b]).item()
        patches = []
        for i, layer in enumerate(layers):
            def patch(module, args, output, i=i):
                hidden = output[0] if isinstance(output, tuple) else output
                changed = hidden.clone()
                changed[:, -1, :] = cached[i]
                return (changed, *output[1:]) if isinstance(output, tuple) else changed
            handle = layer.register_forward_hook(patch)
            logits = model(**corrupt).logits[0, -1]
            handle.remove()
            patches.append(score(logits))
        results.append({'clean_prompt': tokenizer.decode(clean.input_ids[0]), 'corrupt_prompt': tokenizer.decode(corrupt.input_ids[0]), 'target_tokens': [clean_city, corrupt_city], 'clean_logit_difference': score(clean_logits), 'corrupt_logit_difference': score(corrupt_logits), 'patched_logit_differences': patches})
print(json.dumps({'model': MODEL, 'device': torch.cuda.get_device_name(), 'metric': 'logit(clean city) - logit(corrupt city)', 'patch': 'replace final token hidden state after one layer, clean into corrupt', 'results': results}, indent=2, ensure_ascii=False))
