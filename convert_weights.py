import torch
from transformers import GPT2Model

print("Loading GPT-2 from Hugging Face...")
model = GPT2Model.from_pretrained("gpt2")
model.eval()

with open("gpt2_weights.bin", "wb") as f:
    for layer_idx in range(12):
        layer = model.h[layer_idx]
        tensors = [
            layer.ln_1.weight,
            layer.ln_1.bias,
            layer.attn.c_attn.weight,
            layer.attn.c_attn.bias,
            layer.attn.c_proj.weight,
            layer.attn.c_proj.bias,
            layer.ln_2.weight,
            layer.ln_2.bias,
            layer.mlp.c_fc.weight,
            layer.mlp.c_fc.bias,
            layer.mlp.c_proj.weight,
            layer.mlp.c_proj.bias,
        ]
        for t in tensors:
            arr = t.detach().numpy().astype('float32').flatten()
            f.write(arr.tobytes())
        print(f"Layer {layer_idx+1} written")

print("Done! Saved to gpt2_weights.bin")