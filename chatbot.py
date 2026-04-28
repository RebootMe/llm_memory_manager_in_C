import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import psutil
import os

def get_memory_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024

# load model and tokenizer
print("Loading GPT-2...")
mem_before = get_memory_mb()
print(f"Memory before loading: {mem_before:.1f} MB")

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2LMHeadModel.from_pretrained('gpt2')
model.eval()

mem_after = get_memory_mb()
print(f"Memory after loading: {mem_after:.1f} MB")
print(f"Memory used by model: {mem_after - mem_before:.1f} MB")
print(f"\nFor comparison - your C memory manager: 7 MB")
print("-" * 40)

def chat(prompt, max_new_tokens=50):
    inputs = tokenizer.encode(prompt, return_tensors='pt')
    
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response

# simple chat loop
print("\nGPT-2 Chatbot (type 'quit' to exit)")
print("-" * 40)

while True:
    user_input = input("\nYou: ")
    if user_input.lower() == 'quit':
        break
    
    response = chat(user_input)
    print(f"\nGPT-2: {response}")