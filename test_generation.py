import torch
from transformers import pipeline

def test_gpt2_loading():
    print("Loading GPT-2 model...")
    try:
        generator = pipeline('text-generation', model='gpt2')
        print("Model loaded successfully.")
        
        print("Generating test text...")
        # Updated to use max_new_tokens and fix padding/truncation warnings
        result = generator(
            "Hello, world!", 
            max_new_tokens=20, 
            num_return_sequences=1,
            truncation=True,
            pad_token_id=50256
        )
        print("Generation result:", result)
        print("Test PASSED.")
    except Exception as e:
        print(f"Test FAILED: {e}")

if __name__ == "__main__":
    test_gpt2_loading()
