#!/usr/bin/env python3
"""
Example usage of the VLM (Vision Language Model) capabilities in nanochat.

This example demonstrates how to:
1. Initialize a VLM model
2. Process images with the vision encoder
3. Generate text based on image content
"""

import torch
from PIL import Image
from nanochat.gpt import VLMConfig, VLM
from nanochat.vision import preprocess_image
from nanochat.tokenizer import get_tokenizer
from nanochat.engine import Engine

def create_vlm_model():
    """Create a VLM model with default configuration."""

    # Configure the VLM
    config = VLMConfig(
        # Language model settings
        sequence_len=2048,
        vocab_size=50304,
        n_layer=12,
        n_head=6,
        n_kv_head=6,
        n_embd=768,
        # Vision settings (DINOv3 small)
        vision_enabled=True,
        vision_img_size=518,
        vision_patch_size=14,
        vision_embed_dim=384,
        vision_depth=12,
        vision_num_heads=6,
        # Perceiver resampler settings
        num_visual_tokens=64,  # Number of visual tokens
        resampler_depth=6,
        resampler_num_heads=8,
        resampler_head_dim=64,
    )

    # Create model
    model = VLM(config)
    model.init_weights()

    return model


def example_image_captioning():
    """Example: Generate a caption for an image."""

    # Initialize model and tokenizer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = create_vlm_model()
    model = model.to(device)
    model.eval()

    tokenizer = get_tokenizer()
    engine = Engine(model, tokenizer)

    # Load an example image (replace with your own image path)
    # For this example, create a dummy image
    image = Image.new('RGB', (518, 518), color='blue')

    # Preprocess image
    image_tensor = preprocess_image(image).to(device)

    # Encode image to visual tokens
    print("Encoding image...")
    with torch.inference_mode():
        visual_tokens = model.encode_images(image_tensor)
    print(f"Image encoded to {visual_tokens.shape[1]} visual tokens")

    # Create a prompt
    prompt = "Describe this image in detail:"
    bos = tokenizer.get_bos_token_id()
    user_start = tokenizer.encode_special("<|user_start|>")
    user_end = tokenizer.encode_special("<|user_end|>")
    assistant_start = tokenizer.encode_special("<|assistant_start|>")

    # Build conversation tokens
    conversation_tokens = [bos, user_start]
    conversation_tokens.extend(tokenizer.encode(prompt))
    conversation_tokens.extend([user_end, assistant_start])

    # Generate response
    print("Generating response...")
    generated_text = []

    with torch.inference_mode():
        # Use the engine to generate with images
        for token_column, token_masks in engine.generate(
            conversation_tokens,
            num_samples=1,
            max_tokens=256,
            temperature=0.7,
            top_k=50,
            images=[image]  # Pass PIL images
        ):
            token = token_column[0]
            decoded = tokenizer.decode([token])
            generated_text.append(decoded)
            print(decoded, end='', flush=True)

            # Stop at assistant_end or bos
            assistant_end = tokenizer.encode_special("<|assistant_end|>")
            if token == assistant_end or token == bos:
                break

    print("\n\nGeneration complete!")
    return ''.join(generated_text)


def example_visual_question_answering():
    """Example: Answer questions about an image."""

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = create_vlm_model()
    model = model.to(device)
    model.eval()

    tokenizer = get_tokenizer()

    # Load image
    image = Image.new('RGB', (518, 518), color='red')
    image_tensor = preprocess_image(image).to(device)

    # Encode image once
    with torch.inference_mode():
        visual_tokens = model.encode_images(image_tensor)

    # Ask multiple questions about the same image
    questions = [
        "What objects are in this image?",
        "What is the dominant color?",
        "Describe the scene.",
    ]

    bos = tokenizer.get_bos_token_id()
    user_start = tokenizer.encode_special("<|user_start|>")
    user_end = tokenizer.encode_special("<|user_end|>")
    assistant_start = tokenizer.encode_special("<|assistant_start|>")
    assistant_end = tokenizer.encode_special("<|assistant_end|>")

    for question in questions:
        print(f"\nQ: {question}")

        # Build prompt
        tokens = [bos, user_start]
        tokens.extend(tokenizer.encode(question))
        tokens.extend([user_end, assistant_start])
        tokens_tensor = torch.tensor([tokens], dtype=torch.long, device=device)

        # Generate answer
        print("A: ", end='', flush=True)
        with torch.inference_mode():
            logits = model.forward(tokens_tensor, visual_tokens=visual_tokens)
            # Sample from logits (simple greedy decoding)
            next_token = logits[0, -1].argmax().item()

            generated = []
            for _ in range(100):
                decoded = tokenizer.decode([next_token])
                generated.append(decoded)
                print(decoded, end='', flush=True)

                if next_token == assistant_end or next_token == bos:
                    break

                # Continue generation
                tokens.append(next_token)
                tokens_tensor = torch.tensor([tokens], dtype=torch.long, device=device)
                logits = model.forward(tokens_tensor, visual_tokens=visual_tokens)
                next_token = logits[0, -1].argmax().item()

        print()


if __name__ == "__main__":
    print("=" * 60)
    print("NanoChat VLM Example")
    print("=" * 60)

    print("\n1. Image Captioning Example")
    print("-" * 60)
    example_image_captioning()

    print("\n2. Visual Question Answering Example")
    print("-" * 60)
    example_visual_question_answering()

    print("\n" + "=" * 60)
    print("Examples complete!")
