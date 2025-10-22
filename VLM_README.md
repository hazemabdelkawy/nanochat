# Vision Language Model (VLM) Support in NanoChat

This document describes the Vision Language Model capabilities added to nanochat, enabling the model to process and understand images alongside text.

## Overview

The VLM extension adds vision capabilities to nanochat using:
- **DINOv3 Small** as the vision encoder
- **Perceiver Resampler** for vision-language projection

## Architecture

### Components

1. **Vision Encoder (DINOv3 Small)**
   - Image size: 518×518 pixels
   - Patch size: 14×14
   - Embedding dimension: 384
   - Depth: 12 transformer layers
   - Attention heads: 6
   - Extracts visual features from images

2. **Perceiver Resampler**
   - Compresses variable-length vision features into fixed-size tokens
   - Number of output tokens: 64 (configurable)
   - Depth: 6 layers
   - Projects vision features to language model dimension

3. **Language Model**
   - Standard GPT architecture
   - Visual tokens are prepended to text embeddings
   - Full cross-attention between vision and language

## Usage

### 1. Web UI

The web UI now supports image uploads:

1. Click the image icon (📷) next to the input box
2. Select an image file (JPG, PNG, etc.)
3. The image preview will appear above the text input
4. Type your question or leave it blank for automatic captioning
5. Click send to generate a response

**Example prompts:**
- "Describe this image in detail"
- "What objects do you see?"
- "What is the main subject of this image?"
- Leave blank for auto-caption: "Describe this image."

### 2. Python API

```python
from PIL import Image
from nanochat.gpt import VLMConfig, VLM
from nanochat.vision import preprocess_image
from nanochat.engine import Engine
from nanochat.tokenizer import get_tokenizer

# Create VLM model
config = VLMConfig(
    n_embd=768,
    n_layer=12,
    n_head=6,
    vision_enabled=True,
    num_visual_tokens=64
)

model = VLM(config)
model.init_weights()
model.eval()

# Load and preprocess image
image = Image.open("example.jpg")
engine = Engine(model, get_tokenizer())

# Generate caption
tokens = [...]  # Your prompt tokens
for token_col, _ in engine.generate(
    tokens,
    images=[image],  # Pass PIL images
    max_tokens=256
):
    # Process generated tokens
    pass
```

### 3. REST API

The `/chat/completions` endpoint now accepts an `images` field:

```bash
curl -X POST http://localhost:8000/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Describe this image"}
    ],
    "images": ["data:image/jpeg;base64,/9j/4AAQSkZJRg..."],
    "temperature": 0.7,
    "max_tokens": 256
  }'
```

**Request format:**
- `images`: Array of base64-encoded images (with or without data URL prefix)
- Images are associated with the conversation, not individual messages
- Typically sent with the first user message

## Configuration

### VLMConfig Parameters

```python
VLMConfig(
    # Language model settings
    sequence_len=2048,
    vocab_size=50304,
    n_layer=12,
    n_head=6,
    n_embd=768,

    # Vision encoder (DINOv3)
    vision_enabled=True,
    vision_img_size=518,
    vision_patch_size=14,
    vision_embed_dim=384,
    vision_depth=12,
    vision_num_heads=6,

    # Perceiver resampler
    num_visual_tokens=64,
    resampler_depth=6,
    resampler_num_heads=8,
    resampler_head_dim=64,
)
```

### Key Parameters

- `num_visual_tokens`: Number of visual tokens to project (default: 64)
  - Lower = faster inference, less visual detail
  - Higher = more visual detail, slower inference

- `vision_img_size`: Input image size (default: 518 for DINOv3)
  - Images are resized and center-cropped to this size

## Training

To train a VLM model:

1. **Prepare multimodal data**
   - Format: Vision-language pairs (image + text)
   - Store images separately and reference in conversation JSON

2. **Initialize from pretrained**
   ```python
   # Load pretrained language model
   lm_checkpoint = torch.load("base_model.pt")

   # Create VLM and load LM weights
   vlm = VLM(vlm_config)
   vlm.load_state_dict(lm_checkpoint, strict=False)

   # Vision encoder weights can be initialized from DINOv3
   # Or trained from scratch
   ```

3. **Train with vision-language loss**
   - Vision encoder can be frozen or fine-tuned
   - Perceiver resampler should be trained
   - Language model can be fine-tuned or frozen

## Image Processing

### Preprocessing

Images are automatically preprocessed:
```python
from nanochat.vision import preprocess_image

# From PIL Image
preprocessed = preprocess_image(pil_image)

# From numpy array
import numpy as np
img_array = np.array(pil_image)
preprocessed = preprocess_image(img_array)
```

**Preprocessing steps:**
1. Resize to 518×518 (bicubic interpolation)
2. Center crop
3. Normalize with ImageNet statistics:
   - Mean: [0.485, 0.456, 0.406]
   - Std: [0.229, 0.224, 0.225]
4. Convert to tensor

### Supported Formats

- JPEG, PNG, BMP, GIF (via PIL)
- RGB or RGBA (alpha channel is discarded)
- Any resolution (automatically resized)

## File Structure

```
nanochat/
├── vision.py              # Vision encoder and resampler
├── gpt.py                 # VLM class extending GPT
├── engine.py              # Updated for image inputs
├── tokenizer.py           # Added <|image|> token
├── ui.html                # Web UI with image upload
└── scripts/
    └── chat_web.py        # API with image support

examples/
└── vlm_example.py         # Usage examples
```

## Special Tokens

Added image placeholder token:
- `<|image|>`: Marks image position in conversation

This token is reserved but not currently used in the implementation (visual tokens are directly prepended to text embeddings).

## Performance Considerations

### Memory Usage

Visual tokens increase memory usage:
- 64 visual tokens ≈ 64 additional text tokens
- Vision encoder: ~22M parameters (DINOv3 small)
- Perceiver resampler: ~2-5M parameters (depends on config)

### Inference Speed

- Vision encoding: One-time cost per image (~50-100ms on GPU)
- Visual tokens are cached in KV cache like text tokens
- Generation speed: Similar to text-only (small overhead)

### Recommendations

- **Single GPU**: 64 visual tokens, bfloat16
- **Multiple GPUs**: Can increase num_visual_tokens for higher quality
- **CPU inference**: Reduce num_visual_tokens to 32-48

## Limitations

1. **Single image per conversation**
   - Current implementation supports one image per request
   - Image is associated with entire conversation, not per message

2. **No image generation**
   - Model can only understand images, not generate them

3. **Training required**
   - Vision components need training on vision-language data
   - Untrained model will produce poor results

4. **Resolution fixed**
   - Input images resized to 518×518
   - Very high or very low resolution images may lose quality

## Future Improvements

Potential enhancements:
- [ ] Multiple images per conversation
- [ ] Per-message image association
- [ ] Support for video inputs
- [ ] Dynamic resolution handling
- [ ] Image embeddings caching
- [ ] Pretrained vision encoder weights

## Examples

See `examples/vlm_example.py` for complete working examples:
- Image captioning
- Visual question answering
- Multi-turn conversation with images

## Citation

If you use this VLM implementation, consider citing:

```bibtex
@software{nanochat_vlm,
  title={NanoChat Vision Language Model},
  author={NanoChat Contributors},
  year={2025},
  note={DINOv3 + Perceiver Resampler for vision-language understanding}
}
```

## License

Same license as nanochat (see main README).
