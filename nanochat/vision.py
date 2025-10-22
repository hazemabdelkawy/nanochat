"""
Vision components for VLM support.
- DINOv3 small vision encoder
- Perceiver resampler for vision-language projection
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOv3Small(nn.Module):
    """
    DINOv3 Small vision encoder.
    Uses Vision Transformer architecture with DINOv3-specific features.

    DINOv3 Small specs:
    - Image size: 518x518 (can be adapted)
    - Patch size: 14x14
    - Embed dim: 384
    - Depth: 12 layers
    - Num heads: 6
    - Output: patch tokens (no [CLS] token by default in DINOv3)
    """

    def __init__(
        self,
        img_size=518,
        patch_size=14,
        in_chans=3,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.embed_dim = embed_dim

        # Patch embedding
        self.patch_embed = nn.Conv2d(
            in_chans, embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        # Positional embedding (learnable)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, embed_dim)
        )

        # Transformer blocks
        self.blocks = nn.ModuleList([
            VisionTransformerBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                norm_layer=norm_layer,
            )
            for _ in range(depth)
        ])

        # Final norm
        self.norm = norm_layer(embed_dim)

        self.init_weights()

    def init_weights(self):
        # Initialize patch embedding
        w = self.patch_embed.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        # Initialize positional embedding
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Initialize transformer blocks
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) image tensor
        Returns:
            (B, num_patches, embed_dim) patch features
        """
        B = x.shape[0]

        # Patch embedding: (B, C, H, W) -> (B, embed_dim, H/P, W/P)
        x = self.patch_embed(x)

        # Flatten: (B, embed_dim, H/P, W/P) -> (B, embed_dim, num_patches)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)

        # Add positional embedding
        x = x + self.pos_embed

        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final norm
        x = self.norm(x)

        return x


class VisionTransformerBlock(nn.Module):
    """Standard Vision Transformer block with attention and MLP."""

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop=0.0,
        attn_drop=0.0,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = nn.MultiheadAttention(
            dim,
            num_heads,
            dropout=attn_drop,
            bias=qkv_bias,
            batch_first=True,
        )
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(dim, mlp_hidden_dim, drop=drop)

    def forward(self, x):
        # Self-attention with residual
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)
        x = x + attn_out

        # MLP with residual
        x = x + self.mlp(self.norm2(x))

        return x


class MLP(nn.Module):
    """Simple MLP with GELU activation."""

    def __init__(self, in_features, hidden_features, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class PerceiverResampler(nn.Module):
    """
    Perceiver Resampler for vision-language projection.

    Takes variable-length vision features and projects them to a fixed number
    of visual tokens using cross-attention with learnable queries.

    This is similar to the approach used in Flamingo and other VLMs.
    """

    def __init__(
        self,
        vision_dim,
        language_dim,
        num_latents=64,  # Number of output visual tokens
        depth=6,         # Number of resampler layers
        num_heads=8,
        head_dim=64,
    ):
        super().__init__()
        self.num_latents = num_latents
        self.vision_dim = vision_dim
        self.language_dim = language_dim

        dim = num_heads * head_dim

        # Learnable query tokens
        self.latents = nn.Parameter(torch.randn(num_latents, dim))

        # Input projection from vision_dim to internal dim
        self.vision_proj = nn.Linear(vision_dim, dim)

        # Perceiver layers
        self.layers = nn.ModuleList([
            PerceiverLayer(dim=dim, num_heads=num_heads, head_dim=head_dim)
            for _ in range(depth)
        ])

        # Output projection to language_dim
        self.output_proj = nn.Linear(dim, language_dim)

        self.init_weights()

    def init_weights(self):
        nn.init.trunc_normal_(self.latents, std=0.02)
        nn.init.xavier_uniform_(self.vision_proj.weight)
        nn.init.zeros_(self.vision_proj.bias)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, vision_features):
        """
        Args:
            vision_features: (B, N, vision_dim) - vision patch features from encoder
        Returns:
            (B, num_latents, language_dim) - fixed number of visual tokens for LLM
        """
        B = vision_features.shape[0]

        # Project vision features to internal dimension
        x = self.vision_proj(vision_features)  # (B, N, dim)

        # Expand learnable queries for batch
        latents = self.latents.unsqueeze(0).expand(B, -1, -1)  # (B, num_latents, dim)

        # Apply perceiver layers
        for layer in self.layers:
            latents = layer(latents, x)

        # Project to language model dimension
        output = self.output_proj(latents)  # (B, num_latents, language_dim)

        return output


class PerceiverLayer(nn.Module):
    """
    Single Perceiver layer with cross-attention and self-attention.
    """

    def __init__(self, dim, num_heads, head_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

        # Cross-attention: latents attend to vision features
        self.cross_attn = nn.MultiheadAttention(
            dim,
            num_heads,
            batch_first=True,
        )

        # Self-attention: latents attend to each other
        self.self_attn = nn.MultiheadAttention(
            dim,
            num_heads,
            batch_first=True,
        )

        # MLP
        self.mlp = MLP(dim, dim * 4)

    def forward(self, latents, context):
        """
        Args:
            latents: (B, num_latents, dim) - learnable queries
            context: (B, N, dim) - vision features to attend to
        Returns:
            (B, num_latents, dim) - updated latents
        """
        # Cross-attention: latents attend to vision context
        latents_norm = self.norm1(latents)
        context_norm = self.norm1(context)
        attn_out, _ = self.cross_attn(
            latents_norm, context_norm, context_norm, need_weights=False
        )
        latents = latents + attn_out

        # Self-attention: latents attend to each other
        latents_norm = self.norm2(latents)
        attn_out, _ = self.self_attn(
            latents_norm, latents_norm, latents_norm, need_weights=False
        )
        latents = latents + attn_out

        # MLP
        latents = latents + self.mlp(self.norm3(latents))

        return latents


def preprocess_image(image, target_size=518):
    """
    Preprocess PIL Image or numpy array for DINOv3.

    Args:
        image: PIL Image or numpy array (H, W, C) in [0, 255]
        target_size: int, target image size (default 518 for DINOv3)

    Returns:
        torch.Tensor (1, 3, target_size, target_size) normalized image
    """
    import torchvision.transforms as transforms
    from PIL import Image

    # Convert to PIL if needed
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    # DINOv3 normalization (ImageNet stats)
    transform = transforms.Compose([
        transforms.Resize(target_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(target_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    img_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    return img_tensor
