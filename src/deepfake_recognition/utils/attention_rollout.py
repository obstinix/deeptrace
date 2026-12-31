"""
src/deepfake_recognition/utils/attention_rollout.py

Attention Rollout for ViT-B/16.
Reference: Abnar & Zuidema, "Quantifying Attention Flow in Transformers" (2020)
           https://arxiv.org/abs/2005.00928

Usage:
    rollout = AttentionRollout(model)
    mask    = rollout(input_tensor)   # shape: (H, W) float32 numpy array
    overlay = rollout.overlay(original_pil_image, mask)
"""
import math
from typing import List

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


class AttentionRollout:
    """
    Hooks into the attention weight tensors of a timm ViT-B/16 model
    and computes Attention Rollout across all transformer blocks.
    """

    def __init__(self, model: nn.Module, head_fusion: str = "mean",
                 discard_ratio: float = 0.9):
        """
        Args:
            model:         A timm vit_base_patch16_224 with num_classes=2
            head_fusion:   How to merge multi-head attention: "mean" | "max" | "min"
            discard_ratio: Fraction of lowest attention weights to zero out
                           before rollout. Reduces noise. Range: [0.0, 1.0)
        """
        self.model         = model
        self.head_fusion   = head_fusion
        self.discard_ratio = discard_ratio
        self._attention_weights: List[torch.Tensor] = []

    def _listen(self, attention: nn.Module):
        """Work out the attention of one layer from its own query, key and value output.

        The layer itself is not changed. timm uses a fused attention function that never exposes the weights.
        """
        def hook(_module, _input, qkv):
            batch, tokens, _ = qkv.shape
            q, k, _ = qkv.reshape(batch, tokens, 3, attention.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
            q, k = attention.q_norm(q), attention.k_norm(k)
            weights = (q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])).softmax(dim=-1)
            self._attention_weights.append(weights.detach())
        return hook

    def __call__(self, input_tensor: torch.Tensor) -> np.ndarray:
        """
        Run the model on input_tensor and return an attention heatmap.

        Args:
            input_tensor: Shape (1, 3, 224, 224), normalised, on the model's device.

        Returns:
            numpy array of shape (14, 14) with values in [0, 1].
            Upscale to (224, 224) before overlaying on the image.
        """
        self._attention_weights = []
        self.model.eval()
        hooks = [block.attn.qkv.register_forward_hook(self._listen(block.attn)) for block in self.model.blocks]
        try:
            with torch.no_grad():
                self.model(input_tensor)
        finally:
            for hook in hooks:
                hook.remove()
        return self._rollout()

    def _rollout(self) -> np.ndarray:
        # Each tensor: (B, num_heads, num_tokens, num_tokens)
        # For ViT-B/16: num_heads=12, num_tokens=197 (1 cls + 196 patches)
        result = torch.eye(
            self._attention_weights[0].size(-1),
            device=self._attention_weights[0].device,
        )

        for attn in self._attention_weights:
            # Fuse heads
            if self.head_fusion == "mean":
                attn = attn.mean(dim=1)          # (B, N, N)
            elif self.head_fusion == "max":
                attn = attn.max(dim=1).values
            elif self.head_fusion == "min":
                attn = attn.min(dim=1).values
            else:
                raise ValueError(f"Unknown head_fusion: {self.head_fusion}")

            attn = attn[0]                       # single image: (N, N)

            # Discard lowest-attention tokens
            flat       = attn.flatten().cpu()
            threshold  = flat.kthvalue(int(self.discard_ratio * flat.numel())).values
            attn[attn < threshold.to(attn.device)] = 0.0

            # Add identity (residual connection accounts for skip connections)
            attn  = attn + torch.eye(attn.size(0), device=attn.device)
            attn  = attn / attn.sum(dim=-1, keepdim=True)

            result = attn @ result

        # Extract CLS token row → patch attention scores
        # result[0] = how much the CLS token attends to each patch
        mask = result[0, 1:]                     # (196,) — skip CLS itself

        # Reshape to grid
        n_patches = int(math.sqrt(mask.size(0)))  # 14 for ViT-B/16
        mask = mask.reshape(n_patches, n_patches)

        # Normalise to [0, 1]
        mask = mask - mask.min()
        if mask.max() > 0:
            mask = mask / mask.max()

        return mask.cpu().numpy()

    @staticmethod
    def overlay(image: Image.Image, mask: np.ndarray,
                alpha: float = 0.5,
                colormap: str = "jet") -> Image.Image:
        """
        Overlay the attention mask on the original PIL image.

        Args:
            image:    Original PIL image (any size)
            mask:     Attention mask array (14×14 from rollout)
            alpha:    Blend weight for the heatmap overlay
            colormap: matplotlib colormap name

        Returns:
            PIL Image with the heatmap blended in
        """
        import matplotlib
        cmap = matplotlib.colormaps[colormap]

        # Upsample mask to image size
        mask_img = Image.fromarray((mask * 255).astype(np.uint8)).resize(
            image.size, resample=Image.BILINEAR
        )
        mask_arr = np.array(mask_img, dtype=np.float32) / 255.0

        # Apply colormap
        heatmap = (cmap(mask_arr)[:, :, :3] * 255).astype(np.uint8)
        heat_img = Image.fromarray(heatmap).convert("RGB")

        # Blend
        orig_rgb = image.convert("RGB")
        blended  = Image.blend(orig_rgb, heat_img, alpha=alpha)
        return blended
