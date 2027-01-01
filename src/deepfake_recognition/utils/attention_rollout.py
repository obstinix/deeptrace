import math

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


class AttentionRollout:
    def __init__(self, model: nn.Module, head_fusion: str = "mean",
                 discard_ratio: float = 0.9):
        self.model         = model
        self.head_fusion   = head_fusion
        self.discard_ratio = discard_ratio
        self._attention_weights: list[torch.Tensor] = []

    def _listen(self, attention: nn.Module):
        def hook(_module, _input, qkv):
            batch, tokens, _ = qkv.shape
            q, k, _ = qkv.reshape(batch, tokens, 3, attention.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
            q, k = attention.q_norm(q), attention.k_norm(k)
            weights = (q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])).softmax(dim=-1)
            self._attention_weights.append(weights.detach())
        return hook

    def __call__(self, input_tensor: torch.Tensor) -> np.ndarray:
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
        result = torch.eye(
            self._attention_weights[0].size(-1),
            device=self._attention_weights[0].device,
        )

        for attn in self._attention_weights:
            if self.head_fusion == "mean":
                attn = attn.mean(dim=1)
            elif self.head_fusion == "max":
                attn = attn.max(dim=1).values
            elif self.head_fusion == "min":
                attn = attn.min(dim=1).values
            else:
                raise ValueError(f"Unknown head_fusion: {self.head_fusion}")

            attn = attn[0]

            flat       = attn.flatten().cpu()
            threshold  = flat.kthvalue(int(self.discard_ratio * flat.numel())).values
            attn[attn < threshold.to(attn.device)] = 0.0

            attn  = attn + torch.eye(attn.size(0), device=attn.device)
            attn  = attn / attn.sum(dim=-1, keepdim=True)

            result = attn @ result

        mask = result[0, 1:]

        n_patches = int(math.sqrt(mask.size(0)))
        mask = mask.reshape(n_patches, n_patches)

        mask = mask - mask.min()
        if mask.max() > 0:
            mask = mask / mask.max()

        return mask.cpu().numpy()

    @staticmethod
    def overlay(image: Image.Image, mask: np.ndarray,
                alpha: float = 0.5,
                colormap: str = "jet") -> Image.Image:
        import matplotlib
        cmap = matplotlib.colormaps[colormap]

        mask_img = Image.fromarray((mask * 255).astype(np.uint8)).resize(
            image.size, resample=Image.BILINEAR
        )
        mask_arr = np.array(mask_img, dtype=np.float32) / 255.0

        heatmap = (cmap(mask_arr)[:, :, :3] * 255).astype(np.uint8)
        heat_img = Image.fromarray(heatmap).convert("RGB")

        orig_rgb = image.convert("RGB")
        blended  = Image.blend(orig_rgb, heat_img, alpha=alpha)
        return blended
