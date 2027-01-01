import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, target_layer=None):
        if target_layer is None:
            raise ValueError(
                "GradCAM received target_layer=None. "
                "ViT-B/16 uses AttentionRollout, not GradCAM. "
                "Check supports_gradcam() before constructing GradCAM."
            )
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Hook the target layer
        self._hooks = [
            self.target_layer.register_forward_hook(self.save_activation),
            self.target_layer.register_full_backward_hook(self.save_gradient),
        ]

    def remove(self):
        """Detach from the model. Without this, every request would add two more hooks."""
        for hook in self._hooks:
            hook.remove()

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor, class_idx=None):
        b, c, h, w = input_tensor.size()

        # Forward pass
        self.model.eval()
        logits = self.model(input_tensor)

        if class_idx is None:
            class_idx = logits.argmax(dim=-1).item()

        score = logits[0, class_idx]

        # Backward pass
        self.model.zero_grad()
        score.backward()

        # Get gradients and activations
        gradients = self.gradients[0]
        activations = self.activations[0]

        # Global average pooling on gradients
        weights = torch.mean(gradients, dim=(1, 2))

        # Apply weights to activations
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)
        for i, w_i in enumerate(weights):
            cam += w_i * activations[i]

        cam = F.relu(cam)
        cam = cv2.resize(cam.detach().cpu().numpy(), (w, h))

        # Normalize
        cam = cam - np.min(cam)
        cam = cam / (np.max(cam) + 1e-8)
        return cam
