"""Grad-CAM visual explainability utilities for spoilage localization."""

import cv2
import numpy as np
import torch
import torch.nn as nn


class GradCAM:
    """Compute class-discriminative activation heatmaps via forward/backward hooks."""

    def __init__(self, model: nn.Module, target_layer: nn.Module, device: torch.device):
        self.model = model
        self.target_layer = target_layer
        self.device = device
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        def fwd_hook(_module, _inp, out):
            self.activations = out.detach()

        def bwd_hook(_module, _gin, gout):
            self.gradients = gout[0].detach()

        self.target_layer.register_forward_hook(fwd_hook)
        self.target_layer.register_full_backward_hook(bwd_hook)

    def generate_heatmap(self, input_tensor: torch.Tensor, target_class: int | None = None) -> np.ndarray:
        """Return normalized [0, 1] Grad-CAM heatmap aligned to input spatial dimensions."""
        self.model.eval()
        tensor = input_tensor.to(self.device)
        logits = self.model(tensor)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())

        self.model.zero_grad()
        logits[0, target_class].backward()

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.relu(torch.sum(weights * self.activations, dim=1, keepdim=True))
        cam_np = cam.squeeze().cpu().numpy()
        cam_np = cv2.resize(cam_np, (tensor.shape[3], tensor.shape[2]))
        if np.max(cam_np) > 0:
            cam_np = (cam_np - np.min(cam_np)) / (np.max(cam_np) - np.min(cam_np))
        return cam_np


def overlay_heatmap(rgb_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a JET-colormapped Grad-CAM heatmap onto an RGB image."""
    colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return np.uint8((1.0 - alpha) * rgb_image + alpha * colored)
