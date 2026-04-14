"""
Learnable Sobel Edge Detection Layer

Extracts edge information from images to enhance boundary details
in the defect generation process.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnableSobelLayer(nn.Module):
    """Sobel edge detection layer with fixed (non-learnable) kernels."""

    def __init__(self):
        super().__init__()
        kernel_v = [[0, -1, 0],
                    [0,  0, 0],
                    [0,  1, 0]]
        kernel_h = [[0,  0, 0],
                    [-1, 0, 1],
                    [0,  0, 0]]
        kernel_h = torch.FloatTensor(kernel_h).unsqueeze(0).unsqueeze(0)
        kernel_v = torch.FloatTensor(kernel_v).unsqueeze(0).unsqueeze(0)
        self.weight_h = nn.Parameter(data=kernel_h, requires_grad=False)
        self.weight_v = nn.Parameter(data=kernel_v, requires_grad=False)

    def get_gray(self, x: torch.Tensor) -> torch.Tensor:
        """Convert RGB image to grayscale."""
        gray_coeffs = [65.738, 129.057, 25.064]
        convert = x.new_tensor(gray_coeffs).view(1, 3, 1, 1) / 256
        x_gray = x.mul(convert).sum(dim=1)
        return x_gray.unsqueeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W] input image tensor
        Returns:
            edge: [B, 1, H, W] edge detection result
        """
        if x.shape[1] == 3:
            x = self.get_gray(x)

        weight_v = self.weight_v.to(x.dtype)
        weight_h = self.weight_h.to(x.dtype)

        x_v = F.conv2d(x, weight_v, padding=1)
        x_h = F.conv2d(x, weight_h, padding=1)
        x = torch.sqrt(torch.pow(x_v, 2) + torch.pow(x_h, 2) + 1e-6)

        return x
