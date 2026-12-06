"""Depth Anything V2 monocular depth wrapper via HuggingFace transformers."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .base_depth import DepthEstimator


class DepthAnythingV2Estimator(DepthEstimator):
    """Runs Depth Anything V2 on CUDA (FP16 autocast) or CPU."""

    is_disparity: bool = True

    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: str = "auto",
    ) -> None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model_id = model_id
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, rgb_uint8: np.ndarray) -> np.ndarray:
        """Return relative inverse-depth (disparity) float32 array of shape [H, W]."""
        h, w = rgb_uint8.shape[:2]
        pil_img = Image.fromarray(rgb_uint8, mode="RGB")
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        if self.device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                outputs = self.model(**inputs)
        else:
            outputs = self.model(**inputs)

        pred = outputs.predicted_depth.float()  # [1, h', w']
        pred = F.interpolate(
            pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
        ).squeeze(0).squeeze(0)
        return pred.cpu().numpy().astype(np.float32)
