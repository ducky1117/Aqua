"""Abstract interface for depth estimators."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class DepthEstimator(ABC):
    """Base interface returning a relative depth or disparity map matching image HxW."""

    is_disparity: bool = True

    @abstractmethod
    def predict(self, rgb_uint8: np.ndarray) -> np.ndarray:
        """Predict raw depth/disparity float32 [H, W] from display-referred RGB uint8."""
