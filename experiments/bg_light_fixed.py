"""Fixed, single-image Gray and Adapt cues for the BG intensity stem."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F


@torch.no_grad()
def gray_map(rgb):
    """OpenCV contrast-preserving decolorization, one RGB image at a time."""
    images = rgb.detach().float().clamp(0., 1.).mul(255).round().byte().permute(0, 2, 3, 1)
    outputs = []
    for image in images.cpu().numpy():
        bgr = np.ascontiguousarray(image[..., ::-1])
        # The decolor optimization can be singular on tiny or rank-deficient
        # images, returning solid white even for black or a grayscale ramp.
        gray = cv2.decolor(bgr)[0] if min(bgr.shape[:2]) >= 3 else None
        if gray is None or gray.min() == gray.max():
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        outputs.append(gray)
    return torch.from_numpy(np.stack(outputs)[:, None]).to(rgb).div_(255.)


def linear_luminance(rgb):
    """Linear relative Y (D65) from sRGB values in [0, 1]."""
    x = (rgb if rgb.dtype == torch.float64 else rgb.float()).clamp(0., 1.)
    linear = torch.where(x <= .04045, x / 12.92, ((x + .055) / 1.055).pow(2.4))
    r, g, b = linear.split(1, dim=1)
    return .2126729 * r + .7151522 * g + .0721750 * b


def _blur(y, sigma):
    """Separable Gaussian with OpenCV's REFLECT_101, also for small crops."""
    radius = 4 * sigma
    offsets = torch.arange(-radius, radius + 1, device=y.device, dtype=y.dtype)
    kernel = torch.softmax(-.5 * (offsets / sigma).square(), dim=0)
    for axis in (-1, -2):
        length = y.shape[axis]
        if length == 1:
            continue
        period = 2 * (length - 1)
        index = torch.arange(-radius, length + radius, device=y.device).remainder(period)
        padded = y.index_select(axis, torch.minimum(index, period - index))
        weights = kernel.view(1, 1, 1, -1) if axis == -1 else kernel.view(1, 1, -1, 1)
        y = F.conv2d(padded, weights)
    return y


def adapt_maps(rgb):
    """Separate Naka–Rushton responses to near, wider and scene backgrounds."""
    y = linear_luminance(rgb)
    backgrounds = (_blur(y, 2), _blur(y, 10), y.mean((-2, -1), keepdim=True))
    # The offset is one 8-bit sRGB code near black, converted to linear light.
    return torch.cat([y / (y + b + .00030353) for b in backgrounds], dim=1).to(rgb.dtype)
