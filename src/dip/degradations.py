"""Controlled degradations generated from clean reference images.

Every function takes a clean uint8 image and a numpy Generator (seeded),
so the whole degraded dataset can be regenerated bit-for-bit.
"""
from __future__ import annotations

import numpy as np

from . import L
from .io_utils import to_uint8
from .spatial import gaussian_filter


def gaussian_noise(img, sigma: float, rng: np.random.Generator):
    """Additive zero-mean Gaussian noise: g = f + n,  n ~ N(0, sigma^2)."""
    return to_uint8(img.astype(np.float64) + rng.normal(0.0, sigma, img.shape))


def salt_and_pepper(img, density: float, rng: np.random.Generator):
    """Impulse noise: a fraction `density` of the pixels becomes 0 or 255 (half each)."""
    out = img.copy()
    r = rng.random(img.shape)
    out[r < density / 2] = 0
    out[(r >= density / 2) & (r < density)] = L - 1
    return out


def illumination_field(shape, strength: float, rng: np.random.Generator):
    """Smooth multiplicative shading field in [1-strength, 1]:
    a linear gradient in a random direction combined with a vignette
    (dark corners), like a lamp lighting one side of a page or a lens."""
    m, n = shape
    y, x = np.mgrid[0:m, 0:n]
    yn, xn = y / max(m - 1, 1) - 0.5, x / max(n - 1, 1) - 0.5
    theta = rng.uniform(0, 2 * np.pi)
    grad = xn * np.cos(theta) + yn * np.sin(theta)            # in [-0.71, 0.71]
    grad = (grad - grad.min()) / (grad.max() - grad.min())     # 0..1
    vign = 1 - (xn ** 2 + yn ** 2) / 0.5                       # 1 centre, 0 corners
    field = 0.6 * grad + 0.4 * vign
    field = (field - field.min()) / (field.max() - field.min())
    return 1.0 - strength * (1.0 - field)


def uneven_illumination(img, strength: float, rng: np.random.Generator):
    """g(x,y) = f(x,y) * i(x,y): image formation is illumination x reflectance."""
    return to_uint8(img.astype(np.float64) * illumination_field(img.shape, strength, rng))


def blur(img, sigma: float):
    """Gaussian blur (out-of-focus approximation), kernel size ~ 6 sigma."""
    size = int(2 * np.ceil(3 * sigma) + 1)
    return to_uint8(gaussian_filter(img, size, sigma, "reflect"))


def low_contrast(img, low: int = 60, high: int = 140):
    """Compress the intensity range [0,255] -> [low, high] (poor dynamic range)."""
    f = img.astype(np.float64) / (L - 1)
    return to_uint8(low + f * (high - low))


def low_light(img, gain: float = 0.35, gamma: float = 1.6):
    """Under-exposed scene: darken with a power law and a gain."""
    f = img.astype(np.float64) / (L - 1)
    return to_uint8(gain * np.power(f, gamma) * (L - 1))


# Degradation recipes used to build the dataset (name -> function(img, rng)).
RECIPES = {
    "gauss":        lambda f, rng: gaussian_noise(f, 20, rng),
    "saltpepper":   lambda f, rng: salt_and_pepper(f, 0.08, rng),
    "illum":        lambda f, rng: uneven_illumination(f, 0.75, rng),
    "blur":         lambda f, rng: blur(f, 2.0),
    "lowcontrast":  lambda f, rng: low_contrast(f),
    "lowlight_gauss": lambda f, rng: gaussian_noise(low_light(f), 8, rng),
    "illum_sp":     lambda f, rng: salt_and_pepper(uneven_illumination(f, 0.7, rng), 0.04, rng),
    "blur_gauss":   lambda f, rng: gaussian_noise(blur(f, 1.5), 12, rng),
}
