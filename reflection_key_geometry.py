"""Identify reflected keys within each connected component of a DRCT window."""

import numpy as np


WINDOW = 16


def window_vectors(values):
    height, width = values.shape
    return (values.reshape(height // WINDOW, WINDOW, width // WINDOW, WINDOW)
            .transpose(0, 2, 1, 3).reshape(-1, WINDOW**2))


def reflection_geometry(height, width, shift):
    """Return component labels and key exclusions in shifted window coordinates."""
    if shift not in (0, WINDOW // 2) or min(height, width) < 1:
        raise ValueError("Expected a non-empty image and a DRCT window shift")
    padded = (height + (-height) % WINDOW, width + (-width) % WINDOW)
    observed = np.zeros(padded, dtype=bool)
    observed[:height, :width] = True
    valid = window_vectors(np.roll(observed, (-shift, -shift), axis=(0, 1)))
    components = np.zeros(padded, dtype=np.uint8)
    if shift:
        cuts = (slice(None, -WINDOW), slice(-WINDOW, -shift), slice(-shift, None))
        for row, y in enumerate(cuts):
            for col, x in enumerate(cuts):
                components[y, x] = 3 * row + col
    labels = window_vectors(components)
    excluded = np.zeros_like(valid)
    for label in np.unique(labels):
        members = labels == label
        # Pad-only components keep their original keys. No attention row is empty.
        excluded |= members & ~valid & (members & valid).any(axis=1, keepdims=True)
    return labels, excluded
