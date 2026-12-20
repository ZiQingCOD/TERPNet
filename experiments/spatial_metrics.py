"""Per-image scoring. All masks use the same grid as the raw probabilities."""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from terpnet.metrics import EPS, smeasure, emeasure

UNIT = np.ones((3, 3), np.uint8)
BAND = np.ones((5, 5), np.uint8)
GAUSSIAN = cv2.getGaussianKernel(7, 5.0)
METRICS = ("S_alpha", "MAE", "E_adaptive", "boundary_F")


def contour(mask):
    """Foreground minus 3x3 erosion, replicating the image border."""
    binary = np.ascontiguousarray(mask, dtype=np.uint8)
    return binary - cv2.erode(binary, UNIT, borderType=cv2.BORDER_REPLICATE)


def boundary_f(pred, true_edge, tolerance):
    """Symmetric contour F with a two-pixel Chebyshev tolerance."""
    e = contour(pred >= .5)
    n, m = cv2.countNonZero(e), cv2.countNonZero(true_edge)
    if n == 0 or m == 0:
        return float(n == m)
    precision = cv2.countNonZero(e & tolerance) / n
    recall = cv2.countNonZero(true_edge & cv2.dilate(e, BAND)) / m
    return 2*precision*recall/(precision+recall+EPS)


def weighted_f(pred, gt):
    """Weighted F (beta=1), separable equivalent of terpnet.metrics.weighted_fmeasure."""
    fg = gt.astype(bool)
    if not fg.any():
        return 0.
    bg = ~fg
    dist, idx = distance_transform_edt(bg, return_indices=True)
    error = np.abs(pred.astype(np.float64) - fg)
    filled = error[idx[0], idx[1]]
    smooth = cv2.sepFilter2D(filled, -1, GAUSSIAN, GAUSSIAN, borderType=cv2.BORDER_CONSTANT)
    inside = np.minimum(error, smooth)[fg]
    fp = (error[bg] * (2. - np.exp(np.log(.5) / 5 * dist[bg]))).sum()
    tp = inside.size - inside.sum()
    recall = 1 - inside.mean()
    precision = tp / (tp + fp + EPS)
    return float(2*precision*recall/(recall+precision+EPS))


def per_image(p, g, edge, band, full):
    values = [smeasure(p, g), float(np.abs(p-g).mean(dtype=np.float64)),
              emeasure(p, g), boundary_f(p, edge, band)]
    if full:
        values.append(weighted_f(p, g))
    return values


def insertion_means(low, g, band):
    m = cv2.resize(low, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR)
    if not 0 < cv2.countNonZero(band) < band.size:
        return ["", ""]
    return [cv2.mean(m, mask=band)[0], cv2.mean(m, mask=1-band)[0]]


def score_batch(payload):
    names, truth, prob, insertion = payload
    rows = {k: [] for k in prob}
    for i, (name, g) in enumerate(zip(names, truth)):
        edge = contour(g)
        band = cv2.dilate(edge, BAND)
        for mode, masks in prob.items():
            primary = mode == "model"
            values = per_image(masks[i], g, edge, band, primary)
            if primary and insertion is not None:
                values.extend(insertion_means(insertion[i], g, band))
            rows[mode].append([name, *values])
    return rows
