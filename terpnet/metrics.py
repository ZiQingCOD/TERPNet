"""Evaluation metrics for COD: MAE, S_alpha, E_phi, F_beta^w (+ PR / F curves).

Pure NumPy implementation, no project dependency.  The four measures follow the
original definitions and the reference behaviour of ``py_sod_metrics``
(v1.7.1, MIT licence), which is the implementation used by essentially every COD
paper, so the numbers this file reports are directly comparable with published
tables:

* MAE      -- Perazzi et al., CVPR 2012                                  [16]
* S_alpha  -- Fan et al., ICCV 2017            (alpha = 0.5)              [18]
* E_phi    -- Fan et al., IJCAI 2018           (adaptive threshold = 2*mean) [17]
* F_beta^w -- Margolin et al., CVPR 2014       (beta = 1)                [23]

``scipy`` is used for the Euclidean distance transform inside F_beta^w when it is
importable; a NumPy Felzenszwalb transform (with index tracking) is used
otherwise, so results are identical either way.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "mae", "smeasure", "emeasure", "weighted_fmeasure",
    "pr_curve", "fmeasure_curve", "SODMetrics", "EPS",
]

EPS = np.finfo(np.float64).eps

try:  # optional fast path
    from scipy.ndimage import distance_transform_edt as _scipy_edt
    _HAS_SCIPY = True
except Exception:                                            # pragma: no cover
    _HAS_SCIPY = False


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _as_arrays(pred, gt):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    while pred.ndim > 2:
        pred = pred[0]
    while gt.ndim > 2:
        gt = gt[0]
    if pred.max() > 1.0 + 1e-6:
        pred = pred / 255.0
    if gt.max() > 1.0 + 1e-6:
        gt = gt / 255.0
    return np.clip(pred, 0, 1), (gt > 0.5)


def _cval_matrix_sum(img, k):
    """2-D 'same' convolution with constant 0 padding (no scipy needed)."""
    h, w = k.shape
    ph, pw = h // 2, w // 2
    pad = np.pad(img, ((ph, ph), (pw, pw)), mode="constant")
    out = np.zeros_like(img)
    for i in range(h):
        for j in range(w):
            out += k[i, j] * pad[i:i + img.shape[0], j:j + img.shape[1]]
    return out


def _gauss2d(shape=(7, 7), sigma=5.0):
    m, n = [(s - 1.) / 2. for s in shape]
    y, x = np.ogrid[-m:m + 1, -n:n + 1]
    g = np.exp(-(x * x + y * y) / (2. * sigma * sigma))
    g[g < EPS * g.max()] = 0
    return g / g.sum()


def _edt_1d_with_index(f):
    """Felzenszwalb & Huttenlocher 1-D squared distance transform + argmin."""
    n = f.shape[0]
    d = np.empty(n, dtype=np.float64)
    idx = np.empty(n, dtype=np.int64)
    v = np.zeros(n, dtype=np.int64)
    z = np.zeros(n + 1, dtype=np.float64)
    k = 0
    v[0] = 0
    z[0] = -np.inf
    z[1] = np.inf
    for q in range(1, n):
        s = ((f[q] + q * q) - (f[v[k]] + v[k] ** 2)) / (2.0 * q - 2.0 * v[k])
        while s <= z[k]:
            k -= 1
            s = ((f[q] + q * q) - (f[v[k]] + v[k] ** 2)) / (2.0 * q - 2.0 * v[k])
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = np.inf
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        d[q] = (q - v[k]) ** 2 + f[v[k]]
        idx[q] = v[k]
    return d, idx


def _edt(bg_mask):
    """Distance (and nearest-object indices), i.e. MATLAB ``bwdist(dGT)``.

    ``bg_mask`` must be **True on the background** (``gt == 0``), exactly as in
    the reference call ``bwdist(gt == 0)``: the distance is then measured to the
    nearest ``False`` entry, i.e. to the nearest object pixel.
    """
    if _HAS_SCIPY:
        d, inds = _scipy_edt(bg_mask, return_indices=True)
        return d, inds
    h, w = bg_mask.shape
    f = np.where(bg_mask, np.inf, 0.0)               # 0 at object pixels
    g = np.empty((h, w))
    argcol = np.empty((h, w), dtype=np.int64)
    for i in range(h):
        g[i], argcol[i] = _edt_1d_with_index(f[i])
    d = np.empty((h, w))
    rows = np.empty((h, w), dtype=np.int64)
    for j in range(w):
        dj, rj = _edt_1d_with_index(g[:, j])
        d[:, j] = dj
        rows[:, j] = rj
    cols = argcol[rows, np.arange(w)[None, :].repeat(h, 0)]
    return np.sqrt(d), np.stack([rows, cols])


# --------------------------------------------------------------------------- #
# MAE
# --------------------------------------------------------------------------- #
def mae(pred, gt):
    p, g = _as_arrays(pred, gt)
    return float(np.abs(p - g.astype(np.float64)).mean())


# --------------------------------------------------------------------------- #
# S_alpha  (Fan et al., ICCV 2017)
# --------------------------------------------------------------------------- #
def _s_object(x):
    if x.size == 0:
        return np.nan
    mean = x.mean()
    std = x.std(ddof=1) if x.size > 1 else 0.0
    return 2 * mean / (mean ** 2 + 1 + std + EPS)


def _ssim(pred, gt):
    h, w = pred.shape
    n = h * w
    if n == 0:
        return 0.0
    x, y = pred.mean(), gt.mean()
    sigma_x = np.sum((pred - x) ** 2) / (n - 1 + EPS)
    sigma_y = np.sum((gt - y) ** 2) / (n - 1 + EPS)
    sigma_xy = np.sum((pred - x) * (gt - y)) / (n - 1 + EPS)
    alpha = 4 * x * y * sigma_xy
    beta = (x ** 2 + y ** 2) * (sigma_x + sigma_y)
    if alpha != 0:
        return alpha / (beta + EPS)
    return 1.0 if (x == y and sigma_x == 0 and sigma_y == 0) else 0.0


def smeasure(pred, gt, alpha=0.5):
    p, g = _as_arrays(pred, gt)
    gd = g.astype(np.float64)
    y = gd.mean()
    if y == 0:
        return float(1 - p.mean())
    if y == 1:
        return float(p.mean())
    # object term
    fg = _s_object(p[g]) * y
    bg = _s_object((1 - p)[~g]) * (1 - y)
    obj = 0.0 if (np.isnan(fg) or np.isnan(bg)) else fg + bg
    # region term: four quadrants around the foreground centroid
    h, w = gd.shape
    area = h * w
    cy, cx = np.argwhere(g).mean(axis=0).round() if g.any() else (h / 2, w / 2)
    cy, cx = int(cy) + 1, int(cx) + 1
    w_lt = cx * cy / area
    w_rt = cy * (w - cx) / area
    w_lb = (h - cy) * cx / area
    w_rb = 1 - w_lt - w_rt - w_lb
    reg = (_ssim(p[0:cy, 0:cx], gd[0:cy, 0:cx]) * w_lt +
           _ssim(p[0:cy, cx:w], gd[0:cy, cx:w]) * w_rt +
           _ssim(p[cy:h, 0:cx], gd[cy:h, 0:cx]) * w_lb +
           _ssim(p[cy:h, cx:w], gd[cy:h, cx:w]) * w_rb)
    return float(max(0.0, alpha * obj + (1 - alpha) * reg))


# --------------------------------------------------------------------------- #
# E_phi  (Fan et al., IJCAI 2018)
# --------------------------------------------------------------------------- #
def _em_from_counts(gt_fg, gt_size, fg_fg, fg_bg):
    fg_all = fg_fg + fg_bg
    bg_all = gt_size - fg_all
    if gt_fg == 0:
        return float(bg_all / (gt_size - 1 + EPS))
    if gt_fg == gt_size:
        return float(fg_all / (gt_size - 1 + EPS))
    bg_fg = gt_fg - fg_fg
    bg_bg = bg_all - bg_fg
    mean_p = fg_all / gt_size
    mean_g = gt_fg / gt_size
    parts = (fg_fg, fg_bg, bg_fg, bg_bg)
    combos = ((1 - mean_p, 1 - mean_g), (1 - mean_p, -mean_g),
              (-mean_p, 1 - mean_g), (-mean_p, -mean_g))
    total = 0.0
    for n, (a, b) in zip(parts, combos):
        align = 2 * (a * b) / (a ** 2 + b ** 2 + EPS)
        total += ((align + 1) ** 2 / 4) * n
    return float(total / (gt_size - 1 + EPS))


def emeasure(pred, gt, adaptive=True):
    """E_phi.  ``adaptive=True`` uses the standard threshold ``min(2*mean(pred), 1)``."""
    p, g = _as_arrays(pred, gt)
    gt_size = g.size
    gt_fg = int(g.sum())
    if adaptive:
        thr = min(2.0 * p.mean(), 1.0)
        binp = p >= thr
        return _em_from_counts(gt_fg, gt_size,
                               int((binp & g).sum()), int((binp & ~g).sum()))
    # mean over all 256 thresholds (the "changeable"/curve variant)
    q = (p * 255).astype(np.uint8)
    vals = [_em_from_counts(gt_fg, gt_size,
                            int(((q >= t) & g).sum()), int(((q >= t) & ~g).sum()))
            for t in range(256)]
    return float(np.mean(vals))


# --------------------------------------------------------------------------- #
# F_beta^w  (Margolin et al., CVPR 2014)
# --------------------------------------------------------------------------- #
def weighted_fmeasure(pred, gt, beta=1.0):
    p, g = _as_arrays(pred, gt)
    if not g.any():
        return 0.0
    gd = g.astype(np.float64)
    dst, idxt = _edt(~g)                      # distance/indices to the object
    e = np.abs(p - gd)
    et = e.copy()
    bg = ~g
    et[bg] = et[idxt[0][bg], idxt[1][bg]]     # pixel dependency
    ea = _cval_matrix_sum(et, _gauss2d((7, 7), 5))
    min_e_ea = np.where(g & (ea < e), ea, e)
    b = np.where(bg, 2 - np.exp(np.log(0.5) / 5 * dst), 1.0)
    ew = min_e_ea * b
    tpw = gd.sum() - ew[g].sum()
    fpw = ew[bg].sum()
    r = 1 - ew[g].mean()
    prec = tpw / (tpw + fpw + EPS)
    return float((1 + beta) * prec * r / (r + beta * prec + EPS))


# --------------------------------------------------------------------------- #
# curves
# --------------------------------------------------------------------------- #
def pr_curve(pred, gt, n_thr=256):
    p, g = _as_arrays(pred, gt)
    thrs = np.linspace(0, 1, n_thr)
    rec, pre = np.zeros(n_thr), np.zeros(n_thr)
    total = g.sum()
    for i, t in enumerate(thrs):
        b = p >= t
        tp = (b & g).sum()
        pre[i] = tp / (b.sum() + EPS)
        rec[i] = tp / (total + EPS) if total else 0.0
    return rec, pre


def fmeasure_curve(pred, gt, n_thr=256, beta=0.3):
    rec, pre = pr_curve(pred, gt, n_thr)
    b2 = beta ** 2
    return (1 + b2) * pre * rec / (b2 * pre + rec + EPS)


# --------------------------------------------------------------------------- #
# accumulator
# --------------------------------------------------------------------------- #
class SODMetrics:
    """Accumulate dataset-level means of MAE / S_alpha / E_phi / F_beta^w.

    The adaptive E-measure and the max-F across thresholds are the values
    reported in the COD literature; ``wfm`` is reported at ``beta = 0.3`` by
    convention (``F_beta^w``).
    """

    def __init__(self, beta_w=0.3):
        self.beta_w = beta_w
        self.reset()

    def reset(self):
        self._s, self._e, self._f, self._m = [], [], [], []

    def step(self, pred, gt, with_curves=False):
        self._m.append(mae(pred, gt))
        self._s.append(smeasure(pred, gt))
        self._e.append(emeasure(pred, gt, adaptive=True))
        self._f.append(weighted_fmeasure(pred, gt, beta=self.beta_w))
        if with_curves:
            return pr_curve(pred, gt), fmeasure_curve(pred, gt)
        return None

    def get(self):
        out = {"MAE": float(np.mean(self._m)),
               "S_alpha": float(np.mean(self._s)),
               "E_phi": float(np.mean(self._e)),
               "F_beta_w": float(np.mean(self._f))}
        out["n"] = len(self._m)
        return out
