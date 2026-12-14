"""The compass plane: Qwen's hidden state read as a phasor.

Fit: orthogonal Procrustes from centred hidden states to (cos, sin) of the
compass angle. The two columns of W are orthonormal, so the plane cannot
stretch to fit noise. Decode: project, take the angle. No compass word is
parsed anywhere: the reading comes from the residual stream only.
"""
import numpy as np
from ring import index_of, wrap

STEP = np.pi / 4


def targets(d):
    a = np.asarray(d) * STEP
    return np.stack([np.cos(a), np.sin(a)], axis=1)  # (north, east)


def fit(X, d, rng=None, shuffle=False):
    d = np.asarray(d)
    if shuffle:
        d = (rng or np.random.default_rng(0)).permutation(d)
    mu = X.mean(0)
    M = (X - mu).T @ targets(d)
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return {'mu': mu, 'W': U @ Vt}


def project(X, plane, center=None):
    c = plane['mu'] if center is None else center
    P = (X - c) @ plane['W']
    return P[:, 0] + 1j * P[:, 1]  # north + i*east, a compass phasor


def angles(X, plane, center=None):
    return np.angle(project(X, plane, center)) % (2 * np.pi)


def score(ang, d):
    d = np.asarray(d)
    err = np.abs(wrap(ang - d * STEP))
    hits = np.array([index_of(a) for a in ang]) == d
    # Is the circle in order? Mean angle of each class, then check each
    # neighbour sits roughly one step clockwise of the previous one.
    means = []
    for k in range(8):
        sel = d == k
        means.append(np.angle(np.exp(1j * ang[sel]).mean()) if sel.any() else np.nan)
    gaps = [wrap(means[(k + 1) % 8] - means[k]) for k in range(8)]
    ordered = int(sum(0 < g < np.pi / 2 for g in gaps if not np.isnan(g)))
    return {'n': int(len(d)), 'acc8': float(hits.mean()),
            'mean_err_deg': float(np.degrees(err.mean())), 'ordered_steps': ordered}
