"""Predicted mean vote and percentage dissatisfied after ISO 7730."""
from __future__ import annotations

import numpy as np


def pmv(ta, tr, vel=0.1, rh=30.0, met=1.2, clo=1.0):
    """PMV for arrays of air and mean radiant temperature (degC); defaults: seated winter office work."""
    ta, tr = np.asarray(ta, float), np.asarray(tr, float)
    pa = rh * 10 * np.exp(16.6536 - 4030.183 / (ta + 235))
    icl, m = 0.155 * clo, met * 58.15
    fcl = 1.05 + 0.645 * icl if icl > 0.078 else 1.0 + 1.29 * icl
    hcf = 12.1 * np.sqrt(vel)
    taa, tra = ta + 273, tr + 273
    p1 = icl * fcl
    p2, p3, p4 = p1 * 3.96, p1 * 100, p1 * taa
    p5 = 308.7 - 0.028 * m + p2 * (tra / 100) ** 4
    xn = (taa + (35.5 - ta) / (3.5 * icl + 0.1)) / 100
    xf = xn / 2
    for _ in range(150):
        xf = (xf + xn) / 2
        hc = np.maximum(hcf, 2.38 * np.abs(100 * xf - taa) ** 0.25)
        xn = (p5 + p4 * hc - p2 * xf ** 4) / (100 + p3 * hc)
        if np.max(np.abs(xn - xf)) < 1.5e-5:
            break
    tcl = 100 * xn - 273
    loss = (3.05e-3 * (5733 - 6.99 * m - pa) + max(0.42 * (m - 58.15), 0) + 1.7e-5 * m * (5867 - pa)
            + 0.0014 * m * (34 - ta) + 3.96 * fcl * (xn ** 4 - (tra / 100) ** 4) + fcl * hc * (tcl - ta))
    return (0.303 * np.exp(-0.036 * m) + 0.028) * (m - loss)


def ppd(vote):
    vote = np.asarray(vote, float)
    return 100 - 95 * np.exp(-0.03353 * vote ** 4 - 0.2179 * vote ** 2)
