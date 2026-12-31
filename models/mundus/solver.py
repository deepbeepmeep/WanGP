# Adapted from Sperid Labs Corp., https://github.com/speridlabs/orb/tree/7202a2c46f8e310ea5c1b1ae79d804e1f7904028 (see LICENSE_Orb.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Orb's spherical least-squares system and LSMR solver."""
from __future__ import annotations

from collections.abc import Callable

import torch

from shared.utils.phase_progress import check_abort


def laplacian(x):
    """Horizontal wrap with replicated poles. This stencil is its own transpose."""
    result = x.roll(1, 1) + x.roll(-1, 1) - 4 * x
    result[1:] += x[:-1]
    result[:-1] += x[1:]
    result[0] += x[0]
    result[-1] += x[-1]
    return result


class LeastSquares:
    """Apply the spherical differences directly. Zero-weight rows stay zero throughout LSMR.

    The fifth channel, when present, constrains vertical differences from the normals.
    Keeping pole rows in the vertical channels (with weight zero) lets us take their
    transpose without sparse index arrays or scatter-adds.
    """
    def __init__(self, weights, targets):
        self.weights = torch.stack(weights)
        self.rhs = (self.weights * torch.stack(targets)).flatten()

    def matvec(self, x):
        x = x.view(self.weights.shape[1:])
        dx = x - x.roll(-1, 1)
        dy = x - x.roll(-1, 0)
        rows = [dx, dy, laplacian(x), x]
        if len(self.weights) == 5:
            rows.append(dy)
        return torch.stack(rows).mul_(self.weights).flatten()

    def rmatvec(self, r):
        dx, dy, lap, absolute, *normal = (r.view_as(self.weights) * self.weights).unbind()
        if normal:
            dy = dy + normal[0]
        result = laplacian(lap) + absolute
        result += dx - dx.roll(1, 1)
        result += dy - dy.roll(1, 0)
        return result.flatten()


def lsmr(matvec: Callable[[torch.Tensor], torch.Tensor], rmatvec: Callable[[torch.Tensor], torch.Tensor],
         b: torch.Tensor, x0: torch.Tensor | None, n: int, atol: float = 1e-5, btol: float = 1e-5,
         maxiter: int | None = None) -> tuple[torch.Tensor, int]:
    dtype, device = b.dtype, b.device
    eps = torch.finfo(dtype).eps
    maxiter = maxiter or min(2 * n, 100_000)
    x = torch.zeros(n, dtype=dtype, device=device) if x0 is None else x0.clone()
    u = b if x0 is None else b - matvec(x)
    beta = u.norm()
    if beta > 0:
        u = u / beta
    v = rmatvec(u) if beta > 0 else torch.zeros(n, dtype=dtype, device=device)
    alpha = v.norm() if beta > 0 else torch.zeros((), dtype=dtype, device=device)
    if alpha > 0:
        v = v / alpha
    if alpha * beta == 0:
        return x, 0

    zetabar = alpha * beta
    alphabar = alpha
    rho = rhobar = cbar = 1.0
    sbar = 0.0
    h = v.clone()
    hbar = torch.zeros(n, dtype=dtype, device=device)
    betadd = beta
    betad, rhodold = 0.0, 1.0
    tautildeold = thetatilde = zeta = d = 0.0
    normA2 = float(alpha) ** 2
    normb = float(beta)
    normr = normb

    def sym_ortho(a: float, bb: float) -> tuple[float, float, float]:
        if bb == 0:
            return (1.0 if a >= 0 else -1.0), 0.0, abs(a)
        if a == 0:
            return 0.0, (1.0 if bb >= 0 else -1.0), abs(bb)
        if abs(bb) > abs(a):
            tau = a / bb
            s = (1.0 if bb >= 0 else -1.0) / (1 + tau * tau) ** 0.5
            return s * tau, s, bb / s
        tau = bb / a
        c = (1.0 if a >= 0 else -1.0) / (1 + tau * tau) ** 0.5
        return c, c * tau, a / c

    alpha_f, beta_f, zetabar_f, alphabar_f = float(alpha), float(beta), float(zetabar), float(alphabar)
    itn = 0
    while itn < maxiter:
        check_abort()
        itn += 1
        u = matvec(v) - alpha_f * u
        beta_f = float(u.norm())
        if beta_f > 0:
            u = u / beta_f
            v = rmatvec(u) - beta_f * v
            alpha_f = float(v.norm())
            if alpha_f > 0:
                v = v / alpha_f

        chat, shat, alphahat = sym_ortho(alphabar_f, 0.0)
        rhoold = rho
        c, s, rho = sym_ortho(alphahat, beta_f)
        thetanew = s * alpha_f
        alphabar_f = c * alpha_f

        rhobarold = rhobar
        zetaold = zeta
        thetabar = sbar * rho
        cbar, sbar, rhobar = sym_ortho(cbar * rho, thetanew)
        zeta = cbar * zetabar_f
        zetabar_f = -sbar * zetabar_f

        hbar = h - (thetabar * rho / (rhoold * rhobarold)) * hbar
        x = x + (zeta / (rho * rhobar)) * hbar
        h = v - (thetanew / rho) * h

        betaacute = chat * betadd
        betacheck = -shat * betadd
        betahat = c * betaacute
        betadd = -s * betaacute
        thetatildeold = thetatilde
        ctildeold, stildeold, rhotildeold = sym_ortho(rhodold, thetabar)
        thetatilde = stildeold * rhobar
        rhodold = ctildeold * rhobar
        betad = -stildeold * betad + ctildeold * betahat
        tautildeold = (zetaold - thetatildeold * tautildeold) / rhotildeold
        taud = (zeta - thetatilde * tautildeold) / rhodold
        d = d + betacheck * betacheck
        normr = (d + (betad - taud) ** 2 + betadd * betadd) ** 0.5

        normA2 += beta_f * beta_f
        normA = normA2 ** 0.5
        normA2 += alpha_f * alpha_f
        normx = float(x.norm())
        test1 = normr / normb if normb > 0 else 0.0
        test2 = abs(zetabar_f) / (normA * normr) if normA * normr > 0 else 0.0
        rtol = btol + atol * normA * normx / normb if normb > 0 else atol
        if test1 <= rtol or test2 <= atol or normr <= eps:
            break
    return x, itn
