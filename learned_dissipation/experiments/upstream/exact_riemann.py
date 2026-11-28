import numpy as np
import config as cfg


def solve(xc, t, x0, left, right):
    g = cfg.GAMMA
    rhoL, uL, pL = left
    rhoR, uR, pR = right
    aL = np.sqrt(g * pL / rhoL)
    aR = np.sqrt(g * pR / rhoR)

    def prefun(p, rho_k, p_k, a_k):
        if p > p_k:
            A = 2.0 / ((g + 1.0) * rho_k)
            B = (g - 1.0) / (g + 1.0) * p_k
            qq = np.sqrt(A / (p + B))
            return (p - p_k) * qq, qq * (1.0 - 0.5 * (p - p_k) / (p + B))
        pr = p / p_k
        f  = (2.0 * a_k / (g - 1.0)) * (pr ** ((g - 1.0) / (2.0 * g)) - 1.0)
        fd = (1.0 / (rho_k * a_k)) * pr ** (-(g + 1.0) / (2.0 * g))
        return f, fd

    pstar = max(1e-12, 0.5 * (pL + pR) - 0.125 * (uR - uL) * (rhoL + rhoR) * (aL + aR))
    for _ in range(100):
        fL, fdL = prefun(pstar, rhoL, pL, aL)
        fR, fdR = prefun(pstar, rhoR, pR, aR)
        pold  = pstar
        pstar = max(1e-12, pstar - (fL + fR + uR - uL) / (fdL + fdR))
        if 2.0 * abs(pstar - pold) / (pstar + pold) < 1e-10:
            break
    fL, _ = prefun(pstar, rhoL, pL, aL)
    fR, _ = prefun(pstar, rhoR, pR, aR)
    ustar = 0.5 * (uL + uR + fR - fL)

    rho = np.empty_like(xc); u = np.empty_like(xc); p = np.empty_like(xc)
    for idx, x in enumerate(xc):
        S = (x - x0) / t if t > 0 else 0.0
        if S <= ustar:
            if pstar > pL:
                qL = np.sqrt(1.0 + (g + 1.0) / (2.0 * g) * (pstar / pL - 1.0))
                if S <= uL - aL * qL:
                    rho[idx], u[idx], p[idx] = rhoL, uL, pL
                else:
                    rho[idx] = rhoL * ((pstar / pL) + (g - 1.0) / (g + 1.0)) /\
                               (((g - 1.0) / (g + 1.0)) * (pstar / pL) + 1.0)
                    u[idx], p[idx] = ustar, pstar
            else:
                SHL = uL - aL
                aStarL = aL * (pstar / pL) ** ((g - 1.0) / (2.0 * g))
                STL = ustar - aStarL
                if S <= SHL:
                    rho[idx], u[idx], p[idx] = rhoL, uL, pL
                elif S > STL:
                    rho[idx] = rhoL * (pstar / pL) ** (1.0 / g)
                    u[idx], p[idx] = ustar, pstar
                else:
                    u[idx] = 2.0 / (g + 1.0) * (aL + 0.5 * (g - 1.0) * uL + S)
                    c = 2.0 / (g + 1.0) * (aL + 0.5 * (g - 1.0) * (uL - S))
                    rho[idx] = rhoL * (c / aL) ** (2.0 / (g - 1.0))
                    p[idx]   = pL   * (c / aL) ** (2.0 * g / (g - 1.0))
        else:
            if pstar > pR:
                qR = np.sqrt(1.0 + (g + 1.0) / (2.0 * g) * (pstar / pR - 1.0))
                if S >= uR + aR * qR:
                    rho[idx], u[idx], p[idx] = rhoR, uR, pR
                else:
                    rho[idx] = rhoR * ((pstar / pR) + (g - 1.0) / (g + 1.0)) /\
                               (((g - 1.0) / (g + 1.0)) * (pstar / pR) + 1.0)
                    u[idx], p[idx] = ustar, pstar
            else:
                SHR = uR + aR
                aStarR = aR * (pstar / pR) ** ((g - 1.0) / (2.0 * g))
                STR = ustar + aStarR
                if S >= SHR:
                    rho[idx], u[idx], p[idx] = rhoR, uR, pR
                elif S <= STR:
                    rho[idx] = rhoR * (pstar / pR) ** (1.0 / g)
                    u[idx], p[idx] = ustar, pstar
                else:
                    u[idx] = 2.0 / (g + 1.0) * (-aR + 0.5 * (g - 1.0) * uR + S)
                    c = 2.0 / (g + 1.0) * (aR - 0.5 * (g - 1.0) * (uR - S))
                    rho[idx] = rhoR * (c / aR) ** (2.0 / (g - 1.0))
                    p[idx]   = pR   * (c / aR) ** (2.0 * g / (g - 1.0))
    return rho, u, p
