import numpy as np
import config as cfg
import euler


def _minmod(a, b):
    s = np.sign(a)
    return np.where(a * b <= 0.0, 0.0, s * np.minimum(np.abs(a), np.abs(b)))

def _vanleer(a, b):
    denom = a + b
    return np.where(a * b <= 0.0, 0.0, 2.0 * a * b / np.where(denom == 0.0, 1.0, denom))

def _mc(a, b):
    return _minmod(0.5 * (a + b), _minmod(2.0 * a, 2.0 * b))

_LIMITERS = {'minmod': _minmod, 'vanleer': _vanleer, 'mc': _mc}


def _pad1(a, bc='transmissive'):
    if bc == 'periodic':
        return np.concatenate([a[-1:], a, a[:1]])
    return np.concatenate([a[:1], a, a[-1:]])


def _phys_flux(rho, q, E):
    rho = np.maximum(rho, cfg.RHO_MIN)
    u = q / rho
    p = np.maximum((cfg.GAMMA - 1.0) * (E - cfg.EPS * 0.5 * q * q / rho), cfg.P_MIN)
    return q, q * u + p / cfg.EPS, (E + p) * u


def _hllc(rL, qL, EL, rR, qR, ER):
    rL = np.maximum(rL, cfg.RHO_MIN); rR = np.maximum(rR, cfg.RHO_MIN)
    uL, uR = qL / rL, qR / rR
    pL = np.maximum((cfg.GAMMA - 1.0) * (EL - cfg.EPS * 0.5 * qL * qL / rL), cfg.P_MIN)
    pR = np.maximum((cfg.GAMMA - 1.0) * (ER - cfg.EPS * 0.5 * qR * qR / rR), cfg.P_MIN)

    FLr, FLm, FLE = _phys_flux(rL, qL, EL)
    FRr, FRm, FRE = _phys_flux(rR, qR, ER)

    cL = np.sqrt(cfg.GAMMA * pL / (cfg.EPS * rL))
    cR = np.sqrt(cfg.GAMMA * pR / (cfg.EPS * rR))
    SL = np.minimum(uL - cL, uR - cR)
    SR = np.maximum(uL + cL, uR + cR)

    num = (pR - pL) / cfg.EPS + rL * uL * (SL - uL) - rR * uR * (SR - uR)
    den = rL * (SL - uL) - rR * (SR - uR)
    den = np.where(np.abs(den) < cfg.SMALL, np.where(den >= 0, cfg.SMALL, -cfg.SMALL), den)
    SM = num / den


    rsL = rL * (SL - uL) / (SL - SM)
    UsL_r = rsL
    UsL_m = rsL * SM
    UsL_E = rsL * (EL / rL + (SM - uL) * (cfg.EPS * SM + pL / (rL * (SL - uL))))

    rsR = rR * (SR - uR) / (SR - SM)
    UsR_r = rsR
    UsR_m = rsR * SM
    UsR_E = rsR * (ER / rR + (SM - uR) * (cfg.EPS * SM + pR / (rR * (SR - uR))))

    Fr_starL = FLr + SL * (UsL_r - rL); Fr_starR = FRr + SR * (UsR_r - rR)
    Fm_starL = FLm + SL * (UsL_m - qL); Fm_starR = FRm + SR * (UsR_m - qR)
    FE_starL = FLE + SL * (UsL_E - EL); FE_starR = FRE + SR * (UsR_E - ER)

    def pick(FLx, FRx, FsL, FsR):
        f = np.where(SM >= 0.0, FsL, FsR)
        f = np.where(SL >= 0.0, FLx, f)
        f = np.where(SR <= 0.0, FRx, f)
        return f
    return (pick(FLr, FRr, Fr_starL, Fr_starR),
            pick(FLm, FRm, Fm_starL, Fm_starR),
            pick(FLE, FRE, FE_starL, FE_starR))


def muscl_step(rho, q, E, dt, dx, N, limiter, bc='transmissive'):
    lim = _LIMITERS[limiter]
    hdtdx = 0.5 * dt / dx

    WL = {}; WR = {}
    for key, W in (('r', rho), ('q', q), ('E', E)):
        We = _pad1(W, bc)
        dl = We[1:N+1] - We[0:N]
        dr = We[2:N+2] - We[1:N+1]
        slope = lim(dl, dr)
        WL[key] = W - 0.5 * slope
        WR[key] = W + 0.5 * slope


    FLr, FLm, FLE = _phys_flux(WL['r'], WL['q'], WL['E'])
    FRr, FRm, FRE = _phys_flux(WR['r'], WR['q'], WR['E'])
    dFr = hdtdx * (FLr - FRr); dFm = hdtdx * (FLm - FRm); dFE = hdtdx * (FLE - FRE)
    WLr = WL['r'] + dFr; WLq = WL['q'] + dFm; WLE = WL['E'] + dFE
    WRr = WR['r'] + dFr; WRq = WR['q'] + dFm; WRE = WR['E'] + dFE


    WRr_p, WRq_p, WRE_p = _pad1(WRr, bc), _pad1(WRq, bc), _pad1(WRE, bc)
    WLr_p, WLq_p, WLE_p = _pad1(WLr, bc), _pad1(WLq, bc), _pad1(WLE, bc)
    Fr, Fm, FE = _hllc(WRr_p[:-1], WRq_p[:-1], WRE_p[:-1],
                       WLr_p[1:],  WLq_p[1:],  WLE_p[1:])

    rho_n = np.maximum(rho - dt/dx * (Fr[1:] - Fr[:-1]), cfg.RHO_MIN)
    q_n   = q   - dt/dx * (Fm[1:] - Fm[:-1])
    E_n   = E   - dt/dx * (FE[1:] - FE[:-1])
    ke = 0.5 * cfg.EPS * q_n * q_n / np.maximum(rho_n, cfg.RHO_MIN)
    E_n = np.maximum(E_n, ke + cfg.P_MIN / (cfg.GAMMA - 1.0))
    return rho_n, q_n, E_n


def muscl_run(case, limiter='vanleer'):
    N, dx = case['N'], (case['xhi'] - case['xlo']) / case['N']
    bc = case.get('bc', 'transmissive')
    xc = case['xlo'] + (np.arange(N) + 0.5) * dx
    if 'init' in case:
        rho, u, p = case['init'](xc)
    else:
        rho = np.where(xc < case['x0'], case['left'][0], case['right'][0]).astype(float)
        u   = np.where(xc < case['x0'], case['left'][1], case['right'][1]).astype(float)
        p   = np.where(xc < case['x0'], case['left'][2], case['right'][2]).astype(float)
    rho, q, E = euler.prim_to_cons(rho, u, p)
    t = 0.0
    while t < case['t_end'] - 1e-12:
        uu = q / np.maximum(rho, cfg.RHO_MIN)
        c = np.sqrt(cfg.GAMMA * euler.pressure(rho, q, E) / (cfg.EPS * np.maximum(rho, cfg.RHO_MIN)))
        dt = min(case['cfl'] * dx / np.max(np.abs(uu) + c), case['t_end'] - t)
        rho, q, E = muscl_step(rho, q, E, dt, dx, N, limiter, bc)
        t += dt
    return xc, *euler.cons_to_prim(rho, q, E)
