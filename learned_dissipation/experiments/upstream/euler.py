import numpy as np
import config as cfg


def clamp_rho(rho):
    return np.maximum(rho, cfg.RHO_MIN)


def pressure(rho, q, E):
    rho_s = clamp_rho(rho)
    p = (cfg.GAMMA - 1.0) * (E - cfg.EPS * 0.5 * q * q / rho_s)
    return np.maximum(p, cfg.P_MIN)


def sound_speed(rho, q, E):
    rho_s = clamp_rho(rho)
    p = pressure(rho_s, q, E)
    return np.sqrt(cfg.GAMMA * p / (cfg.EPS * rho_s))


def prim_to_cons(rho, u, p):
    rho = clamp_rho(rho)
    q   = rho * u
    E   = p / (cfg.GAMMA - 1.0) + 0.5 * cfg.EPS * rho * u * u
    return rho, q, E


def cons_to_prim(rho, q, E):
    rho = clamp_rho(rho)
    u   = q / rho
    p   = pressure(rho, q, E)
    return rho, u, p
