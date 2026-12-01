"""Differentiable JAX twin of the 1D learned-dissipation operator (learned/SPEC.md, sections 1-5, 9, 11 and 12).

A float64 re-implementation of `host1d/ldo1d.hpp` (advective_flux, step, run) on the first-order IMEX host
`host1d/upstream/1d/imex1.hpp` (DK closure), and of the test setups of `host1d/main_ldo1d.cpp`:

  * advective flux with the doses host, lw, lxf, const and net, the level mapping s_of_level into
    [nu^2, mu_hi] (mu_hi = 1, or the 2-Picard cap), the dispersion channel s2 (B2 term, c1 = -1/6),
    Zalesak FCT on density (one factor per face for all components);
  * features x0..x7, the network forward (layers from netio.load / netio.init_*) and the output mapping: round 1's
    (tanh into the product set) or, with Opts.map2 (SPEC section 12), the round-2 mapping on the exact joint set
    (s2 in [-3, 1.45 (1 - x0^2)], mu on the band of bands_jax.band_capped); and the constant control on that set,
    Opts.s2_frontier (s2f=);
  * the implicit pressure subsystem: `picard` Picard iterations, each linear system assembled with the
    imex1d::Ext index semantics (periodic wrap, transmissive clamp, coinciding indices add up) and solved by an
    exact direct solve for the correction to the current Picard iterate, p + A^{-1} (b - A p) (Opts.defect; the C++
    uses GMRES to its tolerance, which like this form leaves exactly uniform regions exactly uniform);
  * the upstream energy reassembly (cons_energy=False, ce=0) or the conservative energy update (ce=1);
  * every floor (RHO_MIN, P_MIN, h >= 0) where the C++ applies it;
  * pressure positivity (SPEC section 11, Opts.positivity; arXiv:2608.15837 sections 3.4-3.5): each Picard solve is
    the modified system V_mod(p) + T p = b (steep slope M below p_eps, M by Corollary 1), solved by the semi-smooth
    Newton branch search (lax.while_loop, no gradient) and then one differentiable defect solve with the converged
    floored set (a Jacobi refinement step on the floored rows, under stop_gradient); no clip after the solve; the
    final pressure of the conservative energy update is V_mod^{-1}(E - k) with the slope M_f, so nothing is clipped;
    the pressure of a stored state is pres_state();
  * the floor relaxation (SPEC section 11, Opts.pos_relax; not in the paper; with positivity the round-2 host
    HOST_FIX2): after the conservative energy update every cell with negative internal energy E - k is relaxed with
    its two neighbours toward their mass-weighted mean velocity, just far enough that the released kinetic energy pays
    the debt (passes of triples sharing no cell, as ldo1d::relax_floored), conserving mass, momentum and energy; the
    final pressure then uses the relaxed E and k.

API (all arrays float64; the module enables jax_enable_x64 on import)

    state, setup = init_test(name, N, T=..., cfl=...)    initial data exactly as main_ldo1d (blast: 2N cells; test
                                                         'rp': rL uL pL rR uR pR x0 bc, SPEC section 11)
    opts = Opts(dose="lw", cons_energy=True, picard=3)   mirrors ldo1d::Params (HOST_FIX = ce=1, picard=3, the round-1
                                                         host; HOST_FIX2 = HOST_FIX with positivity=True and
                                                         pos_relax=True, the round-2 host; HOST_FIX2_PAPER = HOST_FIX
                                                         with positivity=True alone, the paper's method)
    opts, over = parse_keys(["dose=lw", "ce=1", ...])    main_ldo1d key=value options -> (Opts, overrides)
    layers = load_net(path) / as_params(netio.init_lw()) network parameters (pytree: list of (W, b))

    state, steps, info = run(state, setup, opts, params=None, diag=False)
        exact C++ time loop (lax.while_loop): acoustic CFL for the first `startup` steps, then convective,
        dt = min(cfl dx / spd, T - t, Mach guard), loop while t < T - 1e-13.  info: accumulated Stats (as
        ldo1d::Stats: sum_s2 / viol_joint, the |A_rho|-weighted mean s2_eff, the stability-domain diagnostic
        dom_faces / dom_excess / max_mach / guard_steps) and, with diag=True, info["dump"] = (N+1, 15) per-face
        records of the last step with the fields DUMP_FIELDS (same as the C++ dump of SPEC section 8).
    state = step(state, dt, setup.consts, setup.grid, opts, params, steps=k)     one ldo1d::step (traceable)
    state, t, k = rollout(params, state0, consts, grid, opts, n_steps, remat=True, tbptt=None)
        training rollout: lax.scan over n_steps, steps with t >= T - 1e-13 masked (identity; the masked step
        runs with the safe dummy dt = min(cfl dx / (|u| + c)_max, the CFL rule), positive and finite even for a
        flow at rest), dt under stop_gradient, jax.checkpoint per step (remat, default on: same values, about 60x
        less memory), truncated backpropagation (tbptt=K: stop_gradient on the carried state every K active steps;
        same forward values); jit-able and vmap-able over (state0, consts) of the same grid.
        make_rollout() returns a cached jitted version (optionally sharded over host devices).
        return_dts=True also returns the dt of every step; dt_seq=<that array> replays it (frozen dt: the setting
        in which jvp agrees with central differences, since dt is under stop_gradient).
        n_steps is static: a rollout stops at n_steps even if t < T (check reached(t, consts), or size n_steps
        with steps_needed()); masked steps cost as much as active ones, so bucket problems by step count.
    rho, u, p = primitives(state)                        as written by main_ldo1d (u = q / max(rho, 1e-12))
    load_cpp_output(path) -> dict                        reads a main_ldo1d output file (20-double header)
    global_norm(tree), clip_by_global_norm(tree, max_norm)  gradient clipping for training

Static vs dynamic: Grid (N, bc) and Opts are static (hashable); Consts (eps, dx, T, cfl), the state and the
network parameters are dynamic (traced; batchable).  In run(), a_const and s2_const are passed as dynamic
scalars, so sweeping them does not recompile.

Stability domain (SPEC section 4).  Opts.validate() (called on construction) refuses what ldo1d::check_config refuses
(ce=1 with picard != 3, picard < 1, the Mach guard on a configuration without a validated domain; SPEC section 11:
positivity with ce=0, pos_relax without positivity, p_eps not finite or <= 0, pos_theta outside (0, 1), pos_M0 not
finite or <= 1/(gamma-1), pos_newton not an integer >= 1); run() and make_rollout() refuse cfl outside (0, 1].  The
time-step rule includes the Mach guard (Opts.mach_guard; None = on iff cons_energy), exactly as ldo1d::run.

Pressure positivity (SPEC section 11; Opts.positivity, default off: then every operation is the round-1 one).  Per
Picard iteration: M = max(M0, (V(p_eps) - b_min)_+ / ((1 - theta) p_eps)) (stop_gradient); the branch search (start
F^0 = {p^0 < p_eps} from the incoming iterate p^0, Newton solves p^s + J_s^{-1} (b - c - J_s p^s), stop when the
floored set repeats, when max |p^{s+1} - p^s| <= 1e-13 max |p^{s+1}| (s >= 1), or after pos_newton solves) runs in a
lax.while_loop whose inputs are all under stop_gradient; then one differentiable defect solve with the floored set
of the last Newton solve from p^0, p = p^0 + J^{-1} (b - c - J p^0), refined by one Jacobi step r_i / J_ii on the
floored rows under stop_gradient (from p^0 alone a floored row kept a residual of M eps |p^0_i|), and no
max(p, P_MIN).  Final pressure: pn if
pn >= p_eps, else p_eps + (e - V(p_eps)) / M_f (e = E - k, M_f = max(M_K, (V(p_eps) - e_min)_+ / ((1 - theta) p_eps)),
stop_gradient); E stays the conservative update.  pres_state() replaces pres() on the state (features, Mach numbers,
time step).  The derivative is the exact implicit derivative of the branch system wherever the floored set is locally
constant; a floored cell's pressure depends on the data only at O(1/M).  run() info gains the pos_* diagnostics.

Floor relaxation (SPEC section 11; Opts.pos_relax, needs positivity; HOST_FIX2).  After the conservative energy update
and before the final pressure (_relax_floored): every centre i with e_i = E_i - k_i < 0 relaxes the triple
(i-1, i, i+1) (periodic mod N; transmissive: cut to the existing cells) toward its mass-weighted mean velocity Q / m by
the fraction beta that releases exactly the debt -e_i (beta = 1 if the triple's relative kinetic energy
Krel = sum k - 0.5 eps Q^2 / m is smaller); the released energy goes to the centre, the neighbours keep their
internal energy.  Centres i = p (mod 3) form pass p (periodic with N mod 3 != 0: the wrapping centres get passes 3 and
4), each pass vectorised over its triples (they share no cell) from the values the previous pass left; the final
pressure (e_min, M_f, the floored branch) uses the relaxed E and k.  Every operation in the C++ order: evaluated op by
op (no jit) it is ldo1d::relax_floored bit for bit; under jit XLA may contract E - k (and the like) into an FMA, which
decides e < 0 or Krel > 0 differently only where e or Krel is at the round-off of k (e.g. E = k exactly), as anywhere
else in the operator.  A run in which no internal energy goes negative is the pos_relax=False run bit for bit (state,
steps, Stats, rollout values; the reverse-mode gradient of the rollout agrees to round-off only: the backward pass is
compiled differently, while the relaxation's own vjp is the identity where it relaxes nothing).  Differentiated as
written on the fixed set of relaxed triples (the masks carry no gradient).  run() info: pos_relax_cells (relaxed centres) and pos_relax_energy (sum of R dx), summed over steps (0
without pos_relax).

Gradients.  The forward values never depend on the gradient options.  Opts.fct_grad = "reg" (default)
differentiates the Zalesak ratios q/P with |P| padded by fct_grad_delta = 1e-6 times the local density bound: plain
AD ("exact") divides by anti-diffusive inflows P that are at round-off level in flat-density regions and gives
NaN or inf on full-length runs; a pad of 1e-10 biases the gradient on FCT-active runs (toro3 N = 200: relative
error 2.35 and cosine -0.73 against robust central differences, 0.105 and 0.9993 with 1e-6; lax N = 200: 3.2% and
2.7%).  "exact" and "frozen" (alpha under stop_gradient: biased by 16-29%,
explodes near vacuum) are diagnostics only; rollout() warns when they are used.  Opts.feat_grad = "frozen" stops
gradients through the network inputs (bounded but biased; a fallback when the full gradient explodes).  For
input-sensitive networks the full-horizon gradient grows without bound (1e12..1e82 for netio.init_random) and stops
being a descent direction: train with truncated backpropagation (tbptt = 20..100) and clip_by_global_norm, and log
global_norm(grad).  Derivatives with respect to the initial state take one-sided slopes where max(|u_L|, |u_R|) is
tied (uniform-velocity flow); parameter derivatives are not affected.  The loss itself jumps where an anti-diffusive
density flux at round-off level flips the Zalesak factor between 0 and 1 (an operator property shared with the C++;
SPEC section 9): AD ignores the jumps, finite differences see them, so compare with the median over several step
sizes, and down-weight symmetric stagnation problems (dblrare) in the loss.

Agreement with the C++.  From the same state, the explicit part is the C++ arithmetic (bitwise identical when
evaluated op by op without FMA; XLA contracts a*b+c into FMA on CPUs that have it, and fusion may rewrite a
few operations, giving 1-ulp differences; XLA_FLAGS=--xla_cpu_max_isa=AVX set before the first JAX call
disables the FMA contraction).  XLA flushes subnormal results to zero (2.2e-308 * 0.5 -> 0, where g++ keeps
1.1e-308), so the operator's exact-zero tests (the FCT skip test A == 0, P+ > 0, P- < 0, A_rho >= 0) can differ
where the C++ has a subnormal; this is an accepted round-off-level difference.  The pressure solve differs from the
C++ GMRES by its tolerance.  Over a whole run, differences at that level are amplified wherever the FCT factor is
discontinuous (alpha comes from the density alone but multiplies the momentum and energy parts; where the density
jump is at round-off level, its sign selects the Zalesak branch), so final states of FCT-active runs agree only to
the C++'s own sensitivity to its GMRES tolerance.  For the same reason batched (vmap, sharded) and single runs agree
only to round-off times that sensitivity (7e-11 on sod-type runs), not bit for bit; repeated calls are bitwise
reproducible.
"""
import dataclasses
import functools
import math
import warnings
from typing import Any, NamedTuple

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import bands_jax as BJ  # noqa: E402  (round-2 output mapping, SPEC section 12)
from jax import lax  # noqa: E402
from jax.lax.linalg import tridiagonal_solve  # noqa: E402

GAMMA = 1.4
GM1 = GAMMA - 1.0          # 0.3999999999999999, as GAMMA - 1.0 in the C++
RHO_MIN = 1e-12
P_MIN = 1e-12
SMALL = 1e-14
T_TOL = 1e-13              # run(): while (t < T - 1e-13)

TESTS = ("sod", "lax", "toro3", "toro4", "toro5", "toromod", "dblrare", "rptworare", "rptwoshocks",
         "rpcontact", "smooth", "contact", "contact1e3", "contact1e5", "colliding", "blast", "wave", "rp")
RP_KEYS = ("rL", "uL", "pL", "rR", "uR", "pR")
RP_DEFAULTS = (1.0, 0.0, 1.0, 0.125, 0.0, 0.1)     # test 'rp' (SPEC section 11): Sod by default, x0 = 0.5, T = 0.2
DOSES = ("host", "lw", "lxf", "const", "net")
DUMP_FIELDS = ("f", "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "a", "s2", "alpha", "mu_eff", "s2_eff", "nu")


# ------------------------------------------------------------------------------------------------------------
# containers
# ------------------------------------------------------------------------------------------------------------
class State(NamedTuple):
    """Conserved variables and the stored pressure (imex1d::State; p is the first Picard iterate)."""
    rho: Any
    q: Any
    E: Any
    p: Any


class Consts(NamedTuple):
    """Dynamic scalars of a setup (traced, batchable under vmap)."""
    eps: Any
    dx: Any
    T: Any
    cfl: Any


@dataclasses.dataclass(frozen=True)
class Grid:
    """Static part of a setup: number of cells and boundary condition ('periodic' or 'transmissive')."""
    N: int
    bc: str


class Setup(NamedTuple):
    name: str
    N: int            # number of cells (2 * Nphys for blast)
    Nphys: int        # N as passed to main_ldo1d (also the N in the output file name)
    bc: str           # 'periodic' or 'transmissive'
    eps: float
    dx: float
    T: float
    cfl: float
    xlo: float
    xhi: float
    x: Any            # cell centres (numpy)

    @property
    def grid(self):
        return Grid(self.N, self.bc)

    @property
    def consts(self):
        return Consts(jnp.float64(self.eps), jnp.float64(self.dx), jnp.float64(self.T), jnp.float64(self.cfl))


@dataclasses.dataclass(frozen=True)
class Opts:
    """Mirror of ldo1d::Params (the DK closure; EV and MK are not implemented).

    jacobi / warm / gmres_* only change how the C++ solves the pressure system; the twin solves it exactly.
    solver: 'banded' (cyclic tridiagonal after an even/odd reordering, O(N)), 'dense' (scatter-assembled LU,
    any N) or 'auto' (banded when the structure allows it, i.e. N >= 5, else dense).
    """
    dose: str = "host"            # host | lw | lxf | const | net
    a_const: float = 0.0          # dose == const
    s2_const: float = 0.0         # constant s2 for the non-net doses, clamped to [s2_lo, s2_hi] per face
    fct: bool = True
    cons_energy: bool = False     # ce=1
    picard: int = 2
    picard2_cap: bool = True      # p2cap
    startup: int = 5
    acoustic_dt: bool = False     # imex1d::Params::acoustic_dt (not settable from main_ldo1d)
    solver: str = "auto"
    fct_grad: str = "reg"         # derivative of the FCT factor (forward values identical in every mode):
                                  # reg (default: the Zalesak ratios q/P are differentiated with |P| padded by
                                  # fct_grad_delta * local density bound, which bounds the derivative where the
                                  # anti-diffusive inflow P is at round-off level) | exact (plain AD: NaN or inf on
                                  # full-length runs) | frozen (alpha under stop_gradient; biased); exact and frozen
                                  # are diagnostics only
    fct_grad_delta: float = 1e-6  # 1e-10 biases the gradient on FCT-active runs (toro3 N=200: 2.35 vs FD; 1e-6: 0.105)
    feat_grad: str = "exact"      # exact | frozen (network inputs under stop_gradient; forward identical)
    defect: bool = True           # solve each pressure system for the correction to the current Picard iterate,
                                  # p + A^{-1} (b - A p) (the same exact solution as A^{-1} b): like the C++ GMRES
                                  # (warm start or not), it leaves exactly uniform regions exactly uniform, where the
                                  # elimination of A^{-1} b leaves round-off noise (which the FCT then limits)
    mach_guard: Any = None        # time-step rule limited to the validated (M, nu) domain (ldo1d::Params::mach_guard,
                                  # main_ldo1d mguard=): None = on iff cons_energy, True, False
    # pressure positivity (SPEC section 11; ldo1d::Params positivity, p_eps, pos_theta, pos_M0, pos_newton, pos_relax)
    positivity: bool = False      # pos=0|1: the floor built into the pressure solve (needs ce=1)
    p_eps: float = 1e-7           # peps=: pressure floor p_eps
    pos_theta: float = 0.9        # ptheta=: target floor theta p_eps of Corollary 1
    pos_M0: float = 1e6 / GM1     # pm0=: baseline steep slope M0 = 1e6 / (gamma - 1)
    pos_newton: int = 50          # pnewton=: max Newton iterations per solve
    pos_relax: bool = False       # prelax=0|1: floor relaxation (needs positivity; not in the paper): after the
                                  # conservative energy update every cell with E - k < 0 is relaxed with its two
                                  # neighbours toward their mass-weighted mean velocity until the released kinetic
                                  # energy pays its debt (conserving mass, momentum and energy)
    # round-2 output mapping (SPEC section 12; ldo1d::Params map2, s2_frontier)
    map2: bool = False            # map2=0|1: dose=net uses the round-2 mapping on the exact joint set (refused with
                                  # the other doses)
    s2_frontier: Any = None       # s2f=<c>: doses host|lw|lxf|const with s2 = c (1 - x0^2) on the exact set, mu
                                  # raised to mu_min (None: off; the C++ uses NaN for off)
    clamp_grad: str = "exact"     # training only, forward values identical (no C++ key; SPEC section 12): reverse-mode
                                  # derivative of the two clamps of the map2 mapping. exact: the clamp's own (0
                                  # outside); pass: straight-through toward the inside (a gradient that would move the
                                  # clamped value back inside passes, the other one is 0), so a level that sits below
                                  # the frontier can still be raised where more dissipation lowers the loss (round 3)
    # FCT bounds at smooth extrema (SPEC section 13; ldo1d::Params fct_relax, fct_relax_ratio)
    fct_relax: float = 0.0        # fctrelax=<kappa>: raise (lower) the density bound of a cell by kappa |c| next to a
                                  # local maximum (minimum) of rho^n, c = minmod of the 3 second differences (0: off)
    fct_relax_ratio: float = 0.5  # fctratio=<sigma>: only where min |d| >= sigma max |d| (smooth curvature)

    def __post_init__(self):
        self.validate()

    def validate(self):
        """Refuse what ldo1d::check_config refuses (SPEC sections 4.1, 11 and 12); called on construction."""
        if self.dose not in DOSES:
            raise ValueError(f"dose {self.dose!r} not implemented in the twin (one of {DOSES})")
        if self.solver not in ("auto", "banded", "dense"):
            raise ValueError(f"unknown solver {self.solver!r}")
        if self.fct_grad not in ("exact", "frozen", "reg"):
            raise ValueError(f"unknown fct_grad {self.fct_grad!r}")
        if self.feat_grad not in ("exact", "frozen"):
            raise ValueError(f"unknown feat_grad {self.feat_grad!r}")
        if self.mach_guard not in (None, True, False):
            raise ValueError(f"mach_guard must be None, True or False (got {self.mach_guard!r})")
        # ldo1d::check_config (SPEC section 4): refused configurations
        if int(self.picard) < 1:
            raise ValueError("picard must be >= 1")
        if self.cons_energy and int(self.picard) != 3:
            raise ValueError("the conservative energy update (ce=1) is validated with picard = 3 only (SPEC section 4: "
                             "with picard = 2 the coupled step is unstable even at s2 = 0 on the capped band)")
        if self.mach_guard is True and not stability_domain(self)[0]:
            raise ValueError("no validated stability domain for this configuration (Mach guard)")
        # SPEC section 11 (the parameters are checked whether or not positivity is on; non-finite p_eps and M0 are
        # refused as well)
        # SPEC section 12 (refused whether or not the option would act)
        if self.map2 and int(self.picard) == 2:
            raise ValueError("map2 needs picard = 3 (the 2-Picard cap holds for s2 in [-2, 0] only)")
        if self.map2 and self.dose != "net":
            raise ValueError("map2 is the output mapping of the network dose (dose='net'); the constant control on the "
                             "exact joint set is s2_frontier")
        if self.clamp_grad not in ("exact", "pass"):
            raise ValueError(f"clamp_grad must be 'exact' or 'pass' (got {self.clamp_grad!r})")
        if self.clamp_grad == "pass" and not (self.dose == "net" and self.map2):
            raise ValueError("clamp_grad='pass' applies to the clamps of the map2 mapping (dose='net', map2=True)")
        if self.s2_frontier is not None:
            c = float(self.s2_frontier)
            if not math.isfinite(c):
                raise ValueError(f"s2_frontier must be finite (got {self.s2_frontier!r})")
            if self.dose == "net":
                raise ValueError("s2_frontier is a constant control of the doses host|lw|lxf|const")
            if self.s2_const != 0.0:
                raise ValueError("s2_frontier and s2_const exclude each other")
            if int(self.picard) == 2:
                raise ValueError("s2_frontier needs picard = 3 (the 2-Picard cap holds for s2 in [-2, 0] only)")
        if self.positivity and not self.cons_energy:
            raise ValueError("positivity (pos=1) needs the conservative energy update (ce=1): the upstream reassembly "
                             "(ce=0) is not conservative (SPEC section 11)")
        if self.pos_relax and not self.positivity:
            raise ValueError("the floor relaxation (prelax=1) needs pressure positivity (pos=1) (SPEC section 11)")
        if not (math.isfinite(self.p_eps) and self.p_eps > 0.0):
            raise ValueError(f"p_eps must be > 0 (got {self.p_eps!r})")
        if not (0.0 < self.pos_theta < 1.0):
            raise ValueError(f"pos_theta must be in (0, 1) (got {self.pos_theta!r})")
        if not (math.isfinite(self.pos_M0) and self.pos_M0 > 1.0 / GM1):
            raise ValueError(f"pos_M0 must be > 1/(gamma - 1) (got {self.pos_M0!r})")
        try:                      # an integer >= 1 (NaN, inf and non-numbers refused)
            ok = self.pos_newton >= 1 and math.floor(self.pos_newton) == self.pos_newton
        except (TypeError, ValueError, OverflowError):
            ok = False
        if not ok:
            raise ValueError(f"pos_newton must be an integer >= 1 (got {self.pos_newton!r})")
        # SPEC section 13
        if not (math.isfinite(self.fct_relax) and self.fct_relax >= 0.0):
            raise ValueError(f"fct_relax must be finite and >= 0 (got {self.fct_relax!r})")
        if self.fct_relax > 0.0 and not self.fct:
            raise ValueError("fct_relax relaxes the FCT bounds; it needs fct=True")
        if not (0.0 <= self.fct_relax_ratio <= 1.0):
            raise ValueError(f"fct_relax_ratio must be in [0, 1] (got {self.fct_relax_ratio!r})")


HOST_FIX = dict(cons_energy=True, picard=3)     # ce=1 picard=3 (jacobi=1 warm=1 only affect the C++ GMRES): round 1
HOST_FIX2 = dict(HOST_FIX, positivity=True, pos_relax=True)   # the round-2 host, ce=1 picard=3 pos=1 prelax=1
                                                # (run_suite.FIX2; SPEC section 11)
HOST_FIX2_PAPER = dict(HOST_FIX, positivity=True)             # the paper's positivity method alone, pos=1 prelax=0
                                                # (run_suite.FIX2_PAPER), for comparison


def stability_domain(opts):
    """ldo1d::stability_domain (SPEC section 4): (ok, (nu_a, M_a, M_b, nu_b)) of the configuration; the face Courant
    number must stay below nu_limit(M) = nu_a for M <= M_a, linear to nu_b on [M_a, M_b], nu_b beyond (and for NaN)."""
    if opts.cons_energy:
        if opts.picard == 3:
            return True, (1.0, 1.5, 2.0, 0.7)
    elif opts.picard == 3:
        return True, (1.0, 2.0, 3.0, 0.8)
    elif opts.picard == 2 and opts.picard2_cap:
        return True, (0.99, 1.0, 1.0, 0.45)
    return False, (1.0, 0.0, 0.0, 1.0)


def guard_on(opts):
    """ldo1d::guard_on: the Mach guard of the time-step rule (None = on iff cons_energy)."""
    return bool(opts.cons_energy) if opts.mach_guard is None else bool(opts.mach_guard)


def nu_limit(D, M):
    """ldo1d::nu_limit: largest validated face Courant number at the local Mach number M (array)."""
    nu_a, M_a, M_b, nu_b = D
    ramp = nu_a + (nu_b - nu_a) * ((M - M_a) / (M_b - M_a)) if M_b > M_a else nu_b
    return jnp.where(M <= M_a, nu_a, jnp.where(M < M_b, ramp, nu_b))


_C_SPACE = " \t\n\v\f\r"   # isspace() in the C locale


def _strtod(key, val):
    """main_ldo1d's num(): std::strtod over the whole value (C locale: leading white space allowed, nothing after the
    number; decimal or hexadecimal floats, inf, infinity, nan, nan(chars)), else ValueError."""
    t = val.lstrip(_C_SPACE)
    body = (t[1:] if t[:1] in ("+", "-") else t).lower()
    v = None
    if body.startswith("nan(") and body.endswith(")") and all(c.isascii() and (c.isalnum() or c == "_")
                                                               for c in body[4:-1]):
        v = math.nan
    elif body and t.isascii() and "_" not in t and t == t.rstrip(_C_SPACE):   # float() also takes 1_0, "5 ", "５"
        try:
            v = float.fromhex(t) if body.startswith("0x") else float(t)
        except ValueError:
            v = None
    if v is None:
        raise ValueError(f"bad value {key}={val}")
    return v


def parse_keys(keys):
    """main_ldo1d key=value options -> (Opts, setup overrides {T, cfl}).  Ignores the C++-only solver keys.  The keys
    that main_ldo1d reads with its strict num() (peps, ptheta, pm0, pnewton and the test-rp keys rL uL pL rR uR pR x0)
    are parsed as strtod over the whole value (_strtod); pnewton must then be an integer in [1, 1e9] (5e1 and 50.0
    are 50, 50.5 is refused), as in main_ldo1d."""
    kv = {}
    for k in keys:
        name, val = k.split("=", 1)
        kv[name] = val
    o = {}
    if "dose" in kv:
        o["dose"] = kv.pop("dose")
    if "a" in kv:
        o["a_const"] = float(kv.pop("a"))
    if "s2" in kv:
        o["s2_const"] = float(kv.pop("s2"))
    if "fct" in kv:
        o["fct"] = kv.pop("fct") != "0"
    if "ce" in kv:
        o["cons_energy"] = kv.pop("ce") != "0"
    if "picard" in kv:
        o["picard"] = int(kv.pop("picard"))
    if "p2cap" in kv:
        o["picard2_cap"] = kv.pop("p2cap") != "0"
    if "startup" in kv:
        o["startup"] = int(kv.pop("startup"))
    if "mguard" in kv:
        o["mach_guard"] = kv.pop("mguard") != "0"
    if "pos" in kv:                                   # SPEC section 11
        o["positivity"] = kv.pop("pos") != "0"
    if "prelax" in kv:
        o["pos_relax"] = kv.pop("prelax") != "0"
    if "map2" in kv:                                  # SPEC section 12
        o["map2"] = kv.pop("map2") != "0"
    if "s2f" in kv:
        v = _strtod("s2f", kv.pop("s2f"))
        if not math.isfinite(v):
            raise ValueError(f"s2_frontier must be finite (got s2f={v!r})")
        o["s2_frontier"] = v
    for key, name in (("peps", "p_eps"), ("ptheta", "pos_theta"), ("pm0", "pos_M0"), ("fctrelax", "fct_relax"),
                      ("fctratio", "fct_relax_ratio")):
        if key in kv:
            o[name] = _strtod(key, kv.pop(key))
    if "pnewton" in kv:                               # main_ldo1d: strtod, then an integer in [1, 1e9]
        v = _strtod("pnewton", kv.pop("pnewton"))
        if not (1.0 <= v <= 1e9 and v == math.floor(v)):
            raise ValueError(f"pos_newton must be an integer >= 1 (got pnewton={v!r})")
        o["pos_newton"] = int(v)
    closure = kv.pop("closure", "dk")
    if closure != "dk":
        raise ValueError("only the DK closure is implemented")
    over = {}
    for name in ("x0",) + RP_KEYS:                    # main_ldo1d num()
        if name in kv:
            over[name] = _strtod(name, kv.pop(name))
    for name in ("T", "cfl", "k", "amp", "M", "u0"):
        if name in kv:
            over[name] = float(kv.pop(name))
    for name in ("var", "bc"):
        if name in kv:
            over[name] = kv.pop(name)
    for name in ("jacobi", "warm", "gtol", "grestart", "gmaxit", "out", "weights", "dump", "trace"):
        kv.pop(name, None)
    if kv:
        raise ValueError(f"unsupported keys {sorted(kv)}")
    return Opts(**o), over


# ------------------------------------------------------------------------------------------------------------
# initial data (main_ldo1d.cpp), computed with Python floats and libm in the C++ operation order
# ------------------------------------------------------------------------------------------------------------
def init_test(name, N, **overrides):
    """Initial state and setup of main_ldo1d `<name> <N>`; overrides: T, cfl (the C++ keys), and k, amp, var
    ('rho', 'u' or 'p': the variable that carries the wave), M (eps = gamma M^2) and u0 (base velocity, default 1)
    for the wave test 'wave'; rL, uL, pL, rR, uR, pR (default Sod), x0 (0.5) and bc ('transmissive' (default) or
    'periodic') for the Riemann problem 'rp' on [0, 1] (SPEC section 11; T = 0.2, eps = 1, cfl 0.4)."""
    allowed = {"T", "cfl"}
    if name == "wave":
        allowed |= {"k", "amp", "var", "M", "u0"}
    elif name == "rp":
        allowed |= {"x0", "bc"} | set(RP_KEYS)
    bad = set(overrides) - allowed
    if bad:
        raise ValueError(f"unsupported overrides {sorted(bad)}")
    Nphys = int(N)
    N = Nphys
    T, xlo, xhi, cfl, eps, bc = 0.0, 0.0, 1.0, 0.4, 1.0, "transmissive"
    rho = u = p = None

    def grid(i):
        return xlo + (i + 0.5) * (xhi - xlo) / N

    def riemann(rL, uL, pL, rR, uR, pR, x0):
        rr, uu, pp = [], [], []
        for i in range(N):
            left = grid(i) < x0
            rr.append(float(rL if left else rR))
            uu.append(float(uL if left else uR))
            pp.append(float(pL if left else pR))
        return rr, uu, pp

    if name == "sod":
        rho, u, p = riemann(1, 0, 1, 0.125, 0, 0.1, 0.5); T = 0.25
    elif name == "lax":
        rho, u, p = riemann(0.445, 0.698, 3.528, 0.5, 0, 0.571, 0.5); T = 0.14
    elif name == "toro3":
        rho, u, p = riemann(1, 0, 1000, 1, 0, 0.01, 0.5); T = 0.012
    elif name == "toro4":
        rho, u, p = riemann(1, 0, 0.01, 1, 0, 100, 0.5); T = 0.035
    elif name == "toro5":
        rho, u, p = riemann(5.99924, 19.5975, 460.894, 5.99242, -6.19633, 46.0950, 0.5); T = 0.035
    elif name == "toromod":
        rho, u, p = riemann(1, 0.75, 1, 0.125, 0, 0.1, 0.3); T = 0.2
    elif name == "dblrare":
        rho, u, p = riemann(1, -2, 0.4, 1, 2, 0.4, 0.5); T = 0.15
    elif name == "rptworare":
        rho, u, p = riemann(1, -1, 0.4, 1, 1, 0.4, 0.5); T = 0.15
    elif name == "rptwoshocks":
        rho, u, p = riemann(1, 2, 0.1, 1, -2, 0.1, 0.5); T = 0.8
    elif name == "rpcontact":
        rho, u, p = riemann(1000, 1, 1e5, 0.01, 1, 1e5, 0.25); T = 0.5
    elif name == "rp":     # SPEC section 11: a Riemann problem with the states as keys; periodic: a second jump at 0
        bc = overrides.get("bc", "transmissive")
        if bc not in ("transmissive", "periodic"):
            raise ValueError("rp: bc must be transmissive or periodic")
        vals = [float(overrides.get(k, d)) for k, d in zip(RP_KEYS, RP_DEFAULTS)]
        x0 = float(overrides.get("x0", 0.5))
        rL_, uL_, pL_, rR_, uR_, pR_ = vals
        if not (rL_ > 0.0 and rR_ > 0.0 and pL_ > 0.0 and pR_ > 0.0 and all(map(math.isfinite, vals + [x0]))):
            raise ValueError("rp: rho and p must be finite and > 0, u and x0 finite")
        rho, u, p = riemann(*vals, x0); T = 0.2
    elif name == "smooth":
        xlo, xhi, T, bc, cfl = -1.0, 1.0, 2.0, "periodic", 0.95
        u, p, rho = [1.0] * N, [1.0] * N, []
        for i in range(N):
            s = math.sin(math.pi * grid(i))
            rho.append(2.0 + s * s * s * s)
    elif name.startswith("contact"):
        p0 = 1.0
        if name == "contact1e3":
            p0 = 1e3
        elif name == "contact1e5":
            p0 = 1e5
        rho, u, p = riemann(1, 1, p0, 0.1, 1, p0, 0.5); T = 0.4
    elif name == "colliding":
        M = 1.0 / 11.0
        u0b = 2.0 * math.sqrt(1.4)
        PREF = 0.955 * u0b * u0b
        xlo, xhi, T, eps, bc = -22.0, 22.0, 0.378, 1.4 * M * M, "periodic"
        rho, u, p = [], [], []
        for i in range(N):
            x = grid(i)
            ct = 1.0 - math.cos(2.0 * math.pi * x / 22.0)
            sg = float((x > 0) - (x < 0))
            rho.append(0.955 + 0.5 * M * 2.0 * ct)
            u.append(-0.5 * u0b * sg * ct)
            p.append(PREF + 0.5 * M * PREF * 2.8 * ct)
    elif name == "wave":   # entropy wave (the Fourier tests of learned/golden_test.py); var: rho (default), u or p
        k, amp = float(overrides.get("k", 1.0)), float(overrides.get("amp", 1e-3))
        var = overrides.get("var", "rho")
        if var not in ("rho", "u", "p"):
            raise ValueError("wave: var must be rho, u or p")
        xlo, xhi, T, bc = 0.0, 1.0, 1.0, "periodic"
        if "M" in overrides:
            Mach = float(overrides["M"])
            if not Mach > 0.0:
                raise ValueError("wave: M must be > 0")
            eps = GAMMA * Mach * Mach
        u0 = float(overrides.get("u0", 1.0))
        prim = {"rho": [1.0] * N, "u": [u0] * N, "p": [1.0] * N}
        base = u0 if var == "u" else 1.0
        for i in range(N):
            prim[var][i] = base + amp * math.cos(2.0 * math.pi * k * grid(i))
        rho, u, p = prim["rho"], prim["u"], prim["p"]
    elif name == "blast":
        N = 2 * Nphys
        xlo, xhi, T, bc = 0.0, 2.0, 0.038, "periodic"
        rho, u, p = [1.0] * N, [0.0] * N, []
        for i in range(N):
            x = grid(i)
            if x >= 1.0:
                x = 2.0 - x
            p.append(1000.0 if x < 0.1 else (100.0 if x > 0.9 else 0.01))
    else:
        raise ValueError(f"unknown test {name!r}")

    if "T" in overrides:
        T = float(overrides["T"])
    if "cfl" in overrides:
        cfl = float(overrides["cfl"])
    dx = (xhi - xlo) / N
    rho, u, p = (np.array(v, dtype=np.float64) for v in (rho, u, p))
    q = rho * u                                                  # imex1d::init
    E = p / (GAMMA - 1.0) + 0.5 * eps * rho * u * u
    x = np.array([grid(i) for i in range(N)])
    state = State(jnp.asarray(rho), jnp.asarray(q), jnp.asarray(E), jnp.asarray(p))
    return state, Setup(name, N, Nphys, bc, float(eps), float(dx), float(T), float(cfl), float(xlo), float(xhi), x)


def primitives(S):
    """rho, u, p as written by main_ldo1d (u = q / max(rho, 1e-12), p = the stored pressure)."""
    return S.rho, S.q / jnp.maximum(S.rho, 1e-12), S.p


def totals(S, dx):
    """Mass, momentum, energy (sum of the cell values times dx)."""
    return jnp.stack([jnp.sum(S.rho * dx), jnp.sum(S.q * dx), jnp.sum(S.E * dx)])


def load_cpp_output(path):
    """Read a main_ldo1d output file: 20-double header, then rho, u, p."""
    raw = np.fromfile(path)
    h = raw[:20]
    n = int(h[0])
    a = raw[20:]
    return dict(N=n, xlo=h[1], xhi=h[2], eps=h[3], steps=int(h[4]), tot0=h[5:8], tot1=h[8:11], limited=h[11],
                viol_lo=h[12], viol_hi=h[13], mean_a=h[14], clip_p=h[15], fct_viol=h[16], below=h[17],
                mean_s2=h[18], viol_joint=h[19], rho=a[:n], u=a[n:2 * n], p=a[2 * n:3 * n], header=h)


# ------------------------------------------------------------------------------------------------------------
# network
# ------------------------------------------------------------------------------------------------------------
def as_params(layers):
    """[(W, b), ...] (numpy, from netio) -> pytree of jnp float64 arrays (shapes checked: check_net)."""
    params = [(jnp.asarray(W, dtype=jnp.float64), jnp.asarray(b, dtype=jnp.float64)) for W, b in layers]
    check_net(params)
    return params


def check_net(params):
    """The network of Dose::net: 8 inputs, 2 outputs, W_l of shape (n_in, n_out) with b_l of shape (n_out,) and each
    layer's input size equal to the previous output size (ldo1d::Net::load and advective_flux check the same)."""
    if not params:
        raise ValueError("network without layers")
    n_prev = 8
    for l, (W, b) in enumerate(params):
        if W.ndim != 2 or b.ndim != 1 or W.shape[1] != b.shape[0]:
            raise ValueError(f"layer {l}: W {W.shape} and b {b.shape} do not form a dense layer")
        if W.shape[0] != n_prev:
            raise ValueError(f"layer {l}: {W.shape[0]} inputs, expected {n_prev}")
        n_prev = W.shape[1]
    if n_prev != 2:
        raise ValueError(f"the network must have 2 outputs (has {n_prev})")


def load_net(path):
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import netio
    return as_params(netio.load(path))


@jax.custom_vjp
def clamp_pass(z, lo, hi):
    """min(hi, max(lo, z)) (the same operations as the plain clamp, so the same values bit for bit); its reverse-mode
    derivative passes the incoming cotangent g to z inside [lo, hi] and, outside, only where it moves z back inside
    (below lo: min(g, 0), so that a gradient-descent step raises z; above hi: max(g, 0)); the active bound receives g.
    Opts.clamp_grad = 'pass' (training only; reverse mode only: no JVP rule).  lo and hi have the shape of z."""
    return jnp.minimum(hi, jnp.maximum(lo, z))


def _clamp_pass_fwd(z, lo, hi):
    return jnp.minimum(hi, jnp.maximum(lo, z)), (z, lo, hi)


def _clamp_pass_bwd(res, g):
    z, lo, hi = res
    below, above = z < lo, z > hi
    gz = jnp.where(below, jnp.minimum(g, 0.0), jnp.where(above, jnp.maximum(g, 0.0), g))
    return gz, jnp.where(below, g, 0.0), jnp.where(above, g, 0.0)


clamp_pass.defvjp(_clamp_pass_fwd, _clamp_pass_bwd)


def mlp(x, layers):
    """SPEC section 3: h_{l+1} = tanh(b_l + h_l W_l) (hidden), z = b_{L-1} + h_{L-1} W_{L-1}."""
    h = x
    L = len(layers)
    for l, (W, b) in enumerate(layers):
        h = jnp.dot(h, W) + b
        if l < L - 1:
            h = jnp.tanh(h)
    return h


# ------------------------------------------------------------------------------------------------------------
# operator pieces
# ------------------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _indices(N, bc):
    """imex1d::Ext index maps (static numpy arrays)."""
    if bc == "periodic":
        def ext(j):
            return np.mod(j, N)
    elif bc == "transmissive":
        def ext(j):
            return np.clip(j, 0, N - 1)
    else:
        raise ValueError(f"unknown bc {bc!r}")
    f = np.arange(N + 1)
    i = np.arange(N)
    return dict(c0=ext(f - 2), c1=ext(f - 1), c2=ext(f), c3=ext(f + 1),
                im1=ext(i - 1), ip1=ext(i + 1), im2=ext(i - 2), ip2=ext(i + 2))


def pres(r, q, E, eps):
    """imex1d::pres (floored at P_MIN)."""
    return jnp.maximum(GM1 * (E - eps * 0.5 * q * q / jnp.maximum(r, RHO_MIN)), P_MIN)


def pres_state(S, eps, opts):
    """ldo1d::cell_pressure (SPEC section 11): the pressure of a stored state, wherever round 1 used imex1d::pres on
    the state (features pc, cell Mach numbers, time step, Mach guard).  Without positivity: pres().  With it: pres()
    where (gamma-1) (E - 0.5 eps q^2 / max(rho, RHO_MIN)) >= p_eps, else the stored S.p (on a floored cell E - k can be
    small or negative while S.p is the positive surrogate of the modified relation)."""
    if not opts.positivity:
        return pres(S.rho, S.q, S.E, eps)
    pe = GM1 * (S.E - eps * 0.5 * S.q * S.q / jnp.maximum(S.rho, RHO_MIN))   # the unfloored pres() (same operations)
    return jnp.where(pe >= opts.p_eps, jnp.maximum(pe, P_MIN), S.p)


def mu_upper(nu, opts):
    """ldo1d::mu_upper: 1, or bands1::mu_cap_picard2_1d(nu) with 2 Picard iterations and the cap on."""
    if opts.picard2_cap and opts.picard == 2:
        return jnp.where(jnp.abs(nu) <= 0.77, 1.0, 0.994)
    return jnp.ones_like(nu)


def s_of_level(a, smax, lam, mu_hi):
    """ldo1d::s_of_level: level a in [-1, 1] -> s_eff with lam s_eff in {nu^2 (a=-1), nu (0), mu_hi (+1)}."""
    a = jnp.minimum(1.0, jnp.maximum(-1.0, a))
    s_pos = smax + a * jnp.maximum(0.0, mu_hi / lam - smax)
    s_neg = smax + a * (smax - lam * smax * smax)
    return jnp.where(a == 0.0, smax, jnp.where(a > 0.0, s_pos, s_neg))


def _phi(a, b, ref):
    t = 1e-6 * ref
    return 2.0 * a * b / (a * a + b * b + t * t)


@jax.custom_jvp
def _ratio_reg(num, den, pad):
    """num / den; the derivative uses den + sign(den) pad (bounded where |den| is at round-off level)."""
    return num / den


@_ratio_reg.defjvp
def _ratio_reg_jvp(primals, tangents):
    num, den, pad = primals
    dn, dd, _ = tangents
    r = num / den
    dr = den + jnp.where(den >= 0.0, pad, -pad)
    return r, dn / dr - r * dd / dr


def features(rc, uc, pc, lam, ix):
    """SPEC section 2: per-face features x0..x7, shape (N+1, 8).  rc = max(rho, RHO_MIN), uc = q / rc,
    pc = pres_state(S, eps, opts) per cell (pres() without positivity).  x4..x7 weight the two smoothness values with
    the upwind weight wu = (1 + r)/2, wd = (1 - r)/2, r = u_f / smax (continuous, mirror symmetric)."""
    c0, c1, c2, c3 = ix["c0"], ix["c1"], ix["c2"], ix["c3"]
    u1, u2 = uc[c1], uc[c2]
    smax = jnp.maximum(jnp.maximum(jnp.abs(u1), jnp.abs(u2)), SMALL)
    nu = lam * smax
    x0 = jnp.minimum(nu, 1.0)
    x1 = jnp.minimum(1.0, jnp.maximum(-1.0, lam * (u2 - u1)))
    r = (0.5 * (u1 + u2)) / smax
    wu, wd = 0.5 + 0.5 * r, 0.5 - 0.5 * r
    out = [x0, x1]
    sm = []
    for v in (rc, pc):
        v0, v1, v2, v3 = v[c0], v[c1], v[c2], v[c3]
        out.append(jnp.abs(v2 - v1) / (v2 + v1))
        DL, DC, DR = v1 - v0, v2 - v1, v3 - v2
        ref = 0.5 * (v1 + v2)
        pL, pR = _phi(DL, DC, ref), _phi(DR, DC, ref)
        sm += [wu * pL + wd * pR, wu * pR + wd * pL]
    return jnp.stack(out + sm, axis=-1)


S2_LO = -3.0                     # ldo1d kS2Lo (SPEC section 12)
S2_CAP = BJ.S2_CAP_FACTOR        # ldo1d kS2CapFactor = 1.45: s2 <= 1.45 (1 - x0^2), below the upper fold


def _exact_map(opts):
    """True if the dose uses the round-2 mapping on the exact joint set (SPEC section 12)."""
    return (opts.dose == "net" and opts.map2) or opts.s2_frontier is not None


def _s2_range(x0, opts):
    if opts.picard2_cap and opts.picard == 2:
        return jnp.full_like(x0, -2.0), jnp.zeros_like(x0)
    return jnp.full_like(x0, -3.0), 0.75 * (1.0 - x0 * x0)


def advective_flux(S, lam, eps, steps, params, dv, grid, opts, want=None):
    """ldo1d::advective_flux with the dispersion channel and FCT (SPEC sections 1-5; the round-2 mapping and the
    constant control on the exact joint set, map2 and s2_frontier: section 12).

    lam = dt/dx; steps = completed steps (startup rule); dv = (a_const, s2_const); want in (None, 'stats', 'diag').
    Returns Fr, Fm, FE (length N+1, limited) and a dict of per-face quantities (empty if want is None).
    """
    N = grid.N
    ix = _indices(N, grid.bc)
    c0, c1, c2, c3 = ix["c0"], ix["c1"], ix["c2"], ix["c3"]
    r, q, E = S.rho, S.q, S.E
    rc = jnp.maximum(r, RHO_MIN)                       # rL, rR (and the B2 stencil) use the floored density
    uc = q / rc
    kc = 0.5 * eps * q * q / rc
    rL, rR = rc[c1], rc[c2]
    qL, qR = q[c1], q[c2]
    EL, ER = E[c1], E[c2]
    uL, uR = uc[c1], uc[c2]
    kL, kR = kc[c1], kc[c2]
    smax = jnp.maximum(jnp.maximum(jnp.abs(uL), jnp.abs(uR)), SMALL)
    nu = lam * smax
    mu_hi = mu_upper(nu, opts)
    x0 = jnp.minimum(nu, 1.0)
    s2_lo, s2_hi = _s2_range(x0, opts)

    feats = None
    if opts.dose == "net" or want == "diag":
        feats = features(rc, uc, pres_state(S, eps, opts), lam, ix)     # pc (SPEC sections 1 and 11)
        if opts.feat_grad == "frozen":
            feats = lax.stop_gradient(feats)

    a_const, s2_const = dv
    zero = jnp.zeros_like(nu)
    if opts.dose == "net":
        if params is None:
            raise ValueError("dose 'net' needs the network parameters (params = as_params(layers))")
        check_net(params)
        z = mlp(feats, params)
        if opts.map2:   # SPEC section 12: the level clamped below, s2 piecewise linear with the corner at z1 = 0
            a = z[:, 0]
            n = 1.0 - x0 * x0
            sc = 0.75 * n
            s2 = jnp.where(z[:, 1] >= 0.0, sc + n * z[:, 1], sc + (sc - S2_LO) * z[:, 1])
            if opts.clamp_grad == "pass":   # the same clamps (values bit for bit), straight-through toward the inside
                a = clamp_pass(a, jnp.full_like(a, -1.0), jnp.full_like(a, 1.0))
                s2 = clamp_pass(s2, jnp.full_like(s2, S2_LO), S2_CAP * n)
            else:
                s2 = jnp.minimum(S2_CAP * n, jnp.maximum(S2_LO, s2))
        else:
            a = jnp.tanh(z[:, 0])
            t = jnp.tanh(z[:, 1])
            s2 = jnp.where(t >= 0.0, t * s2_hi, -t * s2_lo)
    else:
        a = {"host": zero, "lw": zero - 1.0, "lxf": zero + 1.0, "const": zero + a_const}[opts.dose]
        s2 = jnp.minimum(jnp.maximum(s2_const, s2_lo), s2_hi)
        if opts.s2_frontier is not None:   # SPEC section 12: the constant control on the exact set
            n = 1.0 - x0 * x0
            s2 = jnp.minimum(S2_CAP * n, jnp.maximum(S2_LO, float(opts.s2_frontier) * n))
    if opts.clamp_grad != "pass":                  # (pass: a is clamped already; a second clamp would halve the
        a = jnp.minimum(1.0, jnp.maximum(-1.0, a))     # gradient at a = -1, where jnp.maximum splits ties)
    # the level used (s_of_level clamps the same way): dump, sum_a
    in_startup = steps < opts.startup
    a = jnp.where(in_startup, 0.0, a)
    s2 = jnp.where(in_startup, 0.0, s2)

    if _exact_map(opts):   # SPEC section 12: mu on the exact band [mu_min(x0, s2), min(mu_upper, mu_max(x0, s2))]
        lo, hi = BJ.band_capped(x0, s2)
        mu_top = jnp.minimum(mu_hi, hi)
        mu_mid = jnp.minimum(mu_top, jnp.maximum(lo, x0))
        if opts.dose == "net":
            mu = jnp.where(a <= 0.0, lo + (a + 1.0) * (mu_mid - lo), mu_mid + a * (mu_top - mu_mid))
        else:
            mu = jnp.minimum(mu_top, jnp.maximum(lo, lam * s_of_level(a, smax, lam, mu_hi)))
        s_eff = jnp.where(in_startup, s_of_level(a, smax, lam, mu_hi), mu / lam)
    else:
        s_eff = s_of_level(a, smax, lam, mu_hi)
    s_low = jnp.maximum(s_eff, smax)
    Fr = 0.5 * (qL + qR) - 0.5 * s_low * (rR - rL)
    Fm = 0.5 * (qL * uL + qR * uR) - 0.5 * s_low * (qR - qL)
    FE = 0.5 * (kL * uL + kR * uR) - 0.5 * s_low * (ER - EL)
    ds = 0.5 * (s_low - s_eff)
    Ar, Am, AE = ds * (rR - rL), ds * (qR - qL), ds * (ER - EL)

    # dispersion channel: A += -(1/6) s2 B2, B2 = (g3 - g2 - g1 + g0)/2, g = (q, q u, k u).  For s2 = 0 the added
    # term is an exact (signed) zero, so every value is unchanged.
    q0, q3 = q[c0], q[c3]
    u0, u3 = uc[c0], uc[c3]
    k0, k3 = kc[c0], kc[c3]
    B2r = 0.5 * (q3 - qR - qL + q0)
    B2m = 0.5 * (q3 * u3 - qR * uR - qL * uL + q0 * u0)
    B2e = 0.5 * (k3 * u3 - kR * uR - kL * uL + k0 * u0)
    cs = (1.0 / 6.0) * s2
    Ar, Am, AE = Ar - cs * B2r, Am - cs * B2m, AE - cs * B2e

    # Zalesak FCT on density: bounds from rho^n and the low-order rho^L over {i-1, i, i+1}
    if opts.fct:
        im1, ip1 = ix["im1"], ix["ip1"]
        rhoL = r - lam * (Fr[1:] - Fr[:-1])
        mx = jnp.maximum(jnp.maximum(jnp.maximum(r[im1], r), jnp.maximum(r[ip1], rhoL[im1])),
                         jnp.maximum(rhoL, rhoL[ip1]))
        mn = jnp.minimum(jnp.minimum(jnp.minimum(r[im1], r), jnp.minimum(r[ip1], rhoL[im1])),
                         jnp.minimum(rhoL, rhoL[ip1]))
        if opts.fct_relax > 0.0:   # SPEC section 13: relaxed bounds at smooth extrema of rho^n
            d2 = r[im1] - 2.0 * r + r[ip1]
            dm, dp = d2[im1], d2[ip1]
            neg = (dm < 0.0) & (d2 < 0.0) & (dp < 0.0)
            pos = (dm > 0.0) & (d2 > 0.0) & (dp > 0.0)
            c = jnp.where(pos, jnp.minimum(jnp.minimum(dm, d2), dp),
                          jnp.where(neg, jnp.maximum(jnp.maximum(dm, d2), dp), 0.0))
            big = jnp.maximum(jnp.maximum(jnp.abs(dm), jnp.abs(d2)), jnp.abs(dp))
            c = jnp.where(jnp.abs(c) < opts.fct_relax_ratio * big, 0.0, c)
            if grid.bc != "periodic":   # transmissive: not where the stencil i-2..i+2 reaches past the boundary
                inner = np.zeros(N, dtype=bool)
                inner[2:N - 2] = True
                c = jnp.where(inner, c, 0.0)
            lmx = (r >= r[im1]) & (r >= r[ip1])
            lmn = (r <= r[im1]) & (r <= r[ip1])
            mx = jnp.where((c < 0.0) & (lmx[im1] | lmx | lmx[ip1]), mx - opts.fct_relax * c, mx)
            mn = jnp.where((c > 0.0) & (lmn[im1] | lmn | lmn[ip1]), mn - opts.fct_relax * c, mn)
        mn = jnp.maximum(mn, RHO_MIN)
        inL = lam * Ar[:-1]
        inR = -lam * Ar[1:]
        pp = jnp.maximum(0.0, inL) + jnp.maximum(0.0, inR)
        pm = jnp.minimum(0.0, inL) + jnp.minimum(0.0, inR)
        qp, qm = mx - rhoL, mn - rhoL
        pp_ok, pm_ok = pp > 0.0, pm < 0.0
        pp_s, pm_s = jnp.where(pp_ok, pp, 1.0), jnp.where(pm_ok, pm, -1.0)
        if opts.fct_grad == "reg":
            pad = opts.fct_grad_delta * lax.stop_gradient(mx)
            ratp = _ratio_reg(jnp.maximum(0.0, qp), pp_s, pad)
            ratm = _ratio_reg(jnp.minimum(0.0, qm), pm_s, pad)
        else:
            ratp = jnp.maximum(0.0, qp) / pp_s
            ratm = jnp.minimum(0.0, qm) / pm_s
        Rp = jnp.where(pp_ok, jnp.minimum(1.0, ratp), 1.0)
        Rm = jnp.where(pm_ok, jnp.minimum(1.0, ratm), 1.0)
        al = jnp.where(Ar >= 0.0, jnp.minimum(Rp[c2], Rm[c1]), jnp.minimum(Rp[c1], Rm[c2]))
        skip = (Ar == 0.0) & (Am == 0.0) & (AE == 0.0)
        alpha = jnp.where(skip, 1.0, al)
        if opts.fct_grad == "frozen":
            alpha = lax.stop_gradient(alpha)
    else:
        alpha = jnp.ones_like(Ar)
    Fr, Fm, FE = Fr + alpha * Ar, Fm + alpha * Am, FE + alpha * AE

    info = {}
    if want is not None:
        mu_eff = lam * (s_low - alpha * (s_low - s_eff))
        s2_eff = alpha * s2
        # local Mach number per cell (as ldo1d::run) and per face, M_f = max(M_L, M_R): stability-domain diagnostic
        uu, cc = _cell_speeds(S, eps, opts)
        Mc = uu / cc
        info = dict(a=a, s2=s2, alpha=alpha, mu_eff=mu_eff, s2_eff=s2_eff, nu=nu, x0=x0, mu_up=mu_hi,
                    below=s_eff < s_low, absA=jnp.abs(Ar), Mf=jnp.maximum(Mc[c1], Mc[c2]))
        if opts.fct:
            rn = r - lam * (Fr[1:] - Fr[:-1])
            sc = jnp.maximum(1.0, jnp.abs(mx))
            info["fct_viol"] = jnp.max(jnp.maximum(rn - mx, mn - rn) / sc)
        if want == "diag":
            info["feats"] = feats
    return Fr, Fm, FE, info


# ------------------------------------------------------------------------------------------------------------
# pressure system: out_i = d_i p_i + cp_i p_{Ext(i+2)} + cm_i p_{Ext(i-2)}
# ------------------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _cycle_structure(N, bc):
    """Orderings in which the matrix is cyclic tridiagonal: the graph i <-> Ext(i +- 2) is a union of cycles
    (periodic: evens and odds, or one cycle for odd N; transmissive: 0, 2, 4, ..., then the odds backwards,
    joined through the clamped indices).  Returns (perm (c, m), loc_p, loc_m) with loc in {0: diagonal,
    +1: next in the cycle, -1: previous}, or None if some cycle is shorter than 3 (then the dense solve is used)."""
    ix = _indices(N, bc)
    jp, jm = ix["ip2"], ix["im2"]
    nb = [set() for _ in range(N)]
    for i in range(N):
        for j in (int(jp[i]), int(jm[i])):
            if j != i:
                nb[i].add(j)
                nb[j].add(i)
    if any(len(s) != 2 for s in nb):
        return None
    seen = np.zeros(N, dtype=bool)
    cycles = []
    for s in range(N):
        if seen[s]:
            continue
        cyc, prev, cur = [s], None, s
        seen[s] = True
        nxt = min(nb[s])
        while nxt != s:
            cyc.append(nxt)
            seen[nxt] = True
            prev, cur = cur, nxt
            cand = [j for j in nb[cur] if j != prev]
            if len(cand) != 1:
                return None
            nxt = cand[0]
        cycles.append(cyc)
    m = len(cycles[0])
    if m < 3 or any(len(c) != m for c in cycles):
        return None
    perm = np.array(cycles, dtype=np.int64)
    loc_p = np.zeros(perm.shape, dtype=np.int64)
    loc_m = np.zeros(perm.shape, dtype=np.int64)
    for c in range(perm.shape[0]):
        for k in range(m):
            i = perm[c, k]
            for j, loc in ((jp[i], loc_p), (jm[i], loc_m)):
                if j == i:
                    loc[c, k] = 0
                elif j == perm[c, (k + 1) % m]:
                    loc[c, k] = 1
                elif j == perm[c, (k - 1) % m]:
                    loc[c, k] = -1
                else:
                    raise AssertionError("pressure matrix is not cyclic tridiagonal in the cycle ordering")
    return perm, loc_p, loc_m


def _solve_dense(d, cp, cm, b, grid):
    """Assemble the matrix with the Ext index semantics (coinciding indices add up) and solve by LU."""
    N = grid.N
    ix = _indices(N, grid.bc)
    i = np.arange(N)
    rows = np.concatenate([i, i, i])
    cols = np.concatenate([i, ix["ip2"], ix["im2"]])
    A = jnp.zeros((N, N), dtype=b.dtype).at[rows, cols].add(jnp.concatenate([d, cp, cm]))
    return jnp.linalg.solve(A, b)


def _solve_banded(d, cp, cm, b, struct):
    """Cyclic tridiagonal solve per cycle (Sherman-Morrison with two tridiagonal solves, as Numerical Recipes'
    `cyclic`); exact up to round-off, O(N), differentiable and batchable."""
    perm, loc_p, loc_m = struct
    m = perm.shape[1]
    D, CP, CM, B = d[perm], cp[perm], cm[perm], b[perm]
    diag = D + jnp.where(loc_p == 0, CP, 0.0) + jnp.where(loc_m == 0, CM, 0.0)
    sup = jnp.where(loc_p == 1, CP, 0.0) + jnp.where(loc_m == 1, CM, 0.0)     # coefficient of x_{k+1}
    sub = jnp.where(loc_p == -1, CP, 0.0) + jnp.where(loc_m == -1, CM, 0.0)   # coefficient of x_{k-1}
    beta = sub[:, 0]                  # A[v_0, v_{m-1}]
    alpha = sup[:, m - 1]             # A[v_{m-1}, v_0]
    gamma = -diag[:, 0]
    dm = diag.at[:, 0].set(diag[:, 0] - gamma).at[:, m - 1].add(-alpha * beta / gamma)
    dl = sub.at[:, 0].set(0.0)
    du = sup.at[:, m - 1].set(0.0)
    U = jnp.zeros_like(B).at[:, 0].set(gamma).at[:, m - 1].set(alpha)
    Y = tridiagonal_solve(dl, dm, du, jnp.stack([B, U], axis=-1))
    y, z = Y[..., 0], Y[..., 1]
    bg = beta / gamma
    fac = (y[:, 0] + bg * y[:, m - 1]) / (1.0 + z[:, 0] + bg * z[:, m - 1])
    x = y - fac[:, None] * z
    return jnp.zeros_like(b).at[perm.reshape(-1)].set(x.reshape(-1))


def solve_pressure(d, cp, cm, b, grid, solver="auto"):
    struct = _cycle_structure(grid.N, grid.bc) if solver != "dense" else None
    if solver == "banded" and struct is None:
        raise ValueError(f"banded solver needs cycles of length >= 3 (N = {grid.N}, {grid.bc})")
    if struct is None:
        return _solve_dense(d, cp, cm, b, grid)
    return _solve_banded(d, cp, cm, b, struct)


def _pos_solve(diag, cp, cm, b, p0, grid, opts):
    """One Picard iteration's pressure solve with the floor built in (SPEC section 11; arXiv:2608.15837, sections
    3.4-3.5): V_mod(p) + T p = b, A = diag(1/(gamma-1)) + T, V_mod = V above p_eps and V(p_eps) + M (p - p_eps) below.
    diag = 1/(gamma-1) + sig_c (h_{i+1} + h_{i-1}) is the diagonal of A.

    M = max(M0, (V(p_eps) - b_min)_+ / ((1 - theta) p_eps)) (Corollary 1, stop_gradient).

    Branch search (semi-smooth Newton, a lax.while_loop on stop_gradient inputs: no derivative flows through it):
    F^0 = {p^0 < p_eps} from the incoming iterate p^0; p^{s+1} = p^s + J_s^{-1} (b - c(F^s) - J_s p^s) with
    J_s = A + diag((M - 1/(gamma-1)) 1[F^s]) and c(F)_i = V(p_eps) - M p_eps on F; F^{s+1} = {p^{s+1} < p_eps}; stop
    when F^{s+1} = F^s, or when max |p^{s+1} - p^s| <= 1e-13 max |p^{s+1}| (s >= 1), or after pos_newton solves
    (non-converged; the last iterate's branch is used).  The diagonal of J on F is formed as M + (diag - 1/(gamma-1)):
    within 1 ulp(M) of the C++ M + sig_c (h_{i+1} + h_{i-1}), and without a product shared with diag (sharing
    sig_c (h_{i+1} + h_{i-1}) changes XLA's FMA contraction of diag, hence the round-1 bits).

    Then one differentiable solve with the floored set F of the last Newton solve, from p^0:
    p = p^0 + J_F^{-1} (b - c(F) - J_F p^0), the exact implicit derivative of that branch system (M held fixed), and on
    the rows of F one Jacobi refinement step, p_i + r_i / (J_F)_ii with r = b - c(F) - J_F p, under stop_gradient (a
    floored row turns the defect form's cancellation error eps |p^0_i| into a residual M eps |p^0_i|; on such a row
    the diagonal M dominates the couplings, so this step is the refinement J_F^{-1} r there to O(sig_c h / M)).
    With F^0 empty and no cell below p_eps after the first solve, this is the round-1 solve operation for operation.

    Returns (p, M, diagnostics dict: Newton iterations, converged flag, cells with p < p_eps, min p, Theorem 1
    margin)."""
    ix = _indices(grid.N, grid.bc)
    ip2, im2 = ix["ip2"], ix["im2"]
    sg = lax.stop_gradient
    p_eps = opts.p_eps
    V_eps = p_eps / GM1                                   # V(p_eps) = p_eps / (gamma - 1)
    b_min = jnp.min(sg(b))
    M = sg(jnp.maximum(opts.pos_M0, jnp.maximum(V_eps - b_min, 0.0) / ((1.0 - opts.pos_theta) * p_eps)))
    c0 = V_eps - M * p_eps                                # c(F)_i on F

    def solve_branch(F, start, d, c_p, c_m, bb, M, c0):
        dJ = jnp.where(F, M + (d - 1.0 / GM1), d)         # diagonal of J: M + sig_c (h_{i+1} + h_{i-1}) on F
        rhs = jnp.where(F, bb - c0, bb)
        if opts.defect:   # as the round-1 solve: the correction to `start`, with the Ext semantics of the C++ Amul
            res = rhs - (dJ * start + c_p * start[ip2] + c_m * start[im2])
            return start + solve_pressure(dJ, c_p, c_m, res, grid, opts.solver)
        return solve_pressure(dJ, c_p, c_m, rhs, grid, opts.solver)

    # branch search: every input under stop_gradient (reverse-mode AD cannot go through a while_loop; with
    # stop-gradient inputs it never has to)
    ins = tuple(sg(x) for x in (diag, cp, cm, b, M, c0))
    p0_s = sg(p0)
    F0 = p0_s < p_eps

    def cond(c):
        s, _, _, _, stop = c
        return jnp.logical_and(jnp.logical_not(stop), s < opts.pos_newton)

    def body(c):
        s, p_s, F_s, _, _ = c
        p_n = solve_branch(F_s, p_s, *ins)
        F_n = p_n < p_eps
        same = jnp.all(F_n == F_s)
        small = (s >= 1) & (jnp.max(jnp.abs(p_n - p_s)) <= 1e-13 * jnp.max(jnp.abs(p_n)))
        return s + 1, p_n, F_n, F_s, jnp.logical_or(same, small)

    s, _, _, F, conv = lax.while_loop(cond, body, (jnp.zeros((), jnp.int64), p0_s, F0, F0, jnp.zeros((), bool)))
    F = sg(F)
    p = solve_branch(F, p0, diag, cp, cm, b, M, c0)    # the differentiable solve (no max(p, P_MIN))
    # Floored rows: one step of iterative refinement, as a correction under stop_gradient. The defect form
    # p^0 + J^{-1} (rhs - J p^0) loses about eps |p^0_i| absolutely, and a floored row (diagonal ~ M) turns that into a
    # residual M eps |p^0_i|: with |p^0_i| = O(0.05) on a cell that the solve floors, the floored pressures were off by
    # up to 1.4e-10 relative, below the Theorem 1 bound by that much (golden test, rp periodic net1). The correction
    # r_i / J_ii (r = rhs - J p, a Jacobi step on the rows of F) is the refinement J^{-1} r there to O(sig_c h / M)
    # relative (the couplings sig_c h <= 0.04 against M >= M0 = 2.5e6), i.e. to round-off of p itself. The derivative is
    # that of the branch solve (the exact implicit derivative); other rows, and every row of a solve without floored
    # cells, are p + 0: the round-1 solve operation for operation. (Starting the differentiable solve from the last
    # Newton iterate on F instead gave the same values, but XLA then fused the jvp program's primal differently:
    # 5.7e-17 in the state, 2.5e-7 between jvp and grad . v on the mirror-symmetric rp periodic.)
    d_s, cp_s, cm_s, b_s, M_s, c0_s = ins
    dJ_s = jnp.where(F, M_s + (d_s - 1.0 / GM1), d_s)
    p_s = sg(p)
    r_s = jnp.where(F, b_s - c0_s, b_s) - (dJ_s * p_s + cp_s * p_s[ip2] + cm_s * p_s[im2])
    p = p + sg(jnp.where(F, r_s / dJ_s, 0.0))
    bound = jnp.minimum(p_eps, p_eps + (b_min - V_eps) / M)     # Theorem 1: min p >= bound
    ps = sg(p)
    pmin = jnp.min(ps)
    return p, M, dict(newton=s, conv=conv, floored=jnp.sum(ps < p_eps), min_p=pmin, margin=pmin - bound)


# ------------------------------------------------------------------------------------------------------------
# floor relaxation (SPEC section 11, prelax=1; ldo1d::relax_floored; not in arXiv:2608.15837)
# ------------------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _relax_passes(N, bc):
    """The centres and passes of ldo1d::relax_floored as static index arrays.  Centre i relaxes the triple
    (i-1, i, i+1) (periodic: mod N; transmissive: cut to the existing cells, (0, 1) for i = 0 and (N-2, N-1) for
    i = N-1).  Pass p takes the centres i = p (mod 3); with periodic boundaries and N mod 3 != 0 the centres whose
    triples wrap onto those of the first ones get passes of their own (N mod 3 = 1: centre N-1 in pass 3; N mod 3 = 2:
    centres N-2 and N-1 in passes 3 and 4); periodic N < 3 and transmissive N = 1: no pass.  The triples of a pass
    share no cell.  Returns, per non-empty pass in pass order, a tuple of groups (cells, cpos): cells is a tuple of
    2 or 3 index arrays in the C++ order c[0], c[1], (c[2]) of the triple, cpos the position of the centre in it."""
    if bc not in ("periodic", "transmissive"):
        raise ValueError(f"unknown bc {bc!r}")
    per = bc == "periodic"
    if (per and N < 3) or (not per and N < 2):
        return ()

    def pass_of(i):
        if per and N % 3 == 1 and i == N - 1:
            return 3
        if per and N % 3 == 2 and i == N - 2:
            return 3
        if per and N % 3 == 2 and i == N - 1:
            return 4
        return i % 3
    out = []
    for p in range(5):
        cs = [i for i in range(N) if pass_of(i) == p]
        if not cs:
            continue
        groups = []
        inner = [i for i in cs if per or 0 < i < N - 1]
        if inner:
            c = np.array(inner, dtype=np.int64)
            groups.append((((c - 1 + N) % N, c, (c + 1) % N), 1))
        if not per and 0 in cs:
            groups.append(((np.array([0]), np.array([1])), 0))
        if not per and N - 1 in cs:
            groups.append(((np.array([N - 2]), np.array([N - 1])), 1))
        out.append(tuple(groups))
    return tuple(out)


def _relax_floored(rho, inv_rho, q, E, eps, dx, grid):
    """ldo1d::relax_floored (SPEC section 11, floor relaxation; Opts.pos_relax), after the conservative energy update
    and before the final pressure.  rho = rho_new (>= RHO_MIN), inv_rho = 1 / rho_new, and q, E of the new state;
    k = 0.5 eps q^2 inv_rho.

    Pass by pass (_relax_passes; each pass reads the values the previous one left), at every centre i of the pass:
    e_i = E_i - k_i; the triple c is relaxed iff e_i < 0 and Krel = sum k - 0.5 eps Q^2 / m > 0 (m = sum rho,
    Q = sum q over c, in the order of c).  beta = 1 if need = -e_i >= Krel, else 1 - sqrt(1 - need / Krel); ub = Q / m;
    q_j' = q_j + beta (rho_j ub - q_j) for all but the last cell of c, the last Q - (the others); k' = 0.5 eps q'^2
    inv_rho; R = sum (k - k'); E_i' = E_i + (k_i' - k_i) + R at the centre, E_j' = E_j + (k_j' - k_j) at the neighbours.
    Mass is untouched, the triple keeps its momentum and energy, the released energy is the debt (or the triple's whole
    relative kinetic energy if smaller), the neighbours keep their internal energy.  Every operation in the C++ order
    (XLA may contract a product and a sum into an FMA: 1 ulp).

    k is not carried as an array: it is recomputed from the gathered q and inv_rho, which gives the C++ k array bit for
    bit (the k_new of the step, or k' of a cell relaxed in an earlier pass).  Taking the step's k_new as an input made
    XLA materialise it, so the final pressure's E - k_new was no longer FMA-contracted as with pos_relax off, and runs
    that relax nothing were not bit-identical to it.

    A pass is vectorised over its triples (they share no cell) with masked gathers and scatters, so a triple that is
    not relaxed leaves its cells bit for bit.  Differentiable as written on the fixed set of relaxed triples: the masks
    carry no gradient, and the square root and the divisions are guarded where they are not used, so no NaN enters a
    gradient.

    Returns (q, E, dict(cells: cells of a relaxed triple (bool, N), count: relaxed centres (int64), energy: sum of R dx
    over them (the Stats::pos_relax_energy increment)))."""
    sel = jnp.where
    cells = jnp.zeros(q.shape, dtype=bool)
    count = jnp.zeros((), dtype=jnp.int64)
    energy = jnp.zeros((), dtype=q.dtype)
    for groups in _relax_passes(grid.N, grid.bc):
        for idx, cpos in groups:
            n = len(idx)
            rh = [rho[a] for a in idx]
            qq = [q[a] for a in idx]
            EE = [E[a] for a in idx]
            kk = [0.5 * eps * qq[j] * qq[j] * inv_rho[idx[j]] for j in range(n)]   # = the C++ k[c[j]]
            ei = EE[cpos] - kk[cpos]
            m, Q, K = rh[0], qq[0], kk[0]
            for j in range(1, n):
                m, Q, K = m + rh[j], Q + qq[j], K + kk[j]
            Krel = K - 0.5 * eps * Q * Q / m
            act = (ei < 0.0) & (Krel > 0.0)
            need = -ei
            full = need >= Krel
            ratio = need / sel(act & ~full, Krel, 1.0)
            beta = sel(full, 1.0, 1.0 - jnp.sqrt(jnp.maximum(1.0 - ratio, 1e-300)))
            ub = Q / m
            qn, Qp = [], None
            for j in range(n):
                if j < n - 1:
                    v = qq[j] + beta * (rh[j] * ub - qq[j])
                    qn.append(v)
                    Qp = v if Qp is None else Qp + v
                else:
                    qn.append(Q - Qp)
            kn = [0.5 * eps * qn[j] * qn[j] * inv_rho[idx[j]] for j in range(n)]
            Rel = kk[0] - kn[0]
            for j in range(1, n):
                Rel = Rel + (kk[j] - kn[j])
            for j in range(n):
                Ej = EE[j] + (kn[j] - kk[j]) + Rel if j == cpos else EE[j] + (kn[j] - kk[j])
                E = E.at[idx[j]].set(sel(act, Ej, EE[j]))
                q = q.at[idx[j]].set(sel(act, qn[j], qq[j]))
                cells = cells.at[idx[j]].set(cells[idx[j]] | act)
            count = count + jnp.sum(act, dtype=jnp.int64)
            energy = energy + jnp.sum(sel(act, Rel * dx, 0.0))
    return q, E, dict(cells=cells, count=count, energy=energy)


# ------------------------------------------------------------------------------------------------------------
# one step (ldo1d::step, DK closure)
# ------------------------------------------------------------------------------------------------------------
def _step(S, dt, consts, params, dv, steps, grid, opts, want=None):
    eps, dx = consts.eps, consts.dx
    N = grid.N
    ix = _indices(N, grid.bc)
    im1, ip1, im2, ip2 = ix["im1"], ix["ip1"], ix["im2"], ix["ip2"]
    dtdx = dt / dx
    hdtdx = 0.5 * dtdx
    sig_c = hdtdx * hdtdx / eps

    Fr, Fm, FE, info = advective_flux(S, dtdx, eps, steps, params, dv, grid, opts, want)
    rho_new = jnp.maximum(S.rho - dtdx * (Fr[1:] - Fr[:-1]), RHO_MIN)
    fq = S.q - dtdx * (Fm[1:] - Fm[:-1])
    fE = S.E - dtdx * (FE[1:] - FE[:-1])
    inv_rho = 1.0 / rho_new

    q_pic = fq
    p = jnp.maximum(S.p, P_MIN)
    h_last = jnp.zeros_like(p)
    pos = []                          # positivity: per-solve diagnostics (SPEC section 11)
    for _ in range(opts.picard):
        h = jnp.maximum(GAMMA * p / (GM1 * rho_new), 0.0)
        h_last = h
        hp, hm = h[ip1], h[im1]
        k_const = 0.5 * eps * q_pic * q_pic * inv_rho
        b = fE - k_const - hdtdx * (hp * fq[ip1] - hm * fq[im1])
        diag = 1.0 / GM1 + sig_c * (hp + hm)
        cp, cm = -(sig_c * hp), -(sig_c * hm)
        if opts.positivity:   # the modified system V_mod(p) + T p = b; no clip afterwards
            p, M_K, d_pos = _pos_solve(diag, cp, cm, b, p, grid, opts)
            pos.append((M_K, d_pos))
        else:
            if opts.defect:   # residual with the Ext semantics of the C++ Amul
                res = b - (diag * p + cp * p[ip2] + cm * p[im2])    # out_i = d_i p_i + cp_i p_{i+2} + cm_i p_{i-2}
                p = p + solve_pressure(diag, cp, cm, res, grid, opts.solver)
            else:
                p = solve_pressure(diag, cp, cm, b, grid, opts.solver)
            p = jnp.maximum(p, P_MIN)
        q_pic = fq - hdtdx / eps * (p[ip1] - p[im1])

    k_new = 0.5 * eps * q_pic * q_pic * inv_rho
    if not opts.cons_energy:          # upstream reassembly (not energy conservative)
        E_new = jnp.maximum(p / GM1 + k_new, k_new + P_MIN / GM1)
        p_new = jnp.maximum(GM1 * (E_new - k_new), P_MIN)
        clip = jnp.zeros((), dtype=jnp.int64)
    else:                             # conservative update with the final momentum and the last enthalpy
        En = fE - hdtdx * (h_last[ip1] * q_pic[ip1] - h_last[im1] * q_pic[im1])
        if opts.positivity:           # no clip; p from V_mod^{-1} with the slope M_f (SPEC section 11)
            e = En - k_new
            if opts.pos_relax:        # floor relaxation of the cells with e < 0 (conservative), before the
                                      # final pressure, which then uses the relaxed E and k (also in e_min, M_f)
                q_pic, En, relax = _relax_floored(rho_new, inv_rho, q_pic, En, eps, dx, grid)
                k_rel = 0.5 * eps * q_pic * q_pic * inv_rho    # the C++ kn after the relaxation
                e = jnp.where(relax["cells"], En - k_rel, e)   # elsewhere E and k are unchanged: e as above, bitwise
            pn = GM1 * e
            p_eps = opts.p_eps
            V_eps = p_eps / GM1
            M_K = pos[-1][0]          # the slope of the last Picard solve
            M_f = lax.stop_gradient(jnp.maximum(M_K, jnp.maximum(V_eps - jnp.min(lax.stop_gradient(e)), 0.0)
                                                / ((1.0 - opts.pos_theta) * p_eps)))
            phys = pn >= p_eps
            p_new = jnp.where(phys, pn, p_eps + (e - V_eps) / M_f)
            E_new = En
            clip = jnp.zeros((), dtype=jnp.int64)     # header slot 15 is 0 by construction
        else:
            pn = GM1 * (En - k_new)
            low = pn < P_MIN
            p_new = jnp.where(low, P_MIN, pn)
            E_new = jnp.where(low, k_new + P_MIN / GM1, En)
            clip = jnp.sum(low)
    if want is not None:
        info["clip_p"] = clip
        if opts.positivity:
            d = [dp for _, dp in pos]
            i64 = functools.partial(jnp.asarray, dtype=jnp.int64)
            info["pos_floored_solve"] = sum(i64(x["floored"]) for x in d)
            info["pos_floored_final"] = i64(jnp.sum(~phys))
            info["pos_newton"] = sum(i64(x["newton"]) for x in d)
            info["pos_newton_max"] = functools.reduce(jnp.maximum, [i64(x["newton"]) for x in d])
            info["pos_nonconv"] = sum(i64(~x["conv"]) for x in d)
            info["pos_min_p"] = jnp.minimum(functools.reduce(jnp.minimum, [x["min_p"] for x in d]),
                                            jnp.min(lax.stop_gradient(p_new)))
            info["pos_margin"] = functools.reduce(jnp.minimum, [x["margin"] for x in d])
            info["pos_M_max"] = jnp.maximum(functools.reduce(jnp.maximum, [M for M, _ in pos]), M_f)
            # floor relaxation (0 without pos_relax, as the C++ Stats): relaxed centres and sum of R dx of this step
            info["pos_relax_cells"] = relax["count"] if opts.pos_relax else i64(0)
            info["pos_relax_energy"] = (lax.stop_gradient(relax["energy"]) if opts.pos_relax
                                        else jnp.zeros((), dtype=jnp.float64))
    return State(rho_new, q_pic, E_new, p_new), info


def step(state, dt, consts, grid, opts, params=None, steps=0, diag=False):
    """One ldo1d::step (traceable).  steps = number of completed steps (startup rule).  With diag=True returns
    (state, dump) with dump the (N+1, 15) per-face records (DUMP_FIELDS)."""
    dv = (opts.a_const, opts.s2_const)
    S, info = _step(state, dt, consts, params, dv, steps, grid, opts, "diag" if diag else None)
    if diag:
        return S, _dump(info, grid.N)
    return S


def _dump(info, N):
    f = jnp.arange(N + 1, dtype=jnp.float64)
    cols = [f] + [info["feats"][:, k] for k in range(8)] + [info[k] for k in DUMP_FIELDS[9:]]
    return jnp.stack(cols, axis=-1)


def _cell_speeds(S, eps, opts):
    """|u| and the sound speed per cell, as ldo1d::run computes them (uu, cc), with the pressure of the stored state
    (pres_state: with positivity a floored cell's surrogate S.p, so it is supersonic for the guard)."""
    rr = jnp.maximum(S.rho, RHO_MIN)
    uu = jnp.abs(S.q / rr)
    cc = jnp.sqrt(GAMMA * pres_state(S, eps, opts) / (eps * rr))
    return uu, cc


def _spd(S, eps, acoustic, opts):
    uu, cc = _cell_speeds(S, eps, opts)
    return jnp.maximum(SMALL, jnp.max(jnp.where(acoustic, uu + cc, uu)))


def _guard_dt(uu, Mc, dx, grid, D):
    """ldo1d::guard_dt: min over faces of nu_limit(M_f) dx / smax_f, M_f = max(M_L, M_R), smax_f = max(|u_L|, |u_R|,
    SMALL)."""
    ix = _indices(grid.N, grid.bc)
    smax = jnp.maximum(jnp.maximum(uu[ix["c1"]], uu[ix["c2"]]), SMALL)
    Mf = jnp.maximum(Mc[ix["c1"]], Mc[ix["c2"]])
    return jnp.min(nu_limit(D, Mf) * dx / smax)


def _dt_rule(S, consts, steps, opts, grid):
    """(cfl dx / spd, Mach-guard dt) of ldo1d::run (acoustic speed for the first `startup` steps or with acoustic_dt;
    the guard dt is +inf where the guard is off)."""
    acoustic = jnp.logical_or(opts.acoustic_dt, steps < opts.startup)
    uu, cc = _cell_speeds(S, consts.eps, opts)
    spd = jnp.maximum(SMALL, jnp.max(jnp.where(acoustic, uu + cc, uu)))
    dt = consts.cfl * consts.dx / spd
    if guard_on(opts):
        dtg = _guard_dt(uu, uu / cc, consts.dx, grid, stability_domain(opts)[1])
    else:
        dtg = jnp.full_like(dt, jnp.inf)
    return dt, dtg


def _dt_cfl(S, consts, steps, opts, grid):
    """min(cfl dx / spd, Mach-guard dt): the time-step rule of ldo1d::run before the min with T - t."""
    dt, dtg = _dt_rule(S, consts, steps, opts, grid)
    return jnp.minimum(dt, dtg)


# ------------------------------------------------------------------------------------------------------------
# run (ldo1d::run) with the accumulated diagnostics of ldo1d::Stats
# ------------------------------------------------------------------------------------------------------------
_I0 = functools.partial(jnp.zeros, (), dtype=jnp.int64)
_F0 = functools.partial(jnp.zeros, (), dtype=jnp.float64)


def _band_closed(x0, s2, tol=1e-12):
    """bands1::band_1d(x0, s2) in its closed-form region ([nu^2, 1] iff s2 in [s2_full_min, s2_full_max]);
    hi = NaN outside it (not reached for s2 inside the mapped range [s2_lo, s2_hi]).  tol absorbs the 1-ulp
    differences between s2_hi = 0.75 (1 - x0^2) and the same edge evaluated here (XLA may contract it to an FMA)."""
    nu = jnp.abs(x0)
    lw_lo = -3.0 * (1.0 + jnp.sqrt(jnp.maximum(0.0, 1.0 - nu * nu)))
    lw_hi = 0.75 * (1.0 - nu * nu)
    nus = jnp.where(nu == 0.0, 1.0, nu)
    lf_lo = jnp.where(nu == 0.0, -jnp.inf, -1.5 * (1.0 + 1.0 / nus))
    lf_hi = jnp.where(nu == 0.0, jnp.inf, 1.5 * (1.0 / nus - 1.0))
    ok = (s2 >= jnp.maximum(lw_lo, lf_lo) - tol) & (s2 <= jnp.minimum(lw_hi, lf_hi) + tol)
    ok = ok | (nu == 0.0)
    lo = jnp.where(nu == 0.0, 0.0, nu * nu)
    return lo, jnp.where(ok, 1.0, jnp.nan), ok


def _stats_update(st, info, opts, N):
    nu, mu_eff, alpha = info["nu"], info["mu_eff"], info["alpha"]
    below = info["below"]
    s2_eff = info["s2_eff"]
    lo, hi, ok = _band_closed(info["x0"], s2_eff)
    if _exact_map(opts):   # SPEC section 12: s2_eff in [-3, 1.45 (1 - x0^2)], beyond the closed form (diagnostic only)
        lo, hi = (lax.stop_gradient(v) for v in BJ.band_capped(info["x0"], s2_eff))
        ok = jnp.isfinite(lo) & jnp.isfinite(hi)
    vj = jnp.maximum(jnp.maximum(lo - mu_eff, mu_eff - jnp.minimum(hi, info["mu_up"])), 0.0)
    if opts.picard2_cap and opts.picard == 2:     # the 2-Picard cap holds for s2 in [-2, 0] only
        vj = jnp.maximum(vj, jnp.maximum(s2_eff, -2.0 - s2_eff))
    vj = jnp.where(ok, vj, jnp.inf)
    new = dict(st)
    new["faces"] = st["faces"] + (N + 1)
    new["below_host"] = st["below_host"] + jnp.sum(below)
    new["limited"] = st["limited"] + jnp.sum(below & (alpha < 1.0))
    new["sum_a"] = st["sum_a"] + jnp.sum(info["a"])
    new["sum_s2"] = st["sum_s2"] + jnp.sum(s2_eff)
    new["sum_absA"] = st["sum_absA"] + jnp.sum(info["absA"])
    new["sum_s2w"] = st["sum_s2w"] + jnp.sum(info["absA"] * s2_eff)
    new["viol_lo"] = jnp.maximum(st["viol_lo"], jnp.max(nu * nu - mu_eff))
    new["viol_hi"] = jnp.maximum(st["viol_hi"], jnp.max(mu_eff - info["mu_up"]))
    new["viol_joint"] = jnp.maximum(st["viol_joint"], jnp.max(vj))
    if opts.fct:
        new["fct_viol"] = jnp.maximum(st["fct_viol"], info["fct_viol"])
    new["clip_p"] = st["clip_p"] + info["clip_p"]
    Mf = info["Mf"]
    new["max_mach"] = jnp.maximum(st["max_mach"], jnp.max(Mf))
    dok, D = stability_domain(opts)
    if dok:
        ex = nu - nu_limit(D, Mf)
        new["dom_faces"] = st["dom_faces"] + jnp.sum(ex > 1e-12)
        new["dom_excess"] = jnp.maximum(st["dom_excess"], jnp.max(ex))
    if opts.positivity:   # SPEC section 11 diagnostics: sums, maxima and minima over steps
        for k in ("pos_floored_solve", "pos_floored_final", "pos_newton", "pos_nonconv", "pos_relax_cells",
                  "pos_relax_energy"):
            new[k] = st[k] + info[k]
        for k in ("pos_newton_max", "pos_M_max"):
            new[k] = jnp.maximum(st[k], info[k])
        for k in ("pos_min_p", "pos_margin"):
            new[k] = jnp.minimum(st[k], info[k])
    return new


def _pos_stats0():
    """Initial values of the positivity Stats (SPEC section 11)."""
    inf = functools.partial(jnp.full, (), jnp.inf, dtype=jnp.float64)
    return dict(pos_floored_solve=_I0(), pos_floored_final=_I0(), pos_newton=_I0(), pos_newton_max=_I0(),
                pos_nonconv=_I0(), pos_min_p=inf(), pos_margin=inf(), pos_M_max=_F0(), pos_relax_cells=_I0(),
                pos_relax_energy=_F0())


@functools.partial(jax.jit, static_argnames=("grid", "opts", "want_diag", "max_steps"))
def _run_jit(S, consts, params, dv, grid, opts, want_diag, max_steps):
    N = grid.N
    st0 = dict(faces=_I0(), below_host=_I0(), limited=_I0(), clip_p=_I0(), sum_a=_F0(), sum_s2=_F0(),
               sum_s2w=_F0(), sum_absA=_F0(), viol_lo=_F0(), viol_hi=_F0(), viol_joint=_F0(), fct_viol=_F0(),
               dom_faces=_I0(), dom_excess=_F0(), max_mach=_F0(), guard_steps=_I0())
    if opts.positivity:
        st0.update(_pos_stats0())
    dump0 = jnp.zeros((N + 1, len(DUMP_FIELDS))) if want_diag else jnp.zeros(())
    want = "diag" if want_diag else "stats"

    def cond(c):
        S, t, k, st, dump = c
        return (t < consts.T - T_TOL) & (k < max_steps)

    def body(c):
        S, t, k, st, dump = c
        dt0, dtg = _dt_rule(S, consts, k, opts, grid)
        dt0 = jnp.minimum(dt0, consts.T - t)          # ldo1d::run: min(cfl dx / spd, T - t), then the guard
        guarded = dtg < dt0
        dt = jnp.where(guarded, dtg, dt0)
        S_new, info = _step(S, dt, consts, params, dv, k, grid, opts, want)
        st = _stats_update(st, info, opts, N)
        st["guard_steps"] = st["guard_steps"] + guarded.astype(jnp.int64)
        if want_diag:
            dump = _dump(info, N)
        return S_new, t + dt, k + 1, st, dump

    S, t, k, st, dump = lax.while_loop(cond, body, (S, _F0(), _I0(), st0, dump0))
    return S, t, k, st, dump


def _check_cfl(consts):
    """cfl in (0, 1] (ldo1d::run): the band [nu^2, 1] is empty for nu > 1.  Skipped for traced values."""
    try:
        c = np.asarray(consts.cfl, dtype=np.float64)
    except Exception:   # a tracer: the caller is inside a transformation
        return
    if not np.all((c > 0.0) & (c <= 1.0)):
        raise ValueError(f"cfl must be in (0, 1] (the band [nu^2, 1] is empty for nu > 1); got {c}")


def run(state, setup, opts, params=None, diag=False, max_steps=10 ** 7):
    """ldo1d::run: returns (state, steps, info).  setup: a Setup, or a (Consts, Grid) pair.
    info: t, the accumulated stats (faces, below_host, limited, clip_p, sum_a, sum_s2, sum_s2w, sum_absA, viol_lo,
    viol_hi, viol_joint, fct_viol, dom_faces, dom_excess, max_mach, guard_steps), the header diagnostics as
    main_ldo1d computes them (limited_frac, mean_a, below_frac, mean_s2 = the |A_rho|-weighted mean s2_eff of header
    slot 18; mean_s2_faces = the plain mean over faces), and with diag=True 'dump': (N+1, 15) per-face records of the
    last step (DUMP_FIELDS).  With opts.positivity also the Stats of SPEC section 11: pos_floored_solve (cells in the
    floored set of the final solve, summed over solves), pos_floored_final (cells on the floored branch of the final
    pressure, summed over steps), pos_newton (Newton iterations, summed), pos_newton_max (largest per solve),
    pos_nonconv (solves stopped by pos_newton), pos_min_p (smallest pressure of any solve or final pressure; inf if no
    step), pos_margin (smallest Theorem 1 margin min p - min(p_eps, p_eps + (b_min - V(p_eps)) / M) over solves),
    pos_M_max (largest slope, M of the solves and M_f of the final pressures), and the floor relaxation's
    pos_relax_cells (relaxed centres, i.e. cells with e < 0, summed over steps) and pos_relax_energy (kinetic energy turned into internal energy,
    sum of R dx over steps), both 0 without opts.pos_relax."""
    consts, grid = (setup.consts, setup.grid) if isinstance(setup, Setup) else setup
    _check_cfl(consts)
    if opts.dose == "net" and params is not None:
        check_net(params)
    key = dataclasses.replace(opts, a_const=0.0, s2_const=0.0)
    dv = (jnp.float64(opts.a_const), jnp.float64(opts.s2_const))
    S, t, k, st, dump = _run_jit(state, consts, params, dv, grid, key, bool(diag), int(max_steps))
    st = {n: (int(v) if v.dtype == jnp.int64 else float(v)) for n, v in st.items()}
    info = dict(st)
    info["t"] = float(t)
    info["limited_frac"] = st["limited"] / st["below_host"] if st["below_host"] else 0.0
    info["mean_a"] = st["sum_a"] / st["faces"] if st["faces"] else 0.0
    info["below_frac"] = st["below_host"] / st["faces"] if st["faces"] else 0.0
    info["mean_s2"] = st["sum_s2w"] / st["sum_absA"] if st["sum_absA"] > 0.0 else 0.0
    info["mean_s2_faces"] = st["sum_s2"] / st["faces"] if st["faces"] else 0.0
    info["domain_ok"] = stability_domain(opts)[0]
    if diag:
        info["dump"] = np.asarray(dump)
    return S, int(k), info


def steps_needed(state, setup, opts, params=None):
    """The number of steps run() takes to reach T (the n_steps a rollout needs; add a small margin, since a perturbed
    network can need a few more)."""
    return run(state, setup, opts, params)[1]


def reached(t, consts):
    """t >= T - 1e-13 per batch element (a rollout whose n_steps was too small stops early, silently)."""
    return np.asarray(t) >= np.asarray(consts.T) - T_TOL


# ------------------------------------------------------------------------------------------------------------
# training rollout (SPEC section 9)
# ------------------------------------------------------------------------------------------------------------
def rollout(params, state0, consts, grid, opts, n_steps, remat=True, return_traj=False, unroll=1,
            dt_seq=None, return_dts=False, tbptt=None):
    """lax.scan over n_steps steps of the run() loop; once t >= T - 1e-13 the steps are masked (identity).

    The masked step is evaluated with the safe dummy dt = min(cfl dx / max(|u| + c), the CFL rule) (positive and
    finite: the acoustic speed is positive even for a flow at rest, where cfl dx / max(|u|, 1e-14) would give
    dt ~ 1e12 and NaN in the masked step, hence a NaN gradient), so no NaN or inf is formed in the unselected branch;
    dt is under stop_gradient; remat=True (default) wraps each step in jax.checkpoint (same values; about 2.8 KB per
    cell and step less memory, and faster); tbptt=K applies stop_gradient to the carried state every K active steps
    (truncated backpropagation through time: same forward values, gradients over windows of K steps).
    Traceable: jit it with (grid, opts, n_steps, remat, tbptt) static, vmap it over (state0, consts).
    dt_seq (length n_steps): prescribed time steps instead of the CFL rule (a step is active iff dt_seq[k] > 0),
    e.g. the sequence of an unperturbed rollout (return_dts=True) for finite-difference checks at frozen dt.
    n_steps is a hard limit: check reached(t, consts) (or size it with steps_needed()).
    Returns (state, t, steps) (+ the stacked per-step states if return_traj, + the dt of every step, 0 when
    masked, if return_dts)."""
    dv = (opts.a_const, opts.s2_const)
    if opts.fct and opts.fct_grad != "reg":
        warnings.warn(f"rollout with fct_grad={opts.fct_grad!r}: a diagnostic mode (exact: NaN/inf on full-length "
                      f"runs; frozen: biased, explodes near vacuum); train with fct_grad='reg', fct_grad_delta ~ 1e-6",
                      stacklevel=2)
    if tbptt is not None and int(tbptt) < 1:
        raise ValueError("tbptt must be a positive number of steps")

    def one(S, dt, k, params):
        return _step(S, dt, consts, params, dv, k, grid, opts, None)[0]

    if remat:
        one = jax.checkpoint(one)

    def body(carry, dt_given):
        S, t, k = carry
        active = (t < consts.T - T_TOL) if dt_given is None else (lax.stop_gradient(dt_given) > 0.0)
        if tbptt is not None:   # truncation: no gradient flows into the state carried across a window boundary
            cut = active & (k > 0) & (k % int(tbptt) == 0)     # (active only: masked steps keep the final state)
            S = jax.tree_util.tree_map(lambda a: jnp.where(cut, lax.stop_gradient(a), a), S)
        dt_cfl = lax.stop_gradient(_dt_cfl(S, consts, k, opts, grid))
        if dt_given is None:
            dt = jnp.minimum(dt_cfl, consts.T - t)
        else:
            dt = lax.stop_gradient(dt_given)
        dt_safe = lax.stop_gradient(jnp.minimum(consts.cfl * consts.dx / _spd(S, consts.eps, True, opts), dt_cfl))
        dt_use = lax.stop_gradient(jnp.where(active, dt, dt_safe))
        S_new = one(S, dt_use, k, params)
        S = jax.tree_util.tree_map(lambda a, b: jnp.where(active, a, b), S_new, S)
        t = jnp.where(active, t + dt, t)
        k = k + active.astype(k.dtype)
        out = (S if return_traj else None, jnp.where(active, dt, 0.0) if return_dts else None)
        return (S, t, k), out

    t0 = jnp.zeros_like(jnp.asarray(consts.T, dtype=jnp.float64))
    xs = None if dt_seq is None else jnp.asarray(dt_seq, dtype=jnp.float64)
    (S, t, k), (traj, dts) = lax.scan(body, (state0, t0, jnp.zeros(t0.shape, dtype=jnp.int64)), xs,
                                      length=n_steps, unroll=unroll)
    out = (S, t, k)
    if return_traj:
        out = out + (traj,)
    if return_dts:
        out = out + (dts,)
    return out


@functools.lru_cache(maxsize=None)
def _rollout_jit(grid, opts, n_steps, remat, batched, tbptt, n_devices):
    f = functools.partial(rollout, grid=grid, opts=opts, n_steps=n_steps, remat=remat, tbptt=tbptt)

    def g(params, state0, consts):
        return f(params, state0, consts)

    if batched:
        g = jax.vmap(g, in_axes=(None, 0, 0))
        if n_devices is not None:   # shard the batch over host devices (each device runs its slice of the vmap)
            from jax.sharding import Mesh, PartitionSpec as Pspec
            devs = jax.devices()
            if len(devs) < n_devices:
                raise ValueError(f"{n_devices} devices requested, {len(devs)} available (set XLA_FLAGS="
                                 f"--xla_force_host_platform_device_count={n_devices} before importing jax)")
            mesh = Mesh(np.array(devs[:n_devices]), ("b",))
            g = jax.shard_map(g, mesh=mesh, in_specs=(Pspec(), Pspec("b"), Pspec("b")), out_specs=Pspec("b"),
                              check_vma=False)   # (the scan carry starts replicated; every shard is independent)
    return jax.jit(g)


def _as_f64(tree):
    return jax.tree_util.tree_map(lambda a: jnp.asarray(a, dtype=jnp.float64), tree)


def make_rollout(grid, opts, n_steps, remat=True, batched=False, tbptt=None, n_devices=None, check=True):
    """jit(rollout) for fixed (grid, opts, n_steps, remat, tbptt), cached (a second call with the same arguments
    returns the same compiled function); batched=True vmaps over (state0, consts), params shared; n_devices=D (with
    batched) shards the batch over D host devices (the batch must be a multiple of D; start Python with
    XLA_FLAGS=--xla_force_host_platform_device_count=D: 4.1-4.7x on 4 free cores).  n_steps is static (one compile
    of 4-6 s per bucket).  The returned function converts its inputs to float64 jax arrays (numpy inputs or Python
    floats would otherwise retrace), refuses cfl outside (0, 1], and with check=True raises if a concrete result
    did not reach T (n_steps too small); under a transformation (jax.grad, ...) check reached(t, consts) yourself.
    .jitted is the underlying jitted function (e.g. for .lower(...).compile())."""
    f = _rollout_jit(grid, opts, int(n_steps), bool(remat), bool(batched), None if tbptt is None else int(tbptt),
                     None if n_devices is None else int(n_devices))

    def call(params, state0, consts):
        params, state0, consts = _as_f64(params), _as_f64(state0), _as_f64(consts)
        _check_cfl(consts)
        out = f(params, state0, consts)
        if check and not isinstance(out[1], jax.core.Tracer):
            ok = reached(out[1], consts)
            if not np.all(ok):
                raise RuntimeError(f"rollout stopped before T in {int(np.sum(~ok))} of {ok.size} problems "
                                   f"(n_steps={n_steps} too small; see steps_needed())")
        return out

    call.jitted = f
    return call


def global_norm(tree):
    """sqrt(sum of squares) over every leaf (log it during training)."""
    return jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree_util.tree_leaves(tree)))


def clip_by_global_norm(tree, max_norm):
    """Scale the tree so that its global norm is at most max_norm (gradient clipping)."""
    n = global_norm(tree)
    s = jnp.minimum(1.0, max_norm / jnp.maximum(n, 1e-300))
    return jax.tree_util.tree_map(lambda x: x * s, tree)


def stack_states(states):
    """List of State -> batched State (leading axis), for vmap."""
    return jax.tree_util.tree_map(lambda *a: jnp.stack(a), *states)


def stack_consts(consts):
    return jax.tree_util.tree_map(lambda *a: jnp.stack(a), *consts)


if __name__ == "__main__":   # smoke test: Sod, LW-FCT with the host fix
    S0, su = init_test("sod", 100)
    S1, n, inf = run(S0, su, Opts(dose="lw", **HOST_FIX))
    r, u, p = primitives(S1)
    print(f"sod N=100 lw+fix: steps={n} t={inf['t']:.6f} rho range [{float(r.min()):.4f}, {float(r.max()):.4f}] "
          f"limited={inf['limited_frac']:.3f} viol={max(inf['viol_lo'], inf['viol_hi']):.1e}")
