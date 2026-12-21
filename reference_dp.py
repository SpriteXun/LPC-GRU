"""Small-strain, compression-positive DP integration in engineering Voigt notation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch

torch.set_default_dtype(torch.float64)

VOIGT_INDEX = ("xx", "yy", "zz", "xy", "yz", "zx")
# weights for the tensor double contraction s:s given Voigt storage
SS_WEIGHT = torch.tensor([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
# engineering-shear conversion: tensor strain -> Voigt engineering strain
ENG = torch.tensor([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
FP_FLOOR = -1.0   # safeguard only; the apex branch can have a small true slope


# --------------------------------------------------------------------------
# elastic operator
# --------------------------------------------------------------------------
def lame(E: torch.Tensor | float, nu: torch.Tensor | float):
    """Return (lambda, mu) Lame parameters in MPa."""
    E = torch.as_tensor(E, dtype=torch.float64)
    nu = torch.as_tensor(nu, dtype=torch.float64)
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return lam, mu


def elastic_matrix(E: torch.Tensor | float, nu: torch.Tensor | float) -> torch.Tensor:
    """Isotropic stiffness matrix in engineering Voigt notation, shape (6, 6)."""
    lam, mu = lame(E, nu)
    lam = lam.reshape(-1)
    mu = mu.reshape(-1)
    if lam.numel() != 1:
        raise ValueError("elastic_matrix expects scalar E, nu")
    lam = lam[0]
    mu = mu[0]
    C = torch.zeros(6, 6, dtype=torch.float64)
    C[:3, :3] = lam
    C[0, 0] += 2 * mu
    C[1, 1] += 2 * mu
    C[2, 2] += 2 * mu
    C[3, 3] = mu
    C[4, 4] = mu
    C[5, 5] = mu
    return C


# --------------------------------------------------------------------------
# invariants
# --------------------------------------------------------------------------
def invariants(sigma: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (p, q, s) for a (..., 6) stress vector (compression positive)."""
    p = sigma[..., :3].sum(-1) / 3.0
    s = sigma.clone()
    s[..., :3] = s[..., :3] - p.unsqueeze(-1)
    ss = (s * s * SS_WEIGHT).sum(-1)
    q = torch.sqrt(torch.clamp(1.5 * ss, min=1e-30))
    return p, q, s


def dp_from_mohr(phi_deg: torch.Tensor, c: torch.Tensor):
    """Map (friction angle [deg], cohesion [MPa]) to (alpha, k).

    Matches the Mohr-Coulomb envelope at triaxial compression:
        f = q - alpha*p - k = 0,  alpha = 6 sin(phi)/(3 - sin(phi)),
        k = 6 c cos(phi)/(3 - sin(phi)).
    """
    phi = phi_deg * math.pi / 180.0
    sp = torch.sin(phi)
    denom = 3.0 - sp
    alpha = 6.0 * sp / denom
    kk = 6.0 * c * torch.cos(phi) / denom
    return alpha, kk


@dataclass
class RockParams:
    """Reference material parameters in MPa, degrees and dimensionless strain."""

    E: float = 30000.0      # MPa
    nu: float = 0.25
    phi_p: float = 30.0     # deg, fully mobilised (peak) friction angle
    phi_r: float = 22.0     # deg, residual friction angle
    c_p: float = 22.0       # MPa, fully mobilised cohesion
    c_r: float = 2.0        # MPa, residual cohesion
    m0: float = 0.45        # initially mobilised fraction of the envelope
    kappa_m: float = 1.2e-3  # mobilisation strain
    kappa_s: float = 4.5e-3  # softening onset (mobilisation starts to decay)
    n_soft: float = 4.0      # softening sharpness
    beta_0: float = 0.50        # dilatancy coefficient scale
    p_d: float = 25.0           # MPa, dilation -> contraction transition pressure
    p_w: float = 12.0           # MPa, transition width
    kappa_beta: float = 8.0e-3  # dilatancy decay with plastic strain
    D_max0: float = 0.85        # damage capacity at zero confinement
    p_Dmax: float = 80.0        # MPa, confinement suppression of damage capacity
    kappa_D0: float = 3.0e-3    # damage initiation
    kappa_D0_p: float = 6.0e-5  # /MPa, confinement delay
    kappa_D1: float = 1.0e-3    # damage rate
    kappa_D1_p: float = 0.10    # /MPa, confinement ductility (p/10)
    name: str = "reference_rock"

    def __post_init__(self):
        """Reject invalid material priors before a numerical state is created."""
        values=[self.E,self.nu,self.phi_p,self.phi_r,self.c_p,self.c_r,
                self.kappa_m,self.kappa_s,self.kappa_D1,self.D_max0]
        if not all(bool(torch.isfinite(torch.as_tensor(v)).all()) for v in values):
            raise ValueError('Nonfinite material prior')
        if self.E<=0 or not (-1.<self.nu<.5):raise ValueError('Invalid isotropic elastic prior')
        if not (0.<=self.phi_r<=self.phi_p<89.):raise ValueError('Expected ordered residual/peak friction angles')
        if bool((torch.as_tensor(self.c_r)<=0).any()) or bool((torch.as_tensor(self.c_p)<torch.as_tensor(self.c_r)).any()):
            raise ValueError('Expected positive c_r <= c_p; inverted softening prior rejected')
        ap,kp=dp_from_mohr(torch.as_tensor(self.phi_p),torch.as_tensor(self.c_p))
        ar,kr=dp_from_mohr(torch.as_tensor(self.phi_r),torch.as_tensor(self.c_r))
        if bool((kp<kr).any()):raise ValueError('DP peak intercept must not be below residual intercept')
        if self.kappa_m<=0 or self.kappa_s<=0 or self.kappa_D1<=0 or self.n_soft<2:
            raise ValueError('Invalid hardening/damage strain scales')
        if not (0<=self.D_max0<.98):raise ValueError('Invalid damage capacity')

    def to_dict(self) -> Dict[str, float]:
        return {k: v for k, v in self.__dict__.items()}


class AnalyticalLaw:
    """Exact material law: surface parameters and their tangent moduli."""

    def __init__(self, prm: RockParams):
        self.prm = prm

    def __call__(self, kappa, p_t, q_t):
        prm = self.prm
        k = kappa
        rise = prm.m0 + (1.0 - prm.m0) * k / (k + prm.kappa_m)
        drise = (1.0 - prm.m0) * prm.kappa_m / (k + prm.kappa_m) ** 2
        x = k / prm.kappa_s
        xn = x ** prm.n_soft
        decay = 1.0 / (1.0 + xn)
        ddecay = -prm.n_soft * xn / (k.clamp_min(1e-15) * (1.0 + xn) ** 2)
        ddecay = torch.where(k > 1e-12, ddecay, torch.zeros_like(ddecay))
        m = rise * decay
        dm = drise * decay + rise * ddecay

        dphi = (prm.phi_p - prm.phi_r) * dm          # deg per unit kappa
        dc = (prm.c_p - prm.c_r) * dm                # MPa per unit kappa
        phi = prm.phi_r + (prm.phi_p - prm.phi_r) * m
        c = prm.c_r + (prm.c_p - prm.c_r) * m

        sp = torch.sin(phi * math.pi / 180.0)
        cosphi = torch.cos(phi * math.pi / 180.0)
        denom = 3.0 - sp
        alpha = 6.0 * sp / denom
        kk = 6.0 * c * cosphi / denom

        dalpha_dphi = 18.0 * cosphi / denom ** 2 * math.pi / 180.0
        dk_dphi = 6.0 * c * (1.0 - 3.0 * sp) / denom ** 2 * math.pi / 180.0
        dk_dc = 6.0 * cosphi / denom
        Ha = dalpha_dphi * dphi
        Hk = dk_dphi * dphi + dk_dc * dc

        beta = prm.beta_0 * torch.tanh((prm.p_d - p_t) / prm.p_w) * torch.exp(-k / prm.kappa_beta)
        kD0 = prm.kappa_D0 + prm.kappa_D0_p * torch.clamp(p_t, min=0.0)
        kD1 = prm.kappa_D1 * (1.0 + prm.kappa_D1_p * torch.clamp(p_t, min=0.0))
        Dmax = prm.D_max0 * torch.exp(-torch.clamp(p_t, min=0.0) / prm.p_Dmax)
        return dict(alpha=alpha, kk=kk, Ha=Ha, Hk=Hk, beta=beta,
                    D_max=Dmax, kD0=kD0, kD1=kD1)

@dataclass
class KernelConfig:
    max_lam: float = 0.05
    n_newton: int = 60          # safeguarded Newton, including a DP apex branch
    f_tol: float = 1e-9        # MPa, consistency tolerance for "converged"
    elastic_tol: float = 1e-8  # MPa, below this the increment is elastic


@dataclass
class State:
    """Internal state of the material point (all tensors, batched on dim 0)."""

    eps_p: torch.Tensor
    kappa: torch.Tensor
    D: torch.Tensor

    @staticmethod
    def zeros(batch: int, device=None) -> "State":
        device = device or torch.device("cpu")
        return State(
            eps_p=torch.zeros(batch, 6, dtype=torch.float64, device=device),
            kappa=torch.zeros(batch, dtype=torch.float64, device=device),
            D=torch.zeros(batch, dtype=torch.float64, device=device),
        )

    def clone(self) -> "State":
        return State(self.eps_p.clone(), self.kappa.clone(), self.D.clone())

    def select(self, idx) -> "State":
        return State(self.eps_p[idx], self.kappa[idx], self.D[idx])

    def stack(self, other: "State") -> "State":
        return State(torch.cat([self.eps_p, other.eps_p], 0),
                     torch.cat([self.kappa, other.kappa], 0),
                     torch.cat([self.D, other.D], 0))


def material_step(
    C: torch.Tensor,
    state: State,
    d_eps: torch.Tensor,
    eps_prev: torch.Tensor,
    law,
    cfg: KernelConfig = KernelConfig(),
    need_diag: bool = False,
):
    """Advance one material point by ``d_eps``.

    Parameters
    ----------
    C : (6, 6) isotropic stiffness (MPa).
    state : current internal state.
    d_eps : (B, 6) strain increment (engineering Voigt, compression positive).
    eps_prev : (B, 6) total strain at the start of the increment.
    law : callable(kappa, p_trial, q_trial) -> dict of surface parameters.

    Returns
    -------
    sigma_new (B,6), state_new (State), diag (dict or None)
    """
    K, mu = _bulk_shear_from_C(C)

    eps_trial = eps_prev + d_eps
    eps_e_trial = eps_trial - state.eps_p
    sig_t = eps_e_trial @ C.T
    p_t, q_t, s_t = invariants(sig_t)

    par = law(state.kappa, p_t, q_t)
    alpha0, kk0, Ha, Hk, beta = par["alpha"], par["kk"], par["Ha"], par["Hk"], par["beta"]

    f_trial = q_t - alpha0 * p_t - kk0
    active = f_trial > cfg.elastic_tol

    # unit deviatoric normal  n = 1.5 s / q
    q_safe = torch.where(q_t > 1e-12, q_t, torch.ones_like(q_t))
    n_vec = 1.5 * s_t / q_safe.unsqueeze(-1)
    n_vec = torch.where((q_t > 1e-12).unsqueeze(-1), n_vec, torch.zeros_like(n_vec))

    # ---- safeguarded Newton on the consistency equation f(lam) = 0 ----------
    # p(lam) = p_t + K*beta*lam,  q(lam) = q_t - 3*mu*lam  (exact for frozen beta)
    # f(lam) = q(lam) - alpha(kappa+lam)*p(lam) - k(kappa+lam)
    denom0 = 3.0 * mu + alpha0 * K * beta + Ha * p_t + Hk
    lam = torch.where(active, torch.clamp(f_trial / torch.clamp(denom0, min=1.0),
                                          min=1e-12, max=cfg.max_lam),
                      torch.zeros_like(q_t))
    lam = torch.minimum(torch.maximum(lam, torch.zeros_like(lam)),
                        torch.full_like(lam, cfg.max_lam))
    lo = torch.zeros_like(q_t)
    hi = torch.full_like(q_t, cfg.max_lam)
    lam = torch.minimum(lam, hi)
    for _ in range(max(1, cfg.n_newton)):
        par = law(state.kappa + lam, p_t, q_t)
        a_i, k_i, Ha_i, Hk_i = par["alpha"], par["kk"], par["Ha"], par["Hk"]
        p_i = p_t + K * beta * lam
        q_i = torch.clamp(q_t - 3.0 * mu * lam,min=0.)
        f_i = q_i - a_i * p_i - k_i
        with torch.no_grad():
            converged = float(torch.where(active, f_i.abs(), torch.zeros_like(f_i)).max()) < 1e-11
        if converged:
            break
        dq = torch.where(q_t > 3.0*mu*lam,-3.0*mu*torch.ones_like(lam),torch.zeros_like(lam))
        fp_i = dq - a_i * K * beta - Ha_i * p_i - Hk_i
        # Update the bracket by residual sign. A valid opposite-sign right
        # endpoint is not guaranteed for inadmissible or strongly softening
        # priors; the final absolute-residual check rejects such failures.
        lo = torch.where(f_i > 0.0, lam, lo)
        hi = torch.where(f_i < 0.0, lam, hi)
        # Safeguard the Newton slope away from zero. The ordinary cone branch
        # is typically stiff; the apex slope can be much smaller. A positive
        # softening slope is not proof of a unique admissible return.
        fp_used = torch.minimum(fp_i, torch.full_like(fp_i, FP_FLOOR))
        step = f_i / fp_used
        lam_new = lam - step
        bad = (lam_new <= lo) | (lam_new >= hi) | ~torch.isfinite(lam_new)
        lam_new = torch.where(bad, 0.5 * (lo + hi), lam_new)
        lam_new = torch.clamp(lam_new, min=0.0, max=cfg.max_lam)
        lam = torch.where(active, lam_new, torch.zeros_like(lam_new))

    par_end = law(state.kappa + lam, p_t, q_t)
    p_end = p_t + K * beta * lam
    q_end = torch.clamp(q_t - 3.0 * mu * lam,min=0.)
    f_conv = q_end - par_end["alpha"] * p_end - par_end["kk"]
    no_root = active & (f_conv.abs() > cfg.f_tol)

    # ---- failure state ------------------------------------------------------
    # An increment is *rejected* when the consistency equation is still
    # violated at the returned lambda, or when anything became non-finite.  The
    # rejected point must not advance: ``kappa`` is the plastic clock, so
    # committing a failed increment would silently inject a non-equilibrium
    # state into the history.
    failed = (active & (f_conv.abs() > cfg.f_tol)) | ~torch.isfinite(f_conv)
    failed = failed | ~torch.isfinite(lam) | ~torch.isfinite(q_end)
    ok = ~failed

    # plastic strain update
    # On the DP cone apex, the deviatoric subgradient is set-valued.
    # Remove all trial deviatoric stress without reversing its direction;
    # the volumetric plastic multiplier continues to enforce f=0 at q=0.
    dev_lam=torch.minimum(lam,q_t/(3.0*mu))
    dep=dev_lam.unsqueeze(-1)*n_vec
    dep[...,:3]=dep[...,:3]-(lam*beta/3.).unsqueeze(-1)
    dep=dep*ENG
    eps_p_new = state.eps_p + dep
    kappa_new = state.kappa + lam
    if failed.any():
        eps_p_new = torch.where(ok.unsqueeze(-1), eps_p_new, state.eps_p)
        kappa_new = torch.where(ok, kappa_new, state.kappa)

    sig_eff = (eps_trial - eps_p_new) @ C.T
    p_new, q_new, _ = invariants(sig_eff)

    # independent damage evolution, evaluated at the committed plastic state
    par_dmg = law(kappa_new, p_new, q_new)
    rel = torch.clamp(kappa_new - par_dmg["kD0"], min=0.0)
    kD1 = torch.clamp(par_dmg["kD1"], min=1e-8)
    D_new = par_dmg["D_max"] * (1.0 - torch.exp(-rel / kD1))
    D_new = torch.clamp(D_new, min=0.0, max=0.98)
    D_new = torch.maximum(D_new, state.D)          # irreversibility, enforced
    D_new = torch.where(active & ok, D_new, state.D)

    sigma_new = sig_eff * (1.0 - D_new).unsqueeze(-1)
    if failed.any():
        # roll a rejected point back to the committed (equilibrium) stress
        sig_prev = ((eps_prev - state.eps_p) @ C.T) * (1.0 - state.D).unsqueeze(-1)
        sigma_new = torch.where(ok.unsqueeze(-1), sigma_new, sig_prev)
    new_state = State(eps_p_new, kappa_new, D_new)

    if not need_diag:
        return sigma_new, new_state, None

    # consistency residual of the **returned** state.  For a rejected increment
    # the returned effective stress is the committed one, so this stays a
    # meaningful measure of equilibrium of what was actually returned; the
    # rejection itself is reported by ``diag["failed"]``.
    sig_eff_ret = torch.where(ok.unsqueeze(-1), sig_eff,
                              (eps_prev - state.eps_p) @ C.T)
    p_diag, q_diag, _ = invariants(sig_eff_ret)
    par_ret = law(new_state.kappa, p_diag, q_diag)
    f_end = q_diag - par_ret["alpha"] * p_diag - par_ret["kk"]
    diag = dict(
        lam=lam,
        f_trial=f_trial,
        f_end=f_end,
        f_conv=f_conv,
        no_root=no_root,
        failed=failed,
        reached_max_lam=(lam >= cfg.max_lam * (1.0 - 1e-12)) & active,
        p=p_diag,
        q=q_diag,
        beta=beta,
        alpha=par_ret["alpha"],
        kk=par_ret["kk"],
        active=active,
        d_eps_p=dep * ok.unsqueeze(-1),
        apex=active & (lam >= q_t/(3.0*mu)),
    )
    return sigma_new, new_state, diag

def _bulk_shear_from_C(C: torch.Tensor):
    K = (C[0, 0] + C[0, 1] + C[0, 2]) / 3.0
    mu = C[3, 3]
    return K, mu


def stress_from_state(C: torch.Tensor, eps: torch.Tensor, state: State) -> torch.Tensor:
    """Total stress (with damage) implied by the committed state."""
    eps_e = eps - state.eps_p
    sig_eff = eps_e @ C.T
    return sig_eff * (1.0 - state.D).unsqueeze(-1)


@dataclass
class Point:
    eps: torch.Tensor
    state: State

    def clone(self):
        return Point(self.eps.clone(), self.state.clone())


def initial(prm, batch=1, confinement=0.):
    C = elastic_matrix(prm.E, prm.nu)
    sig = torch.zeros(batch, 6)
    sig[:, :3] = torch.as_tensor(confinement).reshape(-1, 1)
    eps = torch.linalg.solve(C, sig.T).T
    return Point(eps, State.zeros(batch))


def trial(prm, point, de, cfg=None):
    C = elastic_matrix(prm.E, prm.nu)
    if not bool(de.detach().abs().any()):
        return stress_from_state(C, point.eps, point.state), point.clone(), {
            'failed': torch.zeros(len(de), dtype=torch.bool),
            'active': torch.zeros(len(de), dtype=torch.bool),
            'f_conv': torch.zeros(len(de)),
        }
    law = AnalyticalLaw(prm)
    sig, st, diag = material_step(C, point.state, de, point.eps, law, cfg or KernelConfig(), True)
    ok = ~diag['failed']
    out = Point(torch.where(ok[:, None], point.eps + de, point.eps), st)
    return sig, out, diag


def advance(prm, point, de, max_subdivisions=16, cfg=None):
    """Return nominal stress, a candidate point and substep diagnostics."""
    for n in [1, 2, 4, 8, 16]:
        if n > max_subdivisions:
            break
        cur = point
        diagnostics = []
        for _ in range(n):
            sig, nxt, d = trial(prm, cur, de / n, cfg)
            if bool(d['failed'].any()):
                break
            diagnostics.append(d)
            cur = nxt
        else:
            return sig, cur, {'substeps': n, 'steps': diagnostics}
    raise RuntimeError('Reference integration failed after subdivision')


def _mixed_single(prm, point, dez, target, tol=2e-7):
    B = len(point.eps)
    dez = torch.as_tensor(dez).expand(B)
    target = torch.as_tensor(target).expand(B)

    def evaluate(lat):
        de = torch.stack([lat, lat, dez, lat * 0, lat * 0, lat * 0], -1)
        sig, out, diag = advance(prm, point, de, max_subdivisions=16)
        return .5 * (sig[:, 0] + sig[:, 1]) - target, sig, out, de, diag

    with torch.no_grad():
        lat = -prm.nu / (1 - prm.nu) * dez
        for it in range(30):
            r, sig, out, de, diag = evaluate(lat)
            if float(r.abs().max()) < tol:
                break
            dh = 1e-7
            rp = evaluate(lat + dh)[0]
            rm = evaluate(lat - dh)[0]
            slope = (rp - rm) / (2 * dh)
            if bool((slope.abs() < 1.).any()):
                raise RuntimeError('Mixed-control singular lateral tangent')
            corr = (r / slope).clamp(-.002, .002)
            accepted = False
            for scale in [1., .5, .25, .125, .0625]:
                candidate = lat - scale * corr
                if float(evaluate(candidate)[0].abs().max()) < float(r.abs().max()):
                    lat = candidate
                    accepted = True
                    break
            if not accepted:
                raise RuntimeError('Mixed-control lateral line search failed')
        else:
            raise RuntimeError('Mixed-control lateral stress did not converge')
    r, sig, out, de, diag = evaluate(lat)
    if float(r.detach().abs().max()) > tol * 3:
        raise RuntimeError('Mixed control residual exceeds tolerance')
    return sig, out, dict(lateral_residual=float(r.detach().abs().max()), iterations=it + 1,
                          strain_increment=de, substeps=diag['substeps'])


def mixed_step(prm, point, dez, target, tol=2e-7, _depth=4):
    try:
        return _mixed_single(prm, point, dez, target, tol)
    except RuntimeError:
        if _depth <= 0:
            raise
        C = elastic_matrix(prm.E, prm.nu)
        old_sigma = stress_from_state(C, point.eps, point.state)
        old_side = .5 * (old_sigma[:, 0] + old_sigma[:, 1])
        midpoint = .5 * (old_side + torch.as_tensor(target))
        _, half, d1 = mixed_step(prm, point, dez / 2, midpoint, tol, _depth - 1)
        sig, out, d2 = mixed_step(prm, half, dez / 2, target, tol, _depth - 1)
        return sig, out, dict(lateral_residual=max(d1['lateral_residual'], d2['lateral_residual']),
                              iterations=d1['iterations'] + d2['iterations'],
                              strain_increment=out.eps - point.eps,
                              substeps=d1['substeps'] + d2['substeps'])
