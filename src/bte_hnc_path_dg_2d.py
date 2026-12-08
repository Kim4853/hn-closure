"""Periodic modal DG for the 2D fixed Hermite linear BTE.

The exact lower rows use conservative weak DG. The highest-degree rows use
strong volume products and straight-path Rusanov fluctuations. Spatial degree
is tensor product Q_p (DG1 has four modes per rectangle), independent of N=3.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
from numpy.polynomial.legendre import leggauss, legvander, legder, legval

from dg_element_matrices import build_element_matrices
from train_linear_bte_hnc_2d_n3 import fixed_transport


class ClassicalClosure:
    def __init__(self, device: torch.device, order: int = 3):
        fx, fy, indices, self.lower_count = fixed_transport(order)
        self.components = len(indices)
        self.fixed = torch.tensor(np.stack((fx, fy)), device=device, dtype=torch.float64)
        self.matrices = torch.zeros((2, self.components, self.components), device=device, dtype=torch.float64)
        # Rebuild every retained Hermite multiplication entry, including top rows.
        lookup = {index: j for j, index in enumerate(indices)}
        for row, index in enumerate(indices):
            for direction in (0, 1):
                for shift in (-1, 1):
                    neighbor = list(index)
                    neighbor[direction] += shift
                    column = lookup.get(tuple(neighbor))
                    if column is not None:
                        self.matrices[direction, row, column] = math.sqrt((index[direction] + (shift == 1)) / 2)
        self.speeds = torch.linalg.eigvalsh(self.matrices).abs().amax(dim=-1)

    def evaluate(self, states: torch.Tensor, direction: int):
        return self.matrices[direction].expand(*states.shape[:-1], -1, -1), self.speeds[direction].expand(states.shape[:-1])

    def evaluate_groups(self, groups):
        return [[self.evaluate(states, d) for d in directions] for states, directions in groups]


def _mm(a, b):
    """Batched product of tiny matrices; much faster than cuBLAS batched GEMM for 4x4-10x10 blocks."""
    return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(-2)


def load_closure_model(checkpoint_path, device: torch.device):
    """Trained HN closure network (inputs are normalized inside the model)."""
    from train_linear_bte_hnc_2d_n3 import Config, HyperbolicClosure2DN3, compatibility_basis

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = Config(**checkpoint["config"])
    fixed_x, fixed_y, _, lower_count = fixed_transport(3)
    basis = torch.tensor(compatibility_basis(fixed_x, fixed_y), dtype=torch.float32, device=device)
    model = HyperbolicClosure2DN3(
        torch.zeros(10, dtype=torch.float32, device=device),
        torch.ones(10, dtype=torch.float32, device=device),
        basis,
        torch.tensor(fixed_x, dtype=torch.float32, device=device),
        torch.tensor(fixed_y, dtype=torch.float32, device=device),
        lower_count,
        config,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


class LearnedClosure:
    def __init__(self, checkpoint, device: torch.device):
        self.model = load_closure_model(checkpoint, device)
        fx, fy, indices, self.lower_count = fixed_transport(3)
        self.components = len(indices)
        self.fixed = torch.tensor(np.stack((fx, fy)), device=device, dtype=torch.float64)
        # Inference constants: svec -> symmetric matrix as one matmul (same map as svec_to_matrix).
        self._svec = {}
        for size in (self.components, self.components - self.lower_count):
            count = size * (size + 1) // 2
            gather = torch.zeros((size * size, count), device=device, dtype=torch.float32)
            index = 0
            for row in range(size):
                for column in range(row, size):
                    value = 1.0 if row == column else 1.0 / math.sqrt(2.0)
                    gather[row * size + column, index] = value
                    gather[column * size + row, index] = value
                    index += 1
            self._svec[count] = (size, gather)

    def _matrix(self, values):
        size, gather = self._svec[values.shape[-1]]
        return (values @ gather.T).reshape(*values.shape[:-1], size, size)

    def _capped(self, inverse_symmetrizer, factor, inverse_factor, fixed, raw):
        """HyperbolicClosure2DN3._speed_capped_completion with a precomputed Cholesky factor.

        Returns the symmetric T = L^{-1} S L^{-T}; the closure matrix is A = S W^{-1} = L T L^{-1}."""
        model, low = self.model, self.lower_count
        size = inverse_symmetrizer.shape[-1]
        known = _mm(fixed, inverse_symmetrizer)
        top = _mm(_mm(inverse_factor[:, :low, :low], known), inverse_factor.transpose(-1, -2))
        t11 = 0.5 * (top[..., :low] + top[..., :low].transpose(-1, -2))
        t12 = top[..., low:]
        known_norm = torch.linalg.eigvalsh(_mm(top, top.transpose(-1, -2)))[..., -1].clamp_min(0.0).sqrt()
        cap = torch.clamp(model.hard_speed_cap_margin * known_norm, min=model.hard_speed_cap)[:, None, None]
        eye_low = torch.eye(low, dtype=factor.dtype, device=factor.device)
        eye_high = torch.eye(size - low, dtype=factor.dtype, device=factor.device)
        resolvent = torch.linalg.solve_ex(cap.square() * eye_low - _mm(t11, t11), t12)[0]
        middle = -_mm(_mm(t12.transpose(-1, -2), t11), resolvent)
        middle = 0.5 * (middle + middle.transpose(-1, -2))
        half_width = cap * (eye_high - _mm(t12.transpose(-1, -2), resolvent))
        half_width = 0.5 * (half_width + half_width.transpose(-1, -2))
        width_factor = torch.linalg.cholesky_ex(half_width)[0]
        contraction = raw / (1.0 + torch.linalg.matrix_norm(raw, ord="fro").reshape(-1, 1, 1))
        t22 = middle + _mm(_mm(width_factor, contraction), width_factor.transpose(-1, -2))
        transformed = torch.cat((top, torch.cat((t12.transpose(-1, -2), t22), dim=-1)), dim=-2)
        return 0.5 * (transformed + transformed.transpose(-1, -2))

    def evaluate(self, states: torch.Tensor, direction: int):
        (matrix, bound), = self.evaluate_groups([(states, (direction,))])[0]
        return matrix, bound

    @torch.no_grad()
    def evaluate_groups(self, groups):
        """One network pass for several point sets; groups = [(states [..., C], directions)].

        The symmetrizer network and its Cholesky factor are shared by both directions of a point.
        Returns, per group, a list of (A [..., C, C] float64, spectral radius [...]) per requested direction.
        Closure linear algebra runs in float32 (the network precision); A is returned in float64 with
        the analytically known rows exact. The wave speed is the spectral radius of the symmetric
        T = L^{-1} S L^{-T}, which has the eigenvalues of A (|lambda| <= hard cap by construction)."""
        model, low, size = self.model, self.lower_count, self.components
        flats = [states.reshape(-1, size) for states, _ in groups]
        counts = [len(flat) for flat in flats]
        offsets = np.concatenate(([0], np.cumsum(counts)))
        state = torch.cat(flats).float()
        normalized = model.features(state)
        free_dimension = model.basis.shape[1]
        symmetrizer_raw = model.symmetrizer_network(normalized)
        free = self._matrix(symmetrizer_raw[:, :free_dimension] @ model.basis.T)
        perturbation = free / (1.0 + torch.linalg.matrix_norm(free, ord="fro").reshape(-1, 1, 1))
        tau = torch.nn.functional.softplus(symmetrizer_raw[:, free_dimension]) + 1.0e-4
        identity = torch.eye(size, dtype=state.dtype, device=state.device)
        inverse_symmetrizer = tau[:, None, None] * (identity + model.rho_bound * perturbation)
        factor = torch.linalg.cholesky_ex(inverse_symmetrizer)[0]
        inverse_factor = torch.linalg.solve_triangular(factor, identity.expand_as(factor), upper=False)
        results = [[] for _ in groups]
        for direction, network in ((0, model.completion_x_network), (1, model.completion_y_network)):
            members = [g for g, (_, directions) in enumerate(groups) if direction in directions]
            if not members:
                continue
            rows = torch.cat([torch.arange(offsets[g], offsets[g + 1], device=state.device) for g in members])
            raw = self._matrix(network(normalized[rows]))
            fixed = model.fixed_x if direction == 0 else model.fixed_y
            similar = self._capped(inverse_symmetrizer[rows], factor[rows], inverse_factor[rows], fixed, raw)
            # A = S W^{-1} = L T L^{-1} with W = L L^T; the known rows are then set exactly.
            matrix = _mm(_mm(factor[rows], similar), inverse_factor[rows]).double()
            matrix[:, :low] = self.fixed[direction]
            # Relative float32 eigenvalue error is ~1e-6; the small inflation keeps the Rusanov speed an upper bound.
            speed = torch.linalg.eigvalsh(similar).abs().amax(dim=-1).double() * (1.0 + 1.0e-5)
            start = 0
            for g in members:
                n = counts[g]
                shape = groups[g][0].shape[:-1]
                results[g].append((matrix[start:start + n].reshape(*shape, size, size), speed[start:start + n].reshape(shape)))
                start += n
        return results


class PathDG2D:
    def __init__(self, size: int, closure, degree: int = 1, quadrature: int | None = None, path_points: int = 4):
        if size < 2 or degree < 0 or path_points < 1:
            raise ValueError("Require size >= 2, degree >= 0 and path_points >= 1")
        self.size, self.closure, self.degree = size, closure, degree
        self.h = 1.0 / size
        device = closure.fixed.device
        self.nodes, weights = leggauss(quadrature or max(degree + 2, 3))
        if len(self.nodes) < degree + 1:
            raise ValueError("Quadrature must integrate the modal mass exactly")
        tensor = lambda value: torch.tensor(value, device=device, dtype=torch.float64)
        vandermonde = legvander(self.nodes, degree)
        derivative = np.column_stack([legval(self.nodes, legder(np.eye(degree + 1)[k])) for k in range(degree + 1)])
        self.phi = tensor(np.einsum("qa,rb->qrab", vandermonde, vandermonde).reshape(-1, (degree + 1) ** 2))
        self.dphi = [
            tensor(np.einsum("qa,rb->qrab", derivative, vandermonde).reshape(-1, (degree + 1) ** 2)) * (2 / self.h),
            tensor(np.einsum("qa,rb->qrab", vandermonde, derivative).reshape(-1, (degree + 1) ** 2)) * (2 / self.h),
        ]
        self.volume_weights = tensor(np.outer(weights, weights).ravel()) * self.h ** 2 / 4
        self.face_weights = tensor(weights) * self.h / 2
        element = build_element_matrices(degree, degree, self.h, self.h)
        self.mass = tensor(np.diag(element.M))
        self.faces = [
            (tensor(vandermonde @ element.Rx_minus), tensor(vandermonde @ element.Rx_plus)),
            (tensor(vandermonde @ element.Ry_minus), tensor(vandermonde @ element.Ry_plus)),
        ]
        path_nodes, path_weights = leggauss(path_points)
        self.path_nodes = tensor((path_nodes + 1) / 2)
        self.path_weights = tensor(path_weights / 2)

    def project(self, values: np.ndarray) -> torch.Tensor:
        """L2 projection from values at tensor Gauss nodes in every cell."""
        value = torch.as_tensor(values, device=self.mass.device, dtype=self.mass.dtype)
        value = value.reshape(self.size, self.size, len(self.volume_weights), self.closure.components)
        return torch.einsum("qm,xyqc,q->xymc", self.phi, value, self.volume_weights) / self.mass[None, None, :, None]

    def path_samples(self, left, right):
        delta = right - left
        path = left[..., None, :] + self.path_nodes[:, None] * delta[..., None, :]
        return torch.cat((path, left[..., None, :], right[..., None, :]), dim=-2)

    def path_fluctuations(self, left, right, direction, evaluated=None):
        delta = right - left
        if evaluated is None:
            # Batch the quadrature nodes and both endpoints in one network evaluation.
            evaluated = self.closure.evaluate(self.path_samples(left, right), direction)
        matrix, bound = evaluated
        integral = torch.einsum("...qab,...b,q->...a", matrix[..., :-2, :, :], delta, self.path_weights)
        # The lower rows have a known linear flux, so their path integral is exact.
        lower = self.closure.lower_count
        integral[..., :lower] = torch.einsum("ab,...b->...a", self.closure.fixed[direction], delta)
        alpha = bound.amax(dim=-1)
        return 0.5 * (integral - alpha[..., None] * delta), 0.5 * (integral + alpha[..., None] * delta), alpha

    def rhs(self, coefficients, conservative_all: bool = False):
        """conservative_all is a verification path for constant classical matrices."""
        values = torch.einsum("qm,xymc->xyqc", self.phi, coefficients)
        residual = torch.zeros_like(coefficients)
        speeds = []
        lower = self.closure.components if conservative_all else self.closure.lower_count
        traces = []
        for direction in (0, 1):
            minus, plus = self.faces[direction]
            left_trace = torch.einsum("qm,xymc->xyqc", plus, coefficients)
            right_trace = torch.roll(torch.einsum("qm,xymc->xyqc", minus, coefficients), -1, direction)
            traces.append((left_trace, right_trace))
        # One closure call: volume points (both directions) and the path samples of each face set.
        volume_eval, face_x, face_y = self.closure.evaluate_groups(
            [(values, (0, 1)), (self.path_samples(*traces[0]), (0,)), (self.path_samples(*traces[1]), (1,))])
        face_eval = (face_x[0], face_y[0])
        for direction in (0, 1):
            matrix, volume_bound = volume_eval[direction]
            derivative = torch.einsum("qm,xymc->xyqc", self.dphi[direction], coefficients)
            product = torch.einsum("xyqab,xyqb->xyqa", matrix, derivative)
            local = -torch.einsum("qm,xyqc,q->xymc", self.phi, product, self.volume_weights)
            minus, plus = self.faces[direction]
            left_trace, right_trace = traces[direction]
            dminus, dplus, alpha = self.path_fluctuations(left_trace, right_trace, direction, face_eval[direction])
            local -= torch.einsum("qm,xyqc,q->xymc", plus, dminus, self.face_weights)
            local -= torch.einsum("qm,xyqc,q->xymc", minus, torch.roll(dplus, 1, direction), self.face_weights)

            fixed = matrix[0, 0, 0, :lower] if conservative_all else self.closure.fixed[direction]
            flux = torch.einsum("ab,xyqb->xyqa", fixed, values)
            numerical_flux = 0.5 * torch.einsum("ab,xyqb->xyqa", fixed, left_trace + right_trace) - 0.5 * alpha[..., None] * (right_trace - left_trace)[..., :lower]
            weak = torch.einsum("qm,xyqc,q->xymc", self.dphi[direction], flux, self.volume_weights)
            weak -= torch.einsum("qm,xyqc,q->xymc", plus, numerical_flux, self.face_weights)
            weak += torch.einsum("qm,xyqc,q->xymc", minus, torch.roll(numerical_flux, 1, direction), self.face_weights)
            local[..., :lower] = weak
            residual += local
            speeds.append(torch.maximum(volume_bound.amax(), alpha.amax()))
        return residual / self.mass[None, None, :, None], torch.stack(speeds)

    def stable_dt(self, speeds, cfl):
        return cfl * self.h / ((2 * self.degree + 1) * float(speeds.sum()))

    @torch.no_grad()
    def solve(self, initial, times, sigma=2.0, cfl=0.15, callback: Callable | None = None, max_steps=100000):
        times = sorted(set(float(t) for t in times))
        if not times or times[0] <= 0 or sigma < 0 or not 0 < cfl <= 1:
            raise ValueError("Require positive output times, sigma >= 0 and 0 < CFL <= 1")
        state, time, steps = initial.clone(), 0.0, 0
        outputs = {}
        # The step size uses the stage speeds of the previous step; the retry loop below still
        # enforces the CFL bound with the speeds of the current stages.
        speeds = None
        for target in times:
            while time < target - 1e-13:
                if steps >= max_steps:
                    raise RuntimeError(f"Step budget exhausted at t={time}")
                if speeds is None:
                    _, speeds = self.rhs(state)
                # 2% headroom for wave speeds that grow within a step (avoids most stage retries).
                dt = min(0.98 * self.stable_dt(speeds, cfl), target - time)
                for attempt in range(16):
                    base = state.clone()
                    decay = math.exp(-sigma * dt / 2)
                    base[..., 1:] *= decay
                    k0, speed0 = self.rhs(base)
                    first = base + dt * k0
                    k1, speed1 = self.rhs(first)
                    second = 0.75 * base + 0.25 * (first + dt * k1)
                    k2, speed2 = self.rhs(second)
                    speeds = torch.stack((speed0, speed1, speed2)).amax(dim=0)
                    allowed = self.stable_dt(speeds, cfl)
                    if not math.isfinite(allowed) or allowed <= 0:
                        raise FloatingPointError(f"Invalid wave speed at t={time}")
                    if dt <= allowed * (1 + 1e-10):
                        break
                    dt = 0.95 * allowed
                else:
                    raise RuntimeError(f"Stage CFL retry limit at t={time}")
                state = (base + 2 * (second + dt * k2)) / 3
                state[..., 1:] *= decay
                if not torch.isfinite(state).all():
                    raise FloatingPointError(f"Non-finite DG coefficients at t={time + dt}")
                time += dt
                steps += 1
                if steps % 100 == 0:
                    print(f"step={steps}, t={time:.6f}, dt={dt:.3e}, speed={speeds.tolist()}", flush=True)
            outputs[target] = state.clone()
            if callback:
                callback(target, state, {"step": steps, "dt": dt, "speeds": speeds.tolist()})
        return outputs


def periodic_values(field: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fourier interpolation of periodic point samples at x=i/n, y=j/n."""
    nx, ny = field.shape[:2]
    ex = np.exp(2j * np.pi * np.outer(np.asarray(x).ravel(), np.fft.fftfreq(nx, 1 / nx)))
    ey = np.exp(2j * np.pi * np.outer(np.asarray(y).ravel(), np.fft.fftfreq(ny, 1 / ny)))
    spectrum = np.fft.fft2(field, axes=(0, 1)) / (nx * ny)
    return np.einsum("ik,klc,jl->ijc", ex, spectrum, ey, optimize=True).real


def project_periodic_field(solver: PathDG2D, field: np.ndarray):
    # Cell centers match the DVM points; the first cell straddles periodic x=0.
    coords = (np.arange(solver.size)[:, None] + solver.nodes[None, :] / 2) / solver.size
    values = periodic_values(field, coords, coords)
    q = len(solver.nodes)
    values = values.reshape(solver.size, q, solver.size, q, -1).transpose(0, 2, 1, 3, 4)
    return solver.project(values)
