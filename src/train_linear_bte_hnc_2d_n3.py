#!/usr/bin/env python3
"""Train a two-dimensional N=3 hyperbolic Hermite closure from DVM data."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class Config:
    data_path: str = "data/linear_bte_2d2v_sigma2_multimode_density_deg7/solution_snapshots.npz"
    output_dir: str = "runs/linear_bte_hnc_2d_n3_sigma2_multimode_speed_capped"
    seed: int = 20260906
    epochs: int = 1000
    max_samples: int = 60000
    train_fraction: float = 0.8
    batch_size: int = 8192
    learning_rate: float = 1.0e-3
    width: int = 256
    layers: int = 5
    rho_bound: float = 0.9
    plot_every: int = 100
    checkpoint_every: int = 500
    speed_penalty_weight: float = 0.1
    speed_samples: int = 20000
    speed_batch_size: int = 2048
    axis_speed_bound: float = 3.889724897869782
    tube_speed_penalty_weight: float = 0.0
    tube_mix_max: float = 0.15
    separate_direction_heads: bool = False
    time_snapshot_normalization: bool = False
    snapshot_scale_floor_fraction: float = 0.02
    adaptive_component_weights: bool = False
    component_weight_momentum: float = 0.9
    component_weight_power: float = 0.5
    component_weight_min: float = 0.5
    component_weight_max: float = 2.5
    # Old checkpoints omit this field and retain their original target semantics.
    target_kind: str = "transport"
    # >0: every eigenvalue of A_x and A_y is bounded by max(cap, margin * ||known rows||_2)
    # by construction (Schur-complement parametrization of the free block). 0 keeps the
    # original unconstrained completion, so old checkpoints load unchanged.
    hard_speed_cap: float = 0.0
    hard_speed_cap_margin: float = 1.02
    # 'raw': standardized U. 'invariant': v/|v| with v=U[1:], i.e. invariant under the linear-BTE
    # symmetries f -> c f + d M (amplitude scaling and adding a Maxwellian), so A(U) = A(c U + d e0).
    input_features: str = "raw"
    lr_step_epochs: int = 250
    lr_decay: float = 0.35
    # Add Fourier-interpolated DVM samples at the DG1 volume/face quadrature points and
    # DG1-projected samples, i.e. the states the DG solver actually feeds the closure.
    dg_augment: bool = False
    dg_augment_degree: int = 1
    # Option C: JSON manifest of trajectories (split train/val by trajectory). Each trajectory is
    # DG-augmented on its own grid, normalized per (trajectory, snapshot), then subsampled.
    data_manifest: str = ""
    max_samples_per_trajectory: int = 0
    eval_batch_size: int = 65536
    # "trajectory": split by the manifest labels (train/val); "sample": all manifest train/val
    # trajectories are pooled and split at random by sample with train_fraction.
    split_mode: str = "trajectory"


def moment_indices(order: int) -> list[tuple[int, int]]:
    return [(px, degree - px) for degree in range(order + 1) for px in range(degree, -1, -1)]


def svec_to_matrix(values: torch.Tensor) -> torch.Tensor:
    """Inverse symmetric vectorization with matching Euclidean and Frobenius norms."""
    size = int((math.sqrt(8 * values.shape[-1] + 1) - 1) / 2)
    result = values.new_zeros((*values.shape[:-1], size, size))
    index = 0
    for row in range(size):
        for column in range(row, size):
            entry = values[..., index]
            if row == column:
                result[..., row, column] = entry
            else:
                result[..., row, column] = entry / math.sqrt(2.0)
                result[..., column, row] = entry / math.sqrt(2.0)
            index += 1
    return result


def fixed_transport(order: int) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]], int]:
    """Return known x/y rows for total-degree Hermite truncation."""
    indices = moment_indices(order)
    position = {index: number for number, index in enumerate(indices)}
    lower_count = len(moment_indices(order - 1))
    matrices = []
    for direction in ((1, 0), (0, 1)):
        matrix = np.zeros((lower_count, len(indices)), dtype=np.float64)
        for row, (px, py) in enumerate(indices[:lower_count]):
            degree = (px, py)[0 if direction[0] else 1]
            plus = (px + direction[0], py + direction[1])
            minus = (px - direction[0], py - direction[1])
            matrix[row, position[plus]] = math.sqrt((degree + 1) / 2.0)
            if degree > 0:
                matrix[row, position[minus]] = math.sqrt(degree / 2.0)
        matrices.append(matrix)
    return matrices[0], matrices[1], indices, lower_count


def compatibility_basis(fixed_x: np.ndarray, fixed_y: np.ndarray) -> np.ndarray:
    """SVD nullspace for the common inverse symmetrizer compatibility equations."""
    size = fixed_x.shape[1]
    symmetric_dimension = size * (size + 1) // 2
    columns = []
    for coordinate in range(symmetric_dimension):
        vector = np.zeros((1, symmetric_dimension), dtype=np.float64)
        vector[0, coordinate] = 1.0
        matrix = svec_to_matrix(torch.from_numpy(vector))[0].numpy()
        constraints = []
        for fixed in (fixed_x, fixed_y):
            leading = (fixed @ matrix)[:, :fixed.shape[0]]
            constraints.extend(leading[row, column] - leading[column, row] for row in range(leading.shape[0]) for column in range(row + 1, leading.shape[1]))
        columns.append(constraints)
    operator = np.asarray(columns, dtype=np.float64).T
    _, singular_values, vh = np.linalg.svd(operator, full_matrices=True)
    tolerance = 1.0e-12 * singular_values[0] if len(singular_values) else 0.0
    rank = int(np.count_nonzero(singular_values > tolerance))
    return vh[rank:].T


def spectral_derivatives(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Periodic Fourier derivatives of [time, moment, x, y] DVM fields."""
    nx, ny = values.shape[-2:]
    kx = 2.0 * math.pi * np.fft.fftfreq(nx, d=1.0 / nx)
    ky = 2.0 * math.pi * np.fft.fftfreq(ny, d=1.0 / ny)
    spectrum = np.fft.fft2(values, axes=(-2, -1))
    derivative_x = np.fft.ifft2(1j * kx[None, None, :, None] * spectrum, axes=(-2, -1)).real
    derivative_y = np.fft.ifft2(1j * ky[None, None, None, :] * spectrum, axes=(-2, -1)).real
    return derivative_x, derivative_y


def load_data(path: Path, target_kind: str = "transport") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build transport or explicit unresolved spatial derivative labels."""
    if target_kind not in ("transport", "unresolved_gradient"):
        raise ValueError(f"Unknown target kind: {target_kind}")
    data = np.load(path)
    all_indices = [tuple(pair) for pair in data["moment_indices"]]
    position = {index: number for number, index in enumerate(all_indices)}
    resolved = moment_indices(3)
    values = data["moments"].astype(np.float64)
    derivative_x, derivative_y = spectral_derivatives(values)
    states = values[:, [position[index] for index in resolved]]
    labels_x, labels_y = [], []
    for px, py in resolved[-4:]:
        if target_kind == "unresolved_gradient":
            labels_x.append(derivative_x[:, position[(px + 1, py)]])
            labels_y.append(derivative_y[:, position[(px, py + 1)]])
            continue
        x_value = math.sqrt((px + 1) / 2.0) * derivative_x[:, position[(px + 1, py)]]
        if px > 0:
            x_value += math.sqrt(px / 2.0) * derivative_x[:, position[(px - 1, py)]]
        y_value = math.sqrt((py + 1) / 2.0) * derivative_y[:, position[(px, py + 1)]]
        if py > 0:
            y_value += math.sqrt(py / 2.0) * derivative_y[:, position[(px, py - 1)]]
        labels_x.append(x_value)
        labels_y.append(y_value)
    state_array = np.moveaxis(states, 1, -1).reshape(-1, len(resolved)).astype(np.float32)
    label_x_array = np.moveaxis(np.stack(labels_x, axis=1), 1, -1).reshape(-1, 4).astype(np.float32)
    label_y_array = np.moveaxis(np.stack(labels_y, axis=1), 1, -1).reshape(-1, 4).astype(np.float32)
    return state_array, label_x_array, label_y_array


def fourier_tensor_sample(spectrum: np.ndarray, x: np.ndarray, y: np.ndarray, derivative: tuple[int, int] = (0, 0)) -> np.ndarray:
    """Evaluate periodic fields (given by fft2 / (nx*ny) over the last two axes) on the tensor grid x by y."""
    nx, ny = spectrum.shape[-2:]
    kx = 2.0 * math.pi * np.fft.fftfreq(nx, d=1.0 / nx)
    ky = 2.0 * math.pi * np.fft.fftfreq(ny, d=1.0 / ny)
    ex = np.exp(1j * np.outer(x, kx)) * (1j * kx[None, :]) ** derivative[0]
    ey = np.exp(1j * np.outer(y, ky)) * (1j * ky[None, :]) ** derivative[1]
    return np.einsum("ik,...kl,jl->...ij", ex, spectrum, ey, optimize=True).real


def dg_augmented_samples(path: Path, target_kind: str, degree: int = 1) -> dict[str, np.ndarray]:
    """Samples at the points where the DG solver evaluates the closure.

    kinds: 0 DVM grid point, 1 exact state at volume quadrature point, 2 exact state at x-face
    quadrature point, 3 exact state at y-face quadrature point, 4 DG-projected state at volume
    quadrature point (state, its in-cell derivative, and projected unresolved derivative).
    Cells are centered on the DVM points, matching project_periodic_field in the DG solver.
    """
    from numpy.polynomial.legendre import leggauss, legvander, legder, legval

    data = np.load(path)
    values = data["moments"].astype(np.float64)  # [time, moment, x, y]
    time_count, _, nx, ny = values.shape
    if nx != ny:
        raise ValueError("DG augmentation assumes a square periodic grid")
    all_indices = [tuple(pair) for pair in data["moment_indices"]]
    position = {index: number for number, index in enumerate(all_indices)}
    resolved = moment_indices(3)
    resolved_pos = [position[index] for index in resolved]
    if target_kind == "unresolved_gradient":
        label_pos_x = [position[(px + 1, py)] for px, py in resolved[-4:]]
        label_pos_y = [position[(px, py + 1)] for px, py in resolved[-4:]]
    else:
        raise ValueError("DG augmentation is implemented for unresolved_gradient targets")
    needed = sorted(set(resolved_pos + label_pos_x + label_pos_y))
    spectrum = np.fft.fft2(values[:, needed], axes=(-2, -1)) / (nx * ny)
    column = {p: j for j, p in enumerate(needed)}
    rs = [column[p] for p in resolved_pos]
    lx = [column[p] for p in label_pos_x]
    ly = [column[p] for p in label_pos_y]

    nodes, weights = leggauss(max(degree + 2, 3))
    q = len(nodes)
    h = 1.0 / nx
    grid = np.arange(nx) / nx
    quad = ((np.arange(nx)[:, None] + nodes[None, :] / 2) / nx).ravel()
    face = (np.arange(nx) + 0.5) / nx
    chunks: dict[str, list[np.ndarray]] = {k: [] for k in ("state", "state_x", "state_y", "label_x", "label_y", "time_index", "kind")}

    def add(xs, ys, kind):
        f = fourier_tensor_sample(spectrum, xs, ys)
        fx = fourier_tensor_sample(spectrum, xs, ys, (1, 0))
        fy = fourier_tensor_sample(spectrum, xs, ys, (0, 1))
        flat = lambda a, cols: np.moveaxis(a[:, cols], 1, -1).reshape(-1, len(cols))
        count = len(xs) * len(ys)
        chunks["state"].append(flat(f, rs)); chunks["state_x"].append(flat(fx, rs)); chunks["state_y"].append(flat(fy, rs))
        chunks["label_x"].append(flat(fx, lx)); chunks["label_y"].append(flat(fy, ly))
        chunks["time_index"].append(np.repeat(np.arange(time_count), count)); chunks["kind"].append(np.full(time_count * count, kind))
        return f, fx, fy

    add(grid, grid, 0)
    exact, exact_x, exact_y = add(quad, quad, 1)
    add(face, quad, 2)
    add(quad, face, 3)

    # DG_p L2 projection per cell with tensor Legendre basis, evaluated back at the quadrature points.
    vander = legvander(nodes, degree)                                    # [q, p+1]
    dvander = np.column_stack([legval(nodes, legder(np.eye(degree + 1)[k])) for k in range(degree + 1)]) * (2 / h)
    mass1d = 2.0 / (2 * np.arange(degree + 1) + 1)
    proj1d = (vander * weights[:, None]).T / mass1d[:, None]             # [p+1, q] coefficients from node values

    def project(field):  # field [t, c, nx*q, ny*q] -> (value, d/dx, d/dy) at the same points
        t, c = field.shape[:2]
        cells = field.reshape(t, c, nx, q, nx, q)
        coeff = np.einsum("ai,bj,tcxiyj->tcxayb", proj1d, proj1d, cells, optimize=True)
        out = []
        for vx, vy in ((vander, vander), (dvander, vander), (vander, dvander)):
            out.append(np.einsum("ia,jb,tcxayb->tcxiyj", vx, vy, coeff, optimize=True).reshape(t, c, nx * q, nx * q))
        return out

    proj_state, proj_state_x, proj_state_y = project(exact[:, rs])
    proj_label_x = project(exact_x[:, lx])[0]
    proj_label_y = project(exact_y[:, ly])[0]
    flat = lambda a: np.moveaxis(a, 1, -1).reshape(-1, a.shape[1])
    chunks["state"].append(flat(proj_state)); chunks["state_x"].append(flat(proj_state_x)); chunks["state_y"].append(flat(proj_state_y))
    chunks["label_x"].append(flat(proj_label_x)); chunks["label_y"].append(flat(proj_label_y))
    count = (nx * q) ** 2
    chunks["time_index"].append(np.repeat(np.arange(time_count), count)); chunks["kind"].append(np.full(time_count * count, 4))
    result = {k: np.concatenate(v) for k, v in chunks.items()}
    for key in ("state", "state_x", "state_y", "label_x", "label_y"):
        result[key] = result[key].astype(np.float32)
    return result


class HyperbolicClosure2DN3(nn.Module):
    def __init__(self, mean: torch.Tensor, scale: torch.Tensor, basis: torch.Tensor, fixed_x: torch.Tensor, fixed_y: torch.Tensor, lower_count: int, config: Config):
        super().__init__()
        completion_dimension = (mean.numel() - lower_count) * (mean.numel() - lower_count + 1) // 2

        def build_network(output_dimension: int) -> nn.Sequential:
            blocks: list[nn.Module] = []
            features = mean.numel() - 1 if self.input_features == "invariant" else mean.numel()
            for _ in range(config.layers):
                blocks.extend((nn.Linear(features, config.width), nn.SiLU()))
                features = config.width
            blocks.append(nn.Linear(features, output_dimension))
            return nn.Sequential(*blocks)

        self.input_features = getattr(config, "input_features", "raw")
        self.separate_direction_heads = config.separate_direction_heads
        if self.separate_direction_heads:
            # The symmetrizer is shared, while each transport direction receives
            # its own nonlinear representation for the unconstrained completion.
            self.symmetrizer_network = build_network(basis.shape[1] + 1)
            self.completion_x_network = build_network(completion_dimension)
            self.completion_y_network = build_network(completion_dimension)
        else:
            self.network = build_network(basis.shape[1] + 1 + 2 * completion_dimension)
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.register_buffer("basis", basis)
        self.register_buffer("fixed_x", fixed_x)
        self.register_buffer("fixed_y", fixed_y)
        self.lower_count = lower_count
        self.rho_bound = config.rho_bound
        self.completion_dimension = completion_dimension
        self.target_kind = getattr(config, "target_kind", "transport")
        self.hard_speed_cap = float(getattr(config, "hard_speed_cap", 0.0))
        self.hard_speed_cap_margin = float(getattr(config, "hard_speed_cap_margin", 1.02))
        highest_count = mean.numel() - lower_count
        known_x = torch.zeros((highest_count, mean.numel()), dtype=mean.dtype, device=mean.device)
        known_y = torch.zeros_like(known_x)
        indices = moment_indices(highest_count - 1)
        lookup = {index: j for j, index in enumerate(indices)}
        for row, (px, py) in enumerate(indices[-highest_count:]):
            if px:
                known_x[row, lookup[(px - 1, py)]] = math.sqrt(px / 2)
            if py:
                known_y[row, lookup[(px, py - 1)]] = math.sqrt(py / 2)
        factors = torch.tensor([[math.sqrt((a + 1) / 2), math.sqrt((b + 1) / 2)] for a, b in indices[-highest_count:]], dtype=mean.dtype, device=mean.device)
        # Derived constants are not checkpoint parameters; old state dicts still load.
        self.register_buffer("gradient_known_x", known_x, persistent=False)
        self.register_buffer("gradient_known_y", known_y, persistent=False)
        self.register_buffer("gradient_factors", factors, persistent=False)

    def features(self, state: torch.Tensor) -> torch.Tensor:
        if self.input_features == "invariant":
            v = state[:, 1:]
            return v / torch.sqrt(v.square().sum(dim=-1, keepdim=True) + 1.0e-12)
        return (state - self.mean) / self.scale

    def _symmetric_completions(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        normalized_state = self.features(state)
        free_dimension = self.basis.shape[1]
        if self.separate_direction_heads:
            symmetrizer_raw = self.symmetrizer_network(normalized_state)
            completion_x_raw = self.completion_x_network(normalized_state)
            completion_y_raw = self.completion_y_network(normalized_state)
        else:
            raw = self.network(normalized_state)
            symmetrizer_raw = raw[:, :free_dimension + 1]
            start = free_dimension + 1
            completion_x_raw = raw[:, start:start + self.completion_dimension]
            completion_y_raw = raw[:, start + self.completion_dimension:start + 2 * self.completion_dimension]
        free = svec_to_matrix(symmetrizer_raw[:, :free_dimension] @ self.basis.T)
        perturbation = free / (1.0 + torch.linalg.matrix_norm(free, ord="fro").reshape(-1, 1, 1))
        tau = torch.nn.functional.softplus(symmetrizer_raw[:, free_dimension]) + 1.0e-4
        size = state.shape[1]
        identity = torch.eye(size, dtype=state.dtype, device=state.device).expand_as(free)
        inverse_symmetrizer = tau[:, None, None] * (identity + self.rho_bound * perturbation)
        completion_x = svec_to_matrix(completion_x_raw)
        completion_y = svec_to_matrix(completion_y_raw)
        if self.hard_speed_cap > 0.0:
            return inverse_symmetrizer, self._speed_capped_completion(inverse_symmetrizer, self.fixed_x, completion_x), self._speed_capped_completion(inverse_symmetrizer, self.fixed_y, completion_y)
        return inverse_symmetrizer, self._symmetric_completion(inverse_symmetrizer, self.fixed_x, completion_x), self._symmetric_completion(inverse_symmetrizer, self.fixed_y, completion_y)

    def symmetric_completion_direction(self, state: torch.Tensor, direction: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(W, S_direction) without evaluating the other direction; same values as _symmetric_completions."""
        if not self.separate_direction_heads:
            inverse_symmetrizer, symmetric_x, symmetric_y = self._symmetric_completions(state)
            return inverse_symmetrizer, symmetric_x if direction == 0 else symmetric_y
        normalized_state = self.features(state)
        free_dimension = self.basis.shape[1]
        symmetrizer_raw = self.symmetrizer_network(normalized_state)
        completion_raw = (self.completion_x_network if direction == 0 else self.completion_y_network)(normalized_state)
        free = svec_to_matrix(symmetrizer_raw[:, :free_dimension] @ self.basis.T)
        perturbation = free / (1.0 + torch.linalg.matrix_norm(free, ord="fro").reshape(-1, 1, 1))
        tau = torch.nn.functional.softplus(symmetrizer_raw[:, free_dimension]) + 1.0e-4
        identity = torch.eye(state.shape[1], dtype=state.dtype, device=state.device).expand_as(free)
        inverse_symmetrizer = tau[:, None, None] * (identity + self.rho_bound * perturbation)
        completion = svec_to_matrix(completion_raw)
        fixed = self.fixed_x if direction == 0 else self.fixed_y
        if self.hard_speed_cap > 0.0:
            return inverse_symmetrizer, self._speed_capped_completion(inverse_symmetrizer, fixed, completion)
        return inverse_symmetrizer, self._symmetric_completion(inverse_symmetrizer, fixed, completion)

    def _speed_capped_completion(self, inverse_symmetrizer: torch.Tensor, fixed: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        """Symmetric S with spectrum of T = L^{-1} S L^{-T} (= spectrum of A) inside [-c, c].

        The known rows fix T11 and T12. Writing T22 = mid + G K G^T with ||K||_2 < 1 and
        G G^T = c (I - T21 (c^2 - T11^2)^{-1} T12) makes both Schur complements of
        c I -/+ T positive semidefinite, so |lambda(A)| <= c for every network output.
        A bounded completion exists iff c > ||[T11 T12]||_2 (Parrott), hence the margin.
        """
        low = self.lower_count
        size = inverse_symmetrizer.shape[-1]
        factor = torch.linalg.cholesky(inverse_symmetrizer)
        identity = torch.eye(size, dtype=factor.dtype, device=factor.device).expand_as(factor)
        inverse_factor = torch.linalg.solve_triangular(factor, identity, upper=False)
        known = torch.einsum("ij,bjk->bik", fixed, inverse_symmetrizer)
        top = inverse_factor[:, :low, :low] @ known @ inverse_factor.transpose(-1, -2)
        t11 = 0.5 * (top[..., :low] + top[..., :low].transpose(-1, -2))
        t12 = top[..., low:]
        with torch.no_grad():
            # Largest singular value via the 6x6 Gram matrix (same value as matrix_norm(ord=2), ~7x faster on GPU).
            known_norm = torch.linalg.eigvalsh(top @ top.transpose(-1, -2))[..., -1].clamp_min(0.0).sqrt()
            cap = torch.clamp(self.hard_speed_cap_margin * known_norm, min=self.hard_speed_cap)
        cap = cap[:, None, None]
        eye_low = torch.eye(low, dtype=factor.dtype, device=factor.device)
        eye_high = torch.eye(size - low, dtype=factor.dtype, device=factor.device)
        resolvent = torch.linalg.solve(cap.square() * eye_low - t11 @ t11, t12)
        middle = -t12.transpose(-1, -2) @ t11 @ resolvent
        middle = 0.5 * (middle + middle.transpose(-1, -2))
        half_width = cap * (eye_high - t12.transpose(-1, -2) @ resolvent)
        half_width = 0.5 * (half_width + half_width.transpose(-1, -2))
        width_factor = torch.linalg.cholesky(half_width)
        contraction = raw / (1.0 + torch.linalg.matrix_norm(raw, ord="fro").reshape(-1, 1, 1))
        t22 = middle + width_factor @ contraction @ width_factor.transpose(-1, -2)
        transformed = torch.cat((top, torch.cat((t12.transpose(-1, -2), t22), dim=-1)), dim=-2)
        symmetric = factor @ transformed @ factor.transpose(-1, -2)
        symmetric = 0.5 * (symmetric + symmetric.transpose(-1, -2))
        # Keep the analytically known rows exact (removes L T L^T roundoff).
        symmetric[:, :low, :] = known
        symmetric[:, low:, :low] = known[:, :, low:].transpose(1, 2)
        return symmetric

    def _symmetric_completion(self, inverse_symmetrizer: torch.Tensor, fixed: torch.Tensor, completion: torch.Tensor) -> torch.Tensor:
        known = torch.einsum("ij,bjk->bik", fixed, inverse_symmetrizer)
        size = inverse_symmetrizer.shape[-1]
        symmetric = inverse_symmetrizer.new_zeros((len(inverse_symmetrizer), size, size))
        symmetric[:, :self.lower_count, :] = known
        symmetric[:, self.lower_count:, :self.lower_count] = known[:, :, self.lower_count:].transpose(1, 2)
        symmetric[:, self.lower_count:, self.lower_count:] = completion
        return symmetric

    def jacobians(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inverse_symmetrizer, symmetric_x, symmetric_y = self._symmetric_completions(state)
        return (
            torch.linalg.solve(inverse_symmetrizer, symmetric_x.transpose(1, 2)).transpose(1, 2),
            torch.linalg.solve(inverse_symmetrizer, symmetric_y.transpose(1, 2)).transpose(1, 2),
        )

    def directional_eigenvalues(self, state: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
        """Real spectra of A_n from its symmetric similarity transform."""
        inverse_symmetrizer, symmetric_x, symmetric_y = self._symmetric_completions(state)
        cholesky = torch.linalg.cholesky(inverse_symmetrizer)
        identity = torch.eye(state.shape[1], dtype=state.dtype, device=state.device).expand(len(state), -1, -1)
        inverse_factor = torch.linalg.solve_triangular(cholesky, identity, upper=False)
        symmetric_directional = (
            directions[:, 0][None, :, None, None] * symmetric_x[:, None]
            + directions[:, 1][None, :, None, None] * symmetric_y[:, None]
        )
        transformed = inverse_factor[:, None] @ symmetric_directional @ inverse_factor[:, None].transpose(-1, -2)
        return torch.linalg.eigvalsh(transformed)

    def predict(self, state: torch.Tensor, state_x: torch.Tensor, state_y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        jacobian_x, jacobian_y = self.jacobians(state)
        return torch.einsum("bij,bj->bi", jacobian_x, state_x)[:, self.lower_count:], torch.einsum("bij,bj->bi", jacobian_y, state_y)[:, self.lower_count:]

    def predict_unresolved_gradients(self, state: torch.Tensor, state_x: torch.Tensor, state_y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ax, ay = self.jacobians(state)
        rows_x = (ax[:, self.lower_count:] - self.gradient_known_x) / self.gradient_factors[:, 0, None]
        rows_y = (ay[:, self.lower_count:] - self.gradient_known_y) / self.gradient_factors[:, 1, None]
        return torch.einsum("bij,bj->bi", rows_x, state_x), torch.einsum("bij,bj->bi", rows_y, state_y)

    def predict_targets(self, state: torch.Tensor, state_x: torch.Tensor, state_y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.target_kind == "unresolved_gradient":
            return self.predict_unresolved_gradients(state, state_x, state_y)
        return self.predict(state, state_x, state_y)


def save_scatter(model: HyperbolicClosure2DN3, train: tuple[torch.Tensor, ...], test: tuple[torch.Tensor, ...], path: Path, device: torch.device) -> None:
    model.eval()
    generator = torch.Generator().manual_seed(20260906)
    entries = []
    with torch.no_grad():
        for split, tensors, color, size in (("train", train, "#0000ff", 10), ("test", test, "#ff0000", 15)):
            if len(tensors[0]) == 0:
                continue
            selection = torch.randperm(len(tensors[0]), generator=generator)[:min(20000, len(tensors[0]))]
            prediction_x, prediction_y = model.predict_targets(tensors[0][selection].to(device), tensors[1][selection].to(device), tensors[2][selection].to(device))
            actual = torch.cat((tensors[3][selection], tensors[4][selection]), dim=1).numpy()
            predicted = torch.cat((prediction_x.cpu(), prediction_y.cpu()), dim=1).numpy()
            entries.append((split, actual, predicted, color, size))
    count = model.mean.numel() - model.lower_count
    components = moment_indices(count - 1)[-count:]
    with plt.rc_context({"font.family": "serif", "font.size": 9, "axes.labelsize": 10, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True}):
        figure, axes = plt.subplots(2, count, figsize=(3 * count, 6), layout="constrained", squeeze=False)
        for direction, name in enumerate(("x", "y")):
            for component, (a, b) in enumerate(components):
                axis = axes[direction, component]
                index = direction * count + component
                lower = min(min(actual[:, index].min(), predicted[:, index].min()) for _, actual, predicted, _, _ in entries)
                upper = max(max(actual[:, index].max(), predicted[:, index].max()) for _, actual, predicted, _, _ in entries)
                margin = 0.03 * max(upper - lower, 1e-6)
                for split, actual, predicted, color, size in entries:
                    axis.scatter(actual[:, index], predicted[:, index], s=size, alpha=0.38 if split == "train" else 0.58, color=color, edgecolors="none", rasterized=True, label=split)
                axis.plot([lower - margin, upper + margin], [lower - margin, upper + margin], "--", color="black", lw=0.8)
                axis.set(xlim=(lower - margin, upper + margin), ylim=(lower - margin, upper + margin), aspect="equal", xlabel="DVM actual", ylabel="HN predicted")
                if model.target_kind == "unresolved_gradient":
                    axis.set_title(rf"$\partial_{name}m_{{{a + (direction == 0)}{b + (direction == 1)}}}$")
                else:
                    axis.set_title(rf"$m_{{{a}{b}}}$, {name} transport")
                if index == 0:
                    axis.legend(loc="upper left", frameon=False)
        figure.savefig(path, dpi=600, bbox_inches="tight")
        figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(figure)


def save_loss(history: list[tuple[int, float, float]], path: Path) -> None:
    values = np.asarray(history)
    with plt.rc_context({"font.family": "serif", "font.size": 9, "axes.labelsize": 10, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True}):
        figure, axis = plt.subplots(figsize=(3.6, 2.7))
        axis.semilogy(values[:, 0], values[:, 1], color="#0000ff", lw=1.0, label="train")
        axis.semilogy(values[:, 0], values[:, 2], color="#ff0000", lw=1.0, label="test")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Normalized MSE")
        axis.legend(frameon=False)
        figure.tight_layout(pad=0.35)
        figure.savefig(path, dpi=600, bbox_inches="tight")
        figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(figure)


def apply_speed_penalty(model: HyperbolicClosure2DN3, states: torch.Tensor, tube_partners: torch.Tensor | None, optimizer: torch.optim.Optimizer, config: Config, device: torch.device, generator: torch.Generator) -> tuple[float, float]:
    """Regularize DVM states and their realizability-aware local convex mixtures."""
    if config.speed_penalty_weight == 0.0 and config.tube_speed_penalty_weight == 0.0:
        return 0.0, 0.0
    sample_count = min(config.speed_samples, len(states))
    selection = torch.randperm(len(states), generator=generator)[:sample_count]
    diagonal_bound = math.sqrt(2.0) * config.axis_speed_bound
    directions = torch.tensor(
        ((1.0, 0.0), (0.0, 1.0), (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)), (-1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))),
        dtype=torch.float32,
        device=device,
    )
    bounds = torch.tensor((config.axis_speed_bound, config.axis_speed_bound, diagonal_bound, diagonal_bound), dtype=torch.float32, device=device)
    optimizer.zero_grad(set_to_none=True)
    raw_total, tube_total = 0.0, 0.0
    for start in range(0, sample_count, config.speed_batch_size):
        chosen = selection[start : start + config.speed_batch_size]
        raw_states = states[chosen].to(device, non_blocking=True)
        if config.speed_penalty_weight != 0.0:
            eigenvalues = model.directional_eigenvalues(raw_states, directions)
            excess = torch.relu(eigenvalues.abs() - bounds[None, :, None]) / bounds[None, :, None]
            penalty = excess.square().mean()
            (config.speed_penalty_weight * len(chosen) / sample_count * penalty).backward()
            raw_total += penalty.item() * len(chosen) / sample_count
        if config.tube_speed_penalty_weight != 0.0:
            assert tube_partners is not None
            mix = torch.rand((len(chosen), 1), generator=generator, dtype=raw_states.dtype).to(device)
            tube_states = (1.0 - config.tube_mix_max * mix) * raw_states + config.tube_mix_max * mix * tube_partners[chosen].to(device, non_blocking=True)
            eigenvalues = model.directional_eigenvalues(tube_states, directions)
            excess = torch.relu(eigenvalues.abs() - bounds[None, :, None]) / bounds[None, :, None]
            penalty = excess.square().mean()
            (config.tube_speed_penalty_weight * len(chosen) / sample_count * penalty).backward()
            tube_total += penalty.item() * len(chosen) / sample_count
    optimizer.step()
    return raw_total, tube_total


def local_tube_partners(states: np.ndarray, selected_indices: np.ndarray, train_indices: np.ndarray, time_count: int, nx: int, ny: int, rng: np.random.Generator) -> np.ndarray:
    """Choose a nearest periodic train neighbor from the same DVM snapshot."""
    position = {int(original): selected for selected, original in enumerate(selected_indices)}
    train_set = set(map(int, train_indices))
    offsets = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    cells = nx * ny
    partners = []
    for selected in train_indices:
        original = int(selected_indices[selected])
        time, cell = divmod(original, cells)
        x, y = divmod(cell, ny)
        candidates = []
        for offset in rng.permutation(len(offsets)):
            dx, dy = offsets[offset]
            neighbor = time * cells + ((x + dx) % nx) * ny + (y + dy) % ny
            candidate = position.get(neighbor)
            if candidate in train_set:
                candidates.append(candidate)
        if candidates:
            partners.append(candidates[0])
            continue
        same_time = [index for index in train_indices if int(selected_indices[index]) // cells == time and index != selected]
        partners.append(int(rng.choice(same_time)))
    return states[np.asarray(partners)]


def _grid_samples(config: Config, output_dir: Path):
    """Original DVM grid-point samples (behavior unchanged from the pre-augmentation script)."""
    snapshot_scale_x_np = snapshot_scale_y_np = None
    state_np, label_x_np, label_y_np = load_data(Path(config.data_path), config.target_kind)
    full_label_x_np, full_label_y_np = label_x_np, label_y_np
    rng = np.random.default_rng(config.seed)
    chosen = rng.permutation(len(state_np))[:min(config.max_samples, len(state_np))]
    state_np, label_x_np, label_y_np = state_np[chosen], label_x_np[chosen], label_y_np[chosen]
    fixed_x_np, fixed_y_np, _, lower_count = fixed_transport(3)
    state_x_np = np.empty_like(state_np)
    state_y_np = np.empty_like(state_np)
    # Resolved derivatives contract the learned rows; only U enters the networks.
    data = np.load(config.data_path)
    resolved_count = state_np.shape[1]
    all_values = data["moments"]
    all_indices = [tuple(pair) for pair in data["moment_indices"]]
    position = {index: number for number, index in enumerate(all_indices)}
    resolved_positions = [position[index] for index in moment_indices(3)]
    all_dx, all_dy = spectral_derivatives(all_values)
    derivative_x_np = np.moveaxis(all_dx[:, resolved_positions], 1, -1).reshape(-1, resolved_count).astype(np.float32)[chosen]
    derivative_y_np = np.moveaxis(all_dy[:, resolved_positions], 1, -1).reshape(-1, resolved_count).astype(np.float32)[chosen]
    state_x_np, state_y_np = derivative_x_np, derivative_y_np
    if config.time_snapshot_normalization:
        time_count, _, nx, ny = all_values.shape

        def snapshot_normalizers(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            rms = np.sqrt(np.mean(labels.reshape(time_count, nx, ny, 4).astype(np.float64) ** 2, axis=(1, 2)))
            global_rms = np.sqrt(np.mean(labels.astype(np.float64) ** 2, axis=0))
            floor = config.snapshot_scale_floor_fraction * global_rms
            scales = np.maximum(np.maximum(rms, floor[None, :]), 1e-12).astype(np.float32)
            per_sample = np.broadcast_to(scales[:, None, None, :], (time_count, nx, ny, 4)).reshape(-1, 4)
            return per_sample[chosen].copy(), rms.astype(np.float32), floor.astype(np.float32)

        snapshot_scale_x_np, snapshot_rms_x, snapshot_floor_x = snapshot_normalizers(full_label_x_np)
        snapshot_scale_y_np, snapshot_rms_y, snapshot_floor_y = snapshot_normalizers(full_label_y_np)
        np.savez_compressed(
            output_dir / "snapshot_target_scales.npz",
            time=data["time"], rms_x=snapshot_rms_x, rms_y=snapshot_rms_y,
            floor_x=snapshot_floor_x, floor_y=snapshot_floor_y,
        )
    return (state_np, state_x_np, state_y_np, label_x_np, label_y_np, chosen, all_values, data, fixed_x_np, fixed_y_np, lower_count, rng,
            snapshot_scale_x_np, snapshot_scale_y_np)


def manifest_samples(config: Config, output_dir: Path) -> dict:
    """DG-augmented samples of every train/val trajectory in the manifest.

    Loss scales follow Eq. (gradient_snapshot_scales) with S_t replaced by the samples of one
    (trajectory, snapshot) pair and the floor computed over that trajectory, both over the full
    augmented population before subsampling.
    """
    manifest = json.loads(Path(config.data_manifest).read_text())
    rng = np.random.default_rng(config.seed)
    keys = ("state", "state_x", "state_y", "label_x", "label_y", "scale_x", "scale_y")
    chunks: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    split, trajectory, records = [], [], []
    for number, entry in enumerate(t for t in manifest["trajectories"] if t["split"] in ("train", "val")):
        samples = dg_augmented_samples(Path(entry["path"]), config.target_kind, config.dg_augment_degree)
        time_index = samples["time_index"]
        time_count = int(time_index.max()) + 1
        scales = {}
        for direction in ("x", "y"):
            labels = samples[f"label_{direction}"].astype(np.float64)
            rms = np.stack([np.sqrt(np.mean(labels[time_index == t] ** 2, axis=0)) for t in range(time_count)])
            floor = config.snapshot_scale_floor_fraction * np.sqrt(np.mean(labels ** 2, axis=0))
            scales[direction] = np.maximum(np.maximum(rms, floor[None, :]), 1e-12).astype(np.float32)
        count = len(time_index)
        chosen = rng.permutation(count)
        if config.max_samples_per_trajectory > 0:
            chosen = chosen[:config.max_samples_per_trajectory]
        for key in keys[:5]:
            chunks[key].append(samples[key][chosen])
        chunks["scale_x"].append(scales["x"][time_index[chosen]])
        chunks["scale_y"].append(scales["y"][time_index[chosen]])
        split.append(np.full(len(chosen), entry["split"] == "train"))
        trajectory.append(np.full(len(chosen), number))
        records.append({"id": entry["id"], "family": entry["family"], "sigma": entry["sigma"], "split": entry["split"],
                        "population": int(count), "samples": int(len(chosen)),
                        "rms_x": scales["x"].tolist(), "rms_y": scales["y"].tolist()})
        print(f"[manifest] {entry['id']} {entry['split']} sigma={entry['sigma']:.3f} population={count} kept={len(chosen)}", flush=True)
        del samples
    (output_dir / "manifest_samples.json").write_text(json.dumps(records, indent=1) + "\n")
    result = {k: np.concatenate(v) for k, v in chunks.items()}
    result["is_train"] = np.concatenate(split)
    result["trajectory"] = np.concatenate(trajectory)
    result["records"] = records
    return result


def evaluate_components(model: "HyperbolicClosure2DN3", tensors: tuple[torch.Tensor, ...], device: torch.device, batch_size: int) -> torch.Tensor:
    """Per-component normalized MSE [2, 4], evaluated in chunks."""
    total = torch.zeros((2, 4), device=device, dtype=torch.float64)
    with torch.no_grad():
        for start in range(0, len(tensors[0]), batch_size):
            batch = [value[start:start + batch_size].to(device, non_blocking=True) for value in tensors]
            prediction_x, prediction_y = model.predict_targets(*batch[:3])
            total[0] += ((prediction_x - batch[3]) / batch[5]).square().sum(dim=0).double()
            total[1] += ((prediction_y - batch[4]) / batch[6]).square().sum(dim=0).double()
    return (total / max(len(tensors[0]), 1)).float()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path")
    parser.add_argument("--output-dir")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--train-fraction", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--speed-penalty-weight", type=float)
    parser.add_argument("--speed-samples", type=int)
    parser.add_argument("--axis-speed-bound", type=float)
    parser.add_argument("--tube-speed-penalty-weight", type=float)
    parser.add_argument("--tube-mix-max", type=float)
    parser.add_argument("--separate-direction-heads", action="store_true")
    parser.add_argument("--time-snapshot-normalization", action="store_true")
    parser.add_argument("--snapshot-scale-floor-fraction", type=float)
    parser.add_argument("--adaptive-component-weights", action="store_true")
    parser.add_argument("--component-weight-momentum", type=float)
    parser.add_argument("--component-weight-power", type=float)
    parser.add_argument("--component-weight-min", type=float)
    parser.add_argument("--component-weight-max", type=float)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--target-kind", choices=("transport", "unresolved_gradient"), default="unresolved_gradient")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--hard-speed-cap", type=float)
    parser.add_argument("--hard-speed-cap-margin", type=float)
    parser.add_argument("--dg-augment", action="store_true")
    parser.add_argument("--input-features", choices=("raw", "invariant"))
    parser.add_argument("--lr-step-epochs", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--lr-decay", type=float)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--data-manifest")
    parser.add_argument("--max-samples-per-trajectory", type=int)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--plot-every", type=int)
    parser.add_argument("--split-mode", choices=("trajectory", "sample"))
    args = parser.parse_args()
    config = Config()
    config.dg_augment = args.dg_augment
    for name in ("data_path", "output_dir", "epochs", "max_samples", "train_fraction", "batch_size", "learning_rate", "speed_penalty_weight", "speed_samples", "axis_speed_bound", "tube_speed_penalty_weight", "tube_mix_max", "snapshot_scale_floor_fraction", "component_weight_momentum", "component_weight_power", "component_weight_min", "component_weight_max", "hard_speed_cap", "hard_speed_cap_margin", "input_features", "lr_step_epochs", "checkpoint_every", "width", "layers", "lr_decay", "data_manifest", "max_samples_per_trajectory", "eval_batch_size", "plot_every", "split_mode"):
        value = getattr(args, name)
        if value is not None:
            setattr(config, name, value)
    config.separate_direction_heads = args.separate_direction_heads
    config.time_snapshot_normalization = args.time_snapshot_normalization
    config.adaptive_component_weights = args.adaptive_component_weights
    config.target_kind = args.target_kind
    if args.output_dir is None and config.target_kind == "unresolved_gradient":
        config.output_dir = "runs/linear_bte_hnc_2d_n3_unresolved_gradients"
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_dir = Path(config.output_dir)
    figure_dir, checkpoint_dir = output_dir / "figures", output_dir / "checkpoints"
    figure_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    manifest_mode = bool(config.data_manifest)
    if manifest_mode:
        if not (config.dg_augment and config.time_snapshot_normalization and config.target_kind == "unresolved_gradient"):
            raise ValueError("--data-manifest requires --dg-augment --time-snapshot-normalization --target-kind unresolved_gradient")
        if config.tube_speed_penalty_weight != 0.0:
            raise ValueError("tube partners are not available with --data-manifest")
        samples = manifest_samples(config, output_dir)
        state_np, state_x_np, state_y_np = samples["state"], samples["state_x"], samples["state_y"]
        label_x_np, label_y_np = samples["label_x"], samples["label_y"]
        snapshot_scale_x_np, snapshot_scale_y_np = samples["scale_x"], samples["scale_y"]
        sample_trajectory = samples["trajectory"]
        trajectory_records = samples["records"]
        fixed_x_np, fixed_y_np, _, lower_count = fixed_transport(3)
        rng = np.random.default_rng(config.seed)
        if config.split_mode == "sample":
            permutation = rng.permutation(len(state_np))
            split = int(config.train_fraction * len(permutation))
            train_index, test_index = np.sort(permutation[:split]), np.sort(permutation[split:])
        else:
            train_index = np.flatnonzero(samples["is_train"])
            test_index = np.flatnonzero(~samples["is_train"])
        del samples
    elif config.dg_augment:
        if config.tube_speed_penalty_weight != 0.0:
            raise ValueError("tube partners assume grid samples; disable them with --dg-augment")
        samples = dg_augmented_samples(Path(config.data_path), config.target_kind, config.dg_augment_degree)
        rng = np.random.default_rng(config.seed)
        chosen = rng.permutation(len(samples["state"]))[:min(config.max_samples, len(samples["state"]))]
        state_np, state_x_np, state_y_np = samples["state"][chosen], samples["state_x"][chosen], samples["state_y"][chosen]
        label_x_np, label_y_np = samples["label_x"][chosen], samples["label_y"][chosen]
        data = np.load(config.data_path)
        all_values = data["moments"]
        fixed_x_np, fixed_y_np, _, lower_count = fixed_transport(3)
        kinds, counts = np.unique(samples["kind"][chosen], return_counts=True)
        print("dg-augment sample kinds (0 grid,1 vol,2 xface,3 yface,4 projected):", dict(zip(kinds.tolist(), counts.tolist())), flush=True)
        if config.time_snapshot_normalization:
            time_index = samples["time_index"]
            time_count = int(time_index.max()) + 1

            def snapshot_normalizers(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                rms = np.stack([np.sqrt(np.mean(labels[time_index == t].astype(np.float64) ** 2, axis=0)) for t in range(time_count)])
                floor = config.snapshot_scale_floor_fraction * np.sqrt(np.mean(labels.astype(np.float64) ** 2, axis=0))
                scales = np.maximum(np.maximum(rms, floor[None, :]), 1e-12).astype(np.float32)
                return scales[time_index[chosen]].copy(), rms.astype(np.float32), floor.astype(np.float32)

            snapshot_scale_x_np, snapshot_rms_x, snapshot_floor_x = snapshot_normalizers(samples["label_x"])
            snapshot_scale_y_np, snapshot_rms_y, snapshot_floor_y = snapshot_normalizers(samples["label_y"])
            np.savez_compressed(output_dir / "snapshot_target_scales.npz", time=data["time"], rms_x=snapshot_rms_x, rms_y=snapshot_rms_y, floor_x=snapshot_floor_x, floor_y=snapshot_floor_y)
    else:
        (state_np, state_x_np, state_y_np, label_x_np, label_y_np, chosen, all_values, data, fixed_x_np, fixed_y_np, lower_count, rng,
         snapshot_scale_x_np, snapshot_scale_y_np) = _grid_samples(config, output_dir)
    if not manifest_mode:
        permutation = rng.permutation(len(state_np))
        if not 0.0 < config.train_fraction <= 1.0:
            raise ValueError("train_fraction must lie in (0, 1]")
        split = int(config.train_fraction * len(permutation))
        train_index, test_index = permutation[:split], permutation[split:]
        time_count, _, nx, ny = all_values.shape
    tube_partner_np = None
    if config.tube_speed_penalty_weight != 0.0:
        tube_partner_np = local_tube_partners(state_np, chosen, train_index, time_count, nx, ny, np.random.default_rng(config.seed + 2))
    tensor_values = [state_np, state_x_np, state_y_np, label_x_np, label_y_np]
    if config.time_snapshot_normalization:
        tensor_values.extend((snapshot_scale_x_np, snapshot_scale_y_np))
    tensors = tuple(torch.from_numpy(value) for value in tensor_values)
    train = tuple(value[train_index] for value in tensors)
    test = tuple(value[test_index] for value in tensors)
    mean, scale = train[0].mean(0).to(device), train[0].std(0).clamp_min(1.0e-6).to(device)
    label_scale_x = train[3].std(0).clamp_min(1.0e-6).to(device)
    label_scale_y = train[4].std(0).clamp_min(1.0e-6).to(device)
    basis = torch.tensor(compatibility_basis(fixed_x_np, fixed_y_np), dtype=torch.float32, device=device)
    model = HyperbolicClosure2DN3(mean, scale, basis, torch.tensor(fixed_x_np, dtype=torch.float32, device=device), torch.tensor(fixed_y_np, dtype=torch.float32, device=device), lower_count, config).to(device)
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: config.lr_decay ** (epoch // config.lr_step_epochs))
    if manifest_mode:
        # Whole training set resident on the device; per-epoch random permutation into batches.
        train_device = tuple(value.to(device) for value in train)
        batch_generator = torch.Generator(device=device).manual_seed(config.seed)
        test_family = {}
        test_trajectory = torch.from_numpy(sample_trajectory[test_index])
        for number, record in enumerate(trajectory_records):
            if config.split_mode == "sample" or record["split"] == "val":
                test_family.setdefault(record["family"], []).append(number)

        def loader_epoch():
            order = torch.randperm(len(train_device[0]), device=device, generator=batch_generator)
            for start in range(0, len(order), config.batch_size):
                chosen = order[start:start + config.batch_size]
                yield tuple(value[chosen] for value in train_device)
    else:
        loader = DataLoader(TensorDataset(*train), batch_size=config.batch_size, shuffle=True, pin_memory=device.type == "cuda")

        def loader_epoch():
            return iter(loader)
    import time as _time
    epoch_clock = _time.time()
    (output_dir / "config.json").write_text(json.dumps(asdict(config) | {"device": str(device), "samples": int(len(state_np)), "train_samples": int(len(train_index)), "test_samples": int(len(test_index)), "compatibility_dimension": int(basis.shape[1])}, indent=2) + "\n")
    history: list[tuple[int, float, float]] = []
    with (output_dir / "history.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        closure_components = moment_indices(3)[-4:]
        def target_column(direction, px, py):
            if config.target_kind == "unresolved_gradient":
                return f"d{direction}_m{px + (direction == 'x')}{py + (direction == 'y')}"
            return f"{direction}_m{px}{py}"
        component_columns = [f"{split}_{target_column(direction, px, py)}" for split in ("train", "test") for direction in ("x", "y") for px, py in closure_components]
        weight_columns = [f"weight_{target_column(direction, px, py)}" for direction in ("x", "y") for px, py in closure_components]
        writer.writerow(["epoch", "train_normalized_mse", "raw_speed_penalty", "tube_speed_penalty", "test_normalized_mse", *component_columns, *weight_columns])
        speed_generator = torch.Generator().manual_seed(config.seed + 1)
        component_weights = torch.ones((2, 4), device=device)
        component_loss_ema: torch.Tensor | None = None
        for epoch in range(1, config.epochs + 1):
            model.train()
            component_total = torch.zeros((2, 4), device=device)
            observed = 0
            weights_used = component_weights.detach().clone()
            for batch in loader_epoch():
                prediction_x, prediction_y = model.predict_targets(*(value.to(device, non_blocking=True) for value in batch[:3]))
                normalizer_x = batch[5].to(device, non_blocking=True) if config.time_snapshot_normalization else label_scale_x
                normalizer_y = batch[6].to(device, non_blocking=True) if config.time_snapshot_normalization else label_scale_y
                loss_x = ((prediction_x - batch[3].to(device, non_blocking=True)) / normalizer_x).square().mean(dim=0)
                loss_y = ((prediction_y - batch[4].to(device, non_blocking=True)) / normalizer_y).square().mean(dim=0)
                loss = (component_weights[0] * loss_x).sum() + (component_weights[1] * loss_y).sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                component_total[0] += loss_x.detach() * len(batch[0])
                component_total[1] += loss_y.detach() * len(batch[0])
                observed += len(batch[0])
            tube_partners = torch.from_numpy(tube_partner_np) if tube_partner_np is not None else None
            raw_speed_penalty, tube_speed_penalty = apply_speed_penalty(model, train[0], tube_partners, optimizer, config, device, speed_generator)
            model.eval()
            if manifest_mode and len(test[0]) > 0:
                test_components = evaluate_components(model, test, device, config.eval_batch_size)
                validation = test_components.sum().item()
                if epoch % config.plot_every == 0 or epoch == 1:
                    parts = []
                    for family, numbers in test_family.items():
                        mask = torch.isin(test_trajectory, torch.tensor(numbers))
                        parts.append(f"{family}={evaluate_components(model, tuple(v[mask] for v in test), device, config.eval_batch_size).sum().item():.4e}")
                    print(f"epoch={epoch:04d} val_by_family " + " ".join(parts), flush=True)
            elif len(test[0]) > 0:
                with torch.no_grad():
                    prediction_x, prediction_y = model.predict_targets(*(value.to(device) for value in test[:3]))
                    normalizer_x = test[5].to(device) if config.time_snapshot_normalization else label_scale_x
                    normalizer_y = test[6].to(device) if config.time_snapshot_normalization else label_scale_y
                    test_components = torch.stack((
                        ((prediction_x - test[3].to(device)) / normalizer_x).square().mean(dim=0),
                        ((prediction_y - test[4].to(device)) / normalizer_y).square().mean(dim=0),
                    ))
                    validation = test_components.sum().item()
            else:
                test_components = torch.full((2, 4), float("nan"), device=device)
                validation = float("nan")
            train_components = (component_total / observed).cpu().numpy()
            test_components_np = test_components.cpu().numpy()
            train_loss = float(train_components.sum())
            if config.adaptive_component_weights:
                current_components = torch.from_numpy(train_components).to(device)
                if component_loss_ema is None:
                    component_loss_ema = current_components
                else:
                    component_loss_ema = config.component_weight_momentum * component_loss_ema + (1.0 - config.component_weight_momentum) * current_components
                relative_difficulty = (component_loss_ema / component_loss_ema.mean()).pow(config.component_weight_power)
                component_weights = relative_difficulty.clamp(config.component_weight_min, config.component_weight_max)
                component_weights = component_weights * (component_weights.numel() / component_weights.sum())
            history.append((epoch, train_loss, validation))
            writer.writerow([epoch, train_loss, raw_speed_penalty, tube_speed_penalty, validation, *train_components.reshape(-1), *test_components_np.reshape(-1), *weights_used.cpu().numpy().reshape(-1)])
            handle.flush()
            print(f"epoch={epoch:04d} train={train_loss:.4e} raw_speed={raw_speed_penalty:.4e} tube_speed={tube_speed_penalty:.4e} test={validation:.4e} lr={scheduler.get_last_lr()[0]:.2e} elapsed={_time.time() - epoch_clock:.0f}s", flush=True)
            if epoch % config.plot_every == 0:
                save_scatter(model, train, test, figure_dir / f"actual_vs_predicted_epoch{epoch:04d}.png", device)
                save_loss(history, figure_dir / "loss.png")
            if epoch % config.checkpoint_every == 0:
                torch.save({"epoch": epoch, "model_state": model.state_dict(), "config": asdict(config)}, checkpoint_dir / f"hnc_2d_n3_epoch{epoch:04d}.pt")
            scheduler.step()
    torch.save({"epoch": config.epochs, "model_state": model.state_dict(), "config": asdict(config)}, checkpoint_dir / "hnc_2d_n3_final.pt")
    save_scatter(model, train, test, figure_dir / "actual_vs_predicted_final.png", device)
    save_loss(history, figure_dir / "loss.png")


if __name__ == "__main__":
    main()
