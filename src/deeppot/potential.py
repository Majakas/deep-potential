#!/usr/bin/env python

from __future__ import print_function, division

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray
from jax.tree_util import tree_map_with_path, GetAttrKey
import equinox as eqx
import e3nn_jax as e3nn
from e3nn_jax import Irreps
import optax
from functools import partial

import numpy as np
import matplotlib.pyplot as plt

import json
import time
from pathlib import Path
from datetime import datetime
from tqdm import trange
from typing import Dict, Any, Optional, Tuple, List

# Custom libraries
from deeppot import utils


def calc_phi_derivatives(phi_func: callable, q: Array) -> Tuple[Array, Array]:
    """Calculates higher order derivatives of the potential at q."""
    dphi_dq = jax.grad(phi_func)(q)

    # Laplacian of phi
    hessian_phi = jax.hessian(phi_func)(q)
    d2phi_dq2 = jnp.trace(hessian_phi)

    return dphi_dq, d2phi_dq2


class ResBlock(eqx.Module):
    """A standard residual block with layer normalization and two linear layers."""
    ln: eqx.nn.LayerNorm
    fn: eqx.Module

    def __init__(self, width_size: int, key: PRNGKeyArray):
        key1, key2 = jax.random.split(key)
        self.ln = eqx.nn.LayerNorm(width_size, use_weight=True, use_bias=True)
        self.fn = eqx.nn.Sequential([
            eqx.nn.Linear(width_size, width_size, key=key1),
            eqx.nn.Lambda(jax.nn.silu),
            eqx.nn.Linear(width_size, width_size, key=key2),
        ])

    def __call__(self, x: Array) -> Array:
        h = self.ln(x)
        return x + self.fn(h)


class ResMLP(eqx.Module):
    """A ResNet-style MLP with an initial layer, residual blocks, and a final layer."""
    initial_layer: eqx.nn.Linear
    blocks: list[ResBlock]
    final_layer: eqx.nn.Linear

    def __init__(
        self,
        in_size: int,
        out_size: int,
        width_size: int,
        depth: int, # Depth is the number of residual blocks
        key: PRNGKeyArray,
    ):
        init_key, final_key, *block_keys = jax.random.split(key, 2 + depth)

        self.initial_layer = eqx.nn.Linear(in_size, width_size, key=init_key)
        self.blocks = [ResBlock(width_size, key=k) for k in block_keys]
        self.final_layer = eqx.nn.Linear(
            width_size, out_size, key=final_key,
        )

    def __call__(self, x: Array) -> Array:
        # Initial projection and activation
        h = jax.nn.silu(self.initial_layer(x))

        # Pass through all residual blocks
        for block in self.blocks:
            h = block(h)

        # Final projection to output size
        return self.final_layer(h)


class SHPosResNet(eqx.Module):
    """ResMLP with e3nn-jax Spherical Harmonic embedding."""
    mlp: ResMLP
    sh_irreps: e3nn.Irreps = eqx.field(static=True)
    sh_max_l: int = eqx.field(static=True)
    pos_dim: int = eqx.field(static=True)
    pos_mean: Array
    pos_std: Array
    normalize_SH: bool = eqx.field(static=True)
    include_SH: bool = eqx.field(static=True)
    include_r2: bool = eqx.field(static=True)

    def __init__(
            self, key, input_dim, width_size, depth, sh_max_l=3,
            pos_mean=jnp.zeros(3), pos_std=jnp.ones(3),
            normalize_SH=False, include_SH=True, include_r2=False, logspacing_SH=False
    ):
        self.pos_dim = input_dim

        self.sh_max_l = sh_max_l
        if not logspacing_SH:
            self.sh_irreps = e3nn.Irreps.spherical_harmonics(lmax=sh_max_l) # This describes the shape of the sph features
        else:
            l_values, k = [], 1
            while k <= sh_max_l:
                l_values.append(k)
                k *= 2
            p = -1
            self.sh_irreps = Irreps([(1, (l_value, p**l_value)) for l_value in l_values])
        print(f'Size of SH features with lmax={sh_max_l}: {self.sh_irreps.dim}')

        self.pos_mean = jnp.asarray(pos_mean)
        self.pos_std = jnp.asarray(pos_std)
        self.normalize_SH = normalize_SH
        self.include_SH = include_SH
        self.include_r2 = include_r2

        in_size = input_dim
        if include_SH:
            in_size += self.sh_irreps.dim
        if include_r2:
            in_size += 1

        self.mlp = ResMLP(
            in_size=in_size,
            out_size=1,
            width_size=width_size,
            depth=depth,
            key=key
        )

    def __call__(self, pos: Array) -> Array:
        # e3nn.spherical_harmonics is robust and works directly on the position vector
        pos_emb = [pos]
        if self.include_SH:
            pos_lab_frame = pos * self.pos_std + self.pos_mean
            sh_features = e3nn.spherical_harmonics(
                self.sh_irreps, pos_lab_frame, normalize=self.normalize_SH, normalization='component'
            ).array
            pos_emb.append(sh_features)
        # supplement with original position, radius, radius squared
        if self.include_r2:
            pos_lab_frame = pos * self.pos_std + self.pos_mean
            radius2 = pos_lab_frame[..., 0]**2 + pos_lab_frame[..., 1]**2 + pos_lab_frame[..., 2]**2
            pos_emb.append(radius2[..., None])  # Add an extra dimension for concatenation
        pos_emb = jnp.concatenate(pos_emb, axis=-1)

        return self.mlp(pos_emb)


class RadialRBF(eqx.Module):
    """Radial basis expansion in r (log-spaced centers)."""
    centers: Array = eqx.field(static=True)
    gamma: float = eqx.field(static=True)

    def __init__(self, num_centers: int, r_min: float, r_max: float, gamma: float = 10.0):
        # centers spaced in log(r) to cover wide dynamic range
        self.centers = jnp.geomspace(r_min, r_max, num_centers)
        self.gamma = gamma

    def __call__(self, r: Array) -> Array:
        """
        r: shape (...,)
        returns (..., num_centers)
        """
        r = r[..., None]  # shape (..., 1)
        return jnp.exp(-self.gamma * (jnp.log(r + 1e-8) - jnp.log(self.centers))**2)


class SHRadialEmbeddingResMLP(eqx.Module):
    """Architecture 4: ResMLP with Spherical harmonics in l, b and gaussian radial basis in r."""
    sh_irreps: e3nn.Irreps = eqx.field(static=True)
    sh_max_l: int = eqx.field(static=True)
    rad_encoder: RadialRBF = eqx.field(static=True)
    mlp: ResMLP
    pos_dim: int = eqx.field(static=True)
    r_min: float = eqx.field(static=True)
    pos_mean: Array
    pos_std: Array

    def __init__(
            self, key, input_dim, width_size, depth,
            sh_max_l=5, num_radial=50, r_min=0.1, r_max=8.0, gamma=10.0,
            pos_mean=jnp.zeros(3), pos_std=jnp.ones(3)
    ):
        self.pos_dim = input_dim

        self.pos_mean = jnp.asarray(pos_mean)
        self.pos_std = jnp.asarray(pos_std)

        self.sh_max_l = sh_max_l
        if sh_max_l > 0:
            self.sh_irreps = e3nn.Irreps.spherical_harmonics(lmax=sh_max_l) # This describes the shape of the sph features
        else:
            self.sh_irreps = None

        if num_radial > 0:
            self.rad_encoder = RadialRBF(num_radial, r_min, r_max, gamma)
        else:
            self.rad_encoder = None
        self.r_min = r_min

        in_size = input_dim + num_radial
        if self.sh_irreps is not None:
            in_size += self.sh_irreps.dim

        self.mlp = ResMLP(
            in_size=in_size,
            out_size=1,
            width_size=width_size,
            depth=depth,
            key=key
        )

    def __call__(self, pos: Array) -> Array:
        pos_emb = [pos]

        if self.sh_irreps is not None:
            pos_lab_frame = pos * self.pos_std + self.pos_mean
            sh_features = e3nn.spherical_harmonics(
                self.sh_irreps, pos_lab_frame, normalize=True, normalization='component'
            ).array
            pos_emb.append(sh_features)

        if self.rad_encoder is not None:
            pos_lab_frame = pos * self.pos_std + self.pos_mean
            r_lab_frame = jnp.linalg.norm(pos_lab_frame)
            rad_features = self.rad_encoder(r_lab_frame)
            pos_emb.append(rad_features)

        pos_emb = jnp.concatenate(pos_emb, axis=-1)

        return self.mlp(pos_emb)


class Integrated3DFourierFeatures(eqx.Module):
    """
    A basis of integrated Fourier features for 3D inputs. Each Fourier feature
    is integrated along the line of sight from 0 to the input position. This is meant
    to imitate the line-of-sight effects from, for instance, integrated reddening.

    Fourier features transforms like
        \sin(\vec k \cdot \vec x + \phi_0) -->
        |\vec x|/\alpha * (\cos(\phi_0) - \cos(\alpha+\phi_0)), \alpha = \vec k \cdot \vec x

    The features are described using a wavevector. The num_components wavevectors
    are uniformly spaced between k_min and k_max in log space and are isotropically
    distributed on the unit sphere. include_zero_freq adds a |vec k| = 0 component
    which is just |r|^2.
    """
    num_components: int
    k_min: float
    k_max: float
    include_zero_freq: bool
    k_basis: Array
    phases: Array
    in_dim: int
    out_dim: int

    def __init__(
        self,
        key,
        num_components: int,
        k_min: float,
        k_max: float,
        include_zero_freq: bool = True,
    ):
        self.num_components = num_components
        self.k_min = k_min
        self.k_max = k_max
        self.include_zero_freq = include_zero_freq
        self.in_dim = 3
        self.out_dim = num_components
        if include_zero_freq:
            self.out_dim += 1

        # Generate isotropic wavevectors
        k_amp = jnp.geomspace(k_min, k_max, num_components)

        # Generate unit vectors isotropically on the sphere
        def sample_unit_sphere(key, num_samples):
            u_key, v_key = jax.random.split(key)

            phi = jax.random.uniform(u_key, shape=(num_samples,), minval=0.0, maxval=2*jnp.pi)
            costheta = jax.random.uniform(v_key, shape=(num_samples,), minval=-1.0, maxval=1.0)
            sintheta = jnp.sqrt(1.0 - costheta**2)

            x = sintheta * jnp.cos(phi)
            y = sintheta * jnp.sin(phi)
            z = costheta

            return jnp.stack([x, y, z], axis=-1)

        key, subkey = jax.random.split(key)
        self.k_basis = sample_unit_sphere(key, num_components) * k_amp[:, None] # (num_components, 3)
        self.phases = jax.random.uniform(subkey, shape=(num_components,), minval=0.0, maxval=2*jnp.pi)

    def __call__(self, x: Array) -> Array:
        # Input shape is (3,), output dim is (out_dim,)
        x = jnp.asarray(x).flatten()
        if x.shape[-1] != self.in_dim:
            raise ValueError(f"Input's last dim ({x.shape[-1]}) must equal in_dim ({self.in_dim}).")

        alpha = jnp.sum(self.k_basis * x[None, :], axis=1) + 1e-6  # (num_components,)
        r = jnp.linalg.norm(x) # Scalar
        fourier_features = r / alpha * (jnp.cos(self.phases) - jnp.cos(alpha + self.phases))  # (num_components,)
        if self.include_zero_freq:
            r2_feature = jnp.array([r**2])
            fourier_features = jnp.concatenate([r2_feature, fourier_features], axis=0)  # (num_components + 1,)
        return fourier_features


class IntFourierResNet(eqx.Module):
    """ResMLP with integrated Fourier features."""
    mlp: ResMLP
    pos_dim: int
    pos_mean: Array
    pos_std: Array
    pos_encoder: Integrated3DFourierFeatures

    def __init__(
            self, key, input_dim, width_size, depth,
            pos_mean=jnp.zeros(3), pos_std=jnp.ones(3),
            k_min=1.0, k_max=10.0, num_components=10, include_zero_freq=False
    ):
        self.pos_dim = input_dim

        key, subkey = jax.random.split(key)
        self.pos_encoder = Integrated3DFourierFeatures(
            subkey, num_components, k_min, k_max, include_zero_freq
        )

        self.pos_mean = jnp.asarray(pos_mean)
        self.pos_std = jnp.asarray(pos_std)

        self.mlp = ResMLP(
            in_size=input_dim + self.pos_encoder.out_dim,
            out_size=1,
            width_size=width_size,
            depth=depth,
            key=key
        )

    def __call__(self, pos: Array) -> Array:
        pos_emb = [pos]
        pos_lab_frame = pos * self.pos_std + self.pos_mean
        integrated_emb = self.pos_encoder(pos_lab_frame)
        pos_emb.append(integrated_emb)
        pos_emb = jnp.concatenate(pos_emb, axis=-1)
        return self.mlp(pos_emb)


class IntFourierMLP(eqx.Module):
    """MLP with integrated Fourier features."""
    mlp: eqx.nn.MLP
    pos_dim: int
    pos_mean: Array
    pos_std: Array
    pos_encoder: Integrated3DFourierFeatures

    def __init__(
            self, key, input_dim, width_size, depth,
            pos_mean=jnp.zeros(3), pos_std=jnp.ones(3),
            k_min=1.0, k_max=10.0, num_components=10, include_zero_freq=False
    ):
        self.pos_dim = input_dim

        key, subkey = jax.random.split(key)
        self.pos_encoder = Integrated3DFourierFeatures(
            subkey, num_components, k_min, k_max, include_zero_freq
        )

        self.pos_mean = jnp.asarray(pos_mean)
        self.pos_std = jnp.asarray(pos_std)

        self.mlp = eqx.nn.MLP(
            in_size=input_dim + self.pos_encoder.out_dim,
            out_size=1,
            width_size=width_size,
            depth=depth,
            activation=jax.nn.silu,
            key=key
        )

    def __call__(self, pos: Array) -> Array:
        pos_emb = [pos]
        pos_lab_frame = pos * self.pos_std + self.pos_mean
        integrated_emb = self.pos_encoder(pos_lab_frame)
        pos_emb.append(integrated_emb)
        pos_emb = jnp.concatenate(pos_emb, axis=-1)
        return self.mlp(pos_emb)


class PhiNN(eqx.Module):
    """
    A model to represent the gravitational potential Phi(q).

    Supports both neural network models (ResNet, MLP, etc.) and analytic models
    (Miyamoto-Nagai disks + NFW halo).

    Attributes:
        net: The core model (neural network or AnalyticPotential).
        scale (Array): A non-trainable scaling factor applied to input coordinates
                       for normalization purposes (only used for neural networks).
        type (str): The model type.
    """
    net: eqx.Module
    scale: Array  # Not trainable
    type: str = eqx.field(static=True)

    def __init__(self, key, params):
        """
        Initializes the potential model.

        Args:
            key (PRNGKeyArray): JAX random key for MLP initialization.
            params (dict): Dictionary containing model parameters:
                - type (str): Model type. Options:
                    - 'ResNet': Residual MLP
                    - 'MLP': Standard MLP
                    - 'Analytic': Miyamoto-Nagai + NFW analytic potential
                - For neural network types:
                    - depth (int): The number of residual blocks in the MLP.
                    - width (int): The width of the hidden layers in the MLP.
                    - scale (Optional[Array]): A vector of scales for each input coordinate.
                - For 'Analytic' type:
                    - r_c (float): Distance to galactic center in kpc (default 8.277).
                    - dz (float): Vertical offset in kpc (default 0.0).
                    - dz_trainable (bool): Whether dz is trainable (default False).
                    - mn1_amp, mn1_a, mn1_b, mn1_*_trainable: First Miyamoto-Nagai disk params.
                    - mn2_amp, mn2_a, mn2_b, mn2_*_trainable: Second Miyamoto-Nagai disk params.
                    - mn3_amp, mn3_a, mn3_b, mn3_*_trainable: Third Miyamoto-Nagai disk params.
                    - halo_amp, halo_a, halo_*_trainable: NFW halo params.
                - For 'MWReference' type:
                    - name: 'MWPotential2014' or 'MilkyWayPotential2022'.
                    - r0: Sun-to-centre distance in kpc; published mass scales stay fixed.
                - For 'Parametric' type (`parametric_potential.ParametricPotential`):
                    - components, r0, z_sun, free: named analytic components, some of
                      whose parameters train.
        """
        super().__init__()

        model_type = params.get("type")
        in_size = 3
        scale = params.get("scale", jnp.ones(in_size))

        if model_type == 'MWReference':
            from deeppot.milkyway.reference_potentials import MWReferencePotential
            self.net = MWReferencePotential(**params)
            self.scale = jnp.ones(in_size)
        elif model_type == 'Parametric':
            from deeppot.parametric_potential import ParametricPotential
            self.net = ParametricPotential(**params)
            self.scale = jnp.ones(in_size)
        elif model_type == 'Analytic':
            # Import here to avoid circular imports
            from deeppot.potential_analytic import AnalyticPotential

            self.net = AnalyticPotential(**params)
            # Scale not used for analytic potential
            self.scale = jnp.ones(in_size)
        else:
            # Neural network models
            width = params["width"]
            depth = params["depth"]

            if model_type == 'ResNet':
                self.net = ResMLP(
                    in_size=in_size, out_size=1, width_size=width,
                    depth=depth, key=key,
                )
            elif model_type == 'MLP':
                self.net = eqx.nn.MLP(
                    in_size=in_size, out_size=1, width_size=width,
                    depth=depth, activation=jax.nn.tanh, key=key,
                )
            else:
                raise ValueError(f"Unknown model type: {model_type}")

            print(f"Initializing neural network ({model_type}) with coordinate scale {scale}")
            if scale is None:
                coord_scale = jnp.ones(in_size)
            else:
                coord_scale = jnp.array(scale)
            self.scale = 1 / coord_scale

        self.type = model_type

    def __call__(self, q):
        """Returns the gravitational potential."""
        if self.type in ('Analytic', 'MWReference', 'Parametric'):
            return self.net(q)
        else:
            return self.net(self.scale * q).squeeze()

    def count_parameters(self):
        """Counts the total number of trainable parameters in the model."""
        return sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(self, eqx.is_array)))


def bspline_basis(x, breaks, degree=3):
    """Values and first derivatives of the clamped B-spline basis of `degree` on the breakpoints `breaks`
    (increasing; the two end ones are knots of multiplicity degree + 1), at x. Returns two arrays of shape
    x.shape + (len(breaks) - 1 + degree,). The functions are non-negative and sum to 1, and function j is
    non-zero only between breaks[max(j - degree, 0)] and breaks[min(j + 1, len(breaks) - 1)]: a coefficient acts
    on at most degree + 1 intervals, which is what makes a spline local where a polynomial is global.
    x is clipped to [breaks[0], breaks[-1]], so a spline is constant outside (derivative 0 there).
    """
    b = np.asarray(breaks, dtype=np.float64)
    t = np.concatenate([np.repeat(b[0], degree), b, np.repeat(b[-1], degree)])
    x = jnp.asarray(x, dtype=jnp.float32)
    inside = (x >= b[0]) & (x <= b[-1])
    xc = jnp.clip(x, b[0], b[-1])[..., None]
    # Degree 0: the indicator of each knot interval; the last non-empty one is closed on the right.
    lo, hi = t[:-1], t[1:]
    last = np.arange(len(lo)) == np.flatnonzero(hi > lo)[-1]
    B = ((xc >= lo) & ((xc < hi) | (last & (xc <= hi)))).astype(jnp.float32)
    dB = jnp.zeros_like(B)
    inv = lambda den: np.where(den > 0, 1.0 / np.where(den > 0, den, 1.0), 0.0)     # 0 / 0 = 0 at repeated knots
    for d in range(1, degree + 1):                                                   # Cox-de Boor
        il, ir = inv(t[d:-1] - t[:-d - 1]), inv(t[d + 1:] - t[1:-d])
        if d == degree:
            dB = d * (il * B[..., :-1] - ir * B[..., 1:])
        B = (xc - t[:-d - 1]) * il * B[..., :-1] + (t[d + 1:] - xc) * ir * B[..., 1:]
    return B, jnp.where(inside[..., None], dB, 0.0)


class FrameShift(eqx.Module):
    """
    The frame in which the DF is assumed stationary: rotating about the Galactic z axis
    through the GC at (r0, 0, 0), which moves at (v0_x, v0_y, v0_z) in the data's frame.

    With X = q - (r0, 0, 0) and V = p - v0 (Galactocentric position and velocity) and
    L_z = X V_y - Y V_x, stationarity is the Poisson bracket {f, H - Omega L_z} = 0, i.e.

        (p - u) . df/dq - (dPhi/dq + w) . df/dp = 0,
        u = d(Omega L_z)/dV + v0 = Omega(R) z x X + v0,
        w = -d(Omega L_z)/dX     = Omega(R) z x V - L_z dOmega/dR (X, Y, 0) / R.

    The rigid frame (`omega_degree` 0) has Omega constant and no last term. With
    `omega_degree` d > 0, Omega is a polynomial in the cylindrical radius R from the GC,

        Omega(R) = omega + sum_{k=1..d} omega_poly[k-1] s^k,   s = (R - R_ref) / omega_R_scale,

    so `omega` stays Omega at R_ref, which is |r0| (the observer's radius) unless
    `omega_R_ref` is given. Set `omega_R_scale` to about the volume's radial half-extent
    (4 kpc for a 4 kpc sphere), so that s is O(1) and each coefficient is the change in Omega
    it makes at the edge; Adam then moves the coefficients on the same scale as `omega`.

    With `omega_knots` (breakpoints in R, kpc, increasing) Omega(R) is instead a B-spline with clamped ends,

        Omega(R) = omega + sum_j omega_spline[j] (B_j(R) - B_j(R_ref)),

    of `omega_spline_degree` (cubic by default), with len(omega_knots) - 1 + degree coefficients and constant
    outside the knots. `omega` is again Omega at R_ref whatever the coefficients are; adding one number to
    every coefficient changes nothing (the B_j sum to 1), and the loss has no gradient along that direction.
    Unlike a polynomial coefficient, a spline coefficient acts on at most degree + 1 knot intervals
    (`bspline_basis`), so the fit at one radius does not reach across the volume. Its flexibility is the
    knot spacing, or the penalty `l2_omega_spline` on the coefficients' second differences (`get_phi_loss`).
    Give `omega_degree` or `omega_knots`, not both.

    `omega_frame` says what a differential Omega(R) means:
      'canonical' (the default): the bracket above, {f, H - Omega(R) L_z} = 0, with the last term of w.
          Its flow turns each annulus at Omega(R) and also changes v_R at a rate L_z dOmega/dR. At fixed R,
          <L_z> dOmega/dR is a radial field that Phi absorbs, so dOmega/dR trades with the radial force
          (on a Gaia disc sample, 30% of a_R moved into the frame).
      'annulus': each annulus's pattern turns at Omega(R), dt f = -Omega(R) df/dphi, with phi turning
          positions and velocities together: u and w are the rigid ones with Omega replaced by Omega(R), and
          w has no L_z dOmega/dR term. The flow is volume-preserving (div u = 0, div_V w = 0) but not
          Hamiltonian. Omega(R) then acts only through df/dphi, the non-axisymmetric part of f, and cannot
          shift the axisymmetric radial force. This is the statement for patterns whose speed depends on R:
          each ring carries its own pattern, and none of them exchanges angular momentum with the frame.
    A rigid frame is the same in both.

    A tilt rate (`tilt_degree` d >= 0) adds a rotation about an in-plane axis, so the frame's angular velocity is
    Omega(R) z + omega_perp(r) and
        u = [Omega(R) z + omega_perp(r)] x X + v0,     w = [Omega(R) z + omega_perp(r)] x V,
        omega_perp(r) = tilt_scale * sum_{k=0..d} (tilt_x[k], tilt_y[k], 0) s^k,   s = (r - R_ref) / omega_R_scale,
    with r = |X| the spherical radius from the GC: each spherical shell turns rigidly, which is the tilted-ring
    picture of a warp and keeps the flow volume-preserving at any degree (a rate that depended on the cylindrical R
    would not). It gives the frame the vertical velocity u_z = omega_x Y - omega_y X. For rings tilted by psi(r)
    about the line of nodes at azimuth phi_n, with the in-plane pattern turning at Omega_p and the warp precessing
    at Omega_w, omega_perp = (Omega_p - Omega_w) psi (sin phi_n, -cos phi_n) to first order in psi, so
    u_z = (Omega_p - Omega_w) dz0/dphi: the warp turns at its own rate. Degree 0 is a rigid rotation about a tilted
    axis and is exact; the terms carry no d omega_perp/dr term (the annulus statement, whatever `omega_frame` is).
    `tilt_scale` (0.01, i.e. 1 km/s/kpc where velocities are in 100 km/s) keeps the coefficients of order one for
    the optimiser.
    With `tilt_knots` (breakpoints in r, kpc, increasing) the tilt rate is instead a B-spline with clamped ends,
        omega_perp(r) = tilt_scale * sum_j (tilt_x[j], tilt_y[j], 0) B_j(r),
    of `tilt_spline_degree` (cubic by default) with len(tilt_knots) - 1 + degree coefficients a component, constant
    outside the knots: on Omega's knots, the three components of each shell's angular velocity are then one spline
    each, and a coefficient acts on at most degree + 1 knot intervals. There is no reference value to keep, so every
    coefficient is free and equal coefficients are a rigid rotation about a tilted axis (the B_j sum to 1). Give
    `tilt_degree` or `tilt_knots`, not both.

    A warp term (`warp_r`) is the same rotation with its shape given and one number fitted, the rate Omega_w at which
    the warp precesses about z:
        omega_perp(r) = [Omega(r) - Omega_w] t(r),      t = psi (sin phi_n, -cos phi_n, 0),
    with Omega(r) the frame's own rate at that radius and t(r) the tilt of the shell's mid-plane, tabulated at `warp_r`
    (`warp_tilt_x`, `warp_tilt_y`; linear between the radii, constant beyond them): the mid-plane's height is
    z0 = -(t_x X + t_y Y), so psi is the tilt angle and phi_n the azimuth of the ascending node. It is the frame in
    which a disc of that shape, its pattern turning at Omega and its warp at Omega_w, is stationary to first order in
    psi; Omega_w = Omega(r) is no tilt rate at all, Omega_w = 0 a warp fixed in space. It adds to a polynomial tilt
    rate if both are given. With `warp_omega_degree` d > 0 the rate depends on the shell,
        Omega_w(r) = warp_omega + sum_{k=1..d} warp_omega_poly[k-1] s^k,   s = (r - warp_omega_r_ref) / omega_R_scale,
    each shell's tilt precessing at its own rate (the annulus statement again: no d Omega_w/dr term), so `warp_omega`
    is the rate at `warp_omega_r_ref` (Omega's reference radius unless given).

    Attributes:
        omega, r0, v0_x, v0_y, v0_z (Array): The parameters of the frame transformation.
        omega_poly (Array or None): (d,) coefficients of s^1 ... s^d; None for a rigid frame.
        omega_spline (Array or None): the B-spline coefficients; None unless `omega_knots` is given.
        ..._trainable (bool): Flags controlling which parameters are trainable.
            `omega_poly_trainable` follows `omega_trainable` unless given.
        omega_frame (str): 'canonical' or 'annulus', see above. Static, so checkpoints are unchanged.
        tilt_x, tilt_y (Array or None): (d + 1,) coefficients of s^0 ... s^d of the tilt rate's two components, in
            units of `tilt_scale`; None without a tilt. `tilt_x_trainable`, `tilt_y_trainable` follow `tilt_trainable`.
            With `tilt_knots` (static, as `tilt_spline_degree`) they are the B-spline coefficients instead.
        warp_omega (Array or None): Omega_w, in the units of `omega`; None without a warp term.
        warp_r, warp_tilt_x, warp_tilt_y (tuples or None): the radii (kpc, increasing) and the tilt t(r) there
            (radians). Static, so a checkpoint holds only `warp_omega`.
        warp_omega_poly (Array or None): (d,) coefficients of s^1 ... s^d of Omega_w(r); None at degree 0.
            `warp_omega_poly_trainable` follows `warp_omega_trainable`.
        diseq (deeppot.disequilibrium.Disequilibrium or None): experimental rates added to the residual beside u and
            w (`get_phi_loss`), built from the `disequilibrium` block; None without one. On trial, see that module.
    """
    omega: Array
    r0: Array
    v0_x: Array
    v0_y: Array
    v0_z: Array
    n_dim: int

    # Static metadata indicating which parameters are trainable
    omega_trainable: bool
    r0_trainable: bool
    v0_x_trainable: bool
    v0_y_trainable: bool
    v0_z_trainable: bool

    # Differential rotation. Both leaves are None in a rigid frame, which keeps the leaves, and so
    # every checkpoint saved before Omega(R) existed, unchanged.
    omega_poly: Optional[Array] = None
    omega_poly_trainable: Optional[bool] = None
    omega_R_ref: Optional[float] = eqx.field(static=True, default=None)
    omega_R_scale: float = eqx.field(static=True, default=1.0)
    omega_frame: str = eqx.field(static=True, default='canonical')
    # The spline Omega(R). Declared last and None without knots, so older checkpoints keep their leaves.
    omega_spline: Optional[Array] = None
    omega_spline_trainable: Optional[bool] = None
    omega_knots: Optional[tuple] = eqx.field(static=True, default=None)
    omega_spline_degree: int = eqx.field(static=True, default=3)
    # The tilt rate. Declared last and None without `tilt_degree`, so older checkpoints keep their leaves.
    tilt_x: Optional[Array] = None
    tilt_y: Optional[Array] = None
    tilt_x_trainable: Optional[bool] = None
    tilt_y_trainable: Optional[bool] = None
    tilt_scale: float = eqx.field(static=True, default=0.01)
    # The warp term. Declared last and None without `warp_r`, so older checkpoints keep their leaves.
    warp_omega: Optional[Array] = None
    warp_omega_trainable: Optional[bool] = None
    warp_r: Optional[tuple] = eqx.field(static=True, default=None)
    warp_tilt_x: Optional[tuple] = eqx.field(static=True, default=None)
    warp_tilt_y: Optional[tuple] = eqx.field(static=True, default=None)
    # Omega_w(r). Declared last and None at degree 0, so older checkpoints keep their leaves.
    warp_omega_poly: Optional[Array] = None
    warp_omega_poly_trainable: Optional[bool] = None
    warp_omega_r_ref: Optional[float] = eqx.field(static=True, default=None)
    # The spline tilt rate. Static and declared last, so older checkpoints keep their leaves.
    tilt_knots: Optional[tuple] = eqx.field(static=True, default=None)
    tilt_spline_degree: int = eqx.field(static=True, default=3)
    # Experimental disequilibrium terms (deeppot.disequilibrium). Declared last and None without a `disequilibrium`
    # block, so older checkpoints keep their leaves.
    diseq: Optional[eqx.Module] = None

    def __init__(
        self, n_dim=3, omega=0.0, r0=0.0, v0_x=0.0, v0_y=0.0, v0_z=0.0,
        omega_trainable=True, r0_trainable=False, v0_x_trainable=False,
        v0_y_trainable=False, v0_z_trainable=False,
        omega_degree=0, omega_poly=None, omega_poly_trainable=None,
        omega_R_ref=None, omega_R_scale=1.0, omega_frame='canonical',
        omega_knots=None, omega_spline=None, omega_spline_degree=3, omega_spline_trainable=None,
        tilt_degree=None, tilt_x=None, tilt_y=None, tilt_trainable=True, tilt_scale=0.01,
        warp_r=None, warp_tilt_x=None, warp_tilt_y=None, warp_omega=0., warp_omega_trainable=True,
        warp_omega_degree=0, warp_omega_poly=None, warp_omega_r_ref=None,
        tilt_knots=None, tilt_spline_degree=3, disequilibrium=None,
    ):
        """
        Constructor for FrameShift. `omega_poly` is the initial (omega_degree,) coefficients, and
        `omega_spline` the initial (len(omega_knots) - 1 + omega_spline_degree,) ones; zeros
        (a flat Omega(R)) by default. `tilt_degree` (None: no tilt) turns the tilt rate on, with
        `tilt_x`, `tilt_y` its initial (tilt_degree + 1,) coefficients; zeros by default. `tilt_knots` turns it on
        as a spline instead, `tilt_x`, `tilt_y` its (len(tilt_knots) - 1 + tilt_spline_degree,) coefficients. `warp_r` (None: no warp
        term) with `warp_tilt_x`, `warp_tilt_y` of its length turns the warp term on, `warp_omega` its initial rate;
        `warp_omega_degree` > 0 makes that rate a polynomial in r, `warp_omega_poly` its initial (degree,) coefficients.
        """
        self.n_dim = n_dim
        self.omega = jnp.array(omega, dtype=jnp.float32)
        self.r0 = jnp.array(r0, dtype=jnp.float32)
        self.v0_x = jnp.array(v0_x, dtype=jnp.float32)
        self.v0_y = jnp.array(v0_y, dtype=jnp.float32)
        self.v0_z = jnp.array(v0_z, dtype=jnp.float32)

        self.omega_trainable = omega_trainable
        self.r0_trainable = r0_trainable
        self.v0_x_trainable = v0_x_trainable
        self.v0_y_trainable = v0_y_trainable
        self.v0_z_trainable = v0_z_trainable

        omega_degree = int(omega_degree)
        if omega_degree < 0:
            raise ValueError(f"omega_degree must be >= 0, not {omega_degree}")
        if omega_degree == 0:
            if omega_poly is not None and len(omega_poly) > 0:
                raise ValueError("omega_poly is given but omega_degree is 0")
            self.omega_poly = None
            self.omega_poly_trainable = None
        else:
            c = jnp.zeros(omega_degree) if omega_poly is None else jnp.asarray(omega_poly)
            if c.shape != (omega_degree,):
                raise ValueError(f"omega_poly has shape {c.shape}, omega_degree {omega_degree} needs ({omega_degree},)")
            self.omega_poly = c.astype(jnp.float32)
            self.omega_poly_trainable = bool(omega_trainable if omega_poly_trainable is None else omega_poly_trainable)
        if disequilibrium:      # experimental: the block is deeppot.disequilibrium.Disequilibrium's arguments
            from deeppot.disequilibrium import Disequilibrium
            self.diseq = Disequilibrium(**disequilibrium)
        else:
            self.diseq = None
        if not omega_R_scale > 0:
            raise ValueError(f"omega_R_scale must be positive, not {omega_R_scale}")
        self.omega_R_ref = None if omega_R_ref is None else float(omega_R_ref)
        self.omega_R_scale = float(omega_R_scale)
        if omega_frame not in ('canonical', 'annulus'):
            raise ValueError(f"omega_frame must be 'canonical' or 'annulus', not {omega_frame!r}")
        self.omega_frame = omega_frame

        self.omega_spline_degree = int(omega_spline_degree)
        if omega_knots is None:
            if omega_spline is not None and len(omega_spline) > 0:
                raise ValueError("omega_spline is given without omega_knots")
            self.omega_knots = self.omega_spline = self.omega_spline_trainable = None
        else:
            if omega_degree > 0:
                raise ValueError("give omega_degree (a polynomial Omega(R)) or omega_knots (a spline), not both")
            knots = tuple(float(k) for k in omega_knots)
            if len(knots) < 2 or any(b <= a for a, b in zip(knots, knots[1:])):
                raise ValueError(f"omega_knots must be at least two increasing radii, not {knots}")
            if self.omega_spline_degree < 1:
                raise ValueError(f"omega_spline_degree must be >= 1, not {omega_spline_degree}")
            n_basis = len(knots) - 1 + self.omega_spline_degree
            c = jnp.zeros(n_basis) if omega_spline is None else jnp.asarray(omega_spline)
            if c.shape != (n_basis,):
                raise ValueError(f"omega_spline has shape {c.shape}; {len(knots)} knots of degree "
                                 f"{self.omega_spline_degree} need ({n_basis},)")
            self.omega_knots = knots
            self.omega_spline = c.astype(jnp.float32)
            self.omega_spline_trainable = bool(omega_trainable if omega_spline_trainable is None else omega_spline_trainable)

        if not tilt_scale > 0:
            raise ValueError(f"tilt_scale must be positive, not {tilt_scale}")
        self.tilt_scale = float(tilt_scale)
        self.tilt_spline_degree = int(tilt_spline_degree)
        if tilt_knots is None:
            self.tilt_knots = None
        else:
            if tilt_degree is not None:
                raise ValueError("give tilt_degree (a polynomial tilt rate) or tilt_knots (a spline), not both")
            self.tilt_knots = tuple(float(k) for k in tilt_knots)
            if len(self.tilt_knots) < 2 or any(b <= a for a, b in zip(self.tilt_knots, self.tilt_knots[1:])):
                raise ValueError(f"tilt_knots must be at least two increasing radii, not {self.tilt_knots}")
            if self.tilt_spline_degree < 1:
                raise ValueError(f"tilt_spline_degree must be >= 1, not {tilt_spline_degree}")
        if tilt_degree is None and tilt_knots is None:
            if any(c is not None and len(c) > 0 for c in (tilt_x, tilt_y)):
                raise ValueError("tilt_x or tilt_y is given without tilt_degree or tilt_knots")
            self.tilt_x = self.tilt_y = self.tilt_x_trainable = self.tilt_y_trainable = None
        else:
            if tilt_knots is None:
                n, form = int(tilt_degree) + 1, f"tilt_degree {tilt_degree}"
                if n < 1:
                    raise ValueError(f"tilt_degree must be >= 0, not {tilt_degree}")
            else:
                n = len(self.tilt_knots) - 1 + self.tilt_spline_degree
                form = f"{len(self.tilt_knots)} tilt_knots of degree {self.tilt_spline_degree}"
            coeffs = []
            for name, c in (("tilt_x", tilt_x), ("tilt_y", tilt_y)):
                c = jnp.zeros(n) if c is None else jnp.asarray(c)
                if c.shape != (n,):
                    raise ValueError(f"{name} has shape {c.shape}, {form} needs ({n},)")
                coeffs.append(c.astype(jnp.float32))
            self.tilt_x, self.tilt_y = coeffs
            self.tilt_x_trainable = self.tilt_y_trainable = bool(tilt_trainable)

        if warp_r is None:
            if warp_tilt_x is not None or warp_tilt_y is not None:
                raise ValueError("warp_tilt_x or warp_tilt_y is given without warp_r")
            if int(warp_omega_degree) != 0:
                raise ValueError("warp_omega_degree is given without warp_r")
            self.warp_r = self.warp_tilt_x = self.warp_tilt_y = self.warp_omega = self.warp_omega_trainable = None
            self.warp_omega_poly = self.warp_omega_poly_trainable = self.warp_omega_r_ref = None
        else:
            if warp_tilt_x is None or warp_tilt_y is None:
                raise ValueError("warp_r needs warp_tilt_x and warp_tilt_y")
            self.warp_r, self.warp_tilt_x, self.warp_tilt_y = (tuple(float(v) for v in a) for a in (warp_r, warp_tilt_x, warp_tilt_y))
            if not (len(self.warp_r) >= 2 and len(self.warp_tilt_x) == len(self.warp_tilt_y) == len(self.warp_r)
                    and all(b > a for a, b in zip(self.warp_r[:-1], self.warp_r[1:]))):
                raise ValueError("warp_r must be at least two increasing radii, warp_tilt_x and warp_tilt_y of its length")
            self.warp_omega = jnp.array(warp_omega, dtype=jnp.float32)
            self.warp_omega_trainable = bool(warp_omega_trainable)
            d = int(warp_omega_degree)
            c = jnp.zeros(max(d, 0)) if warp_omega_poly is None else jnp.asarray(warp_omega_poly)
            if d < 0 or c.shape != (d,):
                raise ValueError(f"warp_omega_poly has shape {c.shape}, warp_omega_degree {warp_omega_degree} needs ({d},)")
            self.warp_omega_poly = c.astype(jnp.float32) if d else None
            self.warp_omega_poly_trainable = self.warp_omega_trainable if d else None
            self.warp_omega_r_ref = None if warp_omega_r_ref is None else float(warp_omega_r_ref)

    @property
    def tilt_degree(self):
        """The tilt rate's polynomial degree, or None without a polynomial tilt (none at all, or a spline one)."""
        return None if self.tilt_x is None or self.tilt_knots is not None else int(self.tilt_x.shape[0]) - 1

    def warp_omega_of_r(self, r):
        """Omega_w at spherical radii r from the GC, of r's shape: `warp_omega` plus the polynomial, if any."""
        r = jnp.asarray(r, dtype=jnp.float32)
        val = jnp.zeros_like(r) + self.warp_omega
        if self.warp_omega_poly is not None:
            R_ref = self.warp_omega_r_ref
            if R_ref is None:
                R_ref = jnp.abs(self.r0) if self.omega_R_ref is None else self.omega_R_ref
            s = (r - R_ref) / self.omega_R_scale
            val = val + sum(c * s**(k + 1) for k, c in enumerate(self.warp_omega_poly))
        return val

    def tilt_of_r(self, r):
        """(omega_x, omega_y) of the tilt rate, the polynomial or spline plus the warp term, at spherical radii r from the
        GC, each of r's shape, in the model's units (velocity unit per kpc). Zeros without either."""
        r = jnp.asarray(r, dtype=jnp.float32)
        tx, ty = jnp.zeros_like(r), jnp.zeros_like(r)
        if self.tilt_x is not None and self.tilt_knots is not None:
            B, _ = bspline_basis(r, self.tilt_knots, self.tilt_spline_degree)
            tx, ty = tx + self.tilt_scale * (B @ self.tilt_x), ty + self.tilt_scale * (B @ self.tilt_y)
        elif self.tilt_x is not None:
            R_ref = jnp.abs(self.r0) if self.omega_R_ref is None else self.omega_R_ref
            s = (r - R_ref) / self.omega_R_scale
            powers = [s**k for k in range(self.tilt_x.shape[0])]
            tx = tx + self.tilt_scale * sum(c * b for c, b in zip(self.tilt_x, powers))
            ty = ty + self.tilt_scale * sum(c * b for c, b in zip(self.tilt_y, powers))
        if self.warp_r is not None:
            knots = jnp.asarray(self.warp_r, dtype=jnp.float32)
            rate = self.omega_of_R(r)[0] - self.warp_omega_of_r(r)
            tx = tx + rate * jnp.interp(r, knots, jnp.asarray(self.warp_tilt_x, dtype=jnp.float32))
            ty = ty + rate * jnp.interp(r, knots, jnp.asarray(self.warp_tilt_y, dtype=jnp.float32))
        return tx, ty

    @property
    def omega_degree(self):
        return 0 if self.omega_poly is None else int(self.omega_poly.shape[0])

    @property
    def differential(self):
        """Whether Omega depends on R (a polynomial or a spline)."""
        return self.omega_poly is not None or self.omega_spline is not None

    def omega_of_R(self, R):
        """(Omega(R), dOmega/dR) at cylindrical radii R from the GC, each of R's shape."""
        R = jnp.asarray(R, dtype=jnp.float32)
        if not self.differential:
            return jnp.zeros_like(R) + self.omega, jnp.zeros_like(R)
        R_ref = jnp.abs(self.r0) if self.omega_R_ref is None else self.omega_R_ref
        if self.omega_spline is not None:
            B, dB = bspline_basis(R, self.omega_knots, self.omega_spline_degree)
            B_ref, _ = bspline_basis(R_ref, self.omega_knots, self.omega_spline_degree)
            return self.omega + (B - B_ref) @ self.omega_spline, dB @ self.omega_spline
        s = (R - R_ref) / self.omega_R_scale
        val, der = jnp.zeros_like(R) + self.omega, jnp.zeros_like(R)
        for k in range(1, self.omega_degree + 1):
            c = self.omega_poly[k - 1]
            val = val + c * s**k
            der = der + k * c * s**(k - 1)
        return val, der / self.omega_R_scale

    def __call__(self, q, p):
        """
        Calculates the velocity shift `u` and acceleration `w` due to the frame shift.

        Args:
            q (Array): Position vectors (N, 3).
            p (Array): Momentum (or velocity) vectors (N, 3).

        Returns:
            A tuple (u, w) where `u` is the velocity field of the frame and `w`
            represents the fictitious forces (Coriolis, centrifugal, and with a
            differential Omega(R) in the canonical frame the -L_z dOmega/dR R-hat term).
            A tilt rate adds omega_perp x X to `u` and omega_perp x V to `w`.
        """
        qx, qy, qz = jnp.split(q, 3, axis=1)
        px, py, pz = jnp.split(p, 3, axis=1)
        X, Vx, Vy = qx - self.r0, px - self.v0_x, py - self.v0_y

        if not self.differential:
            omega = self.omega
        else:
            # The floor keeps R and X/R finite on the z axis, which no Galactic volume reaches.
            R = jnp.sqrt(X**2 + qy**2 + 1e-12)
            omega, domega_dR = self.omega_of_R(R)

        ux = qy * -omega + self.v0_x
        uy = X * omega + self.v0_y
        uz = jnp.full_like(qx, self.v0_z)

        wx, wy, wz = Vy * -omega, Vx * omega, jnp.zeros_like(px)
        if self.differential and self.omega_frame == 'canonical':
            k = -(X * Vy - qy * Vx) * domega_dR / R     # -L_z dOmega/dR / R
            wx, wy = wx + k * X, wy + k * qy
        if self.tilt_x is not None or self.warp_r is not None:
            # omega_perp x X and omega_perp x V, omega_perp = (tx, ty, 0) on the spherical shell of the point
            tx, ty = self.tilt_of_r(jnp.sqrt(X**2 + qy**2 + qz**2 + 1e-12))
            Vz = pz - self.v0_z
            ux, uy, uz = ux + ty * qz, uy - tx * qz, uz + tx * qy - ty * X
            wx, wy, wz = wx + ty * Vz, wy - tx * Vz, wz + tx * Vy - ty * Vx
        u = jnp.concatenate((ux, uy, uz), axis=1)
        w = jnp.concatenate((wx, wy, wz), axis=1)
        return u, w


"""
Selection function correction is between 0 and infinity in our case (upper end isn't one because we do
extra spatial correction during the training of the NF), the log is between -infinity and infinity,
and further the correction is a three-dimensional scalar function of position.
"""
class LogSelectionFunctionCorrection(eqx.Module):
    """
    A feed-forward neural network to represent the gravitational potential Phi(q).

    Attributes:
        net (ResMLP): The core neural network model.
        scale (Array): A non-trainable scaling factor applied to input coordinates
                       for normalization purposes.
    """
    net: ResMLP
    scale: Array # Not trainable
    type: str = eqx.field(static=True)
    # Standardisation of the extra labels θ for a network of ln n(x, θ). None without θ,
    # which keeps the leaves, and so every checkpoint saved before θ existed, unchanged.
    theta_mean: Optional[Array] = None  # Not trainable
    theta_std: Optional[Array] = None   # Not trainable

    def __init__(self, key, params):
        """
        Initializes the selection function model.

        Args:
            key (PRNGKeyArray): JAX random key for MLP initialization.
            params (dict): Dictionary containing model parameters:
                - n_dim (int): The dimensionality of the input space (typically 3).
                - depth (int): The number of residual blocks in the MLP.
                - width (int): The width of the hidden layers in the MLP.
                - scale (Optional[Array]): A vector of scales for each input coordinate.
                                         If None, defaults to ones.
                - model_type (str): Type of model, either 'ResNet' or 'MLP'.
                - theta_dim, theta_mean, theta_std (optional): the number of extra labels θ
                  and their standardisation. With theta_dim > 0 the network is ln n(x, θ) and
                  its input is (scaled x, standardised θ). Only 'ResNet' and 'MLP' take θ:
                  the other types assume a 3D position.
        """
        super().__init__()

        width = params["width"]
        depth = params["depth"]
        model_type = params["type"]
        scale = params.get("scale", None)
        theta_dim = int(params.get("theta_dim", 0))
        if theta_dim > 0 and model_type not in ("ResNet", "MLP"):
            raise NotImplementedError(f"a selection-function network of type {model_type} cannot take theta; use ResNet or MLP")
        in_size = 3

        print(f"Initializing the neural network with coordinate scale {scale}")
        if scale is None:
            coord_scale = jnp.ones(in_size)
        else:
            coord_scale = jnp.array(scale)

        if model_type == 'ResNet':
            self.net = ResMLP(
                in_size=in_size + theta_dim, out_size=1, width_size=width,
                depth=depth, key=key,
            )
        elif model_type == 'MLP':
            self.net = eqx.nn.MLP(
                in_size=in_size + theta_dim, out_size=1, width_size=width,
                depth=depth, activation=jax.nn.tanh, key=key,
            )
        elif model_type == "SHPosResNet":
            self.net = SHPosResNet(
                key, in_size, width, depth,
                sh_max_l=params["sh_max_l"],
                pos_mean=jnp.zeros(in_size),
                pos_std=coord_scale,
                normalize_SH=params.get("normalize_SH", False),
                include_SH=params.get("include_SH", True),
                include_r2=params.get("include_r2", False),
                logspacing_SH=params.get("logspacing_SH", False)
            )
        elif model_type == "SHRadialEmbeddingResMLP":
            self.net = SHRadialEmbeddingResMLP(
                key, in_size, width, depth,
                sh_max_l=params.get("sh_max_l", 5),
                num_radial=params.get("num_radial", 50),
                r_min=params.get("r_min", 0.1),
                r_max=params.get("r_max", 8.0),
                gamma=params.get("gamma", 10.0),
                pos_mean=jnp.zeros(in_size),
                pos_std=coord_scale,
            )
        elif model_type == "IntFourierResNet":
            self.net = IntFourierResNet(
                key, in_size, width, depth,
                pos_mean=jnp.zeros(in_size),
                pos_std=coord_scale,
                k_min=params.get("k_min", 1.0),
                k_max=params.get("k_max", 10.0),
                num_components=params.get("num_components", 10),
                include_zero_freq=params.get("include_zero_freq", False)
            )
        elif model_type == "IntFourierMLP":
            self.net = IntFourierMLP(
                key, in_size, width, depth,
                pos_mean=jnp.zeros(in_size),
                pos_std=coord_scale,
                k_min=params.get("k_min", 1.0),
                k_max=params.get("k_max", 10.0),
                num_components=params.get("num_components", 10),
                include_zero_freq=params.get("include_zero_freq", False)
            )
        self.type = model_type
        self.scale = 1 / coord_scale
        if theta_dim > 0:
            self.theta_mean = jnp.asarray(params["theta_mean"], dtype=jnp.float32).reshape(theta_dim)
            self.theta_std = jnp.asarray(params["theta_std"], dtype=jnp.float32).reshape(theta_dim)

    @property
    def theta_dim(self):
        return 0 if self.theta_mean is None else int(self.theta_mean.shape[0])

    def __call__(self, q, theta=None):
        """ln of the selection-function correction at q, or at (q, θ) for a network with θ."""
        if theta is None:
            if self.theta_mean is not None:
                raise ValueError("this selection-function network is conditioned on theta: pass theta")
            return self.net(self.scale * q).squeeze()
        if self.theta_mean is None:
            raise ValueError("this selection-function network is not conditioned on theta")
        z = jnp.concatenate([self.scale * q, (theta - self.theta_mean) / self.theta_std])
        return self.net(z).squeeze()

    def count_parameters(self):
        """Counts the total number of trainable parameters in the model."""
        return sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(self, eqx.is_array)))


class PotentialModel(eqx.Module):
    """
    A container for the complete gravitational potential model.

    This class bundles the neural potential (PhiNN), the optional FrameShift model,
    and provides methods for saving, loading, and parameter counting.
    """
    phi_model: PhiNN
    frameshift_model: Optional[FrameShift]
    log_selection_function_model: Optional[LogSelectionFunctionCorrection]
    checkpoint_index: int
    model_dir: str = eqx.field(static=True)
    metadata: Dict[str, Any] = eqx.field(static=True)

    def __init__(self, key, model_dir, phi_params, frameshift_params=None, selection_function_params=None, checkpoint_index=0):
        key_phi, key_sf = jax.random.split(key)
        self.phi_model = PhiNN(key_phi, phi_params)
        if frameshift_params:
            self.frameshift_model = FrameShift(**frameshift_params)
        else:
            self.frameshift_model = None
        if selection_function_params:
            logselfn = LogSelectionFunctionCorrection(key_sf, selection_function_params)
            self.log_selection_function_model = logselfn
            '''# We modify the last layer to make sure the output is zero everywhere
            if logselfn.type == "MLP":
                last_layer = logselfn.net.layers[-1]
            elif logselfn.type == "ResNet":
                last_layer = logselfn.net.final_layer
            self.log_selection_function_model = eqx.tree_at(
                lambda m: (m.net.layers[-1].weight, m.net.layers[-1].bias),
                logselfn,
                replace=(jnp.zeros_like(last_layer.weight),
                         jnp.zeros_like(last_layer.bias))
            )'''
        else:
            self.log_selection_function_model = None

        self.checkpoint_index = checkpoint_index
        self.model_dir = model_dir
        self.metadata = {
            'creation_date': datetime.now().isoformat(),
            'phi_model_type': str(self.phi_model).splitlines(),
            'frameshift_model_type': str(self.frameshift_model).splitlines(),
            'num_parameters': self.count_parameters(),
            'phi_params': phi_params,
            'frameshift_params': frameshift_params,
            'selection_function_params': selection_function_params,
        }
        if self.theta_dim > 0:
            self.metadata['theta_dim'] = self.theta_dim
            self.metadata['theta_names'] = list(selection_function_params.get("theta_names", []))

    @property
    def theta_dim(self):
        """Number of extra labels θ that ln n(x, θ) takes; 0 for a model of x alone."""
        m = self.log_selection_function_model
        return 0 if m is None else m.theta_dim

    @property
    def theta_names(self):
        return self.metadata.get("theta_names", [])

    def count_parameters(self):
        """Counts the total number of trainable parameters in the model."""
        return sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(self, eqx.is_array)))

    def save(self, loss_history=None):
        """
        Saves the model state and optional loss history to the model directory.

        Args:
            loss_history (dict, optional): Dictionary containing training diagnostics.
                                           If provided, loss plots are also generated.

        Returns:
            PotentialModel: An updated instance with an incremented checkpoint index.
        """
        path = Path(self.model_dir)
        path.mkdir(parents=True, exist_ok=True)

        print(f'Saving to checkpoint with index {self.checkpoint_index}')
        name_prefix = "potential"
        eqx.tree_serialise_leaves(path / f"{name_prefix}-{self.checkpoint_index}_model.eqx", self)
        if loss_history is not None:
            with open(path / f"{name_prefix}-{self.checkpoint_index}_loss.json", "w") as f:
                json.dump(loss_history, f, indent=2)

        utils.write_metadata(self.metadata, path / f"{name_prefix}-metadata.json")

        if loss_history is not None:
            utils.plot_loss(loss_history, path / f"{name_prefix}-{self.checkpoint_index}_loss.pdf", w=1)
            loss_history_noreg = {
                'train': loss_history['train_noreg'],
                'val': loss_history['val_noreg'],
                'lr': loss_history['lr'],
            }
            utils.plot_loss(loss_history_noreg, path / f'potential-{self.checkpoint_index}_loss_noreg.pdf', w=1)

        return eqx.tree_at(lambda tree: tree.checkpoint_index, self, self.checkpoint_index + 1)

    @classmethod
    def load(cls, model_dir, load_history=True, load_index=-1):
        """
        Loads a model from a checkpoint file.

        Args:
            model_dir (Path): The directory containing the model checkpoints.
            load_history (bool): If True, also loads the corresponding loss history.
            load_index (int): The checkpoint index to load. If -1, loads the latest checkpoint.

        Returns:
            A tuple containing the loaded model and the loss history (or None).
        """
        model_dir = Path(model_dir)
        name_suffix = 'potential'

        # Load metadata (always from metadata.json)
        metadata_file = model_dir / f"{name_suffix}-metadata.json"
        if metadata_file.exists():
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)

        # Create an empty model
        empty_model = PotentialModel(
            key=jax.random.PRNGKey(0), # Note that this key is rendundant but needed for initialization 
            model_dir=model_dir,
            phi_params=metadata["phi_params"],
            frameshift_params=metadata["frameshift_params"],
            selection_function_params=metadata["selection_function_params"]
        )

        # Determine the model file to load
        checkpoint_index = -1
        if load_index == -1:
            # Find the model file with the highest suffix
            model_files = list(model_dir.glob(f"{name_suffix}-*_model.eqx"))
            if model_files:
                # Extract suffixes and find the maximum
                suffixes = []
                for f in model_files:
                    try:
                        suffix = f.stem.split('-')[1]
                        suffix = int(suffix.split('_')[0])
                        suffixes.append(suffix)
                    except (IndexError, ValueError):
                        continue
                load_index = max(suffixes)
            if model_files == []:
                raise FileNotFoundError(f"No model files found in {model_dir}")
        checkpoint_index = load_index
        model_file = model_dir / f"{name_suffix}-{load_index}_model.eqx"
        print(f"Loading model from {model_file}")

        print(f"Loading checkpoint index {checkpoint_index}")
        # Load flow model
        model = eqx.tree_deserialise_leaves(model_file, like=empty_model)
        # Print the model standard deviation value
        print("Model loaded!")

        model.metadata.update(metadata)

        loss_history = None
        if load_history:
            # Determine the loss history file to load
            if load_index == -1:
                history_file = model_dir / "loss_history.json"
            else:
                history_file = model_dir / f"{name_suffix}-{load_index}_loss.json"
            print(f"Loading loss history from {history_file}")

            if history_file.exists():
                with open(history_file, 'r') as f:
                    loss_history = json.load(f)

        return model, loss_history


def get_trainable_scalar_history(model: eqx.Module) -> Dict[str, float]:
    """
    Finds and returns the current values of trainable scalar parameters.

    This function traverses the model's PyTree and identifies scalar parameters
    (like `omega`) that have a corresponding `param_name_trainable` flag set to True.
    This is useful for logging the evolution of these parameters during training.
    A 1-D parameter (like `omega_poly`) is logged per element, as name_1 ... name_n.

    Args:
        model (eqx.Module): The model to inspect.

    Returns:
        Dict[str, float]: A dictionary mapping parameter names to their current values.
    """
    history = {}

    def find_trainable_scalars(path, leaf):
        # We are interested in scalar (and short 1-D) JAX arrays reached by attributes alone:
        # a network's biases are 1-D too, but sit in lists and have no flag.
        if (isinstance(leaf, jax.Array) and (leaf.ndim == 0 or (leaf.ndim == 1 and leaf.size <= 16))
                and all(isinstance(k, GetAttrKey) for k in path)):
            # The path gives us the sequence of keys to access the leaf.
            # Example path: (GetAttrKey(name='frameshift_model'), GetAttrKey(name='omega'))
            if len(path) > 0 and isinstance(path[-1], GetAttrKey):
                param_name = path[-1].name
                trainable_flag_name = f"{param_name}_trainable"

                # Navigate the model tree to find the container of the leaf
                # to check if the trainable flag exists and is True.
                container = model
                for key in path[:-1]:
                    # This assumes access is by attribute name
                    if hasattr(container, key.name):
                        container = getattr(container, key.name)
                    else:
                        # Cannot traverse further, break
                        return

                if hasattr(container, trainable_flag_name):
                    if getattr(container, trainable_flag_name):
                        if leaf.ndim == 0:
                            history[param_name] = float(leaf)
                        else:
                            for i, v in enumerate(np.asarray(leaf)):
                                history[f"{param_name}_{i + 1}"] = float(v)

    # Walk the model tree and apply the function to each leaf.
    jax.tree_util.tree_map_with_path(find_trainable_scalars, model)
    # A parametric Phi keeps its parameters in one vector: it names its free ones itself.
    net = getattr(getattr(model, 'phi_model', None), 'net', None)
    if hasattr(net, 'free_values'):
        history.update(net.free_values())
    return history


def calc_selfn_derivatives(fun, q, theta=None):
    """Calculates derivatives of the selection function correction at q (at fixed theta, if given)."""
    if theta is None:
        dlnselfn_dq = jax.grad(fun)(q)
        lnselfn = fun(q)

        return lnselfn, dlnselfn_dq
    lnselfn, dlnselfn_dq = jax.value_and_grad(lambda q_: fun(q_, theta))(q)
    return lnselfn, dlnselfn_dq


def _selfn_terms(log_selection_function_model, q, theta):
    """(ln selfn, d ln selfn/dq) over a batch; the gradient is at fixed theta."""
    if theta is None:
        return jax.vmap(calc_selfn_derivatives, in_axes=(None, 0))(log_selection_function_model, q)
    return jax.vmap(calc_selfn_derivatives, in_axes=(None, 0, 0))(log_selection_function_model, q, theta)

def cbe_residual(model, q, p, dlnp_dq, dlnp_dp, batch_size=65536, theta=None, force=None):
    """The per-point CBE residual that `get_phi_loss` penalises, before `arcsinh`.

        R = (p - u) . dlnp_dq - (dPhi/dq + w) . dlnp_dp - (p - u) . dln n/dq

    with u and w the frame terms of `model.frameshift_model` and the last term present
    when the model has an n(x) correction. Returns a numpy array of shape (n,). Its mean
    absolute value on held-out samples is the loss-independent score of a potential.
    `theta` (n, d) are the samples' labels, needed when that correction is ln n(x, θ).
    `force` (n, 3), the acceleration -dPhi/dq at each point, replaces the model's Phi: the
    residual of an n-only fit (see `get_phi_loss`).
    """
    theta = _theta_for(model, theta)
    out = []
    for i in range(0, len(q), batch_size):
        s = slice(i, i + batch_size)
        n = len(q[s])
        # Every batch is padded to batch_size (repeating its last row) so one shape compiles once per process.
        pad = lambda x, dtype=None: None if x is None else jnp.asarray(
            np.concatenate([x[s], np.repeat(x[s][-1:], batch_size-n, axis=0)]) if n < batch_size else x[s],
            dtype=dtype)
        out.append(np.asarray(_cbe_batch(model.phi_model, model.frameshift_model, model.log_selection_function_model,
                                         pad(q), pad(p), pad(dlnp_dq), pad(dlnp_dp), pad(theta),
                                         pad(force, jnp.float32)))[:n])
    return np.concatenate(out)


@eqx.filter_jit
def _cbe_batch(phi_model, frameshift_model, selfn_model, q, p, gq, gp, th, a):
    """One batch of `cbe_residual`. At module level and given the three networks, not the PotentialModel, so it
    compiles once per shape and architecture: defined inside cbe_residual, or given the whole model (whose static
    model_dir and metadata differ per member), it compiled again for every member (12 s each)."""
    if a is None:
        dphi_dq = jax.vmap(jax.grad(phi_model))(q)
    else:
        dphi_dq = -a
    u, w = frameshift_model(q, p)
    r = jnp.sum((p - u) * gq - (dphi_dq + w) * gp, axis=1)
    if selfn_model is not None:
        _, dlnselfn_dq = _selfn_terms(selfn_model, q, th)
        r = r - jnp.sum((p - u) * dlnselfn_dq, axis=1)
    if frameshift_model.diseq is not None:      # experimental terms (deeppot.disequilibrium), as in get_phi_loss
        r = r + frameshift_model.diseq.rate(frameshift_model, q, p, gq, gp, None if selfn_model is None else -dlnselfn_dq)
    return r


def _theta_for(model, theta):
    """The labels a potential model needs: theta (n, d) when its ln n takes θ, None otherwise.

    A model whose ln n is of x alone cannot be fitted to θ-conditioned gradients (each θ has
    its own n(x | θ)), so θ given to it raises, as does θ missing for a model that needs it.
    θ passes through unused when there is no ln n network: the CBE is then per θ already.
    """
    d = model.theta_dim
    if model.log_selection_function_model is None:
        return None
    if d == 0:
        if theta is not None:
            raise ValueError("the samples carry theta but the ln n network takes x alone: "
                             "build the potential with the samples' theta")
        return None
    if theta is None:
        raise ValueError(f"the ln n network takes {d} theta columns: pass the samples' theta")
    theta = np.asarray(theta, dtype="f4").reshape(len(theta), -1)
    if theta.shape[1] != d:
        raise ValueError(f"theta has {theta.shape[1]} columns but the ln n network takes {d}")
    return theta


def _project_sq(g, q, directions):
    """|D g|^2 per row of g (N, 3): all of g, its z part, or its part along (helio_r) or
    across (helio_tan) the heliocentric direction q/|q|."""
    if directions == "all":
        return jnp.sum(g**2, axis=1)
    if directions == "z":
        return g[:, 2]**2
    if directions in ("helio_r", "helio_tan"):
        qhat = q / (jnp.linalg.norm(q, axis=1, keepdims=True) + 1e-6)
        r = jnp.sum(g * qhat, axis=1, keepdims=True)
        # The tangential part as a vector: |g|^2 - r^2 cancels badly when g is near radial.
        return jnp.sum((r if directions == "helio_r" else g - r * qhat)**2, axis=1)
    raise ValueError(f"unknown nobs_prior_directions {directions!r}: all, z, helio_r or helio_tan")


def _ln_n_values(log_selection_function_model, x, theta):
    """ln n = -ln selfn at the points x (M, 3), at the labels theta (M, d) or None; values only."""
    if theta is None:
        return -jax.vmap(log_selection_function_model)(x)
    return -jax.vmap(log_selection_function_model)(x, theta)


def _ln_n_kernel(log_selection_function_model, x, theta, sigma, eps):
    """ln (K * n)(x), K the Gaussian of per-point widths sigma (M, 3) in x alone (theta held at
    the point's own), by Monte Carlo over standard-normal offsets eps (M, k, 3): the log of
    the mean of n at x + sigma * eps_j. With eps None, ln n(x) itself."""
    if eps is None:
        return _ln_n_values(log_selection_function_model, x, theta)
    m, k = eps.shape[:2]
    y = (x[:, None, :] + sigma[:, None, :] * eps).reshape(m * k, 3)
    th = None if theta is None else jnp.repeat(theta, k, axis=0)
    lnn = _ln_n_values(log_selection_function_model, y, th).reshape(m, k)
    return jax.scipy.special.logsumexp(lnn, axis=1) - jnp.log(k)


def count_nll(log_selection_function_model, arrays, key, kernel_samples=0):
    """Per-star negative log-likelihood of the star positions in the count mask under ln n.

    Inside a mask where the completeness is constant, the observed positions are a Poisson
    process of intensity proportional to n, so conditional on their number they are draws
    from n / int_mask n. Per star,

        -sum_i w_i ln n_K(x_i) / sum_i w_i + ln mean_j n_K(u_j),

    x_i the stars, w_i their weights (0 pads an unused slot), u_j points uniform in the mask,
    whose mean estimates int_mask n / V. The second term makes it 0 for a uniform n and
    blind to the normalisation of n. With `kernel_samples` k > 0, n_K = K * n is n smoothed
    by a Gaussian of per-point widths (`_ln_n_kernel`, k offsets per point), so structure
    of n finer than the kernel does not enter. With θ, n(x, θ) at each point's θ; the uniform
    points carry the θ of random mask stars, which fixes the free normalisation of n(x | θ)
    across θ (a gauge of the CBE) and leaves n(x | θ) at each θ as the counts say.

    Args:
        arrays: (x (B, m, 3), w (B, m), theta_x (B, m, d) or None, sigma_x (B, m, 3) or None,
            u (B, mu, 3), theta_u (B, mu, d) or None, sigma_u (B, mu, 3) or None), the
            columns of `_count_columns` for a batch of rows.
        key: the PRNG key of the kernel's offsets (unused at k = 0).
    """
    xq, wq, tq, sq, xu, tu, su = arrays
    flat = lambda a, d: None if a is None else a.reshape(-1, d)
    d = None if tq is None else tq.shape[-1]
    xq, wq, tq, sq = flat(xq, 3), wq.reshape(-1), flat(tq, d), flat(sq, 3)
    xu, tu, su = flat(xu, 3), flat(tu, d), flat(su, 3)
    eps_q = eps_u = None
    if kernel_samples > 0:
        if sq is None or su is None:
            raise ValueError("a smoothed count term needs the kernel widths count_q_sigma and count_u_sigma")
        kq, ku = jax.random.split(key)
        eps_q = jax.random.normal(kq, (len(xq), kernel_samples, 3), dtype=xq.dtype)
        eps_u = jax.random.normal(ku, (len(xu), kernel_samples, 3), dtype=xu.dtype)
    lnq = _ln_n_kernel(log_selection_function_model, xq, tq, sq, eps_q)
    lnu = _ln_n_kernel(log_selection_function_model, xu, tu, su, eps_u)
    return (-jnp.sum(wq * lnq) / jnp.maximum(jnp.sum(wq), 1.0)
            + jax.scipy.special.logsumexp(lnu) - jnp.log(len(xu)))


def get_phi_loss(
    phi_model,
    frameshift_model,
    log_selection_function_model,
    q, p,
    dlnf_dq, dlnf_dp,
    alpha=1.0,
    beta=1.0,
    lambda_=1.0,
    lambda_selection_function=0.01,
    gamma=0.0,
    mu=0.0,
    l2_potential=0.01,
    l2_selection_function=0.01,
    l2_omega_poly=0.0,
    l2_omega_spline=0.0,
    lambda_nobs_grad=0.0,
    lambda_nobs_value=0.0,
    nobs_prior_directions="all",
    nobs_use_weights=True,
    lambda_counts=0.0,
    count_kernel_samples=0,
    cbe_weight=1.0,
    theta=None,
    force=None,
    nobs=None,
    counts=None,
    core=None,
):
    """
    Calculates the loss based on the collisionless Boltzmann equation (CBE).

    The core of the loss is to minimize `df/dt`, which should be zero for a
    stationary system. The loss includes several regularization terms.

    With `force` given, the n-only fit: the force is known at each sample, so `phi_model`
    is not used, and the terms that act on it (the density penalties and its l2) drop out.
    Only ln n (and any trainable frame parameter) is then fitted. On a mock, with the true
    force and frame, its residual is the part of the DF gradients' error that no n removes.

    Args:
        phi_model, frameshift_model: The model components.
        q, p: Position and momentum samples (N, 3).
        df_dq, df_dp: Gradients of the distribution function `f` w.r.t. q and p.
        alpha: Controls the transition from linear to log-like loss for the CBE term.
        lambda_: Strength of the penalty on negative mass densities.
        beta: Curvature of the negative mass density penalty.
        gamma: Strength of a linear penalty on positive mass densities.
        mu: Strength of a log-like penalty on positive mass densities.
        l2: Strength of L2 weight regularization on the `phi_model`.
        theta: (N, d) labels of the samples when the ln n network is ln n(x, θ). The CBE
            holds at each θ, so its gradient is taken in q at fixed θ.
        force: (N, 3) acceleration -dPhi/dq at each sample, in place of `phi_model`.
        nobs: (dlnn_obs_dq (N, 3), lnn_obs (N,), w (N,)), the observed density n_obs of the
            samples' spatial flows and a per-sample weight, for the n_obs prior below.
        lambda_nobs_grad, lambda_nobs_value, nobs_prior_directions, nobs_use_weights: the
            n_obs prior on ln n = -ln selfn, for the conditional fit (`ignore_nobs`), where
            ln n is otherwise free. Per sample,
                lambda_nobs_grad  * w * |D (dln n/dq - dln n_obs/dq)|^2
                lambda_nobs_value * w * (ln n - ln n_obs - c)^2,
            c the w-weighted batch mean of ln n - ln n_obs (the normalisation of n is free).
            D picks the components (`nobs_prior_directions`): "all", "z", "helio_r" (along
            q/|q|, q heliocentric) or "helio_tan" (orthogonal to it). The gradient form
            weighs a deviation of wavenumber k by k^2, so it is strict on short-wavelength
            bands and lenient on slow trends of the selection function. w = 1 everywhere
            with `nobs_use_weights` False. Note `lambda_selection_function`, which pulls
            ln selfn, and so ln n in the conditional fit, toward 0, a uniform n.
        lambda_counts, count_kernel_samples, counts: the count term, lambda_counts times
            `count_nll` of the star positions in a count mask (`counts` = (the batch's count
            columns, a PRNG key)), for the conditional fit. It is the positions' own
            likelihood where the completeness is constant, so it needs no selection function;
            along the CBE's degenerate directions of ln n (e.g. dPhi = -sigma_z^2 dln n for a
            Gaussian p(v | x)) it alone sets n. count_kernel_samples k > 0 smooths n by the
            columns' per-point Gaussian widths first (k offsets per point), so count noise
            finer than the kernel does not reach n and Phi. Like the l2 terms it is not in
            loss_noreg, which stays comparable with a fit without it.
        cbe_weight: factor on the CBE term; 0 fits ln n to the n_obs prior alone (phase 0).
        core: (N,) 1 for a sample inside the core volume, 0 outside it (a buffer). Every sample
            enters the loss, so Phi and ln n are fitted over the whole training volume, but the
            frame takes its gradient from the core samples alone: outside the core it is used as
            it is. So a buffer can constrain the second derivatives of Phi at the core's edge
            without the buffer's stars, whose gradients are the least reliable, moving the frame.
        l2_omega_poly: penalty l2_omega_poly * sum_k c_k^2 on the R-dependent coefficients of a
            differential frame (`FrameShift.omega_poly`), so on Omega's variation across the volume.
        l2_omega_spline: penalty l2_omega_spline * sum_j (c_{j+1} - 2 c_j + c_{j-1})^2 on the second differences
            of a spline frame's coefficients (`FrameShift.omega_spline`): it leaves a constant and a linear
            trend in Omega(R) free and damps curvature, so the knots can be dense and the penalty set the
            flexibility (a P-spline).
            Omega'(R) trades with the radial force through <L_z> Omega'(R),
            and the CBE term barely sees that direction. Like the l2 terms, it is not in loss_noreg.

    Returns:
        A tuple (total_loss, loss_without_regularization).
    """
    if force is None:
        phi_grads_fn = jax.vmap(calc_phi_derivatives, in_axes=(None, 0))
        dphi_dq, d2phi_dq2 = phi_grads_fn(phi_model, q)
    else:
        dphi_dq = -force
        lambda_ = mu = gamma = l2_potential = 0.0

    if frameshift_model is None:
        raise ValueError("frameshift_model cannot be None in get_phi_loss")
    u, w = frameshift_model(q, p)
    if core is not None:
        # u and w depend on the frame alone, so this stops the frame's gradient row by row.
        inside = core[:, None] > 0
        u = jnp.where(inside, u, jax.lax.stop_gradient(u))
        w = jnp.where(inside, w, jax.lax.stop_gradient(w))
    dlnf_dt_omega = jnp.sum((p - u) * dlnf_dq - (dphi_dq + w) * dlnf_dp, axis=1)
    null_hyp = dlnf_dt_omega

    if log_selection_function_model is not None:
        if theta is None:
            lnselfn_grads_fn = jax.vmap(calc_selfn_derivatives, in_axes=(None, 0))
            lnselfn, dlnselfn_dq = lnselfn_grads_fn(log_selection_function_model, q)
        else:
            lnselfn, dlnselfn_dq = _selfn_terms(log_selection_function_model, q, theta)

        null_hyp -= jnp.sum((p - u) * dlnselfn_dq, axis=1)

    if frameshift_model.diseq is not None:      # experimental terms (deeppot.disequilibrium); ln n = -ln selfn
        if core is not None:
            raise NotImplementedError("the disequilibrium terms are not written for a core volume")
        null_hyp = null_hyp + frameshift_model.diseq.rate(
            frameshift_model, q, p, dlnf_dq, dlnf_dp, None if log_selection_function_model is None else -dlnselfn_dq)

    likelihood = cbe_weight * jnp.arcsinh(alpha * jnp.abs(null_hyp)) / alpha

    if nobs is not None and log_selection_function_model is not None and (lambda_nobs_grad != 0 or lambda_nobs_value != 0):
        dlnn_obs_dq, lnn_obs, w_nobs = nobs      # w is taken: the frame's acceleration term
        if not nobs_use_weights:
            w_nobs = jnp.ones_like(lnn_obs)
        if lambda_nobs_grad != 0:
            # ln n = -ln selfn, so dln n/dq - dln n_obs/dq:
            likelihood = likelihood + lambda_nobs_grad * w_nobs * _project_sq(-dlnselfn_dq - dlnn_obs_dq, q, nobs_prior_directions)
        if lambda_nobs_value != 0:
            d = -lnselfn - lnn_obs
            c = jnp.sum(w_nobs * d) / (jnp.sum(w_nobs) + 1e-12)
            likelihood = likelihood + lambda_nobs_value * w_nobs * (d - c)**2

    # Punishing negative matter densities
    if lambda_ != 0:
        prior_neg = jnp.arcsinh(beta * jnp.clip(-d2phi_dq2, min=0.0)) / beta
        likelihood = likelihood + lambda_ * prior_neg

    if lambda_selection_function != 0 and log_selection_function_model is not None:
        likelihood += lambda_selection_function * lnselfn**2

    # Punishing positive matter densities
    if mu != 0:
        prior_pos = jnp.arcsinh(jnp.clip(d2phi_dq2, min=0.0))
        likelihood = likelihood + mu * prior_pos

    # Punishing positive matter densities linearly
    if gamma != 0:
        prior_pos = jnp.clip(d2phi_dq2, min=0.0)
        likelihood = likelihood + gamma * prior_pos

    # loss = jnp.log(jnp.mean(likelihood))
    loss = jnp.mean(likelihood)
    loss_noreg = loss
    if lambda_counts != 0 and counts is not None and log_selection_function_model is not None:
        loss += lambda_counts * count_nll(log_selection_function_model, *counts, kernel_samples=count_kernel_samples)

    def get_l2_loss(net, l2):
        """
        Calculates the L2 loss exclusively on the weights of eqx.nn.Linear instances.
        """
        potential_leaves = jax.tree_util.tree_leaves(
            net, is_leaf=lambda x: isinstance(x, eqx.nn.Linear)
        )
        linear_layers = [
            leaf for leaf in potential_leaves if isinstance(leaf, eqx.nn.Linear)
        ]
        weights = [layer.weight for layer in linear_layers]

        # Calculate the sum of squares.
        sum_of_squares = jnp.sum(jnp.array([jnp.sum(p**2) for p in weights]))
        # Count the total number of parameters in these weight matrices.
        param_count = jnp.sum(jnp.array([p.size for p in weights]))

        mean_of_squares = sum_of_squares / (param_count + 1e-8)
        penalty = l2 * mean_of_squares
        return penalty

    if l2_potential != 0:
        loss += get_l2_loss(phi_model.net, l2_potential)
    if l2_omega_poly != 0 and frameshift_model.omega_poly is not None:
        loss += l2_omega_poly * jnp.sum(frameshift_model.omega_poly**2)
    if l2_omega_spline != 0 and frameshift_model.omega_spline is not None:
        c = frameshift_model.omega_spline
        loss += l2_omega_spline * jnp.sum((c[2:] - 2 * c[1:-1] + c[:-2])**2)
    if log_selection_function_model is not None and l2_selection_function != 0:
        loss += get_l2_loss(log_selection_function_model.net, l2_selection_function)

    return loss, loss_noreg


@eqx.filter_value_and_grad(has_aux=True)
def loss_fn(params, static, batch, loss_params):
    model = eqx.combine(params, static)
    q, p, dlnf_dq, dlnf_dp, theta, force, nobs, core, counts = batch
    loss, loss_noreg = get_phi_loss(
        model.phi_model, model.frameshift_model, model.log_selection_function_model,
        q, p, dlnf_dq, dlnf_dp, **loss_params, theta=theta, force=force, nobs=nobs, counts=counts, core=core
    )
    return loss, loss_noreg

@eqx.filter_jit
def loss_fn_val(params, static, batch, loss_params):
    model = eqx.combine(params, static)
    q, p, dlnf_dq, dlnf_dp, theta, force, nobs, core, counts = batch
    loss, loss_noreg = get_phi_loss(
        model.phi_model, model.frameshift_model, model.log_selection_function_model,
        q, p, dlnf_dq, dlnf_dp, **loss_params, theta=theta, force=force, nobs=nobs, counts=counts, core=core
    )
    return loss, loss_noreg


@eqx.filter_jit
def _count_nll_jit(log_selection_function_model, arrays, key, kernel_samples):
    return count_nll(log_selection_function_model, arrays, key, kernel_samples=kernel_samples)

@eqx.filter_jit
def train_step(params, static, optimizer, opt_state, batch, loss_params, schedule_type, val_loss):
    (loss, loss_noreg), grads = loss_fn(params, static, batch, loss_params)
    if schedule_type == "step":
        # We additionally pass the validation loss to the scheduler
        updates, opt_state = optimizer.update(grads, opt_state, params, value=val_loss)
    else:
        updates, opt_state = optimizer.update(grads, opt_state, params)
    params = eqx.apply_updates(params, updates)
    return params, opt_state, loss, loss_noreg


def build_trainable_filter(model, train_selfn=False, train_phi=True, only_selfn=False):
    # start with the always-non-trainable names
    non_trainable_names = set(["scale", "pos_mean", "pos_std", "pos_encoder", "theta_mean", "theta_std"])

    # collect all foo for which foo_trainable is equal to False
    def collect_flags(path, leaf):
        final_key = path[-1]
        if isinstance(final_key, GetAttrKey):
            name = final_key.name
            if name.endswith("_trainable"):
                # robustly check for False (python bool, numpy.bool_, jax scalar, ...)
                if leaf is False:
                    base = name[:-len("_trainable")]
                    non_trainable_names.add(base)
        return leaf  # required by tree_map_with_path

    tree_map_with_path(collect_flags, model)
    print(f"Non-trainable parameter names: {non_trainable_names}")

    # produce the boolean filter pytree (True -> trainable)
    def filter_fn(path, leaf):
        # Phase 0 of the n_obs prior: ln n alone, the frame and Phi as they are.
        if only_selfn and not (path and isinstance(path[0], GetAttrKey) and path[0].name == 'log_selection_function_model'):
            return False
        # If train_selfn is False, then model.selfn and its leaves are not trained.
        if not train_selfn and path and isinstance(path[0], GetAttrKey) and path[0].name == 'log_selection_function_model':
            return False
        # An n-only fit (the force given per sample) leaves Phi as it was built.
        if not train_phi and path and isinstance(path[0], GetAttrKey) and path[0].name == 'phi_model':
            return False

        final_key = path[-1]
        if isinstance(final_key, GetAttrKey):
            name = final_key.name
            if name in non_trainable_names:
                return False
        # default: mark JAX arrays as trainable
        return isinstance(leaf, jax.Array)

    return tree_map_with_path(filter_fn, model)


def _nobs_columns(df_data, n_samples):
    """(dlnn_obs_dq, lnn_obs, w) for the n_obs prior, or None when the samples carry no n_obs."""
    if "dlnn_obs_dq" not in df_data:
        return None
    w = df_data.get("nobs_w")
    if w is None:
        w = np.ones(n_samples, dtype="f4")
    return (df_data["dlnn_obs_dq"], df_data["lnn_obs"], w)


COUNT_PROBE_ROWS = 16384    # rows of each split on which the count NLL is logged once per epoch


def _count_columns(df_data):
    """The count term's columns (`count_nll`'s arrays), or None when the samples carry none.

    Each row of the samples carries m star slots and mu uniform points of the count mask,
    unrelated to the row's own point, so that the rows' split, shuffling and batching
    carry the stars along: count_q (N, m, 3), count_q_w (N, m; default 1, 0 for an empty
    slot), count_u (N, mu, 3), and optionally count_q_theta / count_u_theta (N, ., d) and
    the kernel widths count_q_sigma / count_u_sigma (N, ., 3)."""
    if "count_q" not in df_data:
        return None
    q = df_data["count_q"]
    w = df_data.get("count_q_w")
    return (q, np.ones(q.shape[:2], dtype="f4") if w is None else w, df_data.get("count_q_theta"),
            df_data.get("count_q_sigma"), df_data["count_u"], df_data.get("count_u_theta"),
            df_data.get("count_u_sigma"))


def train_potential(
    key: jax.random.key,
    model: PotentialModel,
    optimizer: optax.GradientTransformation,
    schedule: optax.Schedule,
    schedule_type: str,
    lr_final: float,
    df_data: Dict[str, Array],
    n_epochs: int,
    batch_size: int,
    validation_frac: float = 0.25,
    checkpoint_frequency_epochs: int = 10,
    loss_params: Dict = None,
    loss_history=None,
    train_selfn=False,
    reset_lr=False,
    timeout_hours=None,
    ignore_nobs=False,
    only_selfn=False,
):
    """
    Fits a gravitational potential and optionally a frameshift.

    A `force` entry in `df_data` ((n, 3), the acceleration at each sample) makes it an
    n-only fit: that force stands in for Phi, which is not trained (`get_phi_loss`).
    `dlnn_obs_dq` and `lnn_obs` in `df_data` (n_obs of the spatial flows at the samples),
    with an optional weight `nobs_w`, feed the n_obs prior of `get_phi_loss`. With
    `only_selfn` only ln n trains (phase 0 of that prior). The `count_*` columns
    (`_count_columns`) feed the count term when `loss_params` has `lambda_counts`; its
    per-star NLL on COUNT_PROBE_ROWS rows of each split is then logged per epoch as
    `train_counts` and `val_counts`. A `core` column ((n,), 1 inside the core volume) keeps
    the frame's gradient to the core samples (`get_phi_loss`); the losses logged are over
    every sample.
    """
    if loss_history is None:
        loss_history = {'train': [], 'val': [], 'train_noreg': [], 'val_noreg': [], 'lr': []}
    n_samples = df_data["eta"].shape[0]
    n_dim = df_data["eta"].shape[1] // 2
    # The samples' labels θ, for a ln n(x, θ) network; None (an empty leaf) otherwise.
    theta = _theta_for(model, df_data.get("theta"))
    force = df_data.get("force")
    if force is not None:
        print("The force is given per sample: Phi is not trained.")
    # The count term acts on ln n alone: a phase that does not train ln n skips it.
    use_counts = (loss_params or {}).get("lambda_counts", 0) and (train_selfn or only_selfn)
    counts = _count_columns(df_data) if use_counts else None
    if counts is not None:
        sf = model.log_selection_function_model
        if sf is None:
            raise ValueError("the count term acts on the ln n network: build the potential with selection_function_opts")
        if (sf.theta_dim > 0) != (counts[2] is not None) or (counts[2] is None) != (counts[5] is None):
            raise ValueError(f"the ln n network takes {sf.theta_dim} theta columns: the count columns need "
                             "count_q_theta and count_u_theta exactly when it takes theta")
        print(f"Count term: {counts[0].shape[1]} star slots ({float(np.sum(counts[1])):,.0f} stars) and "
              f"{counts[4].shape[1]} uniform points per row, lambda_counts {loss_params['lambda_counts']}, "
              f"kernel samples {loss_params.get('count_kernel_samples', 0)}")

    key_g = "dlnp_deta" if ignore_nobs else "dlnf_deta"
    print("Fitting the potential only using f(v | x)." if ignore_nobs
          else "Fitting the potential using the full distribution function.")
    data = (
        df_data["eta"][:, :n_dim],
        df_data["eta"][:, n_dim:],
        df_data[key_g][:, :n_dim],
        df_data[key_g][:, n_dim:],
        theta,
        force,
        _nobs_columns(df_data, n_samples),
        df_data.get("core"),
        counts,     # last: `with_key` pairs it with the step's key
    )
    if df_data.get("core") is not None:
        print(f"Core volume: {float(np.mean(df_data['core'] > 0)):.3f} of the samples; the frame is fitted on them alone.")

    n_val = int(validation_frac * n_samples)
    n_train = n_samples - n_val
    val_data = jax.tree.map(lambda x: x[:n_val], data)
    train_data = jax.tree.map(lambda x: x[n_val:], data)
    if model.frameshift_model is not None and model.frameshift_model.diseq is not None:
        from deeppot import disequilibrium      # experimental: the local mean velocity, from the training rows
        model = disequilibrium.prepare(model, train_data[0], train_data[1])
    # The count term's kernel offsets are drawn afresh at each step from this key; the
    # logged NLL uses fixed offsets, so that its epochs compare.
    count_key, probe_key = jax.random.split(jax.random.fold_in(key, 1))
    with_key = lambda b, k: b if counts is None else (*b[:-1], (b[-1], k))
    if counts is not None:
        probes = {s: jax.tree.map(lambda x: jnp.asarray(x[:COUNT_PROBE_ROWS]), d[-1])
                  for s, d in (("train", train_data), ("val", val_data))}

    # We partition the model into the trainable and non-trainable parts.
    # First we collect a list of every non-trainable parameter based on the _trainable flag
    # The way it's currently set up can be vulnerable to edge cases where there are multiple
    # parameters which have the same name...
    filter_spec = build_trainable_filter(model, train_selfn=train_selfn or only_selfn, train_phi=force is None,
                                         only_selfn=only_selfn)
    params, static = eqx.partition(model, filter_spec=filter_spec)

    opt_state = optimizer.init(params)
    steps_per_epoch = n_train // batch_size
    val_batch_size = n_val * batch_size // n_train

    print("Starting potential model training...")
    print(f"Number of trainable parameters: {model.count_parameters()}")
    print(f"Number of steps per epoch: {steps_per_epoch}, Batch size: {batch_size}")
    print(f"Number of epochs: {n_epochs}, Total training samples: {n_train}")
    start_epoch = len(loss_history['lr'])
    step = start_epoch * steps_per_epoch  # Continue from previous step if resuming
    if reset_lr:
        step = 0

    epoch_seconds = []  # for the timeout: the first holds the JIT compile
    for epoch in (pbar := trange(n_epochs)):
        t_epoch = time.perf_counter()
        key, subkey = jax.random.split(key)
        perms = jax.random.permutation(subkey, n_train)
        train_data_shuffled = jax.tree.map(lambda x: x[perms], train_data)

        epoch_loss, epoch_loss_noreg, epoch_lr = [], [], []
        epoch_val_loss, epoch_val_loss_noreg = [], []
        for i in range(steps_per_epoch):
            step_key = jax.random.fold_in(count_key, step)
            val_batch = jax.tree.map(lambda x: x[i*val_batch_size:(i+1)*val_batch_size], val_data)
            val_loss, val_loss_noreg = loss_fn_val(
                params, static,
                with_key(val_batch, step_key),
                loss_params
            )
            epoch_val_loss.append(val_loss.item())
            epoch_val_loss_noreg.append(val_loss_noreg.item())

            batch = with_key(jax.tree.map(lambda x: x[i*batch_size:(i+1)*batch_size], train_data_shuffled), step_key)
            params, opt_state, loss, loss_noreg = train_step(params, static, optimizer, opt_state, batch, loss_params, schedule_type, jnp.array(val_loss))
            epoch_loss.append(loss.item())
            epoch_loss_noreg.append(loss_noreg.item())

            if schedule_type == "step":
                lr = float(schedule(step)) * optax.tree.get(opt_state, "scale")
                epoch_lr.append(float(lr))
            else:
                lr = float(schedule(step))
                epoch_lr.append(lr)

            step += 1

        loss_history['train'].append(np.mean(epoch_loss))
        loss_history['train_noreg'].append(np.mean(epoch_loss_noreg))
        loss_history['val'].append(np.mean(epoch_val_loss))
        loss_history['val_noreg'].append(np.mean(epoch_val_loss_noreg))
        loss_history['lr'].append(np.mean(epoch_lr))
        # We also append every scalar trainable parameter's value to the history
        model_snapshot = eqx.combine(params, static)
        # Get the current values of trainable scalar parameters
        trainable_params_snapshot = get_trainable_scalar_history(model_snapshot)
        for name, value in trainable_params_snapshot.items():
            if name not in loss_history:
                loss_history[name] = []  # Initialize list if not present
            loss_history[name].append(value)
        if counts is not None:
            for s, arrays in probes.items():
                nll = _count_nll_jit(model_snapshot.log_selection_function_model, arrays, probe_key,
                                     loss_params.get("count_kernel_samples", 0))
                loss_history.setdefault(f"{s}_counts", []).append(float(nll))

        pbar.set_description(
            f"Epoch {epoch+1}/{n_epochs} | "
            f"Train: {loss_history['train'][-1]:.4f} | "
            f"Val: {loss_history['val'][-1]:.4f} | "
            f"lr: {loss_history['lr'][-1]:.4f}"
        )

        if checkpoint_frequency_epochs > 0 and epoch > 0 and epoch % checkpoint_frequency_epochs == 0:
            model = eqx.combine(params, static)
            model = model.save(loss_history)
            params, static = eqx.partition(model, filter_spec=filter_spec)

        if schedule_type == "step" and loss_history['lr'][-1] < lr_final:
            print("Early stopping triggered.")
            break

        # Stop if the projected training time is too long.
        epoch_seconds.append(time.perf_counter() - t_epoch)
        if timeout_hours is not None:
            projected = utils.projected_training_seconds(epoch_seconds, 0.0, epoch + 1, n_epochs)
            if projected is not None and projected > timeout_hours * 3600:
                print(f"Timeout limit reached: projected {projected / 3600:.2f} h of training "
                      f"exceeds {timeout_hours:.2f} h. Stopping training.")
                return model, None

    model = eqx.combine(params, static)
    model = model.save(loss_history)
    return model, loss_history


def main():
    key = jax.random.PRNGKey(42)
    phi_params = {'n_dim': 3, 'depth': 3, 'width': 64}
    model = PhiNN(key, **phi_params)

    model(jnp.array([1.0, 0.0, 0.0]))

if __name__ == "__main__":
    main()
