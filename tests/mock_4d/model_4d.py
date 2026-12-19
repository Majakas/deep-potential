"""4D analog of ConditionalPhaseSpaceFlow.

The reference `ConditionalPhaseSpaceFlow` (deeppot.flow_ot_flow_matching_conditional)
hardcodes dim=6 (3 positions + 3 velocities). For the 4D mock we model
    f(x, y, vx, vy) = n(x, y) * p(vx, vy | x, y)
with a 2D spatial flow and a 2D conditional velocity flow.

We reuse the dimension-agnostic `NormalizingFlow` wrapper from the reference code; only the
container that splits position/velocity needs a 4D version. The nested module structure is
identical to the reference (`spatial_flow.flow.bijection[0].dynamics_net`, etc.) so the
shared training loop `flow_matching_conditional.train_flow_matching_model` works unchanged.
"""
import re
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray
import equinox as eqx

from deeppot.flow_ot_flow_matching_conditional import NormalizingFlow

POS_DIM = 2
VEL_DIM = 2
DIM = POS_DIM + VEL_DIM


class ConditionalPhaseSpaceFlow4D(eqx.Module):
    """f(x, v) = n(x) * f(v | x) for a 4D phase space (2D positions + 2D velocities)."""

    spatial_flow: NormalizingFlow
    conditional_velocity_flow: NormalizingFlow
    checkpoint_index: int
    model_dir: str = eqx.field(static=True, default="")
    metadata: Dict[str, Any] = eqx.field(static=True)

    def __init__(self, key: PRNGKeyArray, data_mean: Array, data_std: Array,
                 spatial_vf_params: dict, conditional_vf_params: dict,
                 model_dir: Optional[str] = None, checkpoint_index: int = 0):

        if data_mean.shape[0] != DIM or data_std.shape[0] != DIM:
            raise ValueError(f"data_mean and data_std must be {DIM}-dimensional.")

        key_spatial, key_velocity = jax.random.split(key)

        pos_mean, vel_mean = data_mean[:POS_DIM], data_mean[POS_DIM:]
        pos_std, vel_std = data_std[:POS_DIM], data_std[POS_DIM:]

        self.spatial_flow = NormalizingFlow(
            key_spatial, dim=POS_DIM, data_mean=pos_mean, data_std=pos_std,
            vector_field_params=spatial_vf_params, cond_dim=0,
        )
        self.conditional_velocity_flow = NormalizingFlow(
            key_velocity, dim=VEL_DIM, data_mean=vel_mean, data_std=vel_std,
            vector_field_params=conditional_vf_params, cond_dim=POS_DIM,
            cond_mean=pos_mean, cond_std=pos_std,
        )

        self.checkpoint_index = checkpoint_index
        self.model_dir = model_dir
        self.metadata = {
            'creation_date': datetime.now().isoformat(),
            'input_dim': DIM,
            'num_parameters': self.count_parameters(),
            'spatial_vf_params': spatial_vf_params,
            'conditional_vf_params': conditional_vf_params,
        }

    def count_parameters(self):
        return self.spatial_flow.count_parameters() + self.conditional_velocity_flow.count_parameters()

    # --- Density ---
    def log_prob(self, eta: Array) -> Array:
        """Log probability of 4D phase-space point(s) eta = (x, y, vx, vy)."""
        x, v = eta[..., :POS_DIM], eta[..., POS_DIM:]
        log_prob_x = self.spatial_flow.log_prob(x)
        log_prob_v_given_x = self.conditional_velocity_flow.log_prob(v, condition=x)
        return log_prob_x + log_prob_v_given_x

    def log_prob_position(self, x: Array) -> Array:
        return self.spatial_flow.log_prob(x)

    def log_prob_velocity_given_position(self, v: Array, x: Array) -> Array:
        return self.conditional_velocity_flow.log_prob(v, condition=x)

    # --- Sampling ---
    @eqx.filter_jit
    def sample(self, key: PRNGKeyArray, num_samples: int) -> Array:
        key_x, key_v = jax.random.split(key)
        x_samples = self.spatial_flow.sample(key_x, num_samples)
        v_samples = self.conditional_velocity_flow.sample(key_v, num_samples, condition=x_samples)
        return jnp.concatenate([x_samples, v_samples], axis=-1)

    # --- Persistence (mirrors the reference interface) ---
    def save(self, save_prefix: str = "flow", loss_history: Optional[dict] = None):
        path = Path(self.model_dir)
        path.mkdir(parents=True, exist_ok=True)
        eqx.tree_serialise_leaves(path / f"{save_prefix}-{self.checkpoint_index}_model.eqx", self)

        if loss_history is not None:
            with open(path / f"{save_prefix}-{self.checkpoint_index}_loss.json", "w") as f:
                json.dump(loss_history, f, indent=2)

        with open(path / "metadata.json", "w") as f:
            json.dump(self.metadata, f, indent=2)

        return eqx.tree_at(lambda tree: tree.checkpoint_index, self, self.checkpoint_index + 1)

    @classmethod
    def load(cls, model_dir: str, load_index: int = -1, load_prefix: str = "flow", load_history: bool = False):
        model_dir = Path(model_dir)
        with open(model_dir / "metadata.json", 'r') as f:
            metadata = json.load(f)

        empty_model = cls(
            key=jax.random.key(0),
            data_mean=jnp.zeros(DIM), data_std=jnp.ones(DIM),
            spatial_vf_params=metadata['spatial_vf_params'],
            conditional_vf_params=metadata['conditional_vf_params'],
            model_dir=str(model_dir),
        )

        if load_index == -1:
            model_files = list(model_dir.glob(f"{load_prefix}-*_model.eqx"))
            if not model_files:
                raise FileNotFoundError(f"No model files with prefix '{load_prefix}-' in {model_dir}")
            indices = [int(re.search(r'-(\d+)_model.eqx', str(f)).group(1)) for f in model_files]
            load_index = max(indices)

        model_file = model_dir / f"{load_prefix}-{load_index}_model.eqx"
        model = eqx.tree_deserialise_leaves(model_file, like=empty_model)
        model.metadata.update(metadata)

        loss_history = None
        if load_history:
            history_file = model_dir / f"{load_prefix}-{load_index}_loss.json"
            if history_file.exists():
                with open(history_file, 'r') as f:
                    loss_history = json.load(f)
        return model, loss_history
