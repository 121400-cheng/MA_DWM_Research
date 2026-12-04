"""In-place restore for the current Warp allocation and this one task."""

from collections.abc import Mapping
import dataclasses
import random

import numpy as np
import torch
import warp as wp


def arrays(obj, prefix="data"):
    if isinstance(obj, wp.array):
        if obj.size:
            yield prefix, obj
    elif dataclasses.is_dataclass(obj):
        for field in dataclasses.fields(obj):
            yield from arrays(getattr(obj, field.name), f"{prefix}.{field.name}")


class SimulatorSnapshot:
    def __init__(self, replay):
        self.replay = replay
        base = replay.base
        torch.cuda.synchronize()
        self.warp = [(name, arr, wp.clone(arr)) for name,arr in arrays(base.sim.wp_data)]
        blocks = {
            "base": base,
            "command": replay.cmd,
            "command_manager": base.command_manager,
            "action_manager": base.action_manager,
            "termination_manager": base.termination_manager,
            "reward_manager": base.reward_manager,
        }
        for name, term in base.action_manager._terms.items():
            blocks[f"action.{name}"] = term
        self.tensor = []
        self.scalars = []
        identities = set()
        for path, obj in blocks.items():
            for name, value in vars(obj).items():
                self._save(obj, path, name, value, identities)
        self.rng = (torch.get_rng_state(), torch.cuda.get_rng_state(), random.getstate(), np.random.get_state())
        torch.cuda.synchronize()

    def _save(self, obj, path, key, value, identities):
        if isinstance(value, torch.Tensor) and id(value) not in identities:
            self.tensor.append((f"{path}.{key}", obj, key, value.clone()))
            identities.add(id(value))
        elif isinstance(value, Mapping):
            for k, v in value.items():
                if isinstance(v, torch.Tensor):
                    self._save(value, f"{path}.{key}", k, v, identities)
        elif key in ("common_step_counter", "_sim_step_counter", "_pending_forward", "_step_count"):
            self.scalars.append((obj,key,value))

    def restore(self):
        torch.cuda.synchronize()
        for _, dst, src in self.warp:
            wp.copy(dst, src)
        for _, obj, key, src in self.tensor:
            dst = obj[key] if isinstance(obj, Mapping) else getattr(obj, key)
            dst.copy_(src)
        for obj,key,value in self.scalars:
            setattr(obj,key,value)
        cpu, gpu, py, numpy = self.rng
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu)
        random.setstate(py)
        np.random.set_state(numpy)
        self.replay.base.sim._notify_data_changed()
        self.replay.base.observation_manager._obs_buffer = None
        torch.cuda.synchronize()
        return self.replay.env.get_observations()
