"""The B and N axes are flattened only at the learned dynamics boundary."""

import torch
from torch import nn
from models.single_agent_world_model import PhysicalState


class MultiAgentWorldModel(nn.Module):
    def __init__(self, single, relations=None):
        super().__init__()
        self.single = single
        self.relations = relations

    def step(self, state, action, context=None, agent_mask=None):
        if state.rep.ndim != 3 or state.aux.ndim != 3 or action.ndim != 3:
            raise ValueError("State and action must carry explicit [batch, agent, feature] axes")
        b, n, d = state.rep.shape
        if b == 0 or n == 0:
            raise ValueError("Batch and agent axes must be nonempty")
        if state.aux.shape != (b, n, 7) or action.shape != (b, n, self.single.dynamics.num_actions):
            raise ValueError("Auxiliary state and action dimensions must match each agent")
        if d != self.single.dynamics.num_rep_state:
            raise ValueError("Unexpected dynamics state feature width")
        if context is None or context.shape != (b, n, self.single.context_dim):
            raise ValueError("Pass the real per-agent simulation context with shape [B,N,C]")
        if agent_mask is not None:
            if agent_mask.shape != (b, n) or agent_mask.dtype != torch.bool:
                raise ValueError("agent_mask must be bool [B,N]")
            mask = agent_mask.unsqueeze(-1)
            # Keep inactive rows finite on the original quaternion and rotation path.
            neutral_aux = torch.zeros_like(state.aux)
            neutral_aux[..., 3] = 1.0
            inputs = PhysicalState(torch.where(mask, state.rep, 0),
                                   torch.where(mask, state.aux, neutral_aux))
            live_action = torch.where(mask, action, 0)
            live_context = torch.where(mask, context, 0)
        else:
            inputs, live_action, live_context = state, action, context

        native = self.single(
            PhysicalState(inputs.rep.reshape(b*n, d), inputs.aux.reshape(b*n, 7)),
            live_action.reshape(b*n, -1),
            live_context.reshape(b*n, -1),
        )
        result = PhysicalState(native.rep.reshape(b, n, d), native.aux.reshape(b, n, 7))
        if agent_mask is None:
            return result
        return PhysicalState(torch.where(mask, result.rep, state.rep),
                             torch.where(mask, result.aux, state.aux))

    def imagine(self, initial_state, action_sequence, context=None, agent_mask=None):
        if action_sequence.ndim != 4 or action_sequence.shape[1:3] != initial_state.rep.shape[:2]:
            raise ValueError("action_sequence must be time-major [H,B,N,A]")
        if context is None:
            raise ValueError("Original dynamics require per-agent simulation context")
        state = initial_state
        trajectory = [state]
        for action in action_sequence.unbind(0):
            state = self.step(state, action, context, agent_mask)
            trajectory.append(state)
        return PhysicalState(torch.stack([s.rep for s in trajectory]),
                             torch.stack([s.aux for s in trajectory]))

    def encode_relations(self, state, agent_mask=None, reference=None):
        if self.relations is None:
            raise NotImplementedError("No relation encoder was attached")
        return self.relations(state, agent_mask, reference)

    def predict_observation(self, state, context=None):
        raise NotImplementedError("Use a task adapter with G1 IK, previous action and sensor history")

    def predict_reward(self, state, action, task_context):
        raise NotImplementedError("Use explicit native motion tracking or the E01 team task")

    def predict_continuation(self, state, task_context):
        raise NotImplementedError("Continuation is reference/task-specific")

