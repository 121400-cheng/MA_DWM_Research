"""CUDA end-to-end call timing with explicit synchronization."""

from statistics import median, quantiles
from time import perf_counter
import torch

from evaluation.multi_agent_consistency import scenario
from models.single_agent_world_model import PhysicalState


@torch.no_grad()
def evaluate(multi, fixture, cfg):
    rows = []
    device = fixture["context"].device
    count = sum(p.numel() for p in multi.parameters())
    parameter_bytes = sum(p.numel()*p.element_size() for p in multi.parameters())
    for n in cfg["counts"]:
        state, actions, context, _ = scenario(fixture, n, b=1)
        action = actions[0]

        def sequential():
            output = [multi.single(PhysicalState(state.rep[:, j], state.aux[:, j]),
                                   action[:, j], context[:, j]) for j in range(n)]
            return PhysicalState(*(torch.stack(parts, dim=1) for parts in zip(*output)))

        for name, method in (("B0_B1_native_loop", sequential),
                             ("B2_shared_batch", lambda: multi.step(state, action, context))):
            for _ in range(cfg["profile"]["warmup"]):
                method()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            baseline = torch.cuda.memory_allocated(device)
            times = []
            for _ in range(cfg["profile"]["samples"]):
                start = perf_counter()
                method()
                torch.cuda.synchronize(device)
                times.append((perf_counter() - start)*1000)
            peak = torch.cuda.max_memory_allocated(device) - baseline
            rows.append({"agents": n, "method": name, "batch": 1,
                         "samples": len(times), "median_ms": median(times),
                         "p95_ms": quantiles(times, n=20)[-1], "params": count,
                         "parameter_bytes": parameter_bytes, "peak_incremental_allocated_bytes": peak})
    return rows
