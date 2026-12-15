"""Reduce ZeRO-2 hook overhead for NomosWAM's non-reentrant backward graphs."""

from contextlib import contextmanager
from functools import wraps


def per_graph_count(count, current_task):
    """Cache only within one autograd task and only for the same fixed parameter list."""
    last_task, last_params, value = None, None, None

    @wraps(count)
    def counted(parameters):
        nonlocal last_task, last_params, value
        task = current_task()
        if task < 0:
            return count(parameters)
        if task != last_task or parameters is not last_params:
            value = count(parameters)
            last_task, last_params = task, parameters
        return value

    return counted


@contextmanager
def zero_backward(enabled):
    """0.18.5 rescans the same parameter list once for every trainable tensor.

    All model checkpoint calls use use_reentrant=False. The set of participating
    leaves is fixed for a graph task. Let DeepSpeed compute the real count once,
    including unused leaves. Never reuse that result across microbatches.
    """
    if not enabled:
        yield
        return

    import deepspeed
    import torch
    from deepspeed.runtime.zero import stage_1_and_2

    count = getattr(stage_1_and_2, "count_used_parameters_in_backward", None)
    current_task = getattr(torch._C, "_current_graph_task_id", None)
    if deepspeed.__version__ != "0.18.5" or not count or not current_task:
        yield
        return
    stage_1_and_2.count_used_parameters_in_backward = per_graph_count(count, current_task)
    try:
        yield
    finally:
        stage_1_and_2.count_used_parameters_in_backward = count
