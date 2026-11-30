# SPDX-License-Identifier: Apache-2.0
"""Opt-in H3 tile decode graphs; tiling, collectives and output processing stay eager."""

import os
from contextlib import contextmanager, nullcontext

import torch
from torch import nn

from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
    BaseBreakableCudaGraphRunner,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3VideoVAE
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.attention import (
    Attention,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


class _TileDecoder(nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.post_quant_conv = vae.post_quant_conv
        self.decoder = vae.decoder

    def forward(self, z):
        return self.decoder(self.post_quant_conv(z))


class _TileGraphRunner(BaseBreakableCudaGraphRunner):
    capture_enabled = False
    capture_failed = False

    @torch.no_grad()
    def capture(self, **kwargs):
        # Unlike the generic runner, never resume eager execution after a failed
        # NPUGraph capture: torch_npu allocator/capture state may be invalid.
        key = self._signature(kwargs)
        if key in self.entries:
            return True
        try:
            entry = self._capture(kwargs, key)
        except Exception as exc:
            self.capture_failed = True
            raise RuntimeError(
                "MiniMax H3 VAE NPU graph capture failed. Restart the server; "
                "use --minimax-h3-vae-npu-graph-mode piecewise to leave attention "
                "eager, or --enable-minimax-h3-vae-npu-graph false to disable capture."
            ) from exc
        self.entries[key] = entry
        return True

    def __call__(self, **kwargs):
        if self.capture_failed:
            raise RuntimeError("VAE NPU graph capture previously failed; restart the server")
        return super().__call__(**kwargs)

    def _should_capture_on_call(self, key):
        # Keep the first warmup buckets, rather than continually capturing and
        # evicting full-tile activation pools when a request has many shapes.
        return self.capture_enabled and len(self.entries) < self.max_entries

    def _signature(self, kwargs):
        return super()._signature(kwargs) + (
            (
                "vae_autocast",
                (torch.is_autocast_enabled("npu"), torch.get_autocast_dtype("npu")),
            ),
        )

    def _tp_graph_capture(self):
        # Each rank decodes independent full tiles. No TP collectives here.
        return nullcontext()

    def _capture(self, kwargs, key):
        entry = super()._capture(kwargs, key)
        # The decoder has a single-shape RoPE cache. A later tile shape replaces
        # it, while earlier graphs still reference its storage.
        entry.offload_keepalive.append(self.transformer.decoder._rotary_pos_emb_cache)
        return entry

    def replay(self, entry, kwargs):
        if not getattr(self, "_replay_logged", False):
            logger.info("MiniMax H3 VAE NPU graph replay started")
            self._replay_logged = True
        return super().replay(entry, kwargs)


def _weight_signature(module):
    # A graph references storage, not the current Python parameter object.
    return tuple(
        (name, tensor.data_ptr(), tuple(tensor.shape), tensor.dtype, tensor.device)
        for name, tensor in (
            *module.named_parameters(),
            *module.named_buffers(),
        )
    )


@contextmanager
def use_minimax_h3_vae_npu_graph(vae, *, enabled, is_warmup, residency, mode="full"):
    if not enabled:
        yield
        return
    if not current_platform.is_npu() or type(vae) is not MiniMaxH3VideoVAE:
        raise ValueError("VAE NPU graphs require the native MiniMax H3 video VAE")
    if residency != "resident":
        raise ValueError("VAE NPU graphs require --component-residency video_vae=resident")
    if vae.training:
        raise ValueError("VAE NPU graphs require eval mode")
    if mode not in ("full", "piecewise"):
        raise ValueError("VAE NPU graph mode must be full or piecewise")
    if os.environ.get("TASK_QUEUE_ENABLE") == "2":
        raise ValueError("VAE NPU graphs require TASK_QUEUE_ENABLE=0 or 1; restart with it set")
    if os.environ.get("ASCEND_LAUNCH_BLOCKING") == "1":
        raise ValueError("VAE NPU graphs require ASCEND_LAUNCH_BLOCKING unset or 0")

    # Set up after residency acquisition and decode-dtype preparation. Keeping
    # the runner outside nn.Module's child tree avoids duplicate state_dict keys.
    adapter = _TileDecoder(vae)
    signature = (mode, _weight_signature(adapter))
    state = vae.__dict__.get("_npu_tile_graph_state")
    if state is not None and state[1].capture_failed:
        raise RuntimeError("VAE NPU graph capture previously failed; restart the server")
    if state is not None and state[0] != signature:
        state[1].reset(disabled_reason="VAE weight storage changed")
        state = None
    if state is None:
        device = next(adapter.parameters()).device
        runner = _TileGraphRunner(adapter, device)
        # A deliberately small bound: each graph owns full tile activations.
        runner.max_entries = 4
        state = (signature, runner)
        vae.__dict__["_npu_tile_graph_state"] = state
        logger.info(
            "MiniMax H3 VAE NPU graphs enabled: %s; attention %s",
            mode,
            "captured" if mode == "full" else "eager",
        )
    runner = state[1]
    runner.capture_enabled = bool(is_warmup)
    # All native tile/window scheduling keeps
    # calling the same entry point, but only the tile's neural network is graphed.
    previous_decode = vae.__dict__.get("decode")
    attention_modes = [
        (module, module.npu_graph_eager_attention)
        for module in vae.decoder.modules()
        if isinstance(module, Attention)
    ]
    for module, _ in attention_modes:
        module.npu_graph_eager_attention = mode == "piecewise"
    vae.decode = lambda z: runner(z=z)
    try:
        yield
    finally:
        for module, previous_mode in attention_modes:
            module.npu_graph_eager_attention = previous_mode
        if previous_decode is None:
            del vae.decode
        else:
            vae.decode = previous_decode
        runner.capture_enabled = False
        if is_warmup:
            logger.info(
                "MiniMax H3 VAE NPU graphs: %d captured tile shapes", len(runner.entries)
            )
            if not runner.entries and not runner.capture_failed:
                logger.warning("No VAE tile graphs captured; decode will run eager")
