# SPDX-License-Identifier: Apache-2.0
"""Original TAEHV decode with optional full-time spatial parallelism.

The optional upstream ``taehv`` module must be importable by the server.
Input is normalized DiT latent space; output is RGB [0, 1], bypassing
the native VAE's latent and pixel normalization. Serial mode matches PR #37998.
Spatial mode returns the assembled video only on the decode group root.
"""

import math
import os

import torch
from torch import nn

from sglang.multimodal_gen.runtime.distributed import (
    get_decode_parallel_group_coordinator,
    get_replica_group,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


# The standard taeh3 decoder has spatial radius <18 latent pixels:
# conv+9 convs at scale1, 10 convs at scale1/2, 10 at1/4, 2 at1/8.
# Keep20 for nearest-upsample alignment. Pixel shuffle adds no spatial taps.
# Halo context is discarded, not blended: retained cores partition the canvas.
_TAEH3_TILE_HALO = 20
_TAEH3_SPATIAL_SCALE = 16


def _spatial_tiles(height, width, world):
    """At most one nonempty core per rank; minimize the largest halo input."""
    choices = []
    for rows in range(1, min(height, world) + 1):
        for cols in range(1, min(width, world // rows) + 1):
            ys = [i * height // rows for i in range(rows + 1)]
            xs = [i * width // cols for i in range(cols + 1)]
            read_h = max(
                min(height, y1 + _TAEH3_TILE_HALO) - max(0, y0 - _TAEH3_TILE_HALO)
                for y0, y1 in zip(ys, ys[1:])
            )
            read_w = max(
                min(width, x1 + _TAEH3_TILE_HALO) - max(0, x0 - _TAEH3_TILE_HALO)
                for x0, x1 in zip(xs, xs[1:])
            )
            aspect = abs(math.log((height / rows) / (width / cols)))
            choices.append(((-rows * cols, read_h * read_w, aspect), ys, xs))
    _, ys, xs = min(choices, key=lambda choice: choice[0])
    tiles = [
        (y0, y1, x0, x1)
        for y0, y1 in zip(ys, ys[1:])
        for x0, x1 in zip(xs, xs[1:])
    ]
    return tiles, len(ys) - 1, len(xs) - 1


class MiniMaxH3TinyDecoder(nn.Module):
    def __init__(self, checkpoint_path, *, spatial_parallel=False):
        super().__init__()
        try:
            from taehv import TAEHV
        except ImportError as exc:
            raise RuntimeError(
                "TAEH3 requires the original taehv.py module from "
                "https://github.com/madebyollin/taehv. Add its directory to "
                "PYTHONPATH before starting the server."
            ) from exc
        self.taehv = TAEHV(checkpoint_path=checkpoint_path, arch_name="taeh3")
        self.spatial_parallel = spatial_parallel

    def _decode_full(self, z):
        latents_ntchw = z.transpose(1, 2).to(dtype=next(self.parameters()).dtype)
        frames_ntchw = self.taehv.decode_video(
            latents_ntchw,
            parallel=True,
            show_progress_bar=False,
        )
        if not isinstance(frames_ntchw, torch.Tensor):
            raise TypeError("TAEHV.decode_video must return a tensor")
        return frames_ntchw.transpose(1, 2)

    def _decode_spatial(self, z):
        group = get_decode_parallel_group_coordinator()
        if group.ranks[0] != get_replica_group().ranks[0]:
            raise ValueError("TAEH3 decode root must match the replica output rank")
        rank = group.rank_in_group
        batch, _, _, height, width = z.shape
        tiles, rows, cols = _spatial_tiles(height, width, group.world_size)
        if rank == 0:
            logger.info(
                "TAEH3 spatial decode: %dx%d grid across %d ranks, "
                "halo=%d latent pixels, full temporal context; RGB assembled on rank0",
                rows,
                cols,
                group.world_size,
                _TAEH3_TILE_HALO,
            )
        core = None
        if rank < len(tiles):
            y0, y1, x0, x1 = tiles[rank]
            ry0 = max(0, y0 - _TAEH3_TILE_HALO)
            ry1 = min(height, y1 + _TAEH3_TILE_HALO)
            rx0 = max(0, x0 - _TAEH3_TILE_HALO)
            rx1 = min(width, x1 + _TAEH3_TILE_HALO)
            decoded = self._decode_full(z[..., ry0:ry1, rx0:rx1].contiguous())
            scale = _TAEH3_SPATIAL_SCALE
            if decoded.shape[-2:] != ((ry1 - ry0) * scale, (rx1 - rx0) * scale):
                raise ValueError("TAEH3 spatial decode requires the standard 16x decoder")
            # Own the core, so it cannot keep the large halo output alive.
            core = decoded[
                ...,
                (y0 - ry0) * scale : (y1 - ry0) * scale,
                (x0 - rx0) * scale : (x1 - rx0) * scale,
            ].clone(memory_format=torch.contiguous_format)
            del decoded

        # A small CPU metadata broadcast; RGB itself travels only owner->root.
        metadata = (int(core.shape[2]), core.dtype) if rank == 0 else None
        frames_t, dtype = group.broadcast_object(metadata, src=0)
        if rank != 0:
            if core is not None:
                if core.shape[2] != frames_t or core.dtype != dtype:
                    raise ValueError("TAEH3 tile outputs disagree on frame count or dtype")
                group.send(core, dst=0)
            return None

        scale = _TAEH3_SPATIAL_SCALE
        frames = z.new_empty(
            (batch, 3, frames_t, height * scale, width * scale), dtype=dtype
        )
        for owner, (y0, y1, x0, x1) in enumerate(tiles):
            if owner == 0:
                tile = core
            else:
                tile = group.recv(
                    torch.Size(
                        (batch, 3, frames_t, (y1 - y0) * scale, (x1 - x0) * scale)
                    ),
                    dtype=dtype,
                    src=owner,
                )
            frames[..., y0 * scale : y1 * scale, x0 * scale : x1 * scale].copy_(tile)
            del tile
            if owner == 0:
                core = None
        return frames

    @torch.no_grad()
    def decode(self, z, on_frames=None):
        if z.ndim != 5 or z.shape[1] != 24 or min(z.shape) < 1:
            raise ValueError("TAEH3 expects nonempty normalized latents [B,24,T,H,W]")
        if self.spatial_parallel and model_parallel_is_initialized():
            frames = self._decode_spatial(z)
        else:
            frames = self._decode_full(z)
        if on_frames is not None and frames is not None:
            on_frames(frames)
        return frames


def load_minimax_h3_taeh3_decoder(vae, path):
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3VideoVAE

    if type(vae) is not MiniMaxH3VideoVAE or vae.vit_decoder_2d:
        raise ValueError("TAEH3 requires the native MiniMax H3 VIDEO VAE")
    path = os.path.realpath(os.path.expanduser(path))
    decoder = MiniMaxH3TinyDecoder(
        path, spatial_parallel=vae.sglang_config.taehv_spatial_parallel
    ).eval().requires_grad_(False)
    vae.taeh3_decoder = decoder.to(device=next(vae.parameters()).device)
    # Preserve the original reference encoder; remove unused heavy decode weights.
    vae.decoder = nn.Identity()
    vae.post_quant_conv = nn.Identity()
    logger.info(
        "MiniMax H3 TAEH3 decoder loaded from %s; original TAEHV parallel=True; "
        "original encoder retained; spatial parallel=%s",
        path,
        decoder.spatial_parallel,
    )
