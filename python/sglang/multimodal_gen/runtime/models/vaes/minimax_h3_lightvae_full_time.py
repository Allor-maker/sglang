# SPDX-License-Identifier: Apache-2.0
"""Experimental whole-time LightVAE with rank-local spatial tiles.

Attention spans every time position in a tile. FFN/projection chunking does
not restrict that context. The native H3 temporal frame-selection recipe is
retained, but attention context/RoPE and spatial tile boundaries change, so
this is an approximate decoding mode that requires quality validation.
"""

import math
from types import MethodType

import torch

from sglang.multimodal_gen.runtime.distributed import (
    get_decode_parallel_group_coordinator,
    get_replica_group,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

logger = init_logger(__name__)


def _frame_plan(vae, tokens):
    """Indices into one full-time projection, matching native output lengths."""
    ratio = vae.vae_ratio_t
    chunk = vae.tokens_chunk_size
    head = int(vae.isolated_first_frame and vae.frame_pre_padding == 0)
    tail = int(vae.isolated_last_frame)
    body = tokens - head - tail
    if body < 1:
        raise ValueError("LightVAE full-time decode needs at least one body token")
    pseudo = body + vae.token_drop
    pad = (-pseudo) % chunk
    count = (pseudo + pad) // chunk - int(vae.token_drop > 0)
    if count < 1:
        raise ValueError("LightVAE full-time decode has no temporal groups")
    padded_body = body + pad
    indices = []
    if head:
        indices.append(ratio - 1)
    for i in range(count):
        start = (head + i * chunk) * ratio
        end = (head + min(padded_body, i * chunk + chunk + vae.token_overlap)) * ratio
        for j in range(int(vae.token_drop > 0) + 1):
            if j and i != count - 1:
                # These are the same full-context positions as the next group's
                # prefix; they need no second evaluation or temporal blending.
                continue
            first = start + j * chunk * ratio + vae.frame_pre_padding
            last = min(start + (j + 1) * chunk * ratio, end)
            indices.extend(range(min(first, last), last))
    if tail:
        indices.append((head + padded_body + tail) * ratio - 1)
    if pad:
        intra = vae.clip_length % ratio
        removed = sum(
            intra if intra and (body + k) % chunk == 0 else ratio
            for k in range(pad)
        )
        if removed:
            indices = indices[:-removed]
    if not indices:
        raise ValueError("LightVAE full-time decode planned no frames")
    return pad, head, tail, indices


def _spatial_plan(height, width, world, halo, tile_size=0):
    if tile_size:
        core = tile_size - 2 * halo
        if core < 1:
            raise ValueError("LightVAE tile size must exceed twice the halo")
        rows, cols = math.ceil(height / core), math.ceil(width / core)
        ys = [i * height // rows for i in range(rows + 1)]
        xs = [i * width // cols for i in range(cols + 1)]
        tiles = [
            (max(0, y0 - halo), min(height, y1 + halo),
             max(0, x0 - halo), min(width, x1 + halo))
            for y0, y1 in zip(ys, ys[1:])
            for x0, x1 in zip(xs, xs[1:])
        ]
        return rows, cols, tiles
    choices = []
    for rows in range(1, min(height, world) + 1):
        for cols in range(1, min(width, world // rows) + 1):
            ys = [i * height // rows for i in range(rows + 1)]
            xs = [i * width // cols for i in range(cols + 1)]
            tiles = [
                (max(0, y0 - halo), min(height, y1 + halo),
                 max(0, x0 - halo), min(width, x1 + halo))
                for y0, y1 in zip(ys, ys[1:])
                for x0, x1 in zip(xs, xs[1:])
            ]
            largest = max((y1-y0) * (x1-x0) for y0, y1, x0, x1 in tiles)
            aspect = abs(math.log((height / rows) / (width / cols)))
            choices.append(((-rows * cols, largest, aspect), rows, cols, tiles))
    _, rows, cols, tiles = min(choices)
    return rows, cols, tiles


def _axis_weight(start, end, size, halo, *, device, dtype):
    """Separable overlap ramps; root normalizes their sum, including corners."""
    weight = torch.ones(end - start, device=device, dtype=dtype)
    extent = min(2 * halo, end - start)
    if start and extent:
        weight[:extent] *= torch.arange(1, extent + 1, device=device, dtype=dtype) / (extent + 1)
    if end < size and extent:
        weight[-extent:] *= torch.arange(extent, 0, -1, device=device, dtype=dtype) / (extent + 1)
    return weight


@torch.no_grad()
def decode_full_time(vae, z, on_frames=None):
    if z.ndim != 5 or min(z.shape) < 1:
        raise ValueError("LightVAE full-time expects nonempty BCTHW latents")
    if vae.training:
        raise ValueError("LightVAE full-time decode is inference-only")
    compute_dtype = (
        torch.get_autocast_dtype(z.device.type)
        if torch.is_autocast_enabled(z.device.type) else z.dtype
    )
    if compute_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("LightVAE full-time requires FP16/BF16 autocast for the NPU FA path")
    group = (
        get_decode_parallel_group_coordinator()
        if model_parallel_is_initialized() else None
    )
    rank, world = (group.rank_in_group, group.world_size) if group else (0, 1)
    if group and group.ranks[0] != get_replica_group().ranks[0]:
        raise ValueError("LightVAE decode root must match the replica output rank")
    pad, _, tail, frame_indices = _frame_plan(vae, z.shape[2])
    if pad:
        body_end = z.shape[2] - tail
        padding = z[:, :, body_end - 1 : body_end].expand(-1, -1, pad, -1, -1)
        z = torch.cat((z[:, :, :body_end], padding, z[:, :, body_end:]), dim=2)
    height, width = z.shape[-2:]
    scale = vae.vae_ratio
    halo = max(1, math.ceil(vae.decoder_tile_overlap_min / scale))
    tile_pixels = vae.sglang_config.lightvae_full_time_tile_size
    if tile_pixels and tile_pixels % scale:
        raise ValueError(f"LightVAE tile size must be a multiple of {scale}")
    rows, cols, tiles = _spatial_plan(
        height, width, world, halo, tile_pixels // scale
    )
    # Largest full-time token sequence per forward; suffix/register tokens
    # are reported too, so logs expose the attention workload being compared.
    largest_area = max((y1-y0) * (x1-x0) for y0,y1,x0,x1 in tiles)
    sequence_tokens = z.shape[2] * largest_area + 1 + vae.decoder.num_register_tokens
    if rank == 0:
        logger.info(
            "LightVAE full-time decode: %dx%d grid (%d tiles) on %d ranks, "
            "%d latent time positions, halo=%d, %d output frames; "
            "max sequence=%d tokens; FFN/projection chunks=%d tokens; RGB blended on rank0",
            rows, cols, len(tiles), world, z.shape[2], halo, len(frame_indices),
            sequence_tokens,
            vae.sglang_config.lightvae_chunk_tokens,
        )
    # Every tile retains the complete temporal axis. Round-robin ownership
    # matches root's receive order, including uneven/empty rank assignments.
    # Retain local RGB until one final collection phase; never all-gather or
    # synchronize the entire decode group after each tile.
    decoded = {}
    for index in range(rank, len(tiles), world):
        y0, y1, x0, x1 = tiles[index]
        value = vae.post_quant_conv(z[..., y0:y1, x0:x1].contiguous())
        decoded[index] = vae.decoder(value, output_frame_indices=frame_indices)
        del value
    metadata = (decoded[0].shape[2], decoded[0].dtype) if rank == 0 else None
    frames_t, dtype = group.broadcast_object(metadata, src=0) if group else metadata
    if rank != 0:
        for index in range(rank, len(tiles), world):
            tile = decoded.pop(index)
            group.send(tile.contiguous(), dst=0)
            del tile
        return None

    frames = z.new_zeros(
        (z.shape[0], 3, frames_t, height * scale, width * scale), dtype=dtype
    )
    weights = torch.zeros(
        (height * scale, width * scale), device=z.device, dtype=torch.float32
    )
    for index, (y0, y1, x0, x1) in enumerate(tiles):
        owner = index % world
        if owner == 0:
            tile = decoded.pop(index)
        else:
            tile = group.recv(
                torch.Size((z.shape[0], 3, frames_t, (y1-y0)*scale, (x1-x0)*scale)),
                dtype=dtype, src=owner,
            )
        wy = _axis_weight(y0*scale, y1*scale, height*scale, halo*scale, device=z.device, dtype=dtype)
        wx = _axis_weight(x0*scale, x1*scale, width*scale, halo*scale, device=z.device, dtype=dtype)
        # Weight in place: no extra RGB-sized multiply/cat/stack buffers.
        tile.mul_(wy[:, None]).mul_(wx)
        frames[..., y0*scale:y1*scale, x0*scale:x1*scale].add_(tile)
        weights[y0*scale:y1*scale, x0*scale:x1*scale].add_(wy.float()[:, None] * wx.float())
        del tile
    frames.div_(weights.to(dtype=frames.dtype))
    if on_frames is not None:
        on_frames(frames)
    return frames


def configure_full_time_decode(vae):
    if vae.vit_decoder_2d:
        raise ValueError("LightVAE full-time mode requires the 3D video decoder")
    if vae.decoder.mask_enabled:
        raise ValueError("LightVAE full-time mode does not support token masking")
    if (
        vae.decoder.config.patch_size != vae.vae_ratio
        or vae.decoder.config.patch_size_t != vae.vae_ratio_t
    ):
        raise ValueError("LightVAE projection scales must match the native H3 latent ratios")
    tile_pixels = vae.sglang_config.lightvae_full_time_tile_size
    halo = max(1, math.ceil(vae.decoder_tile_overlap_min / vae.vae_ratio))
    if tile_pixels and (
        tile_pixels % vae.vae_ratio or tile_pixels // vae.vae_ratio <= 2 * halo
    ):
        raise ValueError(
            "LightVAE full-time tile size must be a multiple of the spatial "
            f"scale ({vae.vae_ratio}) and exceed {2 * halo * vae.vae_ratio} pixels"
        )
    chunk = vae.sglang_config.lightvae_chunk_tokens
    for block in vae.decoder.transformer_blocks:
        if (
            block.attn.attn is None
            or block.attn.attn.backend != AttentionBackendEnum.FA
        ):
            raise ValueError(
                "LightVAE full-time mode requires "
                "--component-attention-backends video-vae=fa"
            )
        block.ff.chunk_tokens = chunk
    vae.decoder.projection_chunk_tokens = chunk
    vae.lightvae_full_time_decode = MethodType(decode_full_time, vae)
    logger.warning(
        "Experimental LightVAE full-time mode changes temporal context and spatial tiles; "
        "validate quality and NPU memory before comparing performance"
    )
