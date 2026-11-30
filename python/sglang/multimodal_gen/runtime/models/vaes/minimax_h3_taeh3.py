# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Ollin Boer Bohan
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Decoder-only TAEH3, adapted from madebyollin/taehv@9055eee0391548d.

Keep upstream decoder state_dict keys. Process five latents at a time, carrying
each causal MemBlock's last input across chunks instead of materializing every
frame's intermediate activations. Input is normalized DiT latent space; output
is RGB [0, 1], bypassing the native VAE's latent and pixel normalization.
"""

import os

import torch
from torch import nn
from torch.nn import functional as F

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def _conv(n_in, n_out, **kwargs):
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kwargs)


class _Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3) * 3


class _MemBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            _conv(channels * 2, channels),
            nn.ReLU(inplace=True),
            _conv(channels, channels),
            nn.ReLU(inplace=True),
            _conv(channels, channels),
        )
        self.skip = nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x, past):
        return self.act(self.conv(torch.cat([x, past], 1)) + self.skip(x))


class _TGrow(nn.Module):
    def __init__(self, channels, stride):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(channels, channels * stride, 1, bias=False)

    def forward(self, x):
        _, channels, height, width = x.shape
        return self.conv(x).reshape(-1, channels, height, width)


class MiniMaxH3TinyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Sequential(
            _Clamp(),
            _conv(24, 256),
            nn.ReLU(inplace=True),
            _MemBlock(256),
            _MemBlock(256),
            _MemBlock(256),
            nn.Upsample(scale_factor=2),
            _TGrow(256, 1),
            _conv(256, 128, bias=False),
            _MemBlock(128),
            _MemBlock(128),
            _MemBlock(128),
            nn.Upsample(scale_factor=2),
            _TGrow(128, 2),
            _conv(128, 64, bias=False),
            _MemBlock(64),
            _MemBlock(64),
            _MemBlock(64),
            nn.Upsample(scale_factor=2),
            _TGrow(64, 2),
            _conv(64, 64, bias=False),
            nn.ReLU(inplace=True),
            _conv(64, 12),
        )

    def _decode_chunk(self, x, memory):
        batch = x.shape[0]
        x = x.flatten(0, 1)
        for index, block in enumerate(self.decoder):
            if isinstance(block, _MemBlock):
                values = x.reshape(batch, -1, *x.shape[1:])
                previous = memory.get(index)
                if previous is None:
                    previous = torch.zeros_like(values[:, :1])
                past = torch.cat((previous, values[:, :-1]), dim=1).reshape_as(x)
                # Own the last frame; a view would retain the entire chunk.
                memory[index] = values[:, -1:].clone()
                x = block(x, past)
            else:
                x = block(x)
        x = F.pixel_shuffle(x, 2).clamp_(0, 1)
        return x.reshape(batch, -1, *x.shape[1:])

    @torch.no_grad()
    def decode(self, z, on_frames=None):
        if z.ndim != 5 or z.shape[1] != 24:
            raise ValueError("TAEH3 expects normalized DiT latents [B,24,T,H,W]")
        batch, _, latent_t, height, width = z.shape
        if latent_t < 2 or (latent_t - 2) % 5:
            raise ValueError("TAEH3 video decode requires T=5*n+2 latent frames")
        frame_count = ((latent_t - 2) // 5) * 17 + 5
        output = torch.empty(
            (batch, 3, frame_count, height * 16, width * 16),
            device=z.device,
            dtype=torch.float32,
        )
        memory = {}
        offset = 0
        dtype = next(self.parameters()).dtype
        for start in range(0, latent_t, 5):
            chunk = z[:, :, start : start + 5].transpose(1, 2).to(dtype=dtype)
            # Five latent frames expand to 20, of which the first three are
            # native H3 padding. The final two latents contribute five frames.
            frames = self._decode_chunk(chunk, memory)[:, 3:].transpose(1, 2)
            count = frames.shape[2]
            output[:, :, offset : offset + count].copy_(frames)
            if on_frames is not None:
                on_frames(output[:, :, offset : offset + count])
            offset += count
        return output


def load_minimax_h3_taeh3_decoder(vae, path):
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3VideoVAE

    if type(vae) is not MiniMaxH3VideoVAE or vae.vit_decoder_2d:
        raise ValueError("TAEH3 requires the native MiniMax H3 VIDEO VAE")
    path = os.path.realpath(os.path.expanduser(path))
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        state = load_file(path, device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not any(k.startswith("decoder.") for k in state):
        raise ValueError("Expected the official taeh3.pth or taeh3.safetensors checkpoint")
    decoder = MiniMaxH3TinyDecoder()
    state = {key: value for key, value in state.items() if key.startswith("decoder.")}
    # Match upstream patch_tgrow_layers for checkpoints storing extra temporal
    # phases; the H3 architecture takes the last phase at its stride-one stage.
    for index, block in enumerate(decoder.decoder):
        if isinstance(block, _TGrow):
            key = f"decoder.{index}.conv.weight"
            if key in state and state[key].shape[0] > block.conv.weight.shape[0]:
                state[key] = state[key][-block.conv.weight.shape[0] :]
    decoder.load_state_dict(state, strict=True)
    decoder.eval().requires_grad_(False)
    vae.taeh3_decoder = decoder.to(device=next(vae.parameters()).device)
    # Preserve the original reference encoder; remove unused heavy decode weights.
    vae.decoder = nn.Identity()
    vae.post_quant_conv = nn.Identity()
    logger.info("MiniMax H3 TAEH3 decoder loaded from %s; original encoder retained", path)
