# SPDX-License-Identifier: Apache-2.0
"""Original TAEHV parallel video decode, matching SGLang PR #37998.

The optional upstream ``taehv`` module must be importable by the server.
Input is normalized DiT latent space; output is RGB [0, 1], bypassing
the native VAE's latent and pixel normalization.
"""

import os

import torch
from torch import nn

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


class MiniMaxH3TinyDecoder(nn.Module):
    def __init__(self, checkpoint_path):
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

    @torch.no_grad()
    def decode(self, z, on_frames=None):
        latents_ntchw = z.transpose(1, 2).to(dtype=next(self.parameters()).dtype)
        frames_ntchw = self.taehv.decode_video(
            latents_ntchw,
            parallel=True,
            show_progress_bar=False,
        )
        if not isinstance(frames_ntchw, torch.Tensor):
            raise TypeError("TAEHV.decode_video must return a tensor")
        frames = frames_ntchw.transpose(1, 2)
        if on_frames is not None:
            on_frames(frames)
        return frames


def load_minimax_h3_taeh3_decoder(vae, path):
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3VideoVAE

    if type(vae) is not MiniMaxH3VideoVAE or vae.vit_decoder_2d:
        raise ValueError("TAEH3 requires the native MiniMax H3 VIDEO VAE")
    path = os.path.realpath(os.path.expanduser(path))
    decoder = MiniMaxH3TinyDecoder(path).eval().requires_grad_(False)
    vae.taeh3_decoder = decoder.to(device=next(vae.parameters()).device)
    # Preserve the original reference encoder; remove unused heavy decode weights.
    vae.decoder = nn.Identity()
    vae.post_quant_conv = nn.Identity()
    logger.info(
        "MiniMax H3 TAEH3 decoder loaded from %s; original TAEHV parallel=True; "
        "original encoder retained",
        path,
    )
