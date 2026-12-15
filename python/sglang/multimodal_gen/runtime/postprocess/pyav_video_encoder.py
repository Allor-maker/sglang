# SPDX-License-Identifier: Apache-2.0
"""Experimental in-process CPU H.264/AAC output with bounded frame conversion."""

import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import lru_cache

import numpy as np

from sglang.multimodal_gen.runtime.postprocess.ffmpeg_video_encoder import X264_PRESET
from sglang.multimodal_gen.runtime.utils.logging_utils import (
    init_logger,
    log_output_timing,
)

logger = init_logger(__name__)
_frame_state = threading.local()


@lru_cache(maxsize=1)
def _frame_executor() -> ThreadPoolExecutor:
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    return ThreadPoolExecutor(max_workers=min(8, cpus), thread_name_prefix="video-yuv")


def _prepare_frame(frame: np.ndarray, width: int, height: int):
    import av
    from av.video.reformatter import VideoReformatter

    started = time.perf_counter()
    channels = frame.shape[2] if frame.ndim == 3 else 1
    pixel_format = {1: "gray", 3: "rgb24", 4: "rgba"}[channels]
    if channels == 1:
        frame = frame.reshape(frame.shape[:2])
    source = av.VideoFrame.from_ndarray(frame, format=pixel_format)
    reformatter = getattr(_frame_state, "reformatter", None)
    if reformatter is None:
        reformatter = _frame_state.reformatter = VideoReformatter()
    converted = reformatter.reformat(
        source, width=width, height=height, format="yuv420p", interpolation="BICUBIC"
    )
    return converted, time.perf_counter() - started


def save_video_pyav(
    save_file_path: str,
    frames: list,
    *,
    fps: int,
    quality: float,
    x264_preset: str | None = None,
    audio: np.ndarray | None = None,
    audio_sample_rate: int | None = None,
) -> None:
    """Save the same uint8 frames as the FFmpeg path, without a subprocess/pipe.

    Conversion is parallel and bounded to 16 pending frames. Codec calls and
    muxing stay on the calling thread; frames are encoded in their original order.
    """
    import av

    if not frames:
        raise ValueError("video output requires at least one frame")
    if not 1 <= quality <= 10:
        raise ValueError("video quality must be between 1 and 10")
    first = np.asarray(frames[0])
    height, width = first.shape[:2]
    # Match the existing FFmpeg output's 16-pixel alignment.
    output_width = (width + 15) // 16 * 16
    output_height = (height + 15) // 16 * 16
    rate = Fraction(str(fps)).limit_denominator(10000)
    preset = x264_preset or X264_PRESET
    logger.info(
        "CPU video encoder: PyAV %s, libavcodec=%s, preset=%s, frames=%d, size=%dx%d",
        av.__version__,
        av.library_versions.get("libavcodec"),
        preset,
        len(frames),
        width,
        height,
    )
    with log_output_timing(
        logger, f"pyav_total preset={preset} frames={len(frames)} path={save_file_path}"
    ) as timing_enabled:
        with log_output_timing(logger, "pyav_open"):
            container = av.open(save_file_path, mode="w", format="mp4")
        try:
            video_stream = container.add_stream("libx264", rate=rate)
            video_stream.width = output_width
            video_stream.height = output_height
            video_stream.pix_fmt = "yuv420p"
            video_stream.options = {
                "preset": preset,
                "crf": str(int((1 - quality / 10.0) * 51)),
            }
            audio_stream = None
            if audio is not None:
                if not audio_sample_rate:
                    raise ValueError("PyAV audio output requires a sample rate")
                samples = np.asarray(audio, dtype=np.float32)
                if samples.ndim == 1:
                    samples = samples[:, None]
                channels = samples.shape[1]
                layout = {1: "mono", 2: "stereo"}[channels]
                audio_stream = container.add_stream("aac", rate=audio_sample_rate)
                audio_stream.layout = layout
                with log_output_timing(logger, "pyav_audio_encode_and_mux"):
                    # Encode ready audio before video so the muxer need not retain
                    # the whole compressed video while waiting for its audio track.
                    for offset in range(0, samples.shape[0], 4096):
                        audio_frame = av.AudioFrame.from_ndarray(
                            np.ascontiguousarray(samples[offset : offset + 4096].T),
                            format="fltp",
                            layout=layout,
                        )
                        audio_frame.sample_rate = audio_sample_rate
                        audio_frame.pts = offset
                        audio_frame.time_base = Fraction(1, audio_sample_rate)
                        for packet in audio_stream.encode(audio_frame):
                            container.mux(packet)
                    for packet in audio_stream.encode():
                        container.mux(packet)

            executor = _frame_executor()
            pending = deque()
            source_frames = iter(frames)
            prepare_worker_seconds = wait_seconds = encode_seconds = mux_seconds = 0.0

            def submit_next() -> bool:
                frame = next(source_frames, None)
                if frame is None:
                    return False
                frame = np.asarray(frame)
                if frame.shape != first.shape or frame.dtype != np.uint8:
                    raise ValueError(
                        "video frames must have matching shapes and uint8 dtype"
                    )
                pending.append(
                    executor.submit(_prepare_frame, frame, output_width, output_height)
                )
                return True

            try:
                with log_output_timing(logger, "pyav_video_loop"):
                    for _ in range(min(16, len(frames))):
                        submit_next()
                    index = 0
                    while pending:
                        started = time.perf_counter()
                        frame, prepare_seconds = pending.popleft().result()
                        wait_seconds += time.perf_counter() - started
                        prepare_worker_seconds += prepare_seconds
                        submit_next()
                        frame.pts = index
                        frame.time_base = 1 / rate
                        started = time.perf_counter()
                        packets = video_stream.encode(frame)
                        encode_seconds += time.perf_counter() - started
                        started = time.perf_counter()
                        for packet in packets:
                            container.mux(packet)
                        mux_seconds += time.perf_counter() - started
                        index += 1
                with log_output_timing(logger, "pyav_video_flush_and_mux"):
                    for packet in video_stream.encode():
                        container.mux(packet)
            finally:
                for future in pending:
                    future.cancel()
            if timing_enabled:
                logger.info(
                    "[Output timing pid=%d] pyav_video_breakdown "
                    "prepare_workers_sum=%.4f s prepare_wait=%.4f s "
                    "encode_calls=%.4f s mux_calls=%.4f s; "
                    "worker preparation overlaps encoding; do not add it to wall time",
                    os.getpid(),
                    prepare_worker_seconds,
                    wait_seconds,
                    encode_seconds,
                    mux_seconds,
                )
        finally:
            with log_output_timing(logger, "pyav_close"):
                container.close()
