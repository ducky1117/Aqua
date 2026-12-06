"""CPU-only temporal stabilization, scheduling and FFmpeg integration tests."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from seathru_studio.config import SeaThruConfig
from seathru_studio.core_seathru.attenuation import (AttenParams, compute_open_water_mask,
    evaluate_attenuation, physical_attenuation_envelope, recover_scene)
from seathru_studio.core_seathru.backscatter import BackscatterParams
from seathru_studio.core_seathru.pipeline import SeaThruPipeline
from seathru_studio.core_seathru.postprocess import ToneStats, estimate_tone_stats, photo_finish
from seathru_studio.depth_engine import DepthEstimator
from seathru_studio.io_layer import srgb_to_linear
from seathru_studio.io_layer.video_io import VideoInfo, VideoReader, VideoWriter, probe_video
from seathru_studio.video_pipeline import (
    DepthTemporalSmoother, TemporalParamFilter, ToneTemporalFilter, VideoSeaThruProcessor,
)


def params(value):
    return BackscatterParams.from_array(np.full((3, 4), value)), AttenParams.from_array(np.full((3, 4), value))


class MockDepth(DepthEstimator):
    is_disparity = False

    def __init__(self):
        self.shapes = []

    def predict(self, rgb_uint8):
        self.shapes.append(rgb_uint8.shape)
        h, w = rgb_uint8.shape[:2]
        return np.broadcast_to(np.linspace(1, 10, w, dtype=np.float32), (h, w)).copy()


class TemporalTests(unittest.TestCase):
    def test_video_envelope_prevents_crossing_curves_at_every_depth(self):
        atten = AttenParams.from_array(np.array([[0.5, -0.5, 0.02, 0],
                                                [0.2, -0.01, 0, 0],
                                                [0.1, 0, 0.15, -0.2]]))
        z = np.linspace(1.5, 9, 512, dtype=np.float32)[None]
        beta = evaluate_attenuation(z, atten)
        self.assertTrue(np.any(beta[..., 1] > beta[..., 0]))
        self.assertTrue(np.any(beta[..., 2] > beta[..., 1]))
        safe = physical_attenuation_envelope(beta)
        self.assertTrue(np.all(np.diff(safe, axis=-1) <= 0))
        direct = np.full((*z.shape, 3), 0.1, np.float32)
        out = recover_scene(direct, z, atten, max_gain=4.5, enforce_physical_order=True)
        self.assertTrue(np.all(np.diff(out, axis=-1) <= 1e-7))
        self.assertLessEqual(float(out.max()), 0.45)

    def test_sunlit_water_requires_depth_cool_hue_and_smooth_texture(self):
        h, w = 96, 160
        image = np.full((h, w, 3), [0.03, 0.35, 0.5], np.float32)
        depth = np.full((h, w), 9, np.float32)
        depth[:, :32] = 1.5
        image[:, 64:96] = [0.5, 0.35, 0.3]  # Warm, smooth foreground material.
        texture = (np.indices((h, 32)).sum(0) % 2).astype(np.float32)
        image[:, 128:] = (0.1 + 0.8 * texture[..., None]) * [0.1, 0.7, 1]
        mask = compute_open_water_mask(image, image * 0.99, depth)
        self.assertGreater(float(mask[20:76, 40:56].mean()), 0.9)
        self.assertLess(float(mask[:, :24].max()), 0.01)
        self.assertLess(float(mask[:, 72:88].max()), 0.01)
        self.assertLess(float(mask[20:76, 136:152].mean()), 0.05)

    def test_tensor_backend_matches_numpy_without_cuda(self):
        import torch
        rng = np.random.default_rng(31)
        preview = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
        linear = srgb_to_linear(preview.astype(np.float32) / 255)
        z = np.broadcast_to(np.linspace(1.5, 9, 64, dtype=np.float32), (48, 64)).copy()
        bs = BackscatterParams.from_array(np.array([[0.03, 0.3, 0, 0], [0.09, 0.2, 0, 0], [0.12, 0.15, 0, 0]]))
        atten = AttenParams.from_array(np.array([[0.12, -0.03, 0, 0], [0.2, -0.2, 0, 0], [0.1, -0.05, 0, 0]]))
        tone = ToneStats(np.array([1.8, 0.9, 0.7], np.float32), 0.015, 0.65)
        for overrides in ({}, dict(max_gain=1), dict(z_clip=4, strength=0.7, near_preserve_z=3),
                          dict(auto_z_clip=True, gamma=1.8, highlight_rolloff=0, black_point_pct=0),
                          dict(bluewater_protect=0, chroma_denoise_strength=0, contrast_strength=0, far_desat_strength=0)):
            cfg = SeaThruConfig(device='cpu', **overrides)
            pipe = SeaThruPipeline(cfg)
            pipe.video_mode = True
            expected = pipe.apply_with_params(linear, z, bs, atten, preview, tone)
            actual = pipe._apply_tensor(preview, z, bs, atten, preview, tone,
                                        device=torch.device('cpu'), input_srgb=True)
            self.assertLessEqual(int(np.abs(expected[0].astype(int) - actual[0].astype(int)).max()), 2)
            for a, b in zip(expected[1:], actual[1:]):
                np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-5)
        with patch('torch.cuda.is_available', return_value=False):
            pipe = SeaThruPipeline(SeaThruConfig(device='cuda'))
            self.assertFalse(pipe._use_cuda(tone))

    def test_video_fit_is_bounded_and_wb_stats_are_consistent(self):
        proc = VideoSeaThruProcessor(SeaThruConfig(device='cpu'), MockDepth())
        frame = np.full((720, 1280, 3), [8, 100, 160], np.uint8)
        z = np.broadcast_to(np.linspace(1.5, 9, 1280, dtype=np.float32), (720, 1280)).copy()
        bs = BackscatterParams.from_array(np.tile([0.01, 0.1, 0, 0], (3, 1)))
        atten = AttenParams.from_array(np.tile([0.05, 0, 0, 0], (3, 1)))
        shapes = []
        def fit(image, depth):
            shapes.append((image.shape, depth.shape))
            return bs, atten, None, None, None, None, {}
        proc.pipeline.fit_parameters = fit
        _, _, tone = proc._fit(frame, z, False)
        self.assertEqual(shapes, [((360, 640, 3), (360, 640))])
        self.assertTrue(np.all((tone.wb_scales >= 0.55) & (tone.wb_scales <= 2.2)))
        self.assertEqual(proc.cfg.max_gain, 4.5)
        self.assertEqual(SeaThruConfig().max_gain, 8.0)

    def test_tensor_half_resolution_water_mask_matches_numpy(self):
        h, w = 80, 1280
        preview = np.full((h, w, 3), [12, 150, 195], np.uint8)
        preview[:, :320] = [100, 115, 120]
        preview[:, 600:680] = [0, 3, 6]  # Exercise low-signal Red protection.
        linear = srgb_to_linear(preview.astype(np.float32) / 255)
        z = np.full((h, w), 9, np.float32)
        z[:, :320] = 1.5
        bs = BackscatterParams.from_array(np.tile([0.02, 0.1, 0, 0], (3, 1)))
        at = AttenParams.from_array(np.array([[0.5, -0.02, 0, 0], [0.1, 0, 0, 0], [0.2, -0.1, 0, 0]]))
        pipe = SeaThruPipeline(SeaThruConfig(device='cpu', bluewater_protect=0.65))
        pipe.video_mode = True
        tone = ToneStats(np.array([2.2, 1, 0.7], np.float32), 0.001, 0.5)
        expected = pipe.apply_with_params(linear, z, bs, at, preview, tone)[0]
        actual = pipe._apply_tensor(preview, z, bs, at, preview, tone,
                                    input_srgb=True, return_maps=False)
        self.assertEqual(actual[1:], (None, None, None))
        self.assertLessEqual(int(np.abs(expected.astype(int) - actual[0].astype(int)).max()), 2)

    def test_video_cuda_dispatch_and_cpu_fallback(self):
        pipe = SeaThruPipeline(SeaThruConfig(device='cuda'))
        frame = np.full((16, 24, 3), 80, np.uint8)
        z = np.full((16, 24), 3, np.float32)
        bs, at = params(0.01)
        tone = ToneStats(np.ones(3, np.float32), 0, 0.5)
        with patch('torch.cuda.is_available', return_value=True), patch.object(pipe, '_apply_tensor', return_value=(frame, None, None, None)) as backend:
            np.testing.assert_array_equal(pipe.apply_video_frame(frame, z, bs, at, tone), frame)
            self.assertTrue(backend.call_args.kwargs['input_srgb'])
            self.assertFalse(backend.call_args.kwargs['return_maps'])
        with patch('torch.cuda.is_available', return_value=False):
            fallback = pipe.apply_video_frame(frame, z, bs, at, tone)
        cpu = SeaThruPipeline(SeaThruConfig(device='cpu'))
        np.testing.assert_array_equal(fallback, cpu.apply_video_frame(frame, z, bs, at, tone))

    def test_param_interpolation_monotonic_and_cut_reset(self):
        filt = TemporalParamFilter(alpha=0.5)
        start = filt.smooth(*params(0.1))
        end = filt.smooth(*params(0.9))
        values = [filt.interpolate(*start, *end, t)[0].as_array()[0, 0] for t in np.linspace(0, 1, 13)]
        np.testing.assert_allclose(values, np.linspace(0.1, 0.5, 13))
        self.assertTrue(np.all(np.diff(values) > 0))
        cut = filt.smooth(*params(0.9), reset_on_cut=True)
        np.testing.assert_allclose(cut[0].as_array(), 0.9)
        black = np.zeros((32, 32, 3), np.uint8)
        self.assertFalse(filt.is_scene_cut(black))
        self.assertTrue(filt.is_scene_cut(black + 255))
        filt.reset()
        self.assertFalse(filt.is_scene_cut(black))
        np.testing.assert_allclose(filt.smooth(*params(0.2))[1].as_array(), 0.2)

    def test_depth_static_jitter_and_motion_response(self):
        filt = DepthTemporalSmoother(alpha=0.25)
        frame = np.zeros((40, 40, 3), np.uint8)
        filt.smooth(np.ones((40, 40), np.float32) * 3, frame)
        moving = frame.copy()
        moving[10:30, 10:30] = 255
        out = filt.smooth(np.ones((40, 40), np.float32) * 5, moving)
        self.assertAlmostEqual(float(out[2, 2]), 3.5)
        self.assertGreater(float(out[20, 20]), float(out[2, 2]) + 0.9)
        # A second static observation continues convergence without following jitter fully.
        static = DepthTemporalSmoother(alpha=0.25)
        raw = [3, 5, 3, 5, 3, 5]
        values = [static.smooth(np.full((40, 40), z, np.float32), frame)[0, 0] for z in raw]
        self.assertLess(np.std(values), np.std(raw) / 2)
        np.testing.assert_array_equal(filt.smooth(np.full((40, 40), 9), moving, reset_on_cut=True), 9)
        np.testing.assert_array_equal(filt.smooth(np.full((4, 6), 7), np.zeros((4, 6, 3), np.uint8)), 7)

    def test_tone_estimate_matches_photo_default(self):
        rng = np.random.default_rng(14)
        image = rng.uniform(0.01, 0.4, (40, 48, 3)).astype(np.float32)
        mask = rng.uniform(0, 1, (40, 48)).astype(np.float32)
        matrix = np.array([[1.1, -0.1, 0], [0, 1, 0], [0, -0.1, 1.1]], np.float32)
        for bp in (0, 0.5):
            stats = estimate_tone_stats(image, black_point_pct=bp, water_mask=mask, color_matrix=matrix)
            kwargs = dict(black_point_pct=bp, water_mask=mask, color_matrix=matrix, chroma_denoise_strength=0)
            a = photo_finish(image, **kwargs)
            b = photo_finish(image, tone_stats=stats, **kwargs)
            self.assertLessEqual(np.max(np.abs(a.astype(int) - b.astype(int))), 1)

    def test_tone_ema_reduces_background_wb_and_exposure_pumping(self):
        y = np.linspace(0.02, 0.30, 64, dtype=np.float32)[None, :, None]
        base = np.broadcast_to(y * np.array([0.5, 1, 1.2], np.float32), (48, 64, 3)).copy()
        object_frame = base.copy()
        object_frame[8:40, 16:48] = [0.7, 0.08, 0.03]
        sequence = [base, base, object_frame, base, base]
        filt = ToneTemporalFilter(0.15)
        raw_outputs, stable_outputs = [], []
        raw_stats, stable_stats = [], []
        for frame in sequence:
            stats = estimate_tone_stats(frame)
            stable = filt.smooth(stats)
            raw_stats.append(stats.wb_scales)
            stable_stats.append(stable.wb_scales)
            raw_outputs.append(photo_finish(frame, chroma_denoise_strength=0)[:8].mean(axis=(0, 1)))
            stable_outputs.append(photo_finish(frame, tone_stats=stable, chroma_denoise_strength=0)[:8].mean(axis=(0, 1)))
        self.assertLess(np.abs(np.diff(stable_outputs, axis=0)).sum(), np.abs(np.diff(raw_outputs, axis=0)).sum() * 0.5)
        self.assertLess(np.abs(np.diff(stable_stats, axis=0)).sum(), np.abs(np.diff(raw_stats, axis=0)).sum() * 0.5)
        reset = filt.smooth(estimate_tone_stats(object_frame), reset_on_cut=True)
        np.testing.assert_allclose(reset.wb_scales, estimate_tone_stats(object_frame).wb_scales)

    def test_depth_scale_and_dependency_injection(self):
        estimator = MockDepth()
        processor = VideoSeaThruProcessor(SeaThruConfig(video_depth_scale=0.5), estimator)
        depth = processor._depth(np.zeros((120, 160, 3), np.uint8))
        self.assertEqual(estimator.shapes, [(60, 80, 3)])
        self.assertEqual(depth.shape, (120, 160))
        self.assertTrue(np.isfinite(depth).all())
        self.assertGreaterEqual(float(depth.min()), 1.5)
        self.assertLessEqual(float(depth.max()), 9)

    def test_config_validation(self):
        for kwargs in (dict(video_depth_scale=0), dict(video_tone_ema_alpha=0), dict(video_depth_ema_alpha=2), dict(video_crf=52), dict(video_keyframe_interval=0)):
            with self.assertRaises(ValueError):
                SeaThruConfig(**kwargs)


class MemoryReader:
    source = []

    def __init__(self, path):
        self.info = VideoInfo(16, 16, 30, len(self.source), False)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def frames(self):
        yield from self.source


class MemoryWriter:
    output = []

    def __init__(self, *args, **kwargs):
        self.output.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def write(self, frame):
        self.output.append(frame)


class SchedulerTests(unittest.TestCase):
    def run_sequence(self, values, max_frames=None, interpolate=True):
        MemoryReader.source = [np.full((16, 16, 3), v, np.uint8) for v in values]
        proc = VideoSeaThruProcessor(SeaThruConfig(video_keyframe_interval=4, video_interpolate=interpolate), MockDepth())
        observed, fitted = [], []

        def fit(frame, depth, cut):
            value = float(frame[0, 0, 0])
            fitted.append((value, cut))
            return (*params(value), ToneStats(np.full(3, value), value, value))

        def apply(linear, depth, bs, atten, preview_u8=None, tone_stats=None):
            self.assertIsNotNone(preview_u8)
            observed.append((int(preview_u8[0, 0, 0]), bs.as_array()[0, 0], tone_stats.bp_y))
            return (preview_u8, None, None, None)

        proc._fit = fit
        proc.pipeline.apply_with_params = apply
        with patch('seathru_studio.video_pipeline.keyframe_scheduler.VideoReader', MemoryReader), patch('seathru_studio.video_pipeline.keyframe_scheduler.VideoWriter', MemoryWriter), redirect_stdout(io.StringIO()):
            n = proc.process_video('input.mp4', 'output.mp4', max_frames)
        self.assertEqual(n, len(observed))
        return observed, fitted, proc

    def test_lookahead_and_partial_eof(self):
        observed, fitted, proc = self.run_sequence(list(range(10)))
        np.testing.assert_allclose([o[1] for o in observed], [0, 1, 2, 3, 4, 5, 6, 7, 8, 8])
        np.testing.assert_allclose([o[2] for o in observed], [0, 1, 2, 3, 4, 5, 6, 7, 8, 8])
        self.assertEqual([o[0] for o in observed], list(range(10)))
        self.assertEqual(len(fitted), 3)
        self.assertEqual(proc.last_stats['frames_processed'], 10)

    def test_cut_inside_window_flushes_without_crossfade(self):
        observed, fitted, proc = self.run_sequence([10, 11, 12, 220, 221, 222, 223, 224, 225])
        np.testing.assert_allclose([o[1] for o in observed], [10, 10, 10, 220, 221, 222, 223, 224, 224])
        self.assertEqual(fitted[1], (220, True))
        self.assertEqual(proc.last_stats['scene_cuts'], 1)

    def test_max_frames_and_no_interpolation(self):
        observed, fitted, _ = self.run_sequence(list(range(20)), max_frames=6, interpolate=False)
        self.assertEqual([o[0] for o in observed], list(range(6)))
        np.testing.assert_allclose([o[1] for o in observed], [0, 0, 0, 0, 4, 4])
        self.assertEqual(len(fitted), 2)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg required')
class FFmpegTests(unittest.TestCase):
    def test_stream_copy_nonzero_start_has_exact_frames_and_no_frozen_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, offset = Path(tmp) / 'base.mp4', Path(tmp) / 'offset.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                            'testsrc2=size=96x64:rate=30', '-f', 'lavfi', '-i',
                            'anullsrc=r=48000:cl=stereo', '-t', '0.8', '-c:v',
                            'libx264', '-c:a', 'aac', str(base)], check=True, capture_output=True)
            # Preserve audio at zero while the copied video begins at +0.55 s.
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-itsoffset', '0.55',
                            '-i', str(base), '-i', str(base), '-map', '0:v:0',
                            '-map', '1:a:0', '-c', 'copy', str(offset)], check=True, capture_output=True)
            meta = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_streams',
                                               '-of', 'json', str(offset)], check=True,
                                              capture_output=True, text=True).stdout)
            stream = next(s for s in meta['streams'] if s['codec_type'] == 'video')
            self.assertGreater(float(stream['start_time']), 0.5)
            with VideoReader(base) as reader:
                expected = list(reader.frames())
            with VideoReader(offset) as reader:
                actual = list(reader.frames())
            self.assertEqual(len(actual), int(stream['nb_frames']))
            self.assertEqual(len(actual), len(expected))
            self.assertFalse(np.array_equal(actual[0], actual[1]))
            np.testing.assert_array_equal(actual, expected)

    def test_trim_audio_bt709_and_readable_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'source.mp4', Path(tmp) / 'output.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=size=160x120:rate=30000/1001', '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo', '-t', '0.667334', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-vf', 'setparams=colorspace=bt709:color_trc=bt709:color_primaries=bt709', '-colorspace', 'bt709', '-color_trc', 'bt709', '-color_primaries', 'bt709', '-c:a', 'aac', str(source)], check=True, capture_output=True)
            source_info = probe_video(source)
            self.assertEqual((source_info.color_space, source_info.color_transfer, source_info.color_primaries), ('bt709',) * 3)
            estimator = MockDepth()
            cfg = SeaThruConfig(device='cpu', video_keyframe_interval=4, backscatter_restarts=1, attenuation_restarts=1, illuminant_iters=4, chroma_denoise_strength=0, video_preset='ultrafast')
            proc = VideoSeaThruProcessor(cfg, estimator)
            with redirect_stdout(io.StringIO()):
                count = proc.process_video(source, output, max_frames=12)
            self.assertEqual(count, 12)
            info = probe_video(output)
            self.assertEqual(info.nb_frames, 12)
            self.assertEqual((info.color_space, info.color_transfer, info.color_primaries), ('bt709',) * 3)
            self.assertTrue(info.has_audio)
            self.assertEqual(proc.last_stats['keyframe_fits'], 3)
            self.assertTrue(all(s == (60, 80, 3) for s in estimator.shapes))
            meta = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(output)], check=True, capture_output=True, text=True).stdout)
            audio = next(s for s in meta['streams'] if s['codec_type'] == 'audio')
            self.assertLessEqual(float(audio['duration']), 12 / info.fps + 0.05)
            with VideoReader(output) as reader:
                self.assertEqual(len(list(reader.frames())), 12)
            # Repeated early close must reap the decoder, including a full stdout pipe.
            for _ in range(3):
                with VideoReader(source) as reader:
                    next(reader.frames())
                    child = reader._proc
                self.assertIsNotNone(child.poll())

    def test_video_flicker_lower_with_interpolation_and_ema(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'sequence.mp4'
            # Fixed water background; a red object briefly changes Gray World and exposure.
            ramp = np.linspace(24, 130, 160, dtype=np.float32)[None, :, None]
            base = np.broadcast_to(ramp * np.array([0.55, 1, 1.25]), (120, 160, 3)).astype(np.uint8).copy()
            with VideoWriter(source, VideoInfo(160, 120, 30, 20, False, 'bt709', 'bt709', 'bt709'), crf=0, preset='ultrafast') as writer:
                for i in range(20):
                    frame = base.copy()
                    if 8 <= i < 12:
                        frame[30:100, 40:130] = [220, 45, 30]
                    writer.write(frame)
            scores = []
            for enabled in (False, True):
                cfg = SeaThruConfig(device='cpu', video_keyframe_interval=4, video_ema_alpha=0.15 if enabled else 1, video_tone_ema_alpha=0.15 if enabled else 1, video_depth_ema_alpha=0.25 if enabled else 1, video_interpolate=enabled, video_crf=0, video_preset='ultrafast', black_point_pct=0, bluewater_protect=0, chroma_denoise_strength=0, far_desat_strength=0)
                proc = VideoSeaThruProcessor(cfg, MockDepth())
                # Deterministic physical endpoints isolate temporal behavior from optimizer noise.
                def fit(linear, depth):
                    v = float(linear[:, :, 0].mean())
                    bs = BackscatterParams.from_array(np.tile([v * 0.4, 0.15, 0, 0.1], (3, 1)))
                    atten = AttenParams.from_array(np.tile([0.03 + v * 0.2, 0, 0, 0], (3, 1)))
                    return bs, atten, None, None, None, None, {}
                proc.pipeline.fit_parameters = fit
                output = Path(tmp) / f'out_{enabled}.mp4'
                with redirect_stdout(io.StringIO()):
                    proc.process_video(source, output)
                with VideoReader(output) as reader:
                    means = np.array([frame[:20].mean(axis=(0, 1)) for frame in reader.frames()])
                scores.append(float(np.abs(np.diff(means, axis=0)).mean()))
            self.assertLess(scores[1], scores[0])


if __name__ == '__main__':
    unittest.main()
