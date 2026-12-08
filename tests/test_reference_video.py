"""CPU-only checks for the Ref2VA reference-video decode in app.py (no GPU, no model weights)."""

import ast
import math
import pathlib

import av
import numpy as np
import pytest
from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3Ref2VASetupStep
from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3VideoReference

APP = pathlib.Path(__file__).resolve().parents[1] / "app.py"


def load_app_function(name):
    """Compile one helper out of app.py; the module itself loads 33B models at import time."""
    tree = ast.parse(APP.read_text())
    constants = [node for node in tree.body if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Tuple) and "FPS" in [elt.id for elt in target.elts] for target in node.targets)]
    func = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = {"av": av, "math": math, "MiniMaxH3VideoReference": MiniMaxH3VideoReference}
    exec(compile(ast.Module(body=constants + [func], type_ignores=[]), str(APP), "exec"), namespace)
    return namespace[name], namespace


def write_video(path, fps, seconds, size=(64, 48)):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = size[0], size[1], "yuv420p"
        for i in range(int(fps * seconds)):
            pixels = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            pixels[..., 0] = (i * 7) % 256
            pixels[: size[1] // 2, ..., 1] = (i * 13) % 256
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def decode_all(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return [frame.to_image().convert("RGB") for frame in container.decode(stream)], float(stream.average_rate)


def normalize(frames, fps, num_frames):
    # Released MiniMax-H3 canvas: multiple 32, short edge 768, area cap 768 * 1344, 24 fps.
    return MiniMaxH3Ref2VASetupStep._normalize_video_condition(frames, fps, num_frames, 32, 768, 768 * 1344, 24.0)


@pytest.mark.parametrize("fps", [12, 24, 30, 60])
def test_long_reference_video_decodes_only_what_h3_uses(tmp_path, fps):
    video_reference_no_audio, app = load_app_function("video_reference_no_audio")
    path = tmp_path / f"ref_{fps}.mp4"
    write_video(path, fps, seconds=20)

    reference = video_reference_no_audio(path)
    all_frames, source_fps = decode_all(path)

    needed = math.ceil(app["NUM_FRAMES"] * source_fps / app["FPS"]) + 1
    assert len(all_frames) > needed
    assert len(reference.frames) <= needed, f"decoded {len(reference.frames)} frames, H3 only uses the first {needed}"
    assert reference.fps == source_fps
    np.testing.assert_array_equal(normalize(reference.frames, reference.fps, app["NUM_FRAMES"]),
                                  normalize(all_frames, source_fps, app["NUM_FRAMES"]))


def test_short_reference_video_is_decoded_whole(tmp_path):
    video_reference_no_audio, _ = load_app_function("video_reference_no_audio")
    path = tmp_path / "short.mp4"
    write_video(path, 24, seconds=2)
    assert len(video_reference_no_audio(path).frames) == len(decode_all(path)[0])
