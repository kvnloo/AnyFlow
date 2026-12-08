import resource, sys, time, ast, math, pathlib, av, numpy as np
app_path, video = sys.argv[1], sys.argv[2]
tree = ast.parse(pathlib.Path(app_path).read_text())
func = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'video_reference_no_audio')
from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3VideoReference
from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3Ref2VASetupStep
ns = {'av': av, 'math': math, 'MiniMaxH3VideoReference': MiniMaxH3VideoReference, 'FPS': 24, 'NUM_FRAMES': 124}
exec(compile(ast.Module(body=[func], type_ignores=[]), 'app', 'exec'), ns)
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t = time.monotonic(); ref = ns['video_reference_no_audio'](video)
out = MiniMaxH3Ref2VASetupStep._normalize_video_condition(ref.frames, ref.fps, 124, 32, 768, 768 * 1344, 24.0)
dt = time.monotonic() - t
print(f'frames_decoded={len(ref.frames)} normalized={out.shape} seconds={dt:.1f} peak_rss_delta_MB={(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - base) / 1024:.0f}')
