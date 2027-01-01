"""CLI entrypoint for running XTTS API Server."""

from argparse import ArgumentParser
import os

import uvicorn

parser = ArgumentParser(description="Run the XTTS API Server (v1.0.0, powered by xtts-core).")
parser.add_argument("-hs", "--host", default="localhost", help="Host to bind")
parser.add_argument("-p", "--port", default=8020, type=int, help="Port to bind")
parser.add_argument("-d", "--device", default="cuda", type=str, help="Device to use: auto, cpu, cuda, cuda:0, mps")
parser.add_argument("-sf", "--speaker-folder", default="speakers/", type=str, help="Folder containing speaker WAV samples")
parser.add_argument("-o", "--output", default="output/", type=str, help="Output folder")
parser.add_argument("-t", "--tunnel", default="", type=str, help="Public/LAN tunnel URL for speaker preview links")
parser.add_argument("-mf", "--model-folder", default="xtts_models/", type=str, help="Folder for official and fine-tuned XTTS models")
parser.add_argument(
    "-ms",
    "--model-source",
    default="local",
    choices=["api", "apiManual", "local"],
    help="Legacy flag kept for CLI compatibility (xtts-core uses local checkpoints).",
)
parser.add_argument("-v", "--version", default="v2.0.2", type=str, help="Official XTTS version or custom model folder name")
parser.add_argument("--backend", default="coqui", choices=["coqui", "auralis"], help="xtts-core inference backend")
parser.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"], help="Model precision dtype")
parser.add_argument("--listen", action="store_true", help="Bind 0.0.0.0 for LAN / Docker access")
parser.add_argument("--lowvram", action="store_true", help="Offload model to CPU RAM between requests")
parser.add_argument("--deepspeed", action="store_true", help="Enable DeepSpeed inference acceleration")
parser.add_argument("--use-cache", action="store_true", help="Cache generated audio results")
parser.add_argument("--streaming-mode", action="store_true", help="(Deprecated) Local host playback was removed in v1.0.0")
parser.add_argument("--streaming-mode-improve", action="store_true", help="(Deprecated) Local host playback was removed in v1.0.0")
parser.add_argument("--stream-play-sync", action="store_true", help="(Deprecated) Local host playback was removed in v1.0.0")

args = parser.parse_args()

os.environ["LISTEN"] = str(args.listen).lower()
host_ip = "0.0.0.0" if args.listen else args.host

os.environ["DEVICE"] = args.device
os.environ["OUTPUT"] = args.output
os.environ["SPEAKER"] = args.speaker_folder
os.environ["MODEL"] = args.model_folder
os.environ["BASE_HOST"] = host_ip
os.environ["BASE_PORT"] = str(args.port)
os.environ["BASE_URL"] = f"http://{host_ip}:{args.port}"
os.environ["TUNNEL_URL"] = args.tunnel
os.environ["MODEL_SOURCE"] = args.model_source
os.environ["MODEL_VERSION"] = args.version
os.environ["USE_CACHE"] = str(args.use_cache).lower()
os.environ["DEEPSPEED"] = str(args.deepspeed).lower()
os.environ["LOWVRAM_MODE"] = str(args.lowvram).lower()
os.environ["XTTS_BACKEND"] = args.backend
os.environ["XTTS_DTYPE"] = args.dtype
os.environ["STREAM_MODE"] = str(args.streaming_mode).lower()
os.environ["STREAM_MODE_IMPROVE"] = str(args.streaming_mode_improve).lower()
os.environ["STREAM_PLAY_SYNC"] = str(args.stream_play_sync).lower()

from xtts_api_server.server import app  # noqa: E402

uvicorn.run(app, host=host_ip, port=args.port)
