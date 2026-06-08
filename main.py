import argparse
import os
from pathlib import Path

# PyTorch 2.6+ defaults torch.load(weights_only=True), but pyannote's trusted
# pretrained embedding checkpoint still requires full pickle loading.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

from diarizen.pipelines.inference import DiariZenPipeline


MODEL_ID = "BUT-FIT/diarizen-wavlm-large-s80-md"
SUPPORTED_MEDIA_SUFFIXES = {".wav", ".mp3"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diarize a WAV or MP3 media file with DiariZen.")
    parser.add_argument(
        "media_path",
        nargs="?",
        default="./example/EN2002a_30s.wav",
        help="Path to WAV or MP3 file to diarize. Defaults to ./example/EN2002a_30s.wav.",
    )
    parser.add_argument(
        "--rttm-out-dir",
        default=None,
        help="Optional directory where an RTTM file should be written.",
    )
    parser.add_argument(
        "--sess-name",
        default=None,
        help="Optional session name for RTTM output. Defaults to media file stem.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    media_path = Path(args.media_path).expanduser()

    if not media_path.exists():
        raise FileNotFoundError(f"Media file not found: {media_path}")

    suffix = media_path.suffix.lower()
    if suffix not in SUPPORTED_MEDIA_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_MEDIA_SUFFIXES))
        raise ValueError(f"Unsupported media type '{suffix}'. Supported types: {supported}")

    sess_name = args.sess_name or media_path.stem

    diar_pipeline = DiariZenPipeline.from_pretrained(
        MODEL_ID,
        rttm_out_dir=args.rttm_out_dir,
    )
    diar_results = diar_pipeline(str(media_path), sess_name=sess_name)

    print("Start")
    for turn, _, speaker in diar_results.itertracks(yield_label=True):
        print(f"start={turn.start:.1f}s stop={turn.end:.1f}s speaker_{speaker}")
    print("End")


if __name__ == "__main__":
    main()
