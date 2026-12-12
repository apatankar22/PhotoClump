"""Align short camera clips and build an offline, single-clock angle viewer."""

from __future__ import annotations

import argparse
import base64
import json
import math
import shutil
import subprocess
import sys
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

SAMPLE_RATE = 2000
MAX_DURATION = 20
MAX_CLIP_SECONDS = 30


def _run(command: list[str]) -> bytes:
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode:
        message = result.stderr.decode(errors="replace").strip()
        raise ValueError(message or f"{command[0]} failed")
    return result.stdout


def _duration(path: Path) -> float:
    probe = json.loads(_run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=duration:format=duration", "-of", "json", str(path),
    ]))
    if not probe.get("streams"):
        raise ValueError(f"{path.name} has no video track")
    duration = float(probe["streams"][0].get("duration", probe.get("format", {}).get("duration", 0)))
    if not math.isfinite(duration) or not 0 < duration <= MAX_CLIP_SECONDS:
        raise ValueError(f"{path.name} must be a video of at most {MAX_CLIP_SECONDS} seconds")
    return duration


def _audio(path: Path) -> np.ndarray:
    try:
        audio = _run([
            "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
            "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1",
        ])
    except ValueError as error:
        raise ValueError(f"Could not read audio from {path.name}. Use --offsets for silent clips.") from error
    return np.frombuffer(audio, dtype="<f4")


def audio_offset(reference: np.ndarray, angle: np.ndarray, max_shift: float) -> float:
    """Return the angle's start time relative to the reference, in seconds."""
    minimum_overlap = SAMPLE_RATE
    if min(reference.size, angle.size) < minimum_overlap:
        raise ValueError("Audio alignment needs at least one second from each clip.")
    first = reference.astype(float) - reference.mean()
    second = angle.astype(float) - angle.mean()
    length = first.size + second.size - 1
    fft_size = 1 << (length - 1).bit_length()
    correlation = np.fft.irfft(
        np.fft.rfft(first, fft_size) * np.fft.rfft(second[::-1], fft_size),
        fft_size,
    )
    limit = round(max_shift * SAMPLE_RATE)
    lags = np.arange(
        max(-limit, minimum_overlap - second.size),
        min(limit, first.size - minimum_overlap) + 1,
    )
    first_start = np.maximum(lags, 0)
    second_start = np.maximum(-lags, 0)
    overlap = np.minimum(first.size - first_start, second.size - second_start)
    first_energy = np.r_[0.0, np.cumsum(first * first)]
    second_energy = np.r_[0.0, np.cumsum(second * second)]
    energy = np.sqrt(
        np.maximum(first_energy[first_start + overlap] - first_energy[first_start], 0)
        * np.maximum(second_energy[second_start + overlap] - second_energy[second_start], 0)
    )
    scores = np.divide(
        correlation[lags + second.size - 1], energy,
        out=np.zeros(lags.size), where=energy > 1e-8,
    )
    best = int(scores.argmax())
    competitors = scores[np.abs(lags - lags[best]) > 0.075 * SAMPLE_RATE]
    ambiguous = competitors.size > 0 and competitors.max() >= scores[best] * 0.95
    if scores[best] < 0.45 or ambiguous:
        raise ValueError("No clear shared audio match. Try a clap, or supply --offsets.")
    return int(lags[best]) / SAMPLE_RATE


def _render(clips: list[Path], starts: list[float], duration: float, output: Path) -> None:
    command = ["ffmpeg", "-v", "error", "-nostdin"]
    filters = []
    for i, (path, start) in enumerate(zip(clips, starts)):
        command.extend(["-ss", f"{start:.6f}", "-i", str(path)])
        filters.append(
            f"[{i}:v]fps=30,scale=640:360:force_original_aspect_ratio=decrease:"
            f"force_divisible_by=2,pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1[v{i}]"
        )
    inputs = "".join(f"[v{i}]" for i in range(len(clips)))
    filters.append(f"{inputs}hstack=inputs={len(clips)}:shortest=1[angles]")
    _run(command + [
        "-filter_complex", ";".join(filters), "-map", "[angles]", "-map", "0:a:0?",
        "-t", f"{duration:.6f}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "21", "-c:a", "aac", "-movflags", "+faststart", str(output),
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make a synced Other Angles viewer from short clips.")
    parser.add_argument("clips", type=Path, nargs="+", help="Two to four MOV or MP4 clips of the same moment.")
    parser.add_argument("--output", type=Path, required=True, help="New standalone HTML report.")
    parser.add_argument("--max-shift", type=float, default=2, help="Maximum audio offset in seconds.")
    parser.add_argument("--offsets", type=float, nargs="+", help="Manual clip start times on a shared timeline.")
    args = parser.parse_args(argv)
    if not 2 <= len(args.clips) <= 4:
        parser.error("provide two to four clips")
    if args.output.suffix.lower() != ".html":
        parser.error("--output must end in .html")
    if not math.isfinite(args.max_shift) or not 0 < args.max_shift <= MAX_CLIP_SECONDS:
        parser.error(f"--max-shift must be greater than zero and at most {MAX_CLIP_SECONDS}")
    if args.offsets is not None and (
        len(args.offsets) != len(args.clips) or not all(math.isfinite(x) for x in args.offsets)
    ):
        parser.error("--offsets requires one finite value per clip")
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        parser.error("install FFmpeg to make an Other Angles report")

    clips = [path.resolve() for path in args.clips]
    try:
        if args.output.exists():
            raise FileExistsError(f"output already exists: {args.output}")
        durations = [_duration(path) for path in clips]
        offsets = args.offsets
        if offsets is None:
            reference = _audio(clips[0])
            offsets = [0.0] + [
                audio_offset(reference, _audio(path), args.max_shift) for path in clips[1:]
            ]
        overlap_start = max(offsets)
        overlap_end = min(start + duration for start, duration in zip(offsets, durations))
        duration = min(MAX_DURATION, overlap_end - overlap_start)
        if duration < 0.5:
            raise ValueError("The clips need at least half a second of shared playback time.")
        with TemporaryDirectory() as scratch:
            video = Path(scratch) / "angles.mp4"
            _render(clips, [overlap_start - start for start in offsets], duration, video)
            _write_viewer(args.output, clips, video)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(f"Wrote {args.output} ({duration:.2f} seconds from {len(clips)} angles).")
    return 0


def _write_viewer(output: Path, clips: list[Path], video: Path) -> None:
    choices = "".join(
        f'<button type="button" data-angle="{i}" aria-pressed="{str(i == 0).lower()}">'
        f'Angle {i + 1}<small>{escape(path.name)}</small></button>'
        for i, path in enumerate(clips)
    )
    media = base64.b64encode(video.read_bytes()).decode("ascii")
    html = (
        _VIEW_START
        + f'<video playsinline preload="metadata" style="width:{len(clips) * 100}%" '
        + f'src="data:video/mp4;base64,{media}"></video></div>'
        + '<div class="controls"><button type="button" id="play">Play</button>'
        + '<input id="time" type="range" min="0" max="0" step="0.01" value="0" aria-label="Playback position"></div>'
        + f'<nav aria-label="Camera angles">{choices}</nav>' + _VIEW_END
    )
    with output.open("x", encoding="utf-8") as report:
        report.write(html)


_VIEW_START = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Other Angles · PhotoClump</title>
<style>
  :root { color-scheme: dark; font-family: system-ui, sans-serif; }
  body { margin: 0; background: #141414; color: #fff; }
  main { max-width: 800px; margin: auto; padding: 24px; }
  h1 { margin: 0 0 8px; }
  p, small { color: #ccc; }
  .frame { position: relative; aspect-ratio: 16 / 9; overflow: hidden; background: #000;
           border-radius: 12px; touch-action: pan-y; }
  video { position: absolute; top: 0; left: 0; height: 100%; max-width: none; }
  .controls, nav { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
  button { font: inherit; padding: 8px 14px; min-height: 44px; cursor: pointer; border-radius: 8px; }
  button[aria-pressed="true"] { border-color: #87bfff; }
  input { flex: 1; min-width: 100px; }
  small { display: block; overflow-wrap: anywhere; }
</style>
<main>
<h1>Other Angles</h1>
<p>Switch angles as the moment plays. Swipe the video on a touchscreen.</p>
<div class="frame">
"""

_VIEW_END = """
<p id="status" role="status"></p>
</main>
<script>
const frame = document.querySelector('.frame');
const video = frame.querySelector('video');
const play = document.querySelector('#play');
const time = document.querySelector('#time');
const status = document.querySelector('#status');
const angles = [...document.querySelectorAll('[data-angle]')];
let currentAngle = 0;
let swipeStart;

function selectAngle(index) {
  if (index < 0 || index >= angles.length || index === currentAngle) return;
  angles[currentAngle].setAttribute('aria-pressed', 'false');
  currentAngle = index;
  angles[currentAngle].setAttribute('aria-pressed', 'true');
  video.style.left = String(-100 * index) + '%';
}

angles.forEach((button, index) => button.addEventListener('click', () => selectAngle(index)));
frame.addEventListener('pointerdown', event => {
  if (event.pointerType === 'touch') swipeStart = event.clientX;
});
frame.addEventListener('pointercancel', () => { swipeStart = undefined; });
frame.addEventListener('pointerup', event => {
  if (swipeStart === undefined) return;
  const distance = event.clientX - swipeStart;
  swipeStart = undefined;
  if (Math.abs(distance) > 35) selectAngle(currentAngle + (distance < 0 ? 1 : -1));
});
play.addEventListener('click', async () => {
  if (!video.paused) {
    video.pause();
    return;
  }
  try {
    await video.play();
  } catch {
    status.textContent = 'Playback could not start.';
  }
});
video.addEventListener('loadedmetadata', () => { time.max = video.duration; });
video.addEventListener('error', () => { status.textContent = 'This browser could not load the video.'; });
video.addEventListener('timeupdate', () => { time.value = video.currentTime; });
video.addEventListener('play', () => { play.textContent = 'Pause'; });
video.addEventListener('pause', () => { play.textContent = 'Play'; });
video.addEventListener('ended', () => { play.textContent = 'Replay'; });
time.addEventListener('input', () => { video.currentTime = Number(time.value); });
</script>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
