"""Turning frames into video: streamed to ffmpeg for .mp4, collected for .gif or a window."""

from __future__ import annotations

import math
import shutil
import subprocess

import numpy as np

MIN_VIDEO_HEIGHT = 720  # small grids are scaled up (nearest-neighbour) to at least this


class Mp4Writer:
    """Pipes frames straight to ffmpeg, so a long run never holds them all in memory."""

    def __init__(self, path: str, width: int, height: int, fps: int = 10):
        if shutil.which("ffmpeg") is None:
            raise SystemExit("saving .mp4 needs ffmpeg on your PATH (or save a .gif instead)")
        self.path = path
        scale = max(1, math.ceil(MIN_VIDEO_HEIGHT / height))
        self._proc = subprocess.Popen(
            [
                "ffmpeg", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                # Scale up without blurring cells, then pad to even dimensions for yuv420p.
                "-vf", f"scale=iw*{scale}:ih*{scale}:flags=neighbor,pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-pix_fmt", "yuv420p", "-q:v", "2", path,
            ],
            stdin=subprocess.PIPE,
        )  # fmt: skip

    def __call__(self, frame: np.ndarray) -> None:
        try:
            self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError:
            self._proc.wait()
            raise SystemExit(f"ffmpeg stopped while writing {self.path} (see its error above)") from None

    def close(self) -> None:
        self._proc.stdin.close()
        if self._proc.wait() != 0:
            raise SystemExit(f"ffmpeg failed writing {self.path}")
        print(f"saved {self.path}")


class FrameCollector:
    """Keeps every frame, then saves a GIF and/or plays them in a window."""

    def __init__(self, gif_path: str | None, show: bool, fps: int = 10):
        self.frames: list[np.ndarray] = []
        self.gif_path, self.show, self.fps = gif_path, show, fps

    def __call__(self, frame: np.ndarray) -> None:
        self.frames.append(frame)

    def close(self) -> None:
        if not self.frames:
            print("nothing to animate")
            return
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation

        fig, ax = plt.subplots()
        ax.set_axis_off()
        image = ax.imshow(self.frames[0], interpolation="nearest")
        title = ax.set_title("")

        def update(i: int):
            image.set_data(self.frames[i])
            title.set_text(f"t = {i}")
            return image, title

        animation = FuncAnimation(fig, update, frames=len(self.frames), interval=1000 / self.fps, repeat_delay=100)
        if self.gif_path:
            animation.save(self.gif_path, writer="pillow", fps=self.fps)
            print(f"saved {self.gif_path}")
        if self.show:
            plt.show()
        plt.close(fig)


def open_output(path: str | None, show: bool, width: int, height: int, fps: int):
    """A frame sink for the requested output, or None if nothing is to be recorded."""
    if path and path.lower().endswith(".mp4") and not show:
        return Mp4Writer(path, width, height, fps)
    if path and not path.lower().endswith(".gif"):
        raise SystemExit("output must be .mp4 or .gif (and --show works only with .gif or no output)")
    if path or show:
        return FrameCollector(path, show, fps)
    return None
