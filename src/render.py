"""Turning recorded frames into an animation."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


def animate(frames: Sequence[np.ndarray], output: str | None = None, show: bool = False, fps: int = 10) -> None:
    """Save the frames to `output` (.mp4 needs ffmpeg on PATH, .gif does not) and/or show them."""
    if not frames:
        print("nothing to animate")
        return

    fig, ax = plt.subplots()
    ax.set_axis_off()
    image = ax.imshow(frames[0], interpolation="nearest")
    title = ax.set_title("")

    def update(i: int):
        image.set_data(frames[i])
        title.set_text(f"t = {i}")
        return image, title

    animation = FuncAnimation(fig, update, frames=len(frames), interval=1000 / fps, repeat_delay=100)
    if output:
        writer = "pillow" if output.lower().endswith(".gif") else "ffmpeg"
        animation.save(output, writer=writer, fps=fps)
        print(f"saved {output}")
    if show:
        plt.show()
    plt.close(fig)
