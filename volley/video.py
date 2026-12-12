"""Use the same time base for preview, tracking and sparse ball recovery."""

import math
from contextlib import contextmanager
from dataclasses import dataclass

import cv2
import numpy as np


def frame_index(seconds, rate):
    """Choose the later frame at half-frame ties, including float round-off."""
    return math.floor(seconds * rate + 0.5 + 1e-9)


@dataclass
class Video:
    cap: cv2.VideoCapture
    rate: float
    count: int

    @property
    def duration(self):
        return self.count / self.rate

    def index(self, seconds):
        return frame_index(seconds, self.rate)

    def at(self, seconds):
        index = max(0, min(self.count - 1, self.index(seconds)))
        if not self.cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            return None
        ok, image = self.cap.read()
        return image if ok else None

    def samples(self, start, duration, count):
        end = min(start + duration, (self.count - 1) / self.rate)
        for index in dict.fromkeys(map(self.index, np.linspace(start, end, count))):
            seconds = min(index, self.count - 1) / self.rate
            image = self.at(seconds)
            if image is not None:
                yield round(seconds, 5), image

    def frames(self, start, n, fps, *, needed=None):
        """One slot per requested time. Skip decoding unneeded frames without shifting indices."""
        if self.rate < fps - 0.001:
            raise ValueError("Cadence vidéo insuffisante pour l’analyse.")
        cursor = None
        for k in range(n):
            target = self.index(start + k / fps)
            # A failed read or grab may leave the decoder at the previous frame.
            while cursor is not None and cursor < target:
                cursor = cursor + 1 if self.cap.grab() else None
            if cursor != target and not self.cap.set(cv2.CAP_PROP_POS_FRAMES, target):
                cursor = None
                yield None
                continue
            if needed is not None and k not in needed:
                ok, image = self.cap.grab(), None
            else:
                ok, image = self.cap.read()
            cursor = target + 1 if ok else None
            yield image if ok else None


@contextmanager
def open_video(path):
    cap = cv2.VideoCapture(str(path))
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not (
            math.isfinite(rate) and rate > 0 and math.isfinite(count) and count >= 3
        ):
            raise ValueError("Vidéo non décodable ou trop courte.")
        yield Video(cap, rate, int(count))
    finally:
        cap.release()
