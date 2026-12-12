"""Manual observations belong to one analysis, separate from the computed tracks."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .tracks import segments


def review_portions(player, checks):
    """Keep shirt assignments on one side of a possible identity swap."""
    cuts = sorted({c["frame"] for c in checks if player["id"] in c["ids"]})
    for start, end in segments(player["path"]):
        for frame in cuts:
            if start < frame < end:
                yield start, frame
                start = frame
        yield start, end


class Contact(BaseModel, strict=True):
    frame: int = Field(ge=0)
    kind: Literal[
        "Service",
        "Réception",
        "Passe",
        "Attaque",
        "Bloc",
        "Défense",
        "Filet",
        "Sol",
        "Autre",
    ]
    uncertain: bool


class Shirt(BaseModel, strict=True):
    id: str
    start: int = Field(ge=0)
    number: int = Field(ge=0, le=99)


class Review(BaseModel, strict=True):
    revision: int = Field(ge=0)
    contacts: list[Contact]
    shirts: list[Shirt]

    def check(self, data):
        frames = {c.frame for c in self.contacts}
        if len(frames) != len(self.contacts) or any(f >= data["n"] for f in frames):
            raise ValueError("Un seul repère par image de l’échange.")
        portions = {
            (p["id"], start): end
            for p in data["players"]
            for start, end in review_portions(p, data.get("identityChecks", []))
        }
        last_end = {}
        for shirt in sorted(self.shirts, key=lambda s: s.start):
            end = portions.pop((shirt.id, shirt.start), None)
            if end is None:
                raise ValueError("Portion de piste inconnue ou déjà renseignée.")
            if data.get("imageOnly"):
                continue
            key = shirt.id[0], shirt.number
            if shirt.start < last_end.get(key, 0):
                raise ValueError(
                    "Ce maillot est déjà attribué dans ce camp au même instant."
                )
            last_end[key] = end

    @classmethod
    def read(cls, path: Path, data):
        try:
            review = cls.model_validate_json(path.read_bytes())
        except FileNotFoundError:
            return cls(revision=0, contacts=[], shirts=[])
        review.check(data)
        return review
