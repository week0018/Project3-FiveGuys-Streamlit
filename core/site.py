"""Site structure: the four burger layers (tab_info in app.R)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Section:
    id: str
    name: str
    ingredient: str
    title: str
    description: str
    color: str
    number: int

    @property
    def label(self) -> str:                      # "01 / 04 — PCA"
        return f"{self.number:02d} / 04 — {self.name}"


SECTIONS = [
    Section("pca", "PCA", "cheese", "Principal Component Analysis",
            "Search 2,000 shoe photos by their PCA scores, and test which principal components "
            "actually separate boots, sandals, shoes and slippers.", "#F9C63D", 1),
    Section("data1", "Data1", "tomato", "Beyond Genres: Full Analysis",
            "Do audience tags predict a viewer's taste better than genres? Explore the data, "
            "then see a per-user prediction test on 1,000 viewers.", "#CC2027", 2),
    Section("data2", "Data2", "pickle", "Subtitles & Dialogue",
            "What do movie subtitles say about a film? Compare dialogue with genres and tags, "
            "and find look-alike movies.", "#48945C", 3),
    Section("ai", "AI", "patty", "AI Use & Contributions",
            "Ethics statement, what AI did vs. what we did on each tab, team reflections and "
            "contributions.", "#70483C", 4),
]
BY_ID = {s.id: s for s in SECTIONS}

# text colour used for an accent (yellow is too light for text/underlines on white)
ACCENT_INK = {"pca": "#70483C", "data1": "#CC2027", "data2": "#202124", "ai": "#70483C"}

STATIC = "app/static"
