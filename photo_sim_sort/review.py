"""Create a self-contained photo review that runs locally in a browser."""

from __future__ import annotations

import base64
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from photo_sim_sort.explore import (
    PALETTES,
    diverse_shortlist,
    match_questions,
    palette_matches,
    visual_trail,
)
from photo_sim_sort.ingest import ImageRecord


def visual_echoes(
    records: list[ImageRecord], embeddings: np.ndarray
) -> list[tuple[int, int]]:
    """Find up to 12 distinct lookalike pairs captured at least 90 days apart."""
    dated = [i for i, record in enumerate(records) if record.has_exif]
    days = np.array([records[i].sort_key.date().toordinal() for i in dated])
    vectors = embeddings[dated]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norms, 1e-12)
    candidates = []
    for i, vector in enumerate(vectors):
        eligible = np.flatnonzero(days - days[i] >= 90)
        if not eligible.size:
            continue
        scores = vectors[eligible] @ vector
        best = int(scores.argmax())
        if scores[best] >= 0.78:
            candidates.append((float(scores[best]), dated[i], dated[eligible[best]]))

    used = set()
    pairs = []
    for _, earlier, later in sorted(candidates, reverse=True):
        if earlier in used or later in used:
            continue
        pairs.append((earlier, later))
        used.update((earlier, later))
        if len(pairs) == 12:
            break
    return pairs


def _card(record: ImageRecord, input_root: Path) -> str:
    name = escape(record.path.relative_to(input_root).as_posix())
    date = f"<time>{record.sort_key:%Y-%m-%d}</time>" if record.has_exif else ""
    try:
        with Image.open(record.path) as source:
            photo = ImageOps.exif_transpose(source).convert("RGB")
            photo.thumbnail((480, 480))
            buffer = BytesIO()
            photo.save(buffer, "JPEG", quality=78)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        preview = f'<img src="data:image/jpeg;base64,{encoded}" alt="" loading="lazy">'
    except OSError:
        preview = "<p>Preview unavailable</p>"
    return f"<figure>{preview}<figcaption>{name}{date}</figcaption></figure>"


def write_review(
    path: Path,
    input_root: Path,
    records: list[ImageRecord],
    embeddings: np.ndarray,
    labels: np.ndarray,
) -> None:
    groups: dict[int, list[int]] = {}
    for i, label in enumerate(labels):
        if label >= 0:
            groups.setdefault(int(label), []).append(i)

    cards: dict[int, str] = {}

    def card(i: int) -> str:
        if i not in cards:
            cards[i] = _card(records[i], input_root)
        return cards[i]

    duels = []
    for members in groups.values():
        if len(members) < 2:
            continue
        photos = "".join(
            f'<li{" hidden" if position > 1 else ""}>{card(i)}'
            '<button type="button">Pick this photo</button></li>'
            for position, i in enumerate(members)
        )
        duels.append(
            f'<article class="duel"><h3>Set {len(duels) + 1}</h3>'
            f'<p role="status">Compare {len(members)} similar shots.</p>'
            f'<ul class="photos">{photos}</ul></article>'
        )

    echo_pairs = visual_echoes(records, embeddings)
    echoes = [
        '<article><div class="photos">' + card(earlier) + card(later) + "</div></article>"
        for earlier, later in echo_pairs
    ]
    duel_section = "".join(duels) or "<p>No groups with multiple photos.</p>"
    echo_section = "".join(echoes) or "<p>No matches with capture dates at least 90 days apart.</p>"
    trail = visual_trail(records, embeddings, labels)
    trail_section = (
        '<ol class="photos trail">' + "".join(f"<li>{card(i)}</li>" for i in trail) + "</ol>"
        if len(trail) >= 2 else "<p>A trail needs photos from at least two scenes.</p>"
    )
    palettes = palette_matches(records)
    palette_sections = [
        f'<details><summary><span class="swatch" style="background:{color}" aria-hidden="true">'
        f'</span>{name}</summary><div class="photos">'
        + "".join(card(i) for i in palettes[name]) + "</div></details>"
        for name, color, _ in PALETTES
        if name in palettes
    ]
    palette_section = "".join(palette_sections) or "<p>No strong colors found in this set.</p>"
    game = []
    for anchor, options, answer in match_questions(embeddings, echo_pairs):
        choices = "".join(
            f'<li>{card(i)}<button type="button" data-match="{str(i == answer).lower()}">'
            f'Pick option {position}</button></li>'
            for position, i in enumerate(options, start=1)
        )
        game.append(
            f'<article class="match"><h3>Round {len(game) + 1}</h3>{card(anchor)}'
            f'<ol class="photos match-options">{choices}</ol><p role="status"></p></article>'
        )
    game_section = "".join(game) or "<p>No dated matches with enough distinct choices.</p>"
    shortlist = "".join(
        f'<li>{card(i)}<p>Represents {count} {"photo" if count == 1 else "photos"}</p></li>'
        for i, count in diverse_shortlist(embeddings)
    )
    # Exclusive creation protects an existing report or another file at this path.
    with path.open("x", encoding="utf-8") as report:
        report.write(
            _PAGE_START
            + "<h2>Find the match</h2><p>Which photo most resembles the shot above it?</p>"
            + game_section
            + "<h2>Six-shot shortlist</h2><p>Get a quick overview with up to six distinct photos.</p>"
            + f'<ul class="photos">{shortlist}</ul>'
            + "<h2>Photo duels</h2>" + duel_section
            + "<h2>Visual echoes</h2><p>Similar shots from different months.</p>"
            + echo_section
            + "<h2>Visual trail</h2><p>Follow the closest visual match from scene to scene.</p>"
            + trail_section
            + "<h2>Palette hunt</h2><p>Open a color to see where it shows up most.</p>"
            + palette_section + _PAGE_END
        )


_PAGE_START = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PhotoClump review</title>
<style>
  :root { color-scheme: light dark; font-family: system-ui, sans-serif; }
  body { max-width: 900px; margin: auto; padding: 24px; }
  article { border-top: 1px solid GrayText; padding: 12px 0; }
  .photos { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 16px; padding: 0; list-style: none; }
  @media (min-width: 600px) {
    .match-options { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  }
  .match > figure { max-width: 340px; }
  .trail { list-style: decimal inside; }
  details { border-top: 1px solid GrayText; padding: 12px 0; }
  summary { cursor: pointer; padding: 6px 0; }
  .swatch { display: inline-block; width: 1em; height: 1em; border-radius: 50%;
            vertical-align: middle; margin: 0 0.5em; }
  figure { margin: 0 0 10px; overflow-wrap: anywhere; }
  img { display: block; width: 100%; height: clamp(130px, 35vw, 340px);
        object-fit: contain; background: Canvas; }
  time { display: block; }
  button { font: inherit; padding: 8px; cursor: pointer; }
</style>
<h1>PhotoClump review</h1>
"""

_PAGE_END = """
<script>
for (const duel of document.querySelectorAll('.duel')) {
  const photos = [...duel.querySelectorAll('li')];
  const status = duel.querySelector('[role="status"]');
  let winner = photos[0];
  let challenger = 1;

  duel.addEventListener('click', (event) => {
    const choice = event.target.closest('button');
    if (!choice) return;
    const picked = choice.closest('li');
    const other = picked === winner ? photos[challenger] : winner;
    other.hidden = true;
    winner = picked;
    challenger += 1;
    if (challenger < photos.length) {
      photos[challenger].hidden = false;
      status.textContent = `Round ${challenger} of ${photos.length - 1}`;
      photos[challenger].querySelector('button').focus();
    } else {
      status.textContent = 'Your pick: ' + winner.querySelector('figcaption').firstChild.textContent;
      status.tabIndex = -1;
      status.focus();
      choice.hidden = true;
    }
  });
}
for (const round of document.querySelectorAll('.match')) {
  const answer = round.querySelector('[data-match="true"]');
  const status = round.querySelector('[role="status"]');
  round.addEventListener('click', (event) => {
    const choice = event.target.closest('button[data-match]');
    if (!choice || status.textContent) return;
    const label = answer.closest('li').querySelector('figcaption').firstChild.textContent;
    status.textContent = choice === answer ? 'You found the match!' : 'Closest match: ' + label;
    answer.textContent = 'Closest match';
    for (const button of round.querySelectorAll('button')) button.disabled = true;
    status.tabIndex = -1;
    status.focus();
  });
}
</script>
</html>
"""
