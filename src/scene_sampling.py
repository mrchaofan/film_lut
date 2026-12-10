"""Match unpaired digital and film frames by broad scene category and lighting."""
import random
from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass
class SceneCell:
    digital: list
    reference: list
    weight: float


def shared_scene_cells(rows, film, categories, split):
    """Manifest row indices and sampling mass for shared (category, setting) cells."""
    digital, reference = defaultdict(list), defaultdict(list)
    digital_total, reference_total = Counter(), Counter()
    for index, row in enumerate(rows):
        if row["split"] != split or row["category"] not in categories:
            continue
        is_digital = row["domain"] == "digital"
        if not is_digital and row["style"] != film:
            continue
        setting = row["setting"].strip()
        if not setting:
            raise ValueError(f"Missing setting at manifest row {index + 2}")
        if setting == "exception":
            continue
        category = row["category"]
        if is_digital:
            digital[category, setting].append(index)
            digital_total[category] += 1
        else:
            reference[category, setting].append(index)
            reference_total[category] += 1

    cells = {}
    totals = Counter()
    for key in sorted(digital.keys() & reference.keys()):
        category = key[0]
        overlap = min(len(digital[key]) / digital_total[category],
                      len(reference[key]) / reference_total[category])
        cells[key] = SceneCell(digital[key], reference[key], overlap)
        totals[category] += overlap
    if not cells:
        raise ValueError(f"No shared digital/film scenes for {film} in {split}")
    for key, cell in cells.items():
        cell.weight /= totals[key[0]] * len(totals)
    return cells


def draw_scene_batch(cells, per_category, rng=random):
    """Draw equal slots per supported category, using distinct frames when available."""
    if per_category < 1:
        raise ValueError("per_category must be positive")
    by_category = defaultdict(list)
    for key in cells:
        by_category[key[0]].append(key)
    ids, groups = [], {}
    for keys in by_category.values():
        draws = rng.choices(keys, weights=[cells[k].weight for k in keys], k=per_category)
        for key, count in Counter(draws).items():
            available = cells[key].digital
            selected = rng.sample(available, min(count, len(available)))
            if len(selected) < count:
                selected.extend(rng.choices(available, k=count - len(selected)))
            groups[key] = slice(len(ids), len(ids) + count)
            ids.extend(selected)
    return ids, groups
