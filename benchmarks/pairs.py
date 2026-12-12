"""Match tracking runs by video, perturbation, severity and frame rate."""

from collections import defaultdict
from statistics import median


def ratio(a, b):
    if b == 0:
        return "—"
    return ("%.1f" % (a * 100 / b)).replace(".", ",") + " %"


def paired_results(trials):
    """Compare identical sampled instants, skipping incomplete pairs."""
    pairs = defaultdict(dict)
    for row in trials:
        key = tuple(row[k] for k in ("clip", "mode", "level", "fps"))
        pairs[key][row["tiles"]] = row
    result = defaultdict(list)
    for (_, mode, _, _), variants in pairs.items():
        if 0 not in variants or 1 not in variants:
            continue
        a, b = variants[0], variants[1]
        if (
            a["samples"] != b["samples"]
            or a["players_reference"] != b["players_reference"]
            or not a["players_reference"]
        ):
            continue
        result[mode].append((a, b))
        result["ensemble"].append((a, b))
    return result


def player_table(trials):
    groups = paired_results(trials)
    if not groups:
        return []
    rows = [
        "## Joueurs et recadrages supplémentaires",
        "",
        "Chaque paire utilise le même extrait, la même perturbation, le même niveau et la même cadence. Le deuxième mode ajoute deux recadrages latéraux à la détection sur image entière. Les colonnes de suivi cumulent les positions de référence retrouvées à moins d’un mètre. Les trois décomptes indiquent combien de paires gagnent, conservent ou perdent des positions avec les recadrages. Le facteur de temps est la médiane des rapports de durée de traitement par paire.",
        "",
        "| Perturbation | Paires | Image entière | Avec recadrages | Gain | Égalité | Perte | Temps relatif |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in sorted(groups, key=lambda k: (k == "ensemble", k)):
        pairs = groups[mode]
        n = sum(a["players_reference"] for a, _ in pairs)
        first = sum(a["players_within_1m"] for a, _ in pairs)
        second = sum(b["players_within_1m"] for _, b in pairs)
        diffs = [b["players_within_1m"] - a["players_within_1m"] for a, b in pairs]
        times = [
            b["duration_s"] / a["duration_s"] for a, b in pairs if a["duration_s"] > 0
        ]
        factor = f"× {median(times):.2f}".replace(".", ",") if times else "—"
        name = "Résolution" if mode == "resolution" else mode.capitalize()
        rows.append(
            f"| {name} | {len(pairs)} | {ratio(first, n)} | {ratio(second, n)} | {sum(x > 0 for x in diffs)} | {diffs.count(0)} | {sum(x < 0 for x in diffs)} | {factor} |"
        )
    return rows
