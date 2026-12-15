"""Banc de degradations controlees : mesure si un score suit vraiment la qualite.

Pour chaque geste de test (un bon geste), chaque degradation et chaque severite,
on calcule la 'badness' du scoreur. Puis :

FAUTES (le score doit se degrader) :
  - spearman    : correlation de rang severite <-> badness. Ideal = +1.
  - monotonie   : part des paliers ou la badness augmente bien. Ideal = 1.
  - effet       : hausse de badness a la severite max, en ecarts-types de la
                  population de reference. > 1 = faute bien visible.
  - chute_score : points perdus sur 100 a la severite max.
NUISANCES (le score doit rester stable) :
  - derive      : plus grand ecart de badness vs geste intact, en ecarts-types
                  de la population. Ideal = 0 ; > 0.5 = le score est trompe.
  - derive_score: plus grand ecart de note /100.
"""
import numpy as np
from src import degradations as dg


def _spearman(x, y):
    if np.ptp(y) == 0:
        return 0.0
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def away_sign(seq, refs, finger):
    """Sens de flexion qui ELOIGNE ce geste de la norme des references (+1 ou -1).

    Un bon geste n'est jamais exactement sur la moyenne : si son doigt est un peu moins plie
    que la moyenne, le plier un peu le rapproche de la norme (le score monte, a raison).
    Pour mesurer la monotonie d'un score, la faute doit donc partir dans l'autre sens.
    """
    mine = dg.signed_bends(seq, finger).sum(1).mean()
    norm = np.mean([dg.signed_bends(r, finger).sum(1).mean() for r in refs.values()])
    return 1.0 if mine >= norm else -1.0


def run(scorer, tests, names=None, seed=0, refs=None):
    """Retourne la liste des mesures brutes (une ligne par geste x degradation x severite).

    refs : si fourni, les flexions de doigt partent dans le sens qui eloigne de la norme.
    """
    rows = []
    for t_i, (key, seq) in enumerate(tests.items()):
        for name in names or dg.CATALOG:
            fn, kw, sevs, kind, unit = dg.CATALOG[name]
            kw = dict(kw)
            if refs is not None and fn is dg.finger_flexion:
                kw["sign"] = away_sign(seq, refs, kw["finger"])
            for sev in sevs:
                x = fn(seq, sev, seed + t_i, **kw)
                rows.append(dict(scoreur=scorer.name, geste=key, degradation=name, type=kind,
                                 unite=unit, severite=sev, badness=scorer.badness(x),
                                 score=scorer.score(x)))
    return rows


def summarize(rows, pop_std):
    """Agrege les mesures brutes en une ligne par (scoreur, degradation).

    pop_std : {nom_du_scoreur: ecart-type de la badness sur les references}.
    """
    out = []
    keys = list(dict.fromkeys((r["scoreur"], r["degradation"]) for r in rows))
    for sc, name in keys:
        sub = [r for r in rows if r["scoreur"] == sc and r["degradation"] == name]
        kind, sevs = sub[0]["type"], dg.CATALOG[name][2]
        clean_sev = sevs[0]
        per = {}
        for r in sub:
            per.setdefault(r["geste"], {})[r["severite"]] = (r["badness"], r["score"])
        line = dict(scoreur=sc, degradation=name, type=kind)
        if kind == "faute":
            rho, mono, eff, drop = [], [], [], []
            for g in per.values():
                b = np.array([g[s][0] for s in sevs]); sc_ = np.array([g[s][1] for s in sevs])
                rho.append(_spearman(np.array(sevs), b))
                mono.append(np.mean(np.diff(b) > 0))
                eff.append((b[-1] - b[0]) / pop_std[sc])
                drop.append(sc_[0] - sc_[-1])
            line.update(spearman=np.mean(rho), monotonie=np.mean(mono),
                        effet=np.mean(eff), chute_score=np.mean(drop))
        else:
            der, ders = [], []
            for g in per.values():
                b0, s0 = g[clean_sev]
                der.append(max(abs(g[s][0] - b0) for s in sevs) / pop_std[sc])
                ders.append(max(abs(g[s][1] - s0) for s in sevs))
            line.update(derive=np.mean(der), derive_score=np.mean(ders))
        out.append(line)
    return out


def verdict(line):
    if line["type"] == "faute":
        ok = line["spearman"] > 0.9 and line["effet"] > 1
        return "OK" if ok else ("faible" if line["spearman"] > 0.6 else "ECHEC")
    return "OK" if line["derive"] < 0.5 else ("limite" if line["derive"] < 1 else "ECHEC")


def to_markdown(summary):
    lines = ["| scoreur | degradation | type | spearman | monotonie | effet (σ) | chute /100 | derive (σ) | derive /100 | verdict |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda v: "" if v is None else f"{v:.2f}"
    for l in summary:
        lines.append(f"| {l['scoreur']} | {l['degradation']} | {l['type']} | {f(l.get('spearman'))} | "
                     f"{f(l.get('monotonie'))} | {f(l.get('effet'))} | {f(l.get('chute_score'))} | "
                     f"{f(l.get('derive'))} | {f(l.get('derive_score'))} | {verdict(l)} |")
    return "\n".join(lines)


def _boot_ci(values, stat=np.mean, n=2000, seed=0):
    """Intervalle de confiance a 90 % par bootstrap sur les signes."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    b = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return np.percentile(b, 5), np.percentile(b, 95)


def aggregate_markdown(summaries):
    """summaries : {signe: summarize(...)} -> tableau moyen + nombre de signes 'OK'.

    Entre crochets : intervalle de confiance a 90 % (bootstrap sur les signes). Deux scoreurs
    dont les intervalles se chevauchent largement ne sont pas departages par ce banc."""
    groups = {}
    for summ in summaries.values():
        for l in summ:
            groups.setdefault((l["scoreur"], l["degradation"], l["type"]), []).append(l)
    n = len(summaries)
    lines = ["| scoreur | degradation | type | spearman | effet (σ) [IC 90 %] | chute /100 | derive (σ) | derive /100 [IC 90 %] | signes OK [IC 90 %] |",
             "|---|---|---|---|---|---|---|---|---|"]
    f = lambda ls, k: f"{np.mean([l[k] for l in ls]):.2f}" if k in ls[0] else ""

    def fci(ls, k, fmt="{:.2f}"):
        if k not in ls[0]:
            return ""
        v = [l[k] for l in ls]
        lo, hi = _boot_ci(v)
        return f"{fmt.format(np.mean(v))} [{fmt.format(lo)}-{fmt.format(hi)}]"

    for (sc, name, kind), ls in groups.items():
        oks = [float(verdict(l) == "OK") for l in ls]
        lo, hi = _boot_ci(oks, np.sum)
        lines.append(f"| {sc} | {name} | {kind} | {f(ls, 'spearman')} | {fci(ls, 'effet')} | "
                     f"{f(ls, 'chute_score')} | {f(ls, 'derive')} | {fci(ls, 'derive_score', '{:.1f}')} | "
                     f"{int(sum(oks))}/{n} [{lo:.0f}-{hi:.0f}] |")
    return "\n".join(lines)
