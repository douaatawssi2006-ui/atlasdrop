"""
knapsack_core.py — Moteur d'optimisation du problème du sac à dos 0-1
=====================================================================

Application pratique des cours :
  * Chapitre 1 : Introduction à l'optimisation combinatoire (modèle, complexité 2^n)
  * Méthodes exactes : recherche exhaustive, Backtracking, Branch & Bound, PLNE (PuLP)
  * Chapitre 3 : Heuristiques et recherche locale (glouton, voisinages,
    first / best improvement, recherche taboue, aspiration, intensification /
    diversification, évaluation expérimentale)

Modèle (PLNE à variables binaires) :
        max  Z = Σ v_i x_i
        s.c.     Σ w_i x_i ≤ C
                 x_i ∈ {0, 1}

Chaque algorithme renvoie un objet `Result` instrumenté (temps, nombre
d'évaluations, nœuds explorés, historique, arbre de recherche) pour pouvoir
comparer équitablement les méthodes, comme le demande le cours.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Callable

# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------


@dataclass
class Item:
    name: str
    weight: int
    value: int

    @property
    def ratio(self) -> float:
        return self.value / self.weight if self.weight else math.inf


@dataclass
class Instance:
    name: str
    capacity: int
    items: list[Item]
    source: str = ""

    @property
    def n(self) -> int:
        return len(self.items)

    @property
    def weights(self) -> list[int]:
        return [it.weight for it in self.items]

    @property
    def values(self) -> list[int]:
        return [it.value for it in self.items]

    def weight_of(self, x: list[int]) -> int:
        return sum(it.weight for it, b in zip(self.items, x) if b)

    def value_of(self, x: list[int]) -> int:
        return sum(it.value for it, b in zip(self.items, x) if b)

    def feasible(self, x: list[int]) -> bool:
        return self.weight_of(x) <= self.capacity


@dataclass
class Result:
    method: str
    family: str                      # Exacte / Heuristique / Métaheuristique
    x: list[int]
    value: int
    weight: int
    time_ms: float
    evaluations: int                 # solutions / voisins évalués
    nodes: int = 0                   # nœuds d'arbre visités (méthodes exactes)
    proven_optimal: bool = False
    history: list[dict] = field(default_factory=list)
    tree: list[dict] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    trajectory: list[list[int]] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def selected(self, inst: Instance) -> list[str]:
        return [it.name for it, b in zip(inst.items, self.x) if b]


def _finish(res: Result, inst: Instance, t0: float) -> Result:
    res.time_ms = (time.perf_counter() - t0) * 1000
    res.value = inst.value_of(res.x)
    res.weight = inst.weight_of(res.x)
    return res


MAX_TREE_NODES = 1500   # on n'enregistre l'arbre que pour les petites instances

# ---------------------------------------------------------------------------
# 1. MÉTHODES EXACTES
# ---------------------------------------------------------------------------


def exhaustive(inst: Instance, record_tree: bool = False) -> Result:
    """Recherche exhaustive (brute force) : on évalue les 2^n solutions.

    Implémentée comme un arbre binaire complet pour pouvoir le comparer
    visuellement au Backtracking et au Branch & Bound.
    """
    if inst.n > 24:
        raise ValueError("Recherche exhaustive limitée à n ≤ 24 (2^24 ≈ 16,7 M solutions).")
    t0 = time.perf_counter()
    n, C = inst.n, inst.capacity
    w, v = inst.weights, inst.values
    best = {"val": -1, "x": [0] * n}
    counters = {"nodes": 0, "evals": 0}
    tree: list[dict] = []
    x = [0] * n
    rec = record_tree and (2 ** (n + 1)) <= MAX_TREE_NODES

    def visit(i: int, cw: int, cv: int, parent: int | None, label: str) -> None:
        counters["nodes"] += 1
        nid = len(tree)
        if rec:
            tree.append(dict(id=nid, parent=parent, depth=i, label=label,
                             value=cv, weight=cw, bound=None, status="explore"))
        if i == n:
            counters["evals"] += 1
            if cw > C:
                if rec:
                    tree[nid]["status"] = "infeasible"
                return
            if rec:
                tree[nid]["status"] = "leaf"
            if cv > best["val"]:
                best["val"], best["x"] = cv, x.copy()
                best["nid"] = nid
            return
        x[i] = 1
        visit(i + 1, cw + w[i], cv + v[i], nid, f"x{i+1}=1")
        x[i] = 0
        visit(i + 1, cw, cv, nid, f"x{i+1}=0")

    visit(0, 0, 0, None, "Départ")
    if rec and "nid" in best:
        tree[best["nid"]]["status"] = "best"
    res = Result("Recherche exhaustive", "Exacte", best["x"], 0, 0, 0,
                 counters["evals"], counters["nodes"], True, tree=tree)
    res.log.append(f"{2**n:,} solutions potentielles évaluées (2^{n}).".replace(",", " "))
    return _finish(res, inst, t0)


def backtracking(inst: Instance, record_tree: bool = False) -> Result:
    """Backtracking : Construire → Tester → Élaguer → Revenir en arrière.

    Élagage par la contrainte de capacité : dès qu'une solution partielle
    dépasse C, la branche est abandonnée (exemple du cours : 2+3+6 = 11 > 10).
    """
    t0 = time.perf_counter()
    n, C = inst.n, inst.capacity
    w, v = inst.weights, inst.values
    best = {"val": -1, "x": [0] * n}
    counters = {"nodes": 0, "evals": 0, "cuts": 0}
    tree: list[dict] = []
    x = [0] * n

    def visit(i: int, cw: int, cv: int, parent: int | None, label: str) -> None:
        counters["nodes"] += 1
        nid = len(tree)
        rec = record_tree and len(tree) < MAX_TREE_NODES
        if rec:
            tree.append(dict(id=nid, parent=parent, depth=i, label=label,
                             value=cv, weight=cw, bound=None, status="explore"))
        if cw > C:                       # TEST de faisabilité → ÉLAGAGE
            counters["cuts"] += 1
            if rec:
                tree[nid]["status"] = "infeasible"
            return
        if i == n:
            counters["evals"] += 1
            if rec:
                tree[nid]["status"] = "leaf"
            if cv > best["val"]:
                best["val"], best["x"] = cv, x.copy()
                best["nid"] = nid if rec else None
            return
        x[i] = 1                          # CONSTRUIRE : prendre l'objet i
        visit(i + 1, cw + w[i], cv + v[i], nid, f"x{i+1}=1")
        x[i] = 0                          # REVENIR EN ARRIÈRE : annuler le choix
        visit(i + 1, cw, cv, nid, f"x{i+1}=0")

    visit(0, 0, 0, None, "Départ")
    if best.get("nid") is not None:
        tree[best["nid"]]["status"] = "best"
    res = Result("Backtracking", "Exacte", best["x"], 0, 0, 0,
                 counters["evals"], counters["nodes"], True, tree=tree)
    res.extra["coupes"] = counters["cuts"]
    res.log.append(f"{counters['cuts']} branches coupées car poids > C.")
    return _finish(res, inst, t0)


def _fractional_bound(i: int, cw: int, cv: int, order: list[int],
                      w: list[int], v: list[int], C: int) -> float:
    """Borne supérieure de Dantzig : relaxation continue (sac à dos fractionnaire),
    pour laquelle le glouton par ratio est exact (cours, chap. 3)."""
    bound, rem = float(cv), C - cw
    for k in order[i:]:
        if w[k] <= rem:
            rem -= w[k]
            bound += v[k]
        else:
            bound += v[k] * rem / w[k]
            break
    return bound


def branch_and_bound(inst: Instance, record_tree: bool = False,
                     max_nodes: int = 3_000_000) -> Result:
    """Branch & Bound (séparation et évaluation).

    Séparation : x_i = 1 / x_i = 0, objets triés par ratio décroissant.
    Évaluation : borne supérieure fractionnaire. Si borne ≤ Best → on coupe
    (« 85 < 95 : cette branche ne pourra jamais produire mieux »).
    """
    t0 = time.perf_counter()
    n, C = inst.n, inst.capacity
    w, v = inst.weights, inst.values
    order = sorted(range(n), key=lambda k: (-v[k] / w[k], k))
    # Brisure de symétrie : des exemplaires identiques (même w, même v) sont voisins
    # dans l'ordre ; si on refuse un exemplaire, on refuse aussi les suivants.
    next_diff = [n] * (n + 1)
    for d in range(n - 2, -1, -1):
        a, b = order[d], order[d + 1]
        next_diff[d] = next_diff[d + 1] if (w[a], v[a]) == (w[b], v[b]) else d + 1
    if n:
        next_diff[n - 1] = n
    # solution initiale gloutonne → Best de départ (accélère l'élagage)
    g = greedy(inst)
    best = {"val": g.value, "x": g.x.copy(), "nid": None}
    counters = {"nodes": 0, "evals": 0, "cuts_cap": 0, "cuts_bound": 0}
    tree: list[dict] = []
    x = [0] * n

    def visit(d: int, cw: int, cv: int, parent: int | None, label: str) -> None:
        counters["nodes"] += 1
        if counters["nodes"] > max_nodes:
            counters["aborted"] = True
            return
        nid = len(tree)
        rec = record_tree and len(tree) < MAX_TREE_NODES
        if rec:
            tree.append(dict(id=nid, parent=parent, depth=d, label=label,
                             value=cv, weight=cw, bound=None, status="explore"))
        if cw > C:
            counters["cuts_cap"] += 1
            if rec:
                tree[nid]["status"] = "infeasible"
            return
        if cv > best["val"]:
            best["val"], best["x"], best["nid"] = cv, x.copy(), (nid if rec else None)
        if d == n:
            counters["evals"] += 1
            if rec:
                tree[nid]["status"] = "leaf"
            return
        ub = _fractional_bound(d, cw, cv, order, w, v, C)
        if rec:
            tree[nid]["bound"] = round(ub, 2)
        if math.floor(ub + 1e-9) <= best["val"]:   # ÉVALUATION → coupe
            counters["cuts_bound"] += 1
            if rec:
                tree[nid]["status"] = "pruned"
            return
        k = order[d]
        x[k] = 1
        visit(d + 1, cw + w[k], cv + v[k], nid, f"x{k+1}=1")
        x[k] = 0
        visit(next_diff[d], cw, cv, nid, f"x{k+1}=0")

    visit(0, 0, 0, None, "Départ")
    if best["nid"] is not None:
        tree[best["nid"]]["status"] = "best"
    aborted = counters.get("aborted", False)
    res = Result("Branch & Bound", "Exacte", best["x"], 0, 0, 0,
                 counters["evals"], counters["nodes"], not aborted, tree=tree)
    if aborted:
        res.log.append(f"Budget de {max_nodes} nœuds atteint : meilleure solution trouvée, optimalité NON prouvée.")
    res.extra.update(coupes_capacite=counters["cuts_cap"], coupes_borne=counters["cuts_bound"])
    res.log.append(f"Best initial (glouton) = {g.value}.")
    res.log.append(f"{counters['cuts_bound']} coupes par borne, {counters['cuts_cap']} par capacité.")
    return _finish(res, inst, t0)


def dynamic_programming(inst: Instance) -> Result:
    """Programmation dynamique O(n·C) — méthode exacte citée au chap. 3.
    (pseudo-polynomiale : polynomiale en C, pas en log C — cf. chap. 1 « taille de l'entrée »)."""
    t0 = time.perf_counter()
    n, C = inst.n, inst.capacity
    w, v = inst.weights, inst.values
    dp = [[0] * (C + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        wi, vi = w[i - 1], v[i - 1]
        prev, cur = dp[i - 1], dp[i]
        for c in range(C + 1):
            cur[c] = prev[c]
            if wi <= c and prev[c - wi] + vi > cur[c]:
                cur[c] = prev[c - wi] + vi
    x, c = [0] * n, C
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            x[i - 1] = 1
            c -= w[i - 1]
    res = Result("Programmation dynamique", "Exacte", x, 0, 0, 0, n * (C + 1), 0, True)
    res.log.append(f"Table {n+1} × {C+1} = {(n+1)*(C+1):,} cases.".replace(",", " "))
    return _finish(res, inst, t0)


def plne_pulp(inst: Instance, time_limit: int = 30) -> Result:
    """PLNE résolue par un solveur (PuLP + CBC), comme dans le cours."""
    import pulp  # import local : dépendance optionnelle

    t0 = time.perf_counter()
    prob = pulp.LpProblem("Sac_a_dos", pulp.LpMaximize)
    if hasattr(prob, "add_variable"):            # PuLP ≥ 4
        xs = [prob.add_variable(f"x{i+1}", cat="Binary") for i in range(inst.n)]
    else:                                        # PuLP 2.x
        xs = [pulp.LpVariable(f"x{i+1}", cat="Binary") for i in range(inst.n)]
    prob += pulp.lpSum(it.value * xi for it, xi in zip(inst.items, xs)), "Z"
    prob += pulp.lpSum(it.weight * xi for it, xi in zip(inst.items, xs)) <= inst.capacity, "Capacite"
    solver, solver_name = _pick_solver(pulp, time_limit)
    status = prob.solve(solver)
    x = [int(round(xi.value() or 0)) for xi in xs]
    if hasattr(pulp, "LpStatus"):                # PuLP 2.x : entier
        status_txt = pulp.LpStatus[status]
    else:                                        # PuLP ≥ 4 : objet LpSolveStats
        st = getattr(status, "status", status)
        status_txt = getattr(st, "name", str(st))
    res = Result(f"PLNE (PuLP / {solver_name})", "Exacte", x, 0, 0, 0, 0, 0,
                 status_txt == "Optimal")
    res.log.append(f"Statut solveur : {status_txt}")
    res.extra["modele"] = str(prob)
    return _finish(res, inst, t0)


def _pick_solver(pulp, time_limit: int):
    """CBC (PuLP 2.x, livré avec PuLP) sinon HiGHS (PuLP ≥ 4, pip install highspy)."""
    if hasattr(pulp, "PULP_CBC_CMD"):
        try:
            s = pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit)
            if s.available():
                return s, "CBC"
        except Exception:
            pass
    for name in ("HiGHS", "HiGHS_CMD", "COIN_CMD", "GLPK_CMD"):
        cls = getattr(pulp, name, None)
        if cls is None:
            continue
        try:
            s = cls(msg=False, timeLimit=time_limit)
            if s.available():
                return s, name.replace("_CMD", "")
        except Exception:
            continue
    raise RuntimeError("Aucun solveur PLNE disponible (pip install pulp highspy).")


def pulp_available() -> bool:
    try:
        import pulp
        _pick_solver(pulp, 5)
        return True
    except Exception:
        return False

# ---------------------------------------------------------------------------
# 2. HEURISTIQUE GLOUTONNE
# ---------------------------------------------------------------------------


GREEDY_RULES = {
    "ratio": ("Rapport valeur/poids décroissant", lambda it: -it.ratio),
    "valeur": ("Valeur décroissante", lambda it: -it.value),
    "poids": ("Poids croissant", lambda it: it.weight),
}


def greedy(inst: Instance, rule: str = "ratio") -> Result:
    """Construction_Gloutonne(C) : on trie les candidats selon la règle,
    on ajoute chaque objet si l'ajout est admissible. Jamais de retour en arrière."""
    t0 = time.perf_counter()
    label, key = GREEDY_RULES[rule]
    order = sorted(range(inst.n), key=lambda k: (key(inst.items[k]), k))
    x, cw, steps = [0] * inst.n, 0, []
    for k in order:
        it = inst.items[k]
        ok = cw + it.weight <= inst.capacity
        if ok:
            x[k], cw = 1, cw + it.weight
        steps.append(dict(objet=it.name, poids=it.weight, valeur=it.value,
                          ratio=round(it.ratio, 3), decision="✅ ajouté" if ok else "❌ refusé",
                          poids_cumule=cw))
    res = Result(f"Glouton ({label.lower()})", "Heuristique", x, 0, 0, 0, inst.n)
    res.extra["etapes"] = steps
    return _finish(res, inst, t0)

# ---------------------------------------------------------------------------
# 3. VOISINAGES ET RECHERCHE LOCALE
# ---------------------------------------------------------------------------


def neighbours(inst: Instance, x: list[int], cw: int, kind: str):
    """Génère les mouvements réalisables (N_F(x)) avec leur Δ calculé en O(1).

    kind ∈ {"flip", "swap", "flip+swap"}
      flip : changement d'un bit x_i ← 1 − x_i          (≤ n voisins)
      swap : retirer i sélectionné, ajouter j non sélectionné (≤ k(n−k) voisins)
    Un mouvement = (type, i, j, Δvaleur, Δpoids).
    """
    w, v, C = inst.weights, inst.values, inst.capacity
    if kind in ("flip", "flip+swap"):
        for i in range(inst.n):
            if x[i]:
                yield ("retrait", i, None, -v[i], -w[i])
            elif cw + w[i] <= C:
                yield ("ajout", i, None, v[i], w[i])
    if kind in ("swap", "flip+swap"):
        ins = [i for i in range(inst.n) if x[i]]
        outs = [j for j in range(inst.n) if not x[j]]
        for i in ins:
            for j in outs:
                if w[i] == w[j] and v[i] == v[j]:
                    continue                      # échange d'exemplaires identiques : mouvement nul
                if cw - w[i] + w[j] <= C:
                    yield ("échange", i, j, v[j] - v[i], w[j] - w[i])


def apply_move(x: list[int], mv) -> None:
    _, i, j, _, _ = mv
    x[i] = 1 - x[i]
    if j is not None:
        x[j] = 1 - x[j]


def move_label(inst: Instance, mv) -> str:
    t, i, j, dv, _ = mv
    if t == "échange":
        return f"{inst.items[i].name} ⇄ {inst.items[j].name} (Δ={dv:+d})"
    sign = "+" if t == "ajout" else "−"
    return f"{sign}{inst.items[i].name} (Δ={dv:+d})"


def initial_solution(inst: Instance, how: str, seed: int = 0) -> list[int]:
    if how == "glouton":
        return greedy(inst).x
    if how == "vide":
        return [0] * inst.n
    rng = random.Random(seed)            # aléatoire réalisable
    x, cw = [0] * inst.n, 0
    for k in rng.sample(range(inst.n), inst.n):
        if rng.random() < 0.5 and cw + inst.items[k].weight <= inst.capacity:
            x[k], cw = 1, cw + inst.items[k].weight
    return x


def local_search(inst: Instance, start: list[int], strategy: str = "first",
                 neighbourhood: str = "flip+swap", seed: int = 0,
                 random_order: bool = False) -> Result:
    """Descente (maximisation) : First improvement ou Best improvement.

    Ne garde que les voisins réalisables et n'accepte que Δ > 0.
    S'arrête sur un optimum local relativement au voisinage choisi.
    """
    assert strategy in ("first", "best")
    t0 = time.perf_counter()
    rng = random.Random(seed)
    x = list(start)
    cw, cv = inst.weight_of(x), inst.value_of(x)
    evals, it = 0, 0
    history = [dict(iteration=0, courant=cv, meilleur=cv, mouvement="Départ", evals=0)]
    traj = [x.copy()]
    while True:
        moves = list(neighbours(inst, x, cw, neighbourhood))
        if random_order:
            rng.shuffle(moves)
        chosen = None
        for mv in moves:
            evals += 1
            if mv[3] > 0 and (chosen is None or mv[3] > chosen[3]):
                chosen = mv
                if strategy == "first":
                    break
        if chosen is None:
            break                                  # optimum local
        apply_move(x, chosen)
        cv += chosen[3]
        cw += chosen[4]
        it += 1
        history.append(dict(iteration=it, courant=cv, meilleur=cv,
                            mouvement=move_label(inst, chosen), evals=evals))
        traj.append(x.copy())
    name = f"Descente {'First' if strategy == 'first' else 'Best'} improvement"
    res = Result(name, "Heuristique", x, 0, 0, 0, evals, history=history, trajectory=traj)
    res.extra.update(mouvements=it, voisinage=neighbourhood)
    res.log.append(f"Optimum local atteint après {it} mouvement(s), {evals} voisins évalués.")
    return _finish(res, inst, t0)

# ---------------------------------------------------------------------------
# 4. MÉTAHEURISTIQUE : RECHERCHE TABOUE
# ---------------------------------------------------------------------------


def tabu_search(inst: Instance, start: list[int], max_iter: int = 200,
                tenure: int = 5, aspiration: bool = True,
                diversification: bool = True, stagnation_limit: int = 25,
                neighbourhood: str = "flip+swap", seed: int = 0,
                lam_freq: float = 0.0, on_iteration: Callable | None = None) -> Result:
    """Recherche taboue (Tabu Search) — maximisation.

    * Mémoire à court terme sur les ATTRIBUTS : un objet dont le bit vient de
      changer à l'itération t ne peut plus changer jusqu'à t + tenure
      (empêche le retour inverse immédiat).
    * On choisit le meilleur voisin ADMISSIBLE, même s'il dégrade (Δ < 0).
    * Aspiration : un mouvement tabou est autorisé s'il bat x* (f(y) > f(x*)).
    * Aucun mouvement admissible → on lève l'interdiction qui expire le plus tôt.
    * Mémoire de fréquence + diversification après L itérations sans
      amélioration de x* (perturbation favorisant les objets rarement utilisés).
    * On retourne x* (la meilleure rencontrée), PAS la solution courante.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    n, C = inst.n, inst.capacity
    w, v = inst.weights, inst.values
    x = list(start)
    cw, cv = inst.weight_of(x), inst.value_of(x)
    best_x, best_v = x.copy(), cv
    tabu_until = [0] * n                      # itération jusqu'à laquelle l'attribut est tabou
    freq = [0] * n                            # mémoire de fréquence (long terme)
    stagn, evals = 0, 0
    history = [dict(iteration=0, courant=cv, meilleur=best_v, mouvement="Départ",
                    evenement="", evals=0, taille_tabou=0)]
    traj = [x.copy()]
    events = {"aspiration": 0, "diversification": 0, "degradation": 0, "levee": 0}

    for t in range(1, max_iter + 1):
        best_mv, best_score, used_asp = None, -math.inf, False
        all_moves = list(neighbours(inst, x, cw, neighbourhood))
        rng.shuffle(all_moves)                 # départage aléatoire des égalités
        for mv in all_moves:
            evals += 1
            _, i, j, dv, _ = mv
            is_tabu = tabu_until[i] >= t or (j is not None and tabu_until[j] >= t)
            asp = aspiration and is_tabu and cv + dv > best_v
            if is_tabu and not asp:
                continue
            score = dv - lam_freq * (freq[i] + (freq[j] if j is not None else 0))
            if score > best_score:
                best_mv, best_score, used_asp = mv, score, asp
        event = ""
        if best_mv is None:                    # politique documentée : levée anticipée
            if not all_moves:
                break
            best_mv = min(all_moves, key=lambda m: max(tabu_until[m[1]],
                          tabu_until[m[2]] if m[2] is not None else 0))
            event = "levée d'interdiction"
            events["levee"] += 1
        _, i, j, dv, dw = best_mv
        apply_move(x, best_mv)
        cv += dv
        cw += dw
        tabu_until[i] = t + tenure
        freq[i] += 1
        if j is not None:
            tabu_until[j] = t + tenure
            freq[j] += 1
        if used_asp:
            event = "aspiration"
            events["aspiration"] += 1
        elif dv < 0:
            events["degradation"] += 1
        if cv > best_v:
            best_v, best_x, stagn = cv, x.copy(), 0
        else:
            stagn += 1
        label = move_label(inst, best_mv)
        # ---- Diversification après stagnation --------------------------------
        if diversification and stagn >= stagnation_limit:
            sel = [q for q in range(n) if x[q]]
            k = max(1, len(sel) // 3)
            for q in rng.sample(sel, min(k, len(sel))):
                x[q] = 0
            for q in sorted(range(n), key=lambda q: (freq[q] > 0, -v[q] / w[q], rng.random())):
                if not x[q] and inst.weight_of(x) + w[q] <= C:
                    x[q] = 1
            cw, cv = inst.weight_of(x), inst.value_of(x)
            tabu_until = [0] * n
            stagn = 0
            event = "diversification"
            events["diversification"] += 1
            if cv > best_v:
                best_v, best_x = cv, x.copy()
        history.append(dict(iteration=t, courant=cv, meilleur=best_v, mouvement=label,
                            evenement=event, evals=evals,
                            taille_tabou=sum(1 for q in range(n) if tabu_until[q] > t)))
        traj.append(x.copy())
        if on_iteration:
            on_iteration(t, cv, best_v)

    res = Result("Recherche taboue", "Métaheuristique", best_x, 0, 0, 0, evals,
                 history=history, trajectory=traj)
    res.extra.update(events)
    res.extra["frequences"] = freq
    res.log.append(f"{events['degradation']} dégradations acceptées, {events['aspiration']} aspirations, "
                   f"{events['diversification']} diversifications.")
    return _finish(res, inst, t0)

# ---------------------------------------------------------------------------
# 5. ÉVALUATION EXPÉRIMENTALE
# ---------------------------------------------------------------------------


def gap_percent(f_star: float, f_heur: float) -> float:
    """Gap(%) = 100 (f* − f_heur) / f*  (maximisation, cours chap. 3)."""
    return 100.0 * (f_star - f_heur) / f_star if f_star > 0 else 0.0


def reference_optimum(inst: Instance) -> int:
    """Optimum de référence (DP si C raisonnable, sinon B&B)."""
    if inst.capacity * inst.n <= 5_000_000:
        return dynamic_programming(inst).value
    return branch_and_bound(inst).value


def run_all(inst: Instance, tabu_iter: int = 200, tenure: int = 5, seed: int = 0,
            include_exhaustive: bool = True) -> list[Result]:
    out: list[Result] = []
    if include_exhaustive and inst.n <= 20:
        out.append(exhaustive(inst))
    if inst.n <= 22:                     # au-delà, le Backtracking simple explose aussi
        out.append(backtracking(inst))
    out.append(branch_and_bound(inst))
    if inst.capacity * inst.n <= 5_000_000:
        out.append(dynamic_programming(inst))
    if pulp_available():
        try:
            out.append(plne_pulp(inst))
        except Exception:
            pass
    g = greedy(inst)
    out.append(g)
    out.append(local_search(inst, g.x, "first"))
    out.append(local_search(inst, g.x, "best"))
    out.append(tabu_search(inst, g.x, max_iter=tabu_iter, tenure=tenure, seed=seed))
    return out

# ---------------------------------------------------------------------------
# 6. INSTANCES (celles du cours + générateur)
# ---------------------------------------------------------------------------


def _mk(name, C, rows, source):
    return Instance(name, C, [Item(*r) for r in rows], source)


def course_instances() -> dict[str, Instance]:
    return {
        "Méthodes exactes — Backtracking (C=10)": _mk(
            "Backtracking", 10,
            [("Objet 1", 2, 20), ("Objet 2", 3, 30), ("Objet 3", 5, 45), ("Objet 4", 6, 50)],
            "Cours « Méthodes exactes », p. 25 — optimum attendu : 95"),
        "Méthodes exactes — PLNE (C=10)": _mk(
            "PLNE", 10,
            [("Objet 1", 2, 6), ("Objet 2", 3, 10), ("Objet 3", 4, 12),
             ("Objet 4", 5, 15), ("Objet 5", 3, 8)],
            "Cours « Méthodes exactes », p. 37 — optimum attendu : Z* = 31 {1, 2, 4}"),
        "Chap. 3 — Le piège du glouton (C=10)": _mk(
            "Piège", 10, [("A", 6, 30), ("B", 5, 24), ("C", 5, 24)],
            "Chap. 3, p. 10 — glouton = 30, optimum = 48 {B, C}"),
        "Chap. 3 — Exercice 1 (C=15)": _mk(
            "Exercice 1", 15,
            [("A", 6, 30), ("B", 5, 24), ("C", 4, 18), ("D", 3, 14), ("E", 2, 9)],
            "Chap. 3, p. 58 — le corrigé annonce 68 optimal… mais {A, B, C} = 72 !"),
        "Chap. 3 — Synthèse 3 (C=15)": _mk(
            "Synthèse 3", 15,
            [("A", 9, 45), ("B", 8, 39), ("C", 7, 34), ("D", 6, 28), ("E", 5, 24)],
            "Chap. 3, p. 76 — glouton {A, E} = 69, optimum 73"),
        "Chap. 1 — Exemple introductif (C=15)": _mk(
            "Chap. 1", 15,
            [("1", 12, 4), ("2", 2, 2), ("3", 1, 2), ("4", 4, 10), ("5", 1, 1)],
            "Chap. 1, p. 18 — optimum 15 {2, 3, 4, 5}"),
        "🚀 Mission Mars — cargo de la navette (C=60)": _mk(
            "Mission Mars", 60,
            [("Rover", 25, 95), ("Panneaux solaires", 12, 60), ("Foreuse", 18, 70),
             ("Labo bio", 15, 64), ("Antenne", 6, 30), ("Drone", 8, 38),
             ("Réserves d'eau", 14, 52), ("Imprimante 3D", 10, 41), ("Télescope", 9, 33),
             ("Kit médical", 4, 22), ("Serre", 16, 58), ("Batteries", 7, 29),
             ("Sismographe", 5, 21), ("Combinaisons", 11, 40), ("Robot réparateur", 13, 49)],
            "Instance de démonstration — 15 objets, 2^15 = 32 768 solutions"),
    }


def random_instance(n: int, kind: str = "non corrélée", seed: int = 1,
                    wmax: int = 100, cap_ratio: float = 0.5) -> Instance:
    """Générateur classique (Pisinger) :
       non corrélée     : v indépendant de w (facile)
       faiblement corrélée : v ≈ w ± 10
       fortement corrélée  : v = w + 10 (difficile pour les heuristiques)"""
    rng = random.Random(seed)
    items = []
    for i in range(n):
        wi = rng.randint(1, wmax)
        if kind == "non corrélée":
            vi = rng.randint(1, wmax)
        elif kind == "faiblement corrélée":
            vi = max(1, wi + rng.randint(-wmax // 10, wmax // 10))
        else:
            vi = wi + wmax // 10
        items.append(Item(f"o{i+1}", wi, vi))
    C = max(1, int(cap_ratio * sum(it.weight for it in items)))
    return Instance(f"Aléatoire n={n} ({kind})", C, items, f"graine {seed}")
