"""
atlas_planner.py — Planification des vols : chaque rotation de drone est un sac à dos 0-1.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import knapsack_core as kc
from atlas_data import Supply, Village, build_instance

METHODS = {
    "Branch & Bound (exact)": "bb",
    "Programmation dynamique (exact)": "dp",
    "PLNE · PuLP (exact)": "plne",
    "Recherche taboue": "tabu",
    "Glouton valeur/poids": "greedy",
    "Chargement « manuel » (le plus urgent d'abord)": "manual",
}


def manual_loading(inst: kc.Instance, origin: list[Supply]) -> kc.Result:
    """Ce que ferait un logisticien pressé : trier par urgence, puis par personnes aidées,
    et charger tant que ça rentre. Sert de RÉFÉRENCE humaine."""
    t0 = time.perf_counter()
    order = sorted(range(inst.n), key=lambda k: (-origin[k].urgency, -origin[k].people, k))
    x, cw = [0] * inst.n, 0
    for k in order:
        if cw + inst.items[k].weight <= inst.capacity:
            x[k], cw = 1, cw + inst.items[k].weight
    r = kc.Result("Chargement manuel (urgence)", "Heuristique", x, 0, 0, 0, inst.n)
    return kc._finish(r, inst, t0)


def solve(inst: kc.Instance, origin: list[Supply], method: str, seed: int = 0) -> kc.Result:
    if inst.n == 0:
        return kc.Result("vide", "—", [], 0, 0, 0.0, 0)
    if method == "bb":
        return kc.branch_and_bound(inst)
    if method == "dp":
        return kc.dynamic_programming(inst)
    if method == "plne":
        return kc.plne_pulp(inst)
    if method == "greedy":
        return kc.greedy(inst)
    if method == "manual":
        return manual_loading(inst, origin)
    if method == "tabu":
        g = kc.greedy(inst)
        return kc.tabu_search(inst, g.x, max_iter=300, tenure=4, seed=seed)
    raise ValueError(method)


@dataclass
class Flight:
    village: Village
    rotation: int
    capacity: int
    method: str
    result: kc.Result
    inst: kc.Instance
    origin: list[Supply]
    loaded: dict = field(default_factory=dict)      # nom → quantité
    people: int = 0
    weight: int = 0
    impact: int = 0


def plan_village(stock: list[Supply], village: Village, capacity: int, alerts: list[str],
                 rotations: int, method: str, available: dict[str, int] | None = None) -> tuple[list[Flight], dict]:
    """Rotations successives vers un village : on résout un sac à dos par vol,
    puis on retire du stock ce qui est parti (stock partagé)."""
    avail = dict(available) if available is not None else {s.name: s.stock for s in stock}
    flights = []
    for r in range(1, rotations + 1):
        inst, origin = build_instance(stock, village, capacity, alerts, avail)
        res = solve(inst, origin, method)
        loaded: dict[str, int] = {}
        people = 0
        for b, s in zip(res.x, origin):
            if b:
                loaded[s.name] = loaded.get(s.name, 0) + 1
                people += s.people
        for name, q in loaded.items():
            avail[name] -= q
        flights.append(Flight(village, r, capacity, method, res, inst, origin, loaded, people,
                              res.weight, res.value))
    return flights, avail
