"""
Vérifie que le code retrouve EXACTEMENT les résultats annoncés dans les cours.
Lancer :  python test_cours.py      (ou  pytest test_cours.py)
"""
from knapsack_core import (course_instances, exhaustive, backtracking, branch_and_bound,
                           dynamic_programming, greedy, local_search, tabu_search,
                           random_instance, pulp_available, plne_pulp, gap_percent)

I = course_instances()


def _opt_all(inst):
    vals = {exhaustive(inst).value, backtracking(inst).value,
            branch_and_bound(inst).value, dynamic_programming(inst).value}
    if pulp_available():
        vals.add(plne_pulp(inst).value)
    assert len(vals) == 1, f"Les méthodes exactes divergent : {vals}"
    return vals.pop()


def test_backtracking_cours():           # Méthodes exactes p.25-27 : Best = 95
    assert _opt_all(I["Méthodes exactes — Backtracking (C=10)"]) == 95


def test_plne_cours():                   # Méthodes exactes p.48-49 : Z* = 31, {1,2,4}
    inst = I["Méthodes exactes — PLNE (C=10)"]
    assert _opt_all(inst) == 31
    assert exhaustive(inst).x == [1, 1, 0, 1, 0]


def test_piege_glouton():                # Chap.3 p.11 : glouton 30, optimum 48
    inst = I["Chap. 3 — Le piège du glouton (C=10)"]
    assert greedy(inst).value == 30
    assert _opt_all(inst) == 48
    # p.24 : bloqué pour le changement d'un bit ET pour l'échange 1-1
    assert local_search(inst, [1, 0, 0], "best", "flip").value == 30
    assert local_search(inst, [1, 0, 0], "best", "flip+swap").value == 30
    # la recherche taboue accepte une dégradation et s'échappe
    assert tabu_search(inst, [1, 0, 0], max_iter=30, tenure=2).value == 48


def test_exercice1():                    # Chap.3 p.59 : glouton {A,B,D} poids 14 valeur 68
    inst = I["Chap. 3 — Exercice 1 (C=15)"]
    g = greedy(inst)
    assert (g.value, g.weight) == (68, 14)
    assert g.selected(inst) == ["A", "B", "D"]
    # ⚠️ Le corrigé affirme que 68 est optimal. Les 5 méthodes exactes prouvent
    # le contraire : {A, B, C} pèse 6+5+4 = 15 ≤ 15 et vaut 30+24+18 = 72.
    assert _opt_all(inst) == 72
    assert exhaustive(inst).selected(inst) == ["A", "B", "C"]
    # Une simple descente par échange (D ⇄ C, Δ=+4) corrige le glouton.
    assert local_search(inst, g.x, "best", "swap").value == 72


def test_synthese3():                    # Chap.3 p.78-79 : glouton {A,E}=69, échange → 73
    inst = I["Chap. 3 — Synthèse 3 (C=15)"]
    g = greedy(inst)
    assert g.value == 69 and g.selected(inst) == ["A", "E"]
    assert local_search(inst, g.x, "best", "flip").value == 69   # optimum local 1-bit
    assert local_search(inst, g.x, "best", "swap").value == 73   # un échange suffit
    assert _opt_all(inst) == 73


def test_chap1():
    assert _opt_all(I["Chap. 1 — Exemple introductif (C=15)"]) == 15


def test_gap():                          # Chap.3 p.52
    assert round(gap_percent(200, 182), 1) == 9.0


def test_bb_coupe_plus_que_backtracking():
    inst = random_instance(18, "fortement corrélée", seed=3)
    ex, bt, bb = exhaustive(inst), backtracking(inst), branch_and_bound(inst)
    assert ex.value == bt.value == bb.value
    assert bb.nodes < bt.nodes < ex.nodes


if __name__ == "__main__":
    import inspect, sys
    ok = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and inspect.isfunction(fn):
            fn()
            ok += 1
            print(f"  ✅ {name}")
    print(f"\n{ok} tests réussis — le code retrouve les résultats du cours.")
    sys.exit(0)
