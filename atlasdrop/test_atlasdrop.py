"""Vérifications d'AtlasDrop : les plans respectent les contraintes et l'optimiseur bat le chargement manuel."""
import knapsack_core as kc
from atlas_data import default_stock, default_villages, payload_for, build_instance, ALERTS
from atlas_planner import plan_village

STOCK = default_stock()


def test_capacite_et_stock_respectes():
    for v in default_villages():
        flights, avail = plan_village(STOCK, v, payload_for(v), [], 3, "bb")
        for f in flights:
            assert f.weight <= f.capacity
        assert all(q >= 0 for q in avail.values())


def test_optimum_bat_le_manuel():
    for v in default_villages():
        for alerts in ([], [next(iter(ALERTS))]):
            o, _ = plan_village(STOCK, v, payload_for(v), alerts, 1, "bb")
            m, _ = plan_village(STOCK, v, payload_for(v), alerts, 1, "manual")
            assert o[0].impact >= m[0].impact


def test_methodes_exactes_concordent():
    for v in default_villages():
        inst, _ = build_instance(STOCK, v, payload_for(v), ["🚑 Afflux de blessés"])
        vals = {kc.branch_and_bound(inst).value, kc.dynamic_programming(inst).value}
        if kc.pulp_available():
            vals.add(kc.plne_pulp(inst).value)
        assert len(vals) == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("  ✅", name)
    print("AtlasDrop : tous les tests passent.")
