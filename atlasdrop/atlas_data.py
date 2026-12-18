"""
atlas_data.py — Le problème réel : modélisation d'une mission de drone humanitaire.

Scénario (DONNÉES SIMULÉES, inspirées du séisme d'Al Haouz, septembre 2023) :
des villages de montagne sont coupés par des éboulements. Un hub logistique à
Amizmiz envoie des drones cargo. Chaque vol a une charge utile limitée, qui
diminue avec la distance (batterie). Que faut-il embarquer pour aider le plus ?

Passage du réel au modèle (chapitre 1 : variables, objectif, contraintes) :
  * objet i       = une unité de stock (un kit, un bidon, une tente…)
  * poids  w_i    = sa masse en kg
  * valeur v_i    = son IMPACT humanitaire estimé :
                    v_i = urgence_i × personnes_aidées_i × besoin_village(catégorie_i)
  * capacité C    = charge utile du drone pour ce village
  * x_i ∈ {0,1}   = l'unité part (1) ou reste au hub (0)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from knapsack_core import Instance, Item

HUB = dict(name="Hub Amizmiz", lat=31.215, lon=-8.240)

CATEGORIES = ["Médical", "Eau", "Nourriture", "Abri", "Communication", "Énergie", "Hygiène"]
CAT_ICON = {"Médical": "🩺", "Eau": "💧", "Nourriture": "🍞", "Abri": "⛺",
            "Communication": "📡", "Énergie": "🔋", "Hygiène": "🧼"}
CAT_COLOR = {"Médical": "#F43F5E", "Eau": "#38BDF8", "Nourriture": "#FBBF24", "Abri": "#A78BFA",
             "Communication": "#34D399", "Énergie": "#FB923C", "Hygiène": "#F472B6"}


@dataclass
class Supply:
    name: str
    category: str
    weight: int          # kg par unité
    urgency: int         # 1 (confort) … 5 (vital)
    people: int          # personnes aidées par unité
    stock: int           # unités disponibles au hub


def default_stock() -> list[Supply]:
    return [
        Supply("Kit de premiers secours", "Médical", 3, 5, 10, 6),
        Supply("Kit de traumatologie", "Médical", 6, 5, 6, 4),
        Supply("Insuline + glacière", "Médical", 2, 5, 4, 3),
        Supply("Sels de réhydratation (SRO)", "Médical", 1, 4, 25, 5),
        Supply("Antibiotiques", "Médical", 1, 4, 15, 4),
        Supply("Bidon d'eau 10 L", "Eau", 10, 4, 5, 8),
        Supply("Filtre à eau gravitaire", "Eau", 4, 4, 30, 4),
        Supply("Pastilles de purification", "Eau", 1, 4, 40, 6),
        Supply("Rations 3 jours", "Nourriture", 4, 3, 3, 10),
        Supply("Lait infantile", "Nourriture", 2, 5, 4, 4),
        Supply("Dattes et biscuits énergétiques", "Nourriture", 3, 2, 8, 6),
        Supply("Couvertures de survie (×10)", "Abri", 2, 4, 10, 5),
        Supply("Tente familiale", "Abri", 12, 3, 6, 4),
        Supply("Bâche renforcée", "Abri", 5, 3, 8, 5),
        Supply("Sacs de couchage (×4)", "Abri", 6, 3, 4, 4),
        Supply("Téléphone satellite", "Communication", 1, 4, 40, 2),
        Supply("Radio VHF", "Communication", 2, 3, 25, 3),
        Supply("Lampes solaires (×5)", "Énergie", 2, 2, 15, 5),
        Supply("Batterie solaire 1 kWh", "Énergie", 9, 3, 25, 2),
        Supply("Kit hygiène familial", "Hygiène", 3, 3, 6, 6),
    ]


@dataclass
class Village:
    name: str
    lat: float
    lon: float
    population: int
    altitude: int
    needs: dict = field(default_factory=dict)   # multiplicateur par catégorie (1 = normal)
    note: str = ""

    def distance_km(self) -> float:
        R = 6371
        p1, p2 = math.radians(HUB["lat"]), math.radians(self.lat)
        dp, dl = p2 - p1, math.radians(self.lon - HUB["lon"])
        a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return 2 * R * math.asin(math.sqrt(a))


def default_villages() -> list[Village]:
    return [
        Village("Talat N'Yacoub", 30.990, -8.180, 1800, 1150,
                {"Médical": 2.0, "Abri": 1.5}, "Nombreux blessés, maisons détruites"),
        Village("Adassil", 31.110, -8.490, 1200, 1300,
                {"Eau": 2.0, "Communication": 2.0}, "Source coupée, réseau mobile tombé"),
        Village("Ighil", 31.000, -8.390, 700, 1600,
                {"Abri": 2.0, "Énergie": 1.5}, "Altitude : nuits très froides"),
        Village("Imi N'Tala", 31.170, -8.330, 400, 1400,
                {"Médical": 1.5, "Nourriture": 1.5}, "Village isolé, enfants en bas âge"),
        Village("Ouirgane", 31.170, -8.080, 900, 1000,
                {"Nourriture": 1.5, "Hygiène": 1.5}, "Camp de familles déplacées"),
        Village("Asni", 31.250, -7.980, 2500, 1150,
                {"Eau": 1.5, "Hygiène": 1.5}, "Grand camp, risque sanitaire"),
    ]


ALERTS = {
    "🦠 Eau contaminée suspectée": {"Eau": 2.0, "Hygiène": 1.5, "Médical": 1.3},
    "🥶 Nuit glaciale annoncée (−5 °C)": {"Abri": 2.0, "Énergie": 1.5},
    "📵 Réseau coupé": {"Communication": 3.0},
    "🚑 Afflux de blessés": {"Médical": 2.0},
    "👶 Nourrissons signalés": {"Nourriture": 1.5},
}

BASE_PAYLOAD = 60      # kg, charge utile drone au départ
LOSS_PER_KM = 0.8      # kg perdus par km (batterie aller-retour)


def payload_for(village: Village, base: int = BASE_PAYLOAD, loss: float = LOSS_PER_KM) -> int:
    return max(5, int(base - loss * village.distance_km()))


def need_multiplier(village: Village, category: str, alerts: list[str]) -> float:
    m = village.needs.get(category, 1.0)
    for a in alerts:
        m *= ALERTS[a].get(category, 1.0)
    return m


def impact(s: Supply, village: Village, alerts: list[str]) -> int:
    """v_i = urgence × personnes aidées × besoin du village (arrondi, en points d'impact)."""
    return max(1, round(s.urgency * s.people * need_multiplier(village, s.category, alerts)))


def build_instance(stock: list[Supply], village: Village, capacity: int,
                   alerts: list[str], available: dict[str, int] | None = None) -> tuple[Instance, list[Supply]]:
    """Développe le stock en unités 0-1 (sac à dos borné → 0-1)."""
    items, origin = [], []
    for s in stock:
        q = s.stock if available is None else available.get(s.name, 0)
        for k in range(q):
            items.append(Item(f"{s.name} #{k+1}", s.weight, impact(s, village, alerts)))
            origin.append(s)
    return Instance(f"Mission {village.name}", capacity, items, "simulation"), origin
