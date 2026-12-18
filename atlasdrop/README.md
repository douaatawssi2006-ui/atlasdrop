# 🚁 AtlasDrop

**Optimiser la cargaison des drones humanitaires après un séisme dans le Haut Atlas.**

Les pistes sont coupées et un drone cargo ne porte que quelques dizaines de kilos, d'autant moins que le village est loin.
À chaque vol, il faut choisir parmi près de 100 unités de secours (kits médicaux, filtres à eau, tentes, téléphones
satellites…) celles qui aideront le plus de personnes. C'est un **problème du sac à dos 0-1**, résolu ici avec les
méthodes du cours d'optimisation combinatoire.

> Prototype académique. Les données sont **simulées**, en s'inspirant du séisme d'Al Haouz (2023).
> Les scores d'impact sont un modèle de décision, pas une mesure.

## Lancer l'application

```bash
pip install -r requirements.txt
streamlit run app.py
```

Sous Windows : double-clic sur `lancer.bat`.

## Les quatre écrans

| Écran | Ce qu'il fait |
|---|---|
| 🗺️ Centre d'opérations | Carte des villages, priorités, plan de vol de toute la flotte pour la journée, gain par rapport au chargement manuel |
| 🚁 Préparer un vol | Cargaison optimale vers un village, comparée au chargement manuel, bordereau CSV téléchargeable |
| 📦 Stock & modélisation | Passage du terrain au modèle mathématique, stock modifiable, impact de chaque article selon le village |
| 🧠 Sous le capot | Toutes les méthodes du cours sur le vol réel (B&B, programmation dynamique, PLNE, glouton, descentes, recherche taboue) et passage à l'échelle |

Les **alertes terrain** de la barre latérale (eau contaminée, nuit glaciale, réseau coupé, afflux de blessés…) changent
les besoins d'un village, et tout le plan se recalcule en quelques millisecondes.

## Le modèle

- objet i : une unité du stock · poids w_i en kg · x_i = 1 si elle part
- valeur v_i = urgence × personnes aidées × besoin du village pour sa catégorie
- capacité C = charge utile au départ − perte par km × distance
- max Σ v_i x_i sous Σ w_i x_i ≤ C

## Fichiers

- `app.py` : l'application Streamlit
- `atlas_data.py` : villages, stock, alertes et modélisation de l'impact
- `atlas_planner.py` : planification des vols (un sac à dos par vol, stock partagé)
- `knapsack_core.py` : les algorithmes du cours (exhaustive, Backtracking, Branch & Bound, prog. dynamique, PLNE, glouton, descentes, recherche taboue)
- `test_atlasdrop.py` / `test_cours.py` : tests (le moteur retrouve les résultats du cours)
