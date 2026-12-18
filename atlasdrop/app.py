"""
🚁 AtlasDrop — optimiser la cargaison des drones humanitaires dans le Haut Atlas.

Chaque vol de drone est un problème de sac à dos 0-1 : charge utile limitée,
des dizaines d'unités de secours, et une seule question : que faut-il embarquer
pour aider le plus de personnes ?

Lancer :   streamlit run app.py
"""
from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import knapsack_core as kc
from atlas_data import (ALERTS, CAT_COLOR, CAT_ICON, CATEGORIES, HUB, Supply, build_instance,
                        default_stock, default_villages, impact, need_multiplier, payload_for)
from atlas_planner import METHODS, manual_loading, plan_village, solve

st.set_page_config(page_title="AtlasDrop", page_icon="🚁", layout="wide")

VIOLET, GOLD, RED, GREEN, BLUE, ORANGE, GREY = ("#8B5CF6", "#FBBF24", "#F43F5E", "#34D399",
                                                 "#38BDF8", "#FB923C", "#475569")
st.markdown("""
<style>
.block-container {padding-top: 1.4rem; max-width: 1450px;}
.hero {background: radial-gradient(circle at 10% 20%, rgba(244,63,94,.55) 0%, transparent 40%),
        radial-gradient(circle at 85% 25%, rgba(139,92,246,.55) 0%, transparent 42%),
        radial-gradient(circle at 50% 120%, rgba(56,189,248,.45) 0%, transparent 50%), #0B1020;
       border-radius: 22px; padding: 26px 34px; margin-bottom: 14px; border: 1px solid rgba(255,255,255,.08);}
.hero h1 {font-size: 2.5rem; margin: 0; color: #fff; letter-spacing: -1px;}
.hero p {color: #E2E8F0; font-size: 1.05rem; margin: 6px 0 0;}
.pill {display:inline-block; padding: 3px 12px; border-radius: 999px; font-size: .8rem; margin: 10px 6px 0 0;
       background: rgba(255,255,255,.12); color: #F8FAFC; border: 1px solid rgba(255,255,255,.2);}
.card {background: linear-gradient(160deg, rgba(139,92,246,.14), rgba(15,23,42,.6));
       border: 1px solid rgba(139,92,246,.3); border-radius: 16px; padding: 14px 18px; height: 100%;}
.card .k {font-size: .75rem; color: #A5B4FC; text-transform: uppercase; letter-spacing: .08em;}
.card .v {font-size: 1.85rem; font-weight: 800; color: #F8FAFC; line-height: 1.2;}
.card .s {font-size: .82rem; color: #94A3B8;}
.card.win {border-color: rgba(52,211,153,.6); background: linear-gradient(160deg, rgba(52,211,153,.18), rgba(15,23,42,.6));}
.card.win .v {color: #6EE7B7;}
.note {border-left: 4px solid #8B5CF6; background: rgba(139,92,246,.08); padding: 10px 16px;
       border-radius: 0 12px 12px 0; margin: 8px 0 14px; color: #E2E8F0;}
.vcard {border-radius: 14px; padding: 12px 14px; background: rgba(19,26,46,.9); border: 1px solid #263150; margin-bottom: 10px;}
.vcard b {color: #F8FAFC;} .vcard span {color: #94A3B8; font-size: .85rem;}
div[data-testid="stTabs"] button p {font-size: 1.02rem; font-weight: 600;}
</style>""", unsafe_allow_html=True)


def card(col, k, v, s="", win=False):
    col.markdown(f'<div class="card{" win" if win else ""}"><div class="k">{k}</div>'
                 f'<div class="v">{v}</div><div class="s">{s}</div></div>', unsafe_allow_html=True)


def note(t):
    st.markdown(f'<div class="note">{t}</div>', unsafe_allow_html=True)


def layout(fig, h=380, **kw):
    fig.update_layout(template="plotly_dark", height=h, margin=dict(l=10, r=10, t=48, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,.55)",
                      legend=dict(orientation="h", y=-0.15), **kw)
    return fig


def fmt(n) -> str:
    return f"{n:,}".replace(",", " ")


def pct(a, b) -> str:
    return f"{100 * (a - b) / b:+.0f} %" if b else "—"

# ---------------------------------------------------------------------------
# État de l'application
# ---------------------------------------------------------------------------
if "stock" not in st.session_state:
    st.session_state.stock = default_stock()
if "alerts" not in st.session_state:
    st.session_state.alerts = {v.name: [] for v in default_villages()}
VILLAGES = default_villages()
VBY = {v.name: v for v in VILLAGES}

with st.sidebar:
    st.markdown("## 🚁 AtlasDrop")
    st.caption("Optimisation de cargaison pour drones humanitaires · données simulées")
    st.markdown("**Flotte**")
    base = st.slider("Charge utile au départ (kg)", 20, 120, 60, 5)
    loss = st.slider("Perte de charge par km (kg)", 0.0, 2.0, 0.8, 0.1,
                     help="Plus le village est loin, plus la batterie limite la charge.")
    n_drones = st.slider("Drones disponibles", 1, 6, 3)
    n_rot = st.slider("Rotations par drone aujourd'hui", 1, 4, 2)
    method_label = st.selectbox("Moteur d'optimisation", list(METHODS)[:5], index=0)
    METHOD = METHODS[method_label]
    st.divider()
    st.markdown("**🚨 Alertes terrain**")
    for v in VILLAGES:
        st.session_state.alerts[v.name] = st.multiselect(v.name, list(ALERTS),
                                                         default=st.session_state.alerts[v.name],
                                                         key=f"al_{v.name}")
    if st.button("Réinitialiser le stock"):
        st.session_state.stock = default_stock()

STOCK: list[Supply] = st.session_state.stock
ALERT = st.session_state.alerts


def cap(v):
    return payload_for(v, base, loss)


def priority(v) -> float:
    """Priorité d'un village = population × besoin moyen (alertes comprises)."""
    return v.population * sum(need_multiplier(v, c, ALERT[v.name]) for c in CATEGORIES) / len(CATEGORIES)

# ---------------------------------------------------------------------------
# Plan de la journée (toute la flotte)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def day_plan(stock_key, alerts_key, base, loss, n_slots, method):
    stock = [Supply(*s) for s in stock_key]
    alerts = dict(alerts_key)
    order = sorted(VILLAGES, key=lambda v: -(v.population * sum(
        need_multiplier(v, c, alerts[v.name]) for c in CATEGORIES)))
    out = {}
    for m in (method, "manual"):
        avail = {s.name: s.stock for s in stock}
        rows = []
        for slot in range(n_slots):
            v = order[slot % len(order)]
            fl, avail = plan_village(stock, v, payload_for(v, base, loss), alerts[v.name], 1, m, avail)
            f = fl[0]
            rows.append(dict(vol=slot + 1, village=v.name, capacite=f.capacity, charge=f.weight,
                             impact=f.impact, personnes=f.people, temps_ms=f.result.time_ms,
                             cargaison=", ".join(f"{q}× {n}" for n, q in f.loaded.items())))
        out[m] = pd.DataFrame(rows)
    return out


stock_key = tuple((s.name, s.category, s.weight, s.urgency, s.people, s.stock) for s in STOCK)
alerts_key = tuple((k, tuple(v)) for k, v in ALERT.items())
PLAN = day_plan(stock_key, alerts_key, base, loss, n_drones * n_rot, METHOD)
opt_df, man_df = PLAN[METHOD], PLAN["manual"]

n_units = sum(s.stock for s in STOCK)
n_alerts = sum(len(a) for a in ALERT.values())
st.markdown(f"""
<div class="hero"><h1>🚁 AtlasDrop</h1>
<p>Après le séisme, les pistes sont coupées. Chaque drone ne peut porter que quelques dizaines de kilos :
AtlasDrop décide <b>quoi embarquer, pour quel village</b>, afin d'aider le plus de personnes possible.</p>
<span class="pill">{len(VILLAGES)} villages isolés</span><span class="pill">{n_units} unités au hub</span>
<span class="pill">{n_drones} drones × {n_rot} rotations</span><span class="pill">{n_alerts} alerte(s) active(s)</span>
<span class="pill">Moteur : {method_label}</span></div>""", unsafe_allow_html=True)

tabs = st.tabs(["🗺️ Centre d'opérations", "🚁 Préparer un vol", "📦 Stock", "🧠 Sous le capot"])

# ===========================================================================
# 1. CENTRE D'OPÉRATIONS
# ===========================================================================
with tabs[0]:
    k = st.columns(4)
    po, pm = int(opt_df.personnes.sum()), int(man_df.personnes.sum())
    io, im = int(opt_df.impact.sum()), int(man_df.impact.sum())
    card(k[0], "Personnes aidées aujourd'hui", fmt(po), f"chargement manuel : {fmt(pm)}", win=po >= pm)
    card(k[1], "Gain grâce à l'optimisation", f"+{fmt(po - pm)}", f"personnes ({pct(po, pm)})", win=True)
    card(k[2], "Impact humanitaire", fmt(io), f"vs {fmt(im)} en manuel ({pct(io, im)})")
    card(k[3], "Calcul de tout le plan", f"{opt_df.temps_ms.sum():.0f} ms",
         f"{len(opt_df)} vols · {len(opt_df)} sacs à dos résolus")
    st.markdown("")
    c1, c2 = st.columns([1.35, 1])
    with c1:
        fig = go.Figure()
        for _, r in opt_df.groupby("village", as_index=False).agg(vols=("vol", "count")).iterrows():
            v = VBY[r.village]
            fig.add_scatter(x=[HUB["lon"], v.lon], y=[HUB["lat"], v.lat], mode="lines",
                            line=dict(color="rgba(139,92,246,.55)", width=1.5 + 2 * r.vols, dash="dot"),
                            hoverinfo="skip", showlegend=False)
        for km in (10, 20, 30):
            ang = [i * 2 * math.pi / 120 for i in range(121)]
            dlat, dlon = km / 111.0, km / (111.0 * math.cos(math.radians(HUB["lat"])))
            fig.add_scatter(x=[HUB["lon"] + dlon * math.cos(a) for a in ang],
                            y=[HUB["lat"] + dlat * math.sin(a) for a in ang], mode="lines",
                            line=dict(color="rgba(148,163,184,.25)", width=1), hoverinfo="skip", showlegend=False)
            fig.add_annotation(x=HUB["lon"] + dlon * 0.71, y=HUB["lat"] + dlat * 0.71, showarrow=False,
                               text=f"{km} km · {max(5, int(base - loss * km))} kg",
                               font=dict(size=11, color="#94A3B8"))
        pr = {v.name: priority(v) for v in VILLAGES}
        mx = max(pr.values())
        fig.add_scatter(
            x=[v.lon for v in VILLAGES], y=[v.lat for v in VILLAGES], mode="markers+text",
            text=[f"{v.name}{' 🚨' if ALERT[v.name] else ''}" for v in VILLAGES],
            textposition=["middle left" if v.name == "Imi N'Tala" else "top center" for v in VILLAGES],
            textfont=dict(color="#E2E8F0", size=13),
            marker=dict(size=[18 + 30 * math.sqrt(v.population / 2500) for v in VILLAGES],
                        color=[pr[v.name] / mx for v in VILLAGES], colorscale=[[0, "#FBBF24"], [1, "#F43F5E"]],
                        line=dict(color="white", width=1.5), showscale=False),
            hovertext=[f"<b>{v.name}</b><br>{v.population} hab. · {v.altitude} m<br>{v.distance_km():.1f} km"
                       f" → charge {cap(v)} kg<br>{v.note}" for v in VILLAGES], hoverinfo="text", showlegend=False)
        fig.add_scatter(x=[HUB["lon"]], y=[HUB["lat"]], mode="markers+text", text=["🏁 Hub Amizmiz"],
                        textposition="bottom center", marker=dict(size=22, symbol="star", color=VIOLET,
                                                                  line=dict(color="white", width=1.5)),
                        showlegend=False, hoverinfo="text", hovertext="Hub logistique")
        fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, range=[-8.62, -7.86])
        fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x", scaleratio=1.17)
        st.plotly_chart(layout(fig, 520, title="Carte des opérations (schéma) · taille = population · rouge = priorité"))
    with c2:
        st.markdown("##### Villages, par priorité")
        for v in sorted(VILLAGES, key=lambda v: -priority(v)):
            n_v = int((opt_df.village == v.name).sum())
            al = " · ".join(ALERT[v.name])
            st.markdown(f'<div class="vcard"><b>{v.name}</b> — {v.population} hab. · {v.distance_km():.0f} km · '
                        f'charge {cap(v)} kg · <b>{n_v} vol(s)</b><br><span>{v.note}'
                        f'{"<br>🚨 " + al if al else ""}</span></div>', unsafe_allow_html=True)
    st.markdown("##### Plan de vol de la journée")
    show = opt_df.copy()
    st.dataframe(show[["vol", "village", "capacite", "charge", "personnes", "impact", "cargaison"]],
                 hide_index=True, column_config={
                     "capacite": st.column_config.NumberColumn("capacité (kg)"),
                     "charge": st.column_config.ProgressColumn("charge (kg)", min_value=0, max_value=int(base),
                                                               format="%d kg")})
    note("Les villages sont servis par ordre de priorité ; le stock est partagé, donc chaque vol est un nouveau "
         "sac à dos sur ce qui reste au hub. Ajoute une alerte dans la barre latérale : tout le plan se recalcule.")

# ===========================================================================
# 2. PRÉPARER UN VOL
# ===========================================================================
with tabs[1]:
    c = st.columns([1.3, 1, 1])
    vname = c[0].selectbox("Village destinataire", [v.name for v in sorted(VILLAGES, key=lambda v: -priority(v))])
    v = VBY[vname]
    rot = c[1].number_input("Nombre de rotations vers ce village", 1, 6, 1)
    c[2].metric("Charge utile possible", f"{cap(v)} kg", f"−{base - cap(v)} kg (distance {v.distance_km():.1f} km)",
                delta_color="inverse")
    fo, _ = plan_village(STOCK, v, cap(v), ALERT[vname], rot, METHOD)
    fm, _ = plan_village(STOCK, v, cap(v), ALERT[vname], rot, "manual")
    po, pm = sum(f.people for f in fo), sum(f.people for f in fm)
    io, im = sum(f.impact for f in fo), sum(f.impact for f in fm)
    k = st.columns(4)
    card(k[0], "Personnes aidées (AtlasDrop)", fmt(po), f"{rot} vol(s)", win=True)
    card(k[1], "Chargement manuel", fmt(pm), "le plus urgent d'abord")
    card(k[2], "Gain", f"+{fmt(po - pm)}", f"personnes · impact {pct(io, im)}", win=po > pm)
    card(k[3], "Temps de décision", f"{sum(f.result.time_ms for f in fo):.1f} ms",
         f"{fo[0].inst.n} unités candidates · 2^{fo[0].inst.n} combinaisons")
    st.markdown("")

    def manifest_fig(f, title):
        fig = go.Figure()
        used = 0
        for name, q in f.loaded.items():
            s = next(s for s in STOCK if s.name == name)
            fig.add_bar(y=[""], x=[q * s.weight], orientation="h", name=f"{CAT_ICON[s.category]} {name}",
                        marker=dict(color=CAT_COLOR[s.category], line=dict(color="#0B1020", width=2)),
                        text=f"{q}× {name}", textposition="inside", insidetextanchor="middle",
                        hovertemplate=f"{q}× {name}<br>{q * s.weight} kg · {q * s.people} pers.<extra></extra>")
            used += q * s.weight
        if used < f.capacity:
            fig.add_bar(y=[""], x=[f.capacity - used], orientation="h", name="Libre", hoverinfo="skip",
                        marker=dict(color="rgba(148,163,184,.15)"), text=f"libre {f.capacity - used} kg",
                        textposition="inside")
        fig.add_vline(x=f.capacity, line=dict(color=RED, dash="dash", width=2))
        fig.update_layout(barmode="stack", showlegend=False, xaxis_title="kg")
        return layout(fig, 150, title=title)

    for a, b in zip(fo, fm):
        st.markdown(f"##### Vol {a.rotation} → {vname}")
        st.plotly_chart(manifest_fig(a, f"🚁 AtlasDrop · {a.weight}/{a.capacity} kg · {a.people} personnes aidées"))
        st.plotly_chart(manifest_fig(b, f"🧍 Manuel · {b.weight}/{b.capacity} kg · {b.people} personnes aidées"))
        added = {n: q - b.loaded.get(n, 0) for n, q in a.loaded.items() if q > b.loaded.get(n, 0)}
        removed = {n: q - a.loaded.get(n, 0) for n, q in b.loaded.items() if q > a.loaded.get(n, 0)}
        if added or removed:
            note("<b>Ce que l'optimiseur change :</b> "
                 + " · ".join(f"➕ {q}× {n}" for n, q in added.items())
                 + ("  |  " if added and removed else "")
                 + " · ".join(f"➖ {q}× {n}" for n, q in removed.items())
                 + "<br>Le manuel remplit vite avec les objets lourds et urgents ; l'optimum combine des objets "
                   "légers à fort impact pour exploiter chaque kilo.")
    with st.expander("📋 Bordereau de chargement (à imprimer)"):
        rows = []
        for f in fo:
            for name, q in f.loaded.items():
                s = next(s for s in STOCK if s.name == name)
                rows.append(dict(vol=f.rotation, article=name, categorie=s.category, quantite=q,
                                 poids_kg=q * s.weight, personnes=q * s.people))
        d = pd.DataFrame(rows)
        st.dataframe(d, hide_index=True)
        st.download_button("Télécharger le bordereau (CSV)", d.to_csv(index=False).encode("utf-8-sig"),
                           f"bordereau_{vname}.csv", "text/csv")

# ===========================================================================
# 3. STOCK & MODÉLISATION
# ===========================================================================
with tabs[2]:
    st.subheader("Le stock du hub et comment AtlasDrop l'évalue")
    c1, c2 = st.columns([1, 1.1])
    with c1:
        st.markdown('<div class="vcard"><b>⚖️ Ce que le drone peut porter</b><br><span>60 kg au départ, '
                    'moins pour les villages éloignés : la batterie doit tenir l\'aller-retour.</span></div>'
                    '<div class="vcard"><b>⭐ Ce que vaut un article</b><br><span>Plus il est urgent, plus il aide de '
                    'personnes et plus le village en a besoin, plus il compte. AtlasDrop le traduit en '
                    '« points d\'impact ».</span></div>'
                    '<div class="vcard"><b>🚨 Ce que changent les alertes</b><br><span>Une alerte rend une catégorie '
                    'plus importante pour un village : avec de l\'eau contaminée, filtres et pastilles passent en '
                    'priorité.</span></div>'
                    '<div class="vcard"><b>🎯 Ce que fait AtlasDrop</b><br><span>Il choisit la combinaison d\'articles '
                    'qui rapporte le plus de points sans dépasser la charge du drone.</span></div>',
                    unsafe_allow_html=True)
    with c2:
        st.markdown("**Stock au hub — modifiable**")
        df = pd.DataFrame([s.__dict__ for s in STOCK]).rename(columns={
            "name": "article", "category": "catégorie", "weight": "poids (kg)", "urgency": "urgence 1-5",
            "people": "personnes / unité", "stock": "stock"})
        ed = st.data_editor(df, hide_index=True, num_rows="dynamic", key="stock_ed",
                            column_config={"catégorie": st.column_config.SelectboxColumn(options=CATEGORIES)})
        if st.button("✅ Appliquer les modifications du stock", type="primary"):
            new = []
            for r in ed.dropna().itertuples(index=False):
                if int(r[2]) > 0:
                    new.append(Supply(str(r[0]), str(r[1]), int(r[2]), int(r[3]), int(r[4]), int(r[5])))
            st.session_state.stock = new
            st.rerun()
    st.markdown("**Impact d'une unité selon le village (alertes comprises)**")
    z = [[impact(s, v, ALERT[v.name]) for v in VILLAGES] for s in STOCK]
    fig = go.Figure(go.Heatmap(z=z, x=[v.name for v in VILLAGES], y=[f"{CAT_ICON[s.category]} {s.name}" for s in STOCK],
                               colorscale="Magma", text=z, texttemplate="%{text}", hovertemplate="%{y}<br>%{x} : %{z}<extra></extra>"))
    st.plotly_chart(layout(fig, 640, title="Le même objet n'a pas la même valeur partout"))
    ratio = sorted(STOCK, key=lambda s: -(s.urgency * s.people / s.weight))
    fig = go.Figure(go.Bar(x=[s.name for s in ratio], y=[s.urgency * s.people / s.weight for s in ratio],
                           marker_color=[CAT_COLOR[s.category] for s in ratio]))
    fig.update_yaxes(title="impact par kg (sans alerte)")
    st.plotly_chart(layout(fig, 380, title="Les articles qui aident le plus par kilo"))

# ===========================================================================
# 4. SOUS LE CAPOT — le cours appliqué
# ===========================================================================
with tabs[3]:
    st.subheader("Toutes les méthodes du cours, sur le vol réel")
    vname2 = st.selectbox("Vol étudié", [v.name for v in VILLAGES], key="v2")
    v2 = VBY[vname2]
    inst, origin = build_instance(STOCK, v2, cap(v2), ALERT[vname2])
    OPT = kc.dynamic_programming(inst).value
    k = st.columns(4)
    card(k[0], "Unités candidates", f"n = {inst.n}", f"C = {inst.capacity} kg")
    card(k[1], "Combinaisons", f"2^{inst.n}", f"≈ {2 ** inst.n:.2e}")
    card(k[2], "Force brute à 10⁹ /s", f"{2 ** inst.n / 1e9 / 3.15e7:.1e} ans", "recherche exhaustive impossible")
    card(k[3], "Optimum prouvé", f"Z* = {fmt(OPT)}", "points d'impact")
    st.markdown("")
    runs = []
    for label, fn in [("Branch & Bound", lambda: kc.branch_and_bound(inst)),
                      ("Programmation dynamique", lambda: kc.dynamic_programming(inst)),
                      ("PLNE (PuLP)", lambda: kc.plne_pulp(inst) if kc.pulp_available() else None),
                      ("Glouton valeur/poids", lambda: kc.greedy(inst)),
                      ("Manuel (urgence)", lambda: manual_loading(inst, origin)),
                      ("Descente First", lambda: kc.local_search(inst, kc.greedy(inst).x, "first")),
                      ("Descente Best", lambda: kc.local_search(inst, kc.greedy(inst).x, "best")),
                      ("Recherche taboue", lambda: kc.tabu_search(inst, kc.greedy(inst).x, 300, 4))]:
        r = fn()
        if r is None:
            continue
        runs.append(dict(méthode=label, famille=r.family, impact=r.value, poids=r.weight,
                         gap=round(kc.gap_percent(OPT, r.value), 2), temps_ms=round(r.time_ms, 3),
                         preuve="✅" if r.proven_optimal else "—", nœuds=r.nodes, évaluations=r.evaluations,
                         _r=r))
    d = pd.DataFrame(runs)
    st.dataframe(d.drop(columns=["_r"]), hide_index=True, column_config={
        "gap": st.column_config.ProgressColumn("gap à l'optimum", min_value=0,
                                               max_value=max(5.0, float(d.gap.max())), format="%.2f %%")})
    c1, c2 = st.columns(2)
    colors = {"Exacte": BLUE, "Heuristique": ORANGE, "Métaheuristique": VIOLET}
    fig = go.Figure(go.Bar(x=d.méthode, y=d.gap, marker_color=[colors.get(f, GREY) for f in d.famille],
                           text=[f"{g:.1f} %" for g in d.gap], textposition="outside"))
    fig.update_yaxes(title="écart à l'optimum (%)")
    c1.plotly_chart(layout(fig, 360, title="Qualité : écart à l'optimum"))
    fig = go.Figure(go.Bar(x=d.méthode, y=d.temps_ms, marker_color=[colors.get(f, GREY) for f in d.famille]))
    fig.update_yaxes(type="log", title="ms (log)")
    c2.plotly_chart(layout(fig, 360, title="Temps de calcul"))
    ts = d[d.méthode == "Recherche taboue"]._r.iloc[0]
    h = pd.DataFrame(ts.history)
    fig = go.Figure()
    fig.add_scatter(x=h.iteration, y=h.courant, name="solution courante", line=dict(color=BLUE, width=1.5))
    fig.add_scatter(x=h.iteration, y=h.meilleur, name="meilleure x*", line=dict(color=GOLD, width=3, shape="hv"))
    fig.add_hline(y=OPT, line=dict(color=GREEN, dash="dot"), annotation_text="optimum prouvé")
    st.plotly_chart(layout(fig, 360, title="Recherche taboue : accepter des dégradations pour mieux remonter"))
    note("<b>Chapitre 1</b> : modélisation et explosion 2ⁿ · <b>Méthodes exactes</b> : Branch & Bound (borne "
         "fractionnaire), PLNE avec PuLP, programmation dynamique · <b>Chapitre 3</b> : glouton, voisinages "
         "bit/échange, first vs best improvement, recherche taboue avec aspiration et diversification, "
         "évaluation par gap %.")

    st.markdown("#### Et si l'opération grandissait ? (passage à l'échelle)")
    note("Avec des exemplaires identiques, le Branch & Bound naïf explore des branches symétriques à l'infini. "
         "AtlasDrop <b>brise la symétrie</b> : si l'on refuse un exemplaire, on refuse les suivants identiques.")
    if st.button("🚀 Tester avec 100 → 3 000 unités en stock", type="primary"):
        rows, bar = [], st.progress(0.0)
        sizes = [100, 300, 600, 1000, 2000, 3000]
        for i, mult in enumerate(sizes):
            big = []
            reps = max(1, mult // n_units)
            for s in STOCK:
                big.append(Supply(s.name, s.category, s.weight, s.urgency, s.people, s.stock * reps))
            I2, o2 = build_instance(big, v2, cap(v2) * reps // 2 + cap(v2), ALERT[vname2])
            opt2 = kc.dynamic_programming(I2)
            for lab, r in [("Branch & Bound", kc.branch_and_bound(I2)), ("Programmation dynamique", opt2),
                           ("Glouton", kc.greedy(I2)),
                           ("Recherche taboue", kc.tabu_search(I2, kc.greedy(I2).x, 150, 6, neighbourhood="flip"))]:
                rows.append(dict(n=I2.n, méthode=lab, temps=r.time_ms, gap=kc.gap_percent(opt2.value, r.value)))
            bar.progress((i + 1) / len(sizes))
        b = pd.DataFrame(rows)
        c1, c2 = st.columns(2)
        fig = go.Figure()
        for m, dd in b.groupby("méthode"):
            fig.add_scatter(x=dd.n, y=dd.temps, name=m, mode="lines+markers", line=dict(width=3))
        fig.update_yaxes(type="log", title="ms (log)")
        fig.update_xaxes(title="unités candidates n")
        c1.plotly_chart(layout(fig, 380, title="Temps de calcul quand le stock grossit"))
        fig = go.Figure()
        for m, dd in b[b.méthode.isin(["Glouton", "Recherche taboue"])].groupby("méthode"):
            fig.add_scatter(x=dd.n, y=dd.gap, name=m, mode="lines+markers", line=dict(width=3))
        fig.update_yaxes(title="gap (%)")
        fig.update_xaxes(title="unités candidates n")
        c2.plotly_chart(layout(fig, 380, title="Écart à l'optimum des heuristiques"))

st.caption("AtlasDrop · prototype académique · données simulées inspirées du séisme d'Al Haouz (2023). "
           "Les valeurs d'impact sont un modèle de décision, pas une mesure.")
