
# ============================================
# MiniBasket Analytics — STRICT DATE MODE (v6)
# ============================================
# - Solo date esistenti
# - Esclude giocatori con <10 partite
# - Radar SINGOLI: titolo = solo NOME (colore del giocatore); statistiche mostrate sotto
# - Classifica per mese: selezione ANNO -> MESE (nome italiano)
# - Classifica finale: solo Media e Varianza (niente Somma)
# - Radar normalizzato su TUTTI i giocatori validi nel range (indipendente da quanti mostri)
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import pearsonr, spearmanr

# ---------------- CONFIG ----------------
st.set_page_config(page_title="LunchBasket Analytics", layout="wide")
CSV_PATH = "LB_Data_merged.csv"
DATE_COL = "DATE"
NON_PLAYER = {
    DATE_COL, "MEAN", "MAX_Score", "MIN_Score",
    "Tmax", "Tmin", "Tmed", "Pioggia", "Vento", "Sole", "PM10"
}
PLAYER_COLS_MANUAL: list[str] = []   # opzionale: elenco esplicito dei 25 giocatori
MIN_GAMES = 30

# Mesi in italiano
MONTH_IT = {
    1: "Gennaio", 2: "Febbraio", 3: "Marzo", 4: "Aprile",
    5: "Maggio", 6: "Giugno", 7: "Luglio", 8: "Agosto",
    9: "Settembre", 10: "Ottobre", 11: "Novembre", 12: "Dicembre"
}
#Labels variabili ambientali
ENV_LABELS = {
    "Tmax": "Temperatura massima (°C)",
    "Tmin": "Temperatura minima (°C)",
    "Tmed": "Temperatura media (°C)",
    "Pioggia": "Pioggia (mm)",
    "Sole": "Ore di sole",
    "Vento": "Velocità del vento (km/h)",
    "PM10": "PM10 (μg/m³)"
}
# ---------------- LOAD ----------------
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    d_try1 = pd.to_datetime(df[DATE_COL], format="%d/%m/%Y", errors="coerce")
    d_try2 = pd.to_datetime(df[DATE_COL], errors="coerce")
    df[DATE_COL] = d_try1.fillna(d_try2)
    df = df[~df[DATE_COL].isna()].copy()
    df.sort_values(DATE_COL, inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

df_all = load_data(CSV_PATH)

# Colonne giocatore
if PLAYER_COLS_MANUAL:
    BASE_PLAYER_COLS = PLAYER_COLS_MANUAL
else:
    num_cols = df_all.select_dtypes(include="number").columns.tolist()
    BASE_PLAYER_COLS = [c for c in num_cols if c not in NON_PLAYER]

# Filtro giocatori con almeno MIN_GAMES partite (su tutto il file)
long_tmp_all = df_all.melt(
    id_vars=[DATE_COL],
    value_vars=BASE_PLAYER_COLS,
    var_name="Giocatore",
    value_name="Score"
).dropna(subset=["Score"])
games_per_player_all = long_tmp_all.groupby("Giocatore")["Score"].count()
VALID_PLAYERS = games_per_player_all[games_per_player_all >= MIN_GAMES].index.tolist()
PLAYER_COLS = [p for p in BASE_PLAYER_COLS if p in VALID_PLAYERS]

# Utility
def to_long(df_in: pd.DataFrame, players: list[str]) -> pd.DataFrame:
    id_vars = [c for c in [DATE_COL,"MEAN","MAX_Score","MIN_Score","Tmax","Tmin","Tmed","Pioggia","Vento","Sole","PM10"] if c in df_in.columns]
    if not players:
        return pd.DataFrame(columns=id_vars+["Giocatore","Score"])
    long_df = df_in.melt(id_vars=id_vars, value_vars=players, var_name="Giocatore", value_name="Score")
    return long_df.dropna(subset=["Score"])

# Date esistenti
EXISTING_DATES = sorted(pd.to_datetime(df_all[DATE_COL]).dt.date.unique().tolist())
min_date, max_date = EXISTING_DATES[0], EXISTING_DATES[-1]

# Colori giocatore
palette = (
    px.colors.qualitative.Bold
    + px.colors.qualitative.Dark24
    + px.colors.qualitative.Set3
    + px.colors.qualitative.Pastel
)
COLOR_MAP = {p: palette[i % len(palette)] for i, p in enumerate(sorted(PLAYER_COLS))}

# ---------------- Sidebar ----------------
st.sidebar.header("Filtri")
st.sidebar.write(f"File: **{CSV_PATH}**")
st.sidebar.caption(f"Date disponibili: **{min_date} → {max_date}**")
st.sidebar.caption(f"GIOCATORI CON ≥{MIN_GAMES} PARTITE: {len(PLAYER_COLS)}")

sel_start, sel_end = st.sidebar.select_slider(
    "Intervallo date",
    options=EXISTING_DATES,
    value=(min_date, max_date)
)

ALLOWED_DATES = [d for d in EXISTING_DATES if sel_start <= d <= sel_end]
df = df_all[df_all[DATE_COL].dt.date.isin(ALLOWED_DATES)].copy()
df_long = to_long(df, PLAYER_COLS)

players_selected = st.sidebar.multiselect(
    "Giocatori (per analisi generali)",
    options=PLAYER_COLS,
    default=PLAYER_COLS[:8] if len(PLAYER_COLS) > 8 else PLAYER_COLS
)

# ---------------- Header & KPI ----------------
st.title("🏀 Lunch Basket Analytics v0.7")


c1,c2,c3 = st.columns(3)
c1.metric("Partite giocate", df[DATE_COL].nunique())
c2.metric("Player disponibili", len(PLAYER_COLS))
c3.metric("Player selezionati", len(players_selected))

st.divider()

# ==========================================================
# CLASSIFICA FINALE — solo Media e Varianza (niente Somma)
# ==========================================================
st.subheader("🏁 Classifica FINALE — Anno LunchBasket 2024/2025")

df_all_long = to_long(df_all, PLAYER_COLS)
agg_all = df_all_long.groupby("Giocatore", as_index=False)["Score"].agg(
    Media=lambda s: s.mean(),
    Varianza=lambda s: s.var(ddof=1),
    Partite='count'
)

def make_ranked(df_in: pd.DataFrame, col: str, ascending: bool) -> pd.DataFrame:
    d = df_in.sort_values(col, ascending=ascending).reset_index(drop=True).copy()
    d.insert(0, "Posizione", d.index + 1)
    d["Media"] = d["Media"].map(lambda x: round(x,1))
    return d

c1, c2 = st.columns(2)
with c1:
    st.markdown("**🥇 Podio — Media**")
    d_media = make_ranked(agg_all, "Media", ascending=False)
    for _, row in d_media.head(3).iterrows():
        medal = "🥇" if row["Posizione"]==1 else ("🥈" if row["Posizione"]==2 else "🥉")
        st.write(f"{medal} **{row['Posizione']}. {row['Giocatore']}** — {row['Media']:.1f}")
with c2:
    st.markdown("**🥇 Podio — Varianza**")
    d_var = make_ranked(agg_all, "Varianza", ascending=True)
    for _, row in d_var.head(3).iterrows():
        medal = "🥇" if row["Posizione"]==1 else ("🥈" if row["Posizione"]==2 else "🥉")
        st.write(f"{medal} **{row['Posizione']}. {row['Giocatore']}** — {row['Varianza']:.2f}")

st.markdown("### Classifica completa — Media")
st.dataframe(d_media, use_container_width=True)

st.markdown("### Classifica completa — Varianza")
st.dataframe(d_var, use_container_width=True)

st.divider()
# ==========================================================
# CLASSIFICA MENSILE — Selezione ANNO -> MESE (italiano)
# ==========================================================
st.subheader("📅 Classifica per mese")

if df.empty:
    st.info("Nessun dato nelle date selezionate.")
else:
    df_aux = df.assign(Anno = df[DATE_COL].dt.year,
                       MeseNum = df[DATE_COL].dt.month,
                       Mese = df[DATE_COL].dt.month.map(MONTH_IT))
    # Anni disponibili (ordinati)
    years = sorted(df_aux["Anno"].unique().tolist())
    y_selected = st.selectbox("Anno", options=years, index=len(years)-1)

    # Mesi disponibili per quell'anno (rispettando le date filtrate)
    months_for_year = (
        df_aux[df_aux["Anno"]==y_selected]
        .sort_values("MeseNum")[["MeseNum","Mese"]]
        .drop_duplicates()
        .values.tolist()
    )
    if not months_for_year:
        st.info("Nessun mese disponibile per l'anno selezionato.")
    else:
        # select by name (Italian)
        month_names = [m[1] for m in months_for_year]
        m_selected_name = st.selectbox("Mese", options=month_names, index=len(month_names)-1)
        # recover month number
        m_selected_num = [m[0] for m in months_for_year if m[1]==m_selected_name][0]

        criterio = st.selectbox("Criterio classifica", ["Media", "Varianza", "Entrambe (rank combinato)"])

        # Filtra df_long per anno/mese selezionati
        df_long_aux = df_long.assign(Anno=df_long[DATE_COL].dt.year,
                                     Mese=df_long[DATE_COL].dt.month)
        df_m = df_long_aux[(df_long_aux["Anno"]==y_selected) & (df_long_aux["Mese"]==m_selected_num)].copy()

        if df_m.empty:
            st.warning("Nessun dato per il mese selezionato.")
        else:
            pool = players_selected if players_selected else PLAYER_COLS
            df_m = df_m[df_m["Giocatore"].isin(pool)]
            agg_m = df_m.groupby("Giocatore", as_index=False)["Score"].agg(
                Media=lambda s: s.mean(),
                Varianza=lambda s: s.var(ddof=1),
                Partite='count'
            )
            if criterio == "Media":
                agg_m = agg_m.sort_values("Media", ascending=False); ycol="Media"
            elif criterio == "Varianza":
                agg_m = agg_m.sort_values("Varianza", ascending=True); ycol="Varianza"
            else:
                agg_m["rank_media"] = agg_m["Media"].rank(method="first", ascending=False)
                agg_m["rank_var"] = agg_m["Varianza"].rank(method="first", ascending=True)
                agg_m["rank_combo"] = agg_m["rank_media"] + agg_m["rank_var"]
                agg_m = agg_m.sort_values("rank_combo", ascending=True); ycol="rank_combo"

            agg_m = agg_m.reset_index(drop=True)
            agg_m.insert(0, "Posizione", agg_m.index + 1)
            agg_m["Media"] = agg_m["Media"].map(lambda x: round(x,1))

            st.dataframe(agg_m, use_container_width=True)
            fig_m = px.bar(agg_m, x="Giocatore", y=ycol,
                           title=f"Classifica {m_selected_name} {y_selected} — {criterio}",
                           color="Giocatore", color_discrete_map=COLOR_MAP,
                           hover_data=["Posizione","Media","Varianza","Partite"])
            st.plotly_chart(fig_m, use_container_width=True)

st.divider()

# ==========================================================
# RADAR SINGOLI — Titolo: solo nome (colorato) + stats sotto
# ==========================================================
st.subheader("🛰️ Statistiche per player")

def compute_metrics(df_long_in: pd.DataFrame, players: list[str]) -> pd.DataFrame:
    if df_long_in.empty or not players:
        return pd.DataFrame(columns=["Giocatore","Media","Varianza","Max","Std","Partite"])
    g = (df_long_in[df_long_in["Giocatore"].isin(players)]
         .groupby("Giocatore")["Score"]
         .agg(Media="mean", Varianza=lambda s: s.var(ddof=1), Max="max", Std=lambda s: s.std(ddof=1), Partite="count")
         .reset_index())
    return g

# Radar: scegli i giocatori da vedere
if players_selected:
    radar_players = st.multiselect(
        "Scegli il Player da mostrare",
        options=players_selected,
        default=players_selected[:4] if len(players_selected)>4 else players_selected
    )
else:
    radar_players = []

# Calcola la SCALA di normalizzazione su **TUTTI** i giocatori validi nel RANGE
metrics_all_valid = compute_metrics(df_long, PLAYER_COLS)  # base indipendente
METRICS = ["Partite","Varianza","Media","Max","Std"]

if not radar_players or metrics_all_valid.empty:
    st.info("Seleziona almeno un Player.")
else:
    global_mins = {m: metrics_all_valid[m].min() for m in METRICS}
    global_maxs = {m: metrics_all_valid[m].max() for m in METRICS}

    cols = st.columns(3)
    for i, p in enumerate(radar_players):
        row = metrics_all_valid[metrics_all_valid["Giocatore"]==p]
        if row.empty:
            continue
        vals = {m: float(row.iloc[0][m]) for m in METRICS}
        rvals = []
        for m in METRICS:
            a, b, v = global_mins[m], global_maxs[m], vals[m]
            if pd.isna(a) or pd.isna(b) or b == a:
                rvals.append(0.0)
            else:
                rvals.append((v - a) / (b - a))
        theta = METRICS + [METRICS[0]]
        r = rvals + [rvals[0]]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=r, theta=theta, fill='toself', name=p,
            line=dict(color=COLOR_MAP.get(p)),
            fillcolor=COLOR_MAP.get(p), opacity=0.25
        ))
        fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0,1])),
        showlegend=False,
        title=dict(
        text=p,
        font=dict(color=COLOR_MAP.get(p), size=25),  # <-- cambia la grandezza qui
        x=0.5,  # <-- regola la centratura orizzontale (0.5 = centro perfetto)
        xanchor='center',
        y=0.88,  # valore più basso = più vicino al grafico (default ~1.0)
        yanchor='top',
            )
        )
        with cols[i % 3]:
            st.plotly_chart(fig, use_container_width=True)
            # stats sotto il grafico (valori reali)
            st.markdown(
                f"<div style='text-align:center; font-size:1rem; margin-top:-60px;'>"
                f"<b>Media:</b> {vals['Media']:.1f} &nbsp;·&nbsp; "
                f"<b>Varianza:</b> {vals['Varianza']:.1f} &nbsp;·&nbsp; "
                f"<b>Std:</b> {vals['Std']:.1f} &nbsp;·&nbsp; "
                f"<b>Max:</b> {int(vals['Max'])} &nbsp;·&nbsp; "
                f"<b>Partite:</b> {int(vals['Partite'])}"
                f"</div>",
                unsafe_allow_html=True
            )

st.divider()

# ==========================================================
# CORRELAZIONI (immutate)
# ==========================================================
st.subheader("🔗 Correlazioni Punteggio ↔ Environment")

score_opts = ["MEAN","MAX_Score","MIN_Score","Punteggio singolo di un giocatore"]
env_opts = [c for c in ["Tmed","Tmax","Tmin","Pioggia","Sole","Vento","PM10"] if c in df.columns]
env_labels = [ENV_LABELS.get(c, c) for c in env_opts]

co1, co2, co3 = st.columns([1,1,1])
with co1:
    score_choice = st.selectbox("Variabile di PUNTEGGIO", options=score_opts)
with co2:
    env_choice_label = st.selectbox("Variabile AMBIENTALE", options=env_labels)
    env_choice = env_opts[env_labels.index(env_choice_label)]
with co3:
    method = st.selectbox("Metodo", ["Pearson","Spearman"])

player_for_single = None
if score_choice == "Punteggio singolo di un giocatore":
    player_for_single = st.selectbox("Seleziona giocatore", options=PLAYER_COLS)

def corr_and_plot(df_in: pd.DataFrame, xcol: str, ycol: str, title: str):
    data = df_in[[DATE_COL, xcol, ycol]].dropna()
    if len(data) < 3:
        st.warning("Dati insufficienti per calcolare la correlazione.")
        return
    r, p = (pearsonr(data[xcol], data[ycol]) if method=="Pearson" else spearmanr(data[xcol], data[ycol]))
    st.info(f"**{method}** — r = **{r:.3f}**, p = **{p:.3g}**  |  n = {len(data)}")
    fig = px.scatter(data, x=xcol, y=ycol, trendline="ols", title=title,
                     color_discrete_sequence=[px.colors.qualitative.Bold[0]])
    st.plotly_chart(fig, use_container_width=True)

if df.empty:
    st.info("Nessun dato nelle date selezionate.")
else:
    if score_choice in ["MEAN","MAX_Score","MIN_Score"]:
        if env_choice in df.columns and score_choice in df.columns:
            corr_and_plot(df, env_choice, score_choice, f"{score_choice} vs {env_choice} (date esistenti)")
        else:
            st.warning("Variabili non trovate nel dataset filtrato.")
    else:
        if player_for_single is None:
            st.stop()
        temp = df_long[df_long["Giocatore"]==player_for_single].copy()
        if env_choice in df.columns and not temp.empty:
            merged = temp[[DATE_COL, "Score"]].merge(df[[DATE_COL, env_choice]], on=DATE_COL, how="inner").dropna()
            if not merged.empty:
                merged = merged.rename(columns={"Score": f"Score_{player_for_single}"})
                corr_and_plot(merged, env_choice, f"Score_{player_for_single}", f"Score {player_for_single} vs {env_choice} (date esistenti)")
            else:
                st.warning("Nessun dato combinato disponibile nelle date selezionate.")
        else:
            st.warning("Variabile ambientale non trovata o nessun dato per il giocatore selezionato.")
