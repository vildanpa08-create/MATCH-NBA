"""🏀 NBA – son 5 maç sayı ortalaması + oran filtresi (Streamlit).

Veri:
  • Sonuçlar ve fikstür : ESPN'in herkese açık NBA scoreboard verisi (anahtar gerekmez)
  • Oranlar             : The Odds API – maç sonucu + alt/üst (ücretsiz plan: ayda 500 kredi,
                          her oran çekimi 2 kredi). Anahtar yoksa oranları elle yazarsın.

Çalıştır : streamlit run app.py
Anahtar  : .streamlit/secrets.toml içine  ODDS_API_KEY = "..."  (GitHub'a atma!)
"""
import math
import os

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="NBA Analiz", page_icon="🏀", layout="wide")

N_LAST = 5          # her takım için son kaç maça bakılacak
LOOKBACK_DAYS = 35  # sonuçlar için geriye bakış
AHEAD_DAYS = 3      # fikstür için ileriye bakış
TZ = "Europe/Istanbul"
ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
ODDS_URL = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds/"
BEST = "En iyi oran"
ODDS_COLS = ["home_odds", "away_odds", "line", "over_odds", "under_odds"]
MARKETS = {
    "Maç sonucu": {
        "sides": ["Herhangi biri", "Ev sahibi", "Deplasman"],
        "cols": ["date", "home", "away", "home_odds", "away_odds", "home_avg", "away_avg"],
    },
    "Alt/üst": {
        "sides": ["Herhangi biri", "Üst", "Alt"],
        "cols": ["date", "home", "away", "line", "over_odds", "under_odds",
                 "home_avg", "away_avg", "total_avg", "diff"],
    },
}
SORTS = {
    "Başlangıç saati": ("date", True),
    "Toplam ortalama (çoktan aza)": ("total_avg", False),
    "Ort. − baraj (çoktan aza)": ("diff", False),
    "Ev oranı (düşükten yükseğe)": ("home_odds", True),
    "Deplasman oranı (düşükten yükseğe)": ("away_odds", True),
    "Üst oranı (düşükten yükseğe)": ("over_odds", True),
    "Alt oranı (düşükten yükseğe)": ("under_odds", True),
}
TEAMS = ["Lakers", "Celtics", "Warriors", "Bucks", "Nuggets", "Suns",
         "Heat", "Knicks", "Mavericks", "76ers", "Thunder", "Timberwolves"]


# ───────────────────────── VERİ KATMANI ─────────────────────────
def team_key(name):
    """'LA Clippers' ile 'Los Angeles Clippers' aynı takım: lakabıyla eşleştir."""
    return name.split()[-1].lower()


def get_secret(name):
    try:
        val = st.secrets.get(name)
    except Exception:  # secrets dosyası yoksa
        val = None
    return val or os.environ.get(name)


@st.cache_data(ttl=3600, show_spinner="NBA maçları alınıyor…")
def fetch_games():
    """ESPN: geçmiş LOOKBACK_DAYS gün + önümüzdeki AHEAD_DAYS gün, tek istek."""
    now = pd.Timestamp.now(tz="UTC")
    start = (now - pd.Timedelta(days=LOOKBACK_DAYS)).strftime("%Y%m%d")
    end = (now + pd.Timedelta(days=AHEAD_DAYS)).strftime("%Y%m%d")
    r = requests.get(ESPN_URL, params={"dates": f"{start}-{end}", "limit": 500}, timeout=30)
    r.raise_for_status()

    rows = []
    for ev in r.json().get("events", []):
        try:
            comp = ev["competitions"][0]
            side = {c["homeAway"]: c for c in comp["competitors"]}
            status = (ev.get("status") or comp.get("status"))["type"]
            rows.append({
                "date": ev["date"],
                "state": status["state"],  # pre / in / post
                "done": bool(status.get("completed", status["state"] == "post")),
                "home": side["home"]["team"]["displayName"],
                "away": side["away"]["team"]["displayName"],
                "home_pts": int(side["home"].get("score") or 0),
                "away_pts": int(side["away"].get("score") or 0),
            })
        except (KeyError, IndexError, TypeError, ValueError):
            continue
    if not rows:
        raise ValueError("ESPN maç listesi boş döndü")
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert(TZ).dt.tz_localize(None)
    return df


@st.cache_data(ttl=4 * 3600, show_spinner="Oranlar alınıyor…")
def fetch_odds(api_key, regions):
    """The Odds API: maç sonucu (h2h) + alt/üst (totals), ondalık oran.
    Maliyet = market sayısı x bölge sayısı = 2 kredi."""
    r = requests.get(ODDS_URL, params={"apiKey": api_key, "regions": regions,
                                       "markets": "h2h,totals", "oddsFormat": "decimal"}, timeout=30)
    r.raise_for_status()
    rows = []
    for ev in r.json():
        home, away = ev["home_team"], ev["away_team"]
        for bk in ev.get("bookmakers", []):
            row = {"home_key": team_key(home), "away_key": team_key(away), "book": bk["title"],
                   **{c: np.nan for c in ODDS_COLS}}
            got = False
            for mk in bk.get("markets", []):  # h2h_lay (exchange) gibi diğerleri atlanır
                out = {o["name"]: o for o in mk["outcomes"]}
                if mk["key"] == "h2h" and home in out and away in out:
                    row["home_odds"], row["away_odds"] = out[home]["price"], out[away]["price"]
                    got = True
                elif mk["key"] == "totals" and "Over" in out and "Under" in out:
                    row["line"] = out["Over"].get("point", np.nan)
                    row["over_odds"], row["under_odds"] = out["Over"]["price"], out["Under"]["price"]
                    got = True
            if got:
                rows.append(row)
    cols = ["home_key", "away_key", "book"] + ODDS_COLS
    return pd.DataFrame(rows, columns=cols), r.headers.get("x-requests-remaining")


@st.cache_data
def demo_data():
    """İnternet/ESPN yoksa arayüzü denemek için örnek veri."""
    rng = np.random.default_rng(42)
    base = {t: rng.normal(112, 5) for t in TEAMS}
    today = pd.Timestamp.now(tz=TZ).tz_localize(None).normalize()
    rows = []
    for d in range(30, 0, -1):
        for h, a in rng.permutation(TEAMS)[:6].reshape(3, 2).tolist():
            rows.append((today - pd.Timedelta(days=d), h, a,
                         int(rng.normal(base[h] + 2, 9)), int(rng.normal(base[a], 9))))
    results = pd.DataFrame(rows, columns=["date", "home", "away", "home_pts", "away_pts"])
    fx = []
    for h, a in rng.permutation(TEAMS).reshape(6, 2).tolist():
        p = rng.uniform(0.3, 0.75)  # ev sahibinin kazanma ihtimali
        fx.append((today + pd.Timedelta(hours=26), h, a, round(0.95 / p, 2), round(0.95 / (1 - p), 2),
                   round(base[h] + base[a]) + 0.5, 1.91, 1.91))
    return results, pd.DataFrame(fx, columns=["date", "home", "away"] + ODDS_COLS)


def team_stats(results, n=N_LAST):
    """Her takımın son n maçtaki attığı/yediği sayı ortalaması."""
    cols = ["date", "team", "pf", "pa"]
    home = results.rename(columns={"home": "team", "home_pts": "pf", "away_pts": "pa"})[cols]
    away = results.rename(columns={"away": "team", "away_pts": "pf", "home_pts": "pa"})[cols]
    games = pd.concat([home, away]).sort_values("date", ascending=False)
    g = games.groupby("team").head(n).groupby("team")
    out = g.agg(games=("pf", "size"), avg_pf=("pf", "mean"), avg_pa=("pa", "mean")).round(1)
    out["last_pts"] = g["pf"].apply(lambda s: " · ".join(map(str, s)))
    return out.reset_index()


def attach_odds(fixtures, odds_all, book):
    """Fikstüre oranları ekler. 'En iyi oran': maç sonucunda en yüksek oran; alt/üstte
    bahis şirketlerinin en yaygın barajı seçilir, o barajdaki en yüksek üst/alt oranı alınır."""
    k = ["home_key", "away_key"]
    if book == BEST:
        o = odds_all.groupby(k, as_index=False)[["home_odds", "away_odds"]].max()
        tot = odds_all.dropna(subset=["line"])
        if not tot.empty:
            common = tot.groupby(k)["line"].agg(lambda s: s.mode().iloc[0]).reset_index()
            tot = (tot.merge(common, on=k + ["line"]).groupby(k, as_index=False)
                      .agg(line=("line", "first"), over_odds=("over_odds", "max"),
                           under_odds=("under_odds", "max")))
            o = o.merge(tot, on=k, how="left")
    else:
        o = odds_all[odds_all["book"] == book]
    out = fixtures.merge(o[[c for c in k + ODDS_COLS if c in o.columns]], on=k, how="left")
    for c in ODDS_COLS:
        if c not in out:
            out[c] = np.nan
    return out


def apply_manual(fixtures, manual):
    """Elle yazılan oranlar: fikstürde varsa yalnızca yazdığın alanları günceller, yoksa maçı ekler."""
    for m in manual:
        hit = (fixtures["home"] == m["home"]) & (fixtures["away"] == m["away"])
        if hit.any():
            for c in ODDS_COLS:
                if pd.notna(m.get(c)):
                    fixtures.loc[hit, c] = m[c]
        else:
            fixtures = pd.concat([fixtures, pd.DataFrame([m])], ignore_index=True)
    return fixtures


def span(s, default):
    s = s.dropna()
    if s.empty:
        return default
    lo = float(math.floor(s.min()))
    return lo, max(float(math.ceil(s.max())), lo + 1)


def apply_filters(t, market, side, odds_rng, avg_rng, diff_rng, q):
    """Her aralık (min, max) ya da None (filtre kapalı). Oran ve ortalama birlikte aranır."""
    def inside(s, rng):
        return s.between(*rng) if rng else pd.Series(True, index=t.index)

    if market == "Maç sonucu":  # oran VE ortalama aynı takım için aralıkta
        h = inside(t["home_odds"], odds_rng) & inside(t["home_avg"], avg_rng)
        a = inside(t["away_odds"], odds_rng) & inside(t["away_avg"], avg_rng)
        mask = {"Ev sahibi": h, "Deplasman": a, "Herhangi biri": h | a}[side]
    else:  # alt/üst: ortalama = iki takımın ortalama toplamı
        over, under = inside(t["over_odds"], odds_rng), inside(t["under_odds"], odds_rng)
        mask = {"Üst": over, "Alt": under, "Herhangi biri": over | under}[side]
        mask = mask & inside(t["total_avg"], avg_rng) & inside(t["diff"], diff_rng)
    if q:
        mask = mask & (t["home"].str.contains(q, case=False, regex=False)
                       | t["away"].str.contains(q, case=False, regex=False))
    return mask


# ───────────────────────── VERİYİ YÜKLE ─────────────────────────
st.sidebar.header("Veri")
if st.sidebar.button("Verileri yenile", help="Oran çekimi 2 kredi harcar."):
    st.cache_data.clear()
    st.rerun()

try:
    games = fetch_games()
    results = games[games["done"] & (games["home_pts"] > 0) & (games["away_pts"] > 0)]
    fixtures = games[games["state"] == "pre"][["date", "home", "away"]].reset_index(drop=True)
    live = True
except Exception as e:  # ağ hatası, ESPN şema değişikliği vb.
    st.warning(f"Canlı NBA verisi alınamadı ({str(e)[:100]}). Örnek veri gösteriliyor.")
    results, fixtures = demo_data()
    live = False

if live:
    fixtures["home_key"] = fixtures["home"].map(team_key)
    fixtures["away_key"] = fixtures["away"].map(team_key)
    odds_all, remaining = None, None
    api_key = get_secret("ODDS_API_KEY") or st.sidebar.text_input(
        "Odds API anahtarı", type="password", help="the-odds-api.com'dan ücretsiz alınır.")
    if api_key:
        try:
            odds_all, remaining = fetch_odds(api_key, get_secret("ODDS_REGIONS") or "eu")
        except requests.RequestException as e:
            code = getattr(e.response, "status_code", "")
            st.sidebar.warning(f"Oranlar alınamadı {code}. Anahtarı ve kalan krediyi kontrol et.")
    if odds_all is not None:
        books = [BEST] + sorted(odds_all["book"].unique())
        book = st.sidebar.selectbox("Bahis şirketi", books)
        fixtures = attach_odds(fixtures, odds_all, book)
        st.sidebar.caption(f"Kalan kredi: {remaining}")
    else:
        for c in ODDS_COLS:
            fixtures[c] = np.nan

stats = team_stats(results)
if stats.empty:
    st.error("Maç sonucu bulunamadı.")
    st.stop()

# Oranı kendin yaz: fikstürdeki maçın oranını güncelle ya da maç ekle
if "manual" not in st.session_state:
    st.session_state.manual = []

teams = sorted(stats["team"])
with st.sidebar.expander("Maç ve oran ekle"):
    st.caption("Girmeyeceğin alanı 0 bırak.")
    mh = st.selectbox("Ev sahibi", teams, key="mh")
    ma = st.selectbox("Deplasman", teams, index=min(1, len(teams) - 1), key="ma")
    typed = [st.number_input(label, 0.0, 300.0, 0.0, step, key=key)
             for label, step, key in [("Ev sahibi oranı", 0.05, "m_ho"),
                                      ("Deplasman oranı", 0.05, "m_ao"),
                                      ("Baraj (alt/üst)", 0.5, "m_ln"),
                                      ("Üst oranı", 0.05, "m_ov"),
                                      ("Alt oranı", 0.05, "m_un")]]
    if st.button("Oranı kaydet", key="add"):
        entry = dict(zip(ODDS_COLS, [v if v > 0 else np.nan for v in typed]))
        if mh == ma:
            st.warning("İki takım farklı olmalı.")
        elif all(pd.isna(v) for v in entry.values()):
            st.warning("En az bir alan gir.")
        else:
            st.session_state.manual.append(
                {"date": pd.Timestamp.now(tz=TZ).tz_localize(None), "home": mh, "away": ma, **entry})
    if st.session_state.manual and st.button("Elle yazılanları temizle", key="clear"):
        st.session_state.manual = []

fixtures = apply_manual(fixtures, st.session_state.manual)

avg = stats.set_index("team")["avg_pf"]
table = fixtures.copy()
table[ODDS_COLS] = table[ODDS_COLS].apply(pd.to_numeric, errors="coerce")
table["home_avg"] = table["home"].map(avg)
table["away_avg"] = table["away"].map(avg)
table["total_avg"] = table["home_avg"] + table["away_avg"]
table["diff"] = table["total_avg"] - table["line"]  # + ise ortalamalar barajın üstünde

# ───────────────────────── FİLTRELER ─────────────────────────
st.sidebar.header("Filtreler")
market = st.sidebar.radio("Piyasa", list(MARKETS), horizontal=True)
side = st.sidebar.radio("Hangi taraf?", MARKETS[market]["sides"])
c1, c2 = st.sidebar.columns(2)
o_min = c1.number_input("Min oran", 1.0, 100.0, 1.0, 0.05)
o_max = c2.number_input("Max oran", 1.0, 100.0, 100.0, 0.05)

if market == "Maç sonucu":
    lo, hi = span(stats["avg_pf"], (90.0, 130.0))
    avg_label = f"Takım ortalaması (son {N_LAST} maç)"
else:
    lo, hi = span(table["total_avg"], (200.0, 260.0))
    avg_label = "İki takımın ortalama toplamı"
a_min, a_max = st.sidebar.slider(avg_label, lo, hi, (lo, hi), 0.5)

diff_rng = None
if market == "Alt/üst":
    d_min, d_max = st.sidebar.slider("Ort. toplamı − baraj", -30.0, 30.0, (-30.0, 30.0), 0.5)
    if d_min > -30.0 or d_max < 30.0:
        diff_rng = (d_min, d_max)

q = st.sidebar.text_input("Takım ara")
sort_by = st.sidebar.selectbox("Sırala", list(SORTS))

odds_rng = (o_min, o_max) if (o_min > 1.0 or o_max < 100.0) else None
avg_rng = (a_min, a_max) if (a_min > lo or a_max < hi) else None
mask = apply_filters(table, market, side, odds_rng, avg_rng, diff_rng, q)

key, asc = SORTS[sort_by]
view = table[mask].sort_values(key, ascending=asc)

# ───────────────────────── EKRAN ─────────────────────────
st.title("🏀 NBA: son 5 maç sayı ortalaması ve oranlar")
if live and not table[["home_odds", "over_odds"]].notna().any().any():
    st.info("Oran yok. Soldan Odds API anahtarını gir ya da “Maç ve oran ekle” ile elle yaz.")

tab_m, tab_t = st.tabs(["Maçlar", "Takım ortalamaları"])

with tab_m:
    st.caption(f"{len(view)} / {len(table)} maç gösteriliyor. Ort. = takımın son {N_LAST} maçta "
               "attığı ortalama sayı, ort. toplamı = iki takımın ortalamalarının toplamı. "
               "Saatler Türkiye saati.")
    num = st.column_config.NumberColumn
    st.dataframe(
        view[MARKETS[market]["cols"]],
        hide_index=True,
        column_config={
            "date": st.column_config.DatetimeColumn("Başlangıç", format="DD.MM HH:mm"),
            "home": "Ev sahibi",
            "away": "Deplasman",
            "home_odds": num("Ev oranı", format="%.2f"),
            "away_odds": num("Dep. oranı", format="%.2f"),
            "line": num("Baraj", format="%.1f"),
            "over_odds": num("Üst oranı", format="%.2f"),
            "under_odds": num("Alt oranı", format="%.2f"),
            "home_avg": num("Ev ort.", format="%.1f"),
            "away_avg": num("Dep. ort.", format="%.1f"),
            "total_avg": num("Ort. toplamı", format="%.1f"),
            "diff": num("Ort. − baraj", format="%.1f"),
        },
    )

with tab_t:
    team_rng = avg_rng if market == "Maç sonucu" else None  # alt/üstte takım aralığı uygulanmaz
    t = stats[stats["avg_pf"].between(*team_rng)] if team_rng else stats
    if q:
        t = t[t["team"].str.contains(q, case=False, regex=False)]
    st.caption(f"{len(t)} takım gösteriliyor.")
    st.dataframe(
        t.sort_values("avg_pf", ascending=False),
        hide_index=True,
        column_config={
            "team": "Takım",
            "games": "Maç",
            "avg_pf": num("Attığı ort.", format="%.1f"),
            "avg_pa": num("Yediği ort.", format="%.1f"),
            "last_pts": "Attığı sayılar (yeniden eskiye)",
        },
    )
