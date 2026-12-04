"""Discovery patterns borrowed from consumer apps, applied to financial research.

Each pattern answers a real question an investor has; none of them computes anything new.
Every value shown comes from the stored analysis (Health Score, ratios) or from the
Quality & Value screen (screening DCF model value, valuation label):

* Netflix rows      -> curated, horizontally browsable "rails" of companies
* Zomato / Swiggy   -> rating pill (Health Score), quick filter chips with counts
* MakeMyTrip / ixigo-> sort tabs that show the leader of each sort, and a "price check"
                       meter (is today's price low / typical / high against the model value?)
* Tinder            -> one-card-at-a-time discovery with Pass / Shortlist / Undo
* Amazon            -> "investors also look at" peers and a compare-with-similar table

The pure functions below build the data (and are unit-tested); the ``render_*``
functions only draw it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from html import escape
from typing import Any, Callable

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from app.reporting import ui

CARDS_PER_PAGE = 5
# Drag / arrow-key swipe card (plain HTML + JS custom component, see its index.html).
_SWIPE_CARD = components.declare_component(
    "fsa_swipe_card", path=str(Path(__file__).parent / "components" / "swipe_card"))
TYPICAL_BAND = 0.20          # +/-20 % around the model value = "typical" (the screen's margin of safety)
VAL_COLORS = {"Undervalued": "#26a69a", "Fairly valued": "#8b97a8", "Overvalued": "#f9a825",
              "Not enough data": "#5d6b7e"}


# ============================================================================ data (pure)
def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _col(frame: pd.DataFrame, name: str, numeric: bool = True) -> pd.Series:
    """A column, or all-missing when the stored data has no such field (never zero)."""
    if name not in frame:
        return pd.Series([None] * len(frame), index=frame.index, dtype="float64" if numeric
                         else "object")
    return pd.to_numeric(frame[name], errors="coerce") if numeric else frame[name]


@dataclass
class Rail:
    key: str
    title: str
    subtitle: str
    rows: pd.DataFrame


def build_rails(frame: pd.DataFrame, size: int = 15) -> list[Rail]:
    """Curated collections (Netflix rows / Zomato collections) from the Q&V frame."""
    if frame.empty:
        return []
    f = frame.copy()
    for col in ("score", "debt_to_equity", "free_cash_flow_margin", "revenue_cagr",
                "return_on_capital_employed", "high_flags", "val_score"):
        f[col] = _col(f, col)
    f["decision"] = _col(f, "decision", numeric=False)
    scored = f.dropna(subset=["score"])
    rails = [
        Rail("top", "Top-rated financial health", "highest Health Scores in the universe",
             scored.nlargest(size, "score")),
        Rail("quality_value", "Strong financials, price below model value",
             "Quality & Value screen: top-quartile health and price under the screening DCF",
             scored[scored["decision"] == "BUY"].nlargest(size, "score")),
        Rail("cash", "Debt-free cash machines",
             "debt / equity below 0.1 and free-cash-flow margin above 15 %",
             scored[(scored["debt_to_equity"] < 0.1) & (scored["free_cash_flow_margin"] > 15)]
             .nlargest(size, "score")),
        Rail("growth", "Fastest growers with healthy books",
             "highest revenue CAGR among companies scoring 50+",
             scored[(scored["score"] >= 50) & scored["revenue_cagr"].notna()]
             .nlargest(size, "revenue_cagr")),
        Rail("review", "Worth a closer look", "HIGH-severity red flags in the latest year",
             f[f["high_flags"] > 0].sort_values(["high_flags", "score"],
                                                ascending=[False, True]).head(size)),
    ]
    return [r for r in rails if not r.rows.empty]


QUICK_FILTERS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "Top-quartile health": lambda f: _col(f, "interpretation", False) == "TOP QUARTILE",
    "Debt-free (D/E < 0.1)": lambda f: _col(f, "debt_to_equity") < 0.1,
    "High ROCE (> 20 %)": lambda f: _col(f, "return_on_capital_employed") > 20,
    "No HIGH red flags": lambda f: _col(f, "high_flags") == 0,
    "Undervalued (screen)": lambda f: _col(f, "val_label", False) == "Undervalued",
    "Growing > 10 %/yr": lambda f: _col(f, "revenue_cagr") > 10,
    "Dividend > 2 %": lambda f: _col(f, "dividend_yield") > 2,
    "India": lambda f: _col(f, "currency", False) == "INR",
    "US": lambda f: _col(f, "currency", False) == "USD",
}


def filter_counts(frame: pd.DataFrame, active: list[str]) -> dict[str, int]:
    """How many companies each chip would leave, given the other active chips (Zomato)."""
    out = {}
    for name in QUICK_FILTERS:
        out[name] = int(apply_filters(frame, sorted(set(active) | {name})).shape[0])
    return out


def apply_filters(frame: pd.DataFrame, active: list[str]) -> pd.DataFrame:
    """AND of the chosen chips. A missing value never passes (NaN comparisons are False)."""
    if frame.empty:
        return frame
    mask = pd.Series(True, index=frame.index)
    for name in active:
        mask &= QUICK_FILTERS[name](frame).fillna(False).astype(bool)
    return frame[mask]


SORTS = {  # MakeMyTrip-style sort tabs: label -> (column, ascending, value format)
    "Healthiest": ("score", False, "{:.0f}/100"),
    "Best value": ("val_score", False, "value {:.0f}"),
    "Fastest growing": ("revenue_cagr", False, "{:+.1f}%/yr"),
    "Lowest debt": ("debt_to_equity", True, "D/E {:.2f}"),
}


def sort_frame(frame: pd.DataFrame, sort: str) -> pd.DataFrame:
    col, asc, _ = SORTS[sort]
    f = frame.copy()
    f[col] = _col(f, col)
    return f.dropna(subset=[col]).sort_values(col, ascending=asc)


def sort_leader(frame: pd.DataFrame, sort: str) -> str:
    """'TICKER value' of the first company under this sort (shown on the tab, like MMT)."""
    f = sort_frame(frame, sort)
    if f.empty:
        return "-"
    top = f.iloc[0]
    return f"{top['ticker']} · {SORTS[sort][2].format(float(top[SORTS[sort][0]]))}"


def price_check(row: pd.Series | dict) -> dict[str, Any] | None:
    """ixigo / Google-Flights style 'is the price low, typical or high?' against the
    screening model value from the Quality & Value screen. None when there is no model value
    or no price in the statement currency (no FX conversion)."""
    dcf = row.get("dcf") if isinstance(row, dict) else row.get("dcf")
    if not isinstance(dcf, dict):
        return None
    fair, price = _num(dcf.get("fair_value")), _num(dcf.get("price"))
    if not fair or fair <= 0 or not price or price <= 0:
        return None
    ratio = price / fair
    zone = "low" if ratio < 1 - TYPICAL_BAND else ("high" if ratio > 1 + TYPICAL_BAND
                                                   else "typical")
    return {"zone": zone, "ratio": ratio, "price": price, "fair": fair,
            "low_edge": fair * (1 - TYPICAL_BAND), "high_edge": fair * (1 + TYPICAL_BAND),
            "position": min(max((ratio - 0.4) / 1.2, 0.0), 1.0)}   # 0.4x .. 1.6x on the bar


def discover_order(frame: pd.DataFrame, seed: int = 7) -> list[str]:
    """A stable shuffle (same deck every visit) of scored companies for the swipe deck."""
    tickers = sorted(frame.dropna(subset=["score"])["ticker"].tolist())
    rng = np.random.default_rng(seed)
    rng.shuffle(tickers)
    return tickers


def apply_swipe(state: dict[str, Any], event: Any, current: str | None,
                max_shortlist: int = 5) -> bool:
    """Apply a swipe event from the card component once. The component keeps returning its
    last value on every rerun, so an event is applied only if its nonce is new and it is
    for the card on screen. Returns True when the state changed."""
    if not isinstance(event, dict) or event.get("nonce") is None:
        return False
    if event["nonce"] == state.get("last_nonce"):
        return False
    state["last_nonce"] = event["nonce"]          # handled (or stale): never re-apply
    ticker, action = event.get("ticker"), event.get("action")
    if not current or ticker != current or action not in ("pass", "like"):
        return False
    if action == "like":
        if len(state["shortlist"]) >= max_shortlist:
            return False
        if ticker not in state["shortlist"]:
            state["shortlist"].append(ticker)
    state["seen"].append(ticker)
    return True


def compare_table(frame: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Amazon 'compare with similar items': key metrics side by side, one row per metric."""
    rows = frame.set_index("ticker").reindex(tickers)
    spec = [("Health score", "score", "{:.0f}"), ("ROCE %", "return_on_capital_employed", "{:.1f}"),
            ("Operating margin %", "operating_profit_margin", "{:.1f}"),
            ("Debt / equity", "debt_to_equity", "{:.2f}"),
            ("Revenue CAGR %", "revenue_cagr", "{:.1f}"), ("P/E", "pe_meaningful", "{:.1f}"),
            ("Valuation (screen)", "val_label", "{}")]
    data = {}
    for label, col, fmt in spec:
        vals = []
        for t in tickers:
            v = rows.at[t, col] if col in rows.columns else None
            if isinstance(v, str):
                vals.append(v)
            else:
                n = _num(v)
                vals.append("–" if n is None else fmt.format(n))
        data[label] = vals
    return pd.DataFrame(data, index=tickers).T


# ============================================================================ presentation
SECTOR_STYLE = {   # sector -> (Material icon, accent colour)
    "Technology": ("memory", "#5b8cff"), "Financial Services": ("account_balance", "#26a69a"),
    "Healthcare": ("medical_services", "#ef5350"), "Energy": ("bolt", "#ffb300"),
    "Consumer Cyclical": ("shopping_bag", "#ab47bc"),
    "Consumer Defensive": ("local_grocery_store", "#66bb6a"),
    "Industrials": ("precision_manufacturing", "#8d9db6"), "Utilities": ("water_drop", "#29b6f6"),
    "Real Estate": ("apartment", "#ff8a65"), "Basic Materials": ("construction", "#a1887f"),
    "Communication Services": ("cell_tower", "#ec407a"),
}
RAIL_ICONS = {"top": "workspace_premium", "quality_value": "local_offer", "cash": "savings",
              "growth": "rocket_launch", "review": "report", "peers": "group"}
FILTER_ICONS = {"Top-quartile health": "workspace_premium", "Debt-free (D/E < 0.1)": "savings",
                "High ROCE (> 20 %)": "donut_large", "No HIGH red flags": "verified_user",
                "Undervalued (screen)": "local_offer", "Growing > 10 %/yr": "trending_up",
                "Dividend > 2 %": "payments", "India": "currency_rupee", "US": "attach_money"}
SORT_ICONS = {"Healthiest": "favorite", "Best value": "sell", "Fastest growing": "trending_up",
              "Lowest debt": "savings"}
PRICE_WORDS = {"low": ("Price low", "#26a69a"), "typical": ("Price typical", "#b8c2cf"),
               "high": ("Price high", "#f9a825")}


def sector_style(sector: Any) -> tuple[str, str]:
    return SECTOR_STYLE.get(sector if isinstance(sector, str) else "", ("domain", "#8b97a8"))


CSS = """<style>
/* ---------- company card (Zomato-style: header band, rating pill, chips) ---------- */
.fsa-rcard {background: var(--fsa-surface); border: 1px solid var(--fsa-border); border-radius: 16px;
  overflow: hidden; height: 100%; transition: transform .18s ease, border-color .18s ease,
  box-shadow .18s ease;}
.fsa-rcard:hover {transform: translateY(-3px); border-color: var(--fsa-border-strong);
  box-shadow: 0 10px 26px rgba(0,0,0,.35);}
.fsa-rcard .hd {position: relative; height: 3.4rem; display: flex; align-items: center;
  padding: 0 .75rem; gap: .45rem;}
.fsa-rcard .hd .fsa-ico {font-size: 1.7rem;}
.fsa-rcard .mk {font-size: .62rem; font-weight: 800; letter-spacing: .08em; padding: .1rem .4rem;
  border-radius: 6px; background: rgba(0,0,0,.35); color: #dbe4ef;}
.fsa-rpill {position: absolute; right: .65rem; top: .7rem; border-radius: 9px; padding: .15rem .5rem;
  font-weight: 800; font-size: .9rem; color: #0a0e17; display: inline-flex; align-items: center;
  gap: .15rem; box-shadow: 0 2px 8px rgba(0,0,0,.35);}
.fsa-rpill small {font-weight: 700; font-size: .6rem; opacity: .75;}
.fsa-rcard .bd {padding: .55rem .75rem .7rem;}
.fsa-rcard .tk {font-weight: 800; font-size: 1.02rem; letter-spacing: -.01em;}
.fsa-rcard .nm {font-size: .76rem; color: #b8c2cf; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis;}
.fsa-rcard .sec {font-size: .64rem; color: #8b97a8; text-transform: uppercase; letter-spacing: .06em;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-top: .1rem;}
.fsa-rcard .facts {display: flex; flex-direction: column; gap: .18rem; font-size: .74rem;
  color: #cfd8e3; margin-top: .5rem;}
.fsa-rcard .facts .fsa-ico {font-size: 1rem; color: #8b97a8; margin-right: .25rem; vertical-align: -.22em;}
.fsa-rcard .tags {display: flex; flex-wrap: wrap; gap: .3rem; margin-top: .55rem;}
.fsa-tag {font-size: .63rem; font-weight: 700; border-radius: 999px; padding: .08rem .5rem; border: 1px solid;
  white-space: nowrap;}
/* ---------- rails: one swipeable row (Netflix); snap scrolling on touch screens ---------- */
.fsa-rail-h {display: flex; align-items: center; gap: .5rem; margin: .9rem 0 .1rem; flex-wrap: wrap;}
.fsa-rail-h .fsa-ico {font-size: 1.35rem; color: #9fb9ff;}
.fsa-rail-h b {font-size: 1.06rem; letter-spacing: -.01em;}
.fsa-rail-h span.s {font-size: .78rem; color: #8b97a8;}
.fsa-rail-h span.more {margin-left: auto; font-size: .72rem; color: #8b97a8;}
[class*="st-key-rail_"] [data-testid="stHorizontalBlock"] {flex-wrap: nowrap !important;
  overflow-x: auto; overflow-y: hidden; scroll-snap-type: x mandatory; gap: .75rem !important;
  padding: .35rem .1rem .7rem; scrollbar-width: thin; scrollbar-color: #2a3548 transparent;
  -webkit-overflow-scrolling: touch;}
[class*="st-key-rail_"] [data-testid="stColumn"] {flex: 0 0 13.2rem !important;
  width: 13.2rem !important; min-width: 13.2rem !important; scroll-snap-align: start;}
[class*="st-key-rail_"] .stButton > button {border-radius: 0 0 14px 14px; margin-top: -.45rem;
  border-top: none; height: 2.15rem; font-size: .8rem;}
/* ---------- swipe card (Tinder) ---------- */
.fsa-swipe {background: linear-gradient(160deg, #18243b, #111827 55%); border: 1px solid
  var(--fsa-border-strong); border-radius: 24px; overflow: hidden; box-shadow: 0 18px 40px rgba(0,0,0,.35);}
.fsa-swipe .band {height: 5.2rem; position: relative; display: flex; align-items: flex-end; padding: 0 1.3rem .6rem;}
.fsa-swipe .band .fsa-ico {font-size: 3rem; opacity: .9;}
.fsa-swipe .in {padding: .4rem 1.3rem 1.1rem;}
.fsa-swipe .top {display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem;}
.fsa-swipe h3 {margin: 0; font-size: 1.6rem; letter-spacing: -.02em;} .fsa-swipe .nm {color: #b8c2cf;}
.fsa-swipe .big {position: absolute; right: 1.1rem; bottom: -1.4rem; border-radius: 16px; padding: .4rem .75rem;
  font-weight: 900; font-size: 1.85rem; color: #0a0e17; text-align: center; line-height: 1.05;
  box-shadow: 0 6px 18px rgba(0,0,0,.4);}
.fsa-swipe .big small {display: block; font-size: .58rem; font-weight: 800; letter-spacing: .05em;}
.fsa-swipe .grid {display: grid; grid-template-columns: repeat(4, 1fr); gap: .5rem; margin: .9rem 0;}
.fsa-swipe .grid div {background: rgba(255,255,255,.04); border: 1px solid var(--fsa-border);
  border-radius: 12px; padding: .5rem .55rem;} .fsa-swipe .grid b {display: block; font-size: 1.05rem;}
.fsa-swipe .grid span {font-size: .68rem; color: #8b97a8;}
.fsa-swipe .grid .fsa-ico {font-size: .95rem; margin-right: .2rem; color: #8b97a8;}
.fsa-swipe .lst {font-size: .78rem; font-weight: 700; margin-top: .3rem;}
.fsa-swipe .lst .fsa-ico {font-size: 1rem; margin-right: .2rem;}
.fsa-swipe ul {margin: .2rem 0 0 1.1rem; padding: 0; font-size: .86rem;}
.fsa-swipe .pc {color: #7fd1c6;} .fsa-swipe .cc {color: #ef9a9a;}
.fsa-swipe .tags {display: flex; flex-wrap: wrap; align-items: center; gap: .4rem; margin-top: .7rem;}
.st-key-swipe_actions [data-testid="stHorizontalBlock"] {flex-wrap: nowrap !important; gap: .55rem !important;}
.st-key-swipe_actions [data-testid="stColumn"] {min-width: 0 !important; flex: 1 1 0 !important;
  width: auto !important;}
.st-key-swipe_actions .stButton > button {border-radius: 999px; height: 3.1rem; font-weight: 700;}
.st-key-disc_pass .stButton > button, .st-key-disc_pass button {color: #ff8a80;
  border-color: rgba(239,83,80,.55) !important;}
.st-key-disc_like .stButton > button, .st-key-disc_like button {background: linear-gradient(135deg,
  #26a69a, #1e8c7e) !important; border: none !important; color: #fff !important;}
[class*="st-key-slrm_"] button p {display: none;}
[class*="st-key-slrm_"] button {padding: 0 .55rem; border-radius: 999px;}
/* ---------- price check (ixigo / fare tracker) ---------- */
.fsa-meter {margin: .45rem 0 .2rem; position: relative; height: 12px; border-radius: 999px;
  background: linear-gradient(90deg, #26a69a 0 33.3%, #5d6b7e 33.3% 66.6%, #f9a825 66.6% 100%);}
.fsa-meter i {position: absolute; top: -6px; width: 6px; height: 24px; border-radius: 3px;
  background: #fff; box-shadow: 0 0 0 2px #0a0e17;}
.fsa-meter-l {display: flex; justify-content: space-between; font-size: .7rem; color: #8b97a8;}
.fsa-pcheck {border: 1px solid var(--fsa-border); border-radius: 16px; padding: .85rem 1rem;
  background: var(--fsa-surface);}
.fsa-pcheck .v {font-size: 1.05rem; font-weight: 800; display: flex; align-items: center; gap: .35rem;}
.fsa-pcheck .v .fsa-ico {font-size: 1.4rem;}
/* ---------- shortlist rows ---------- */
.fsa-sl {display: flex; align-items: center; gap: .55rem; background: var(--fsa-surface);
  border: 1px solid var(--fsa-border); border-radius: 12px; padding: .45rem .6rem;}
.fsa-sl .fsa-ico {font-size: 1.3rem;} .fsa-sl b {font-size: .9rem;}
.fsa-sl span.n {font-size: .74rem; color: #8b97a8; display: block; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; max-width: 12rem;}
.fsa-sl .sc {margin-left: auto; border-radius: 8px; padding: .1rem .45rem; font-weight: 800;
  font-size: .82rem; color: #0a0e17;}
@media (max-width: 640px) {
  .fsa-swipe .grid {grid-template-columns: repeat(2, 1fr);}
  .fsa-swipe h3 {font-size: 1.35rem;} .fsa-swipe .in {padding: .4rem 1rem 1rem;}
  [class*="st-key-rail_"] [data-testid="stColumn"] {flex: 0 0 11.6rem !important;
    width: 11.6rem !important; min-width: 11.6rem !important;}
  .st-key-swipe_actions .stButton > button {height: 3.3rem; padding: 0 .4rem; white-space: nowrap;}
  .st-key-swipe_actions .stButton > button p {font-size: .8rem; white-space: nowrap;}
  /* like the round icon-only middle buttons of swipe apps: Undo and Open lose their text */
  .st-key-disc_undo button p, .st-key-disc_open button p {display: none;}
  .st-key-swipe_actions [data-testid="stColumn"]:nth-child(2),
  .st-key-swipe_actions [data-testid="stColumn"]:nth-child(3) {flex: 0 0 3.3rem !important;}
  .st-key-swipe_actions [data-testid="stColumn"]:nth-child(1),
  .st-key-swipe_actions [data-testid="stColumn"]:nth-child(4) {flex: 1 1 0 !important;}
}
</style>"""


def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def _fmt(v: Any, fmt: str, dash: str = "–") -> str:
    n = _num(v)
    return dash if n is None else fmt.format(n)


def _score_pill(score: float | None) -> str:
    if score is None:
        return '<span class="fsa-rpill" style="background:#5d6b7e">N/A</span>'
    return (f'<span class="fsa-rpill" style="background:{ui.score_color(score)}">'
            f'{ui.icon("star", size=".85rem")}{score:.0f}<small>/100</small></span>')


def _tags(row: pd.Series | dict) -> str:
    label = row.get("val_label") if isinstance(row.get("val_label"), str) else "Not enough data"
    color = VAL_COLORS.get(label, "#5d6b7e")
    out = f'<span class="fsa-tag" style="color:{color};border-color:{color}88">{escape(label)}</span>'
    check = price_check(row)
    if check is not None:
        word, pcolor = PRICE_WORDS[check["zone"]]
        out += (f'<span class="fsa-tag" style="color:{pcolor};border-color:{pcolor}88">'
                f'{escape(word)}</span>')
    return out


def card_html(row: pd.Series) -> str:
    """Company card: sector band with icon and market, rating pill, three facts, tags."""
    ico, color = sector_style(row.get("sector"))
    market = {"INR": "IN", "USD": "US"}.get(str(row.get("currency") or ""), "")
    facts = (f'<span>{ui.icon("donut_large")}ROCE {_fmt(row.get("return_on_capital_employed"), "{:.0f}%")}</span>'
             f'<span>{ui.icon("account_balance")}Debt/equity {_fmt(row.get("debt_to_equity"), "{:.2f}")}</span>'
             f'<span>{ui.icon("trending_up")}Growth {_fmt(row.get("revenue_cagr"), "{:+.1f}%/yr")}</span>')
    return (f'<div class="fsa-rcard"><div class="hd" style="background:linear-gradient(135deg,'
            f'{color}55,{color}12 70%)">{ui.icon(ico, color)}'
            f'{f"<span class=mk>{market}</span>" if market else ""}'
            f'{_score_pill(_num(row.get("score")))}</div><div class="bd">'
            f'<div class="tk">{escape(str(row["ticker"]))}</div>'
            f'<div class="nm">{escape(str(row.get("name") or ""))}</div>'
            f'<div class="sec">{escape(str(row.get("sector") or "-"))}</div>'
            f'<div class="facts">{facts}</div><div class="tags">{_tags(row)}</div></div></div>')


def _open(ticker: str) -> None:
    """Open a company: select it and jump to the Company tab (like tapping a card)."""
    ui.go_to("company", ticker)


def render_rail(rail: Rail, key: str, icon_name: str | None = None) -> None:
    """A Netflix-style row of cards that scrolls sideways (swipe on touch screens)."""
    with st.container(key="rail_" + re.sub(r"[^A-Za-z0-9_-]", "_", key)):
        _html(f'<div class="fsa-rail-h">{ui.icon(icon_name or RAIL_ICONS.get(rail.key, "view_carousel"))}'
              f'<b>{escape(rail.title)}</b><span class="s">{escape(rail.subtitle)}</span>'
              f'<span class="more">{len(rail.rows)} companies · scroll {ui.icon("swipe")}</span></div>')
        cols = st.columns(len(rail.rows))
        for col, (_, row) in zip(cols, rail.rows.iterrows()):
            with col:
                _html(card_html(row))
                st.button("Open", key=f"open_{key}_{row['ticker']}", width="stretch",
                          icon=":material/arrow_forward:", on_click=_open, args=(row["ticker"],),
                          help=f"Open {row['ticker']} in the Company tab")


def _search_go() -> None:
    ticker = st.session_state.get("global_search")
    if ticker:
        st.session_state["global_search"] = None
        ui.go_to("company", ticker)


def render_search(frame: pd.DataFrame) -> None:
    """Amazon-style search box: type a name or ticker, pick, land on the Company tab."""
    if frame.empty:
        return
    names = dict(zip(frame["ticker"], frame["name"].fillna("")))
    options = sorted(names, key=lambda t: (names[t] or t).lower())
    st.selectbox("Search companies", options, index=None, key="global_search",
                 placeholder=f"Search {len(options):,} companies by name or ticker…",
                 format_func=lambda t: f"{names.get(t) or t} · {t}", on_change=_search_go,
                 icon=":material/search:", label_visibility="collapsed")


def render_rails(frame: pd.DataFrame) -> None:
    _html(CSS)
    if frame.empty:
        return
    _html(ui.section("Browse", "collections and sectors - tap Open to see a company", kind="data"))
    counts = frame["sector"].value_counts() if "sector" in frame else pd.Series(dtype=int)
    sectors = [s for s in counts.index if isinstance(s, str)]
    pick = st.pills("Browse by sector", sectors, selection_mode="single", key="ov_sector",
                    format_func=lambda s: f":material/{sector_style(s)[0]}: {s}",
                    label_visibility="collapsed")
    data = frame[frame["sector"] == pick] if pick else frame
    rails = build_rails(data)
    if pick:
        ico = sector_style(pick)[0]
        top = data.assign(_s=pd.to_numeric(data["score"], errors="coerce")).dropna(subset=["_s"])
        if not top.empty:
            render_rail(Rail("sector", f"Best of {pick}", "highest Health Scores in this sector",
                             top.nlargest(15, "_s")), f"sector_{pick}", ico)
    for rail in rails:
        render_rail(rail, f"{rail.key}_{pick or 'all'}")
    st.caption("Collections are filters on stored results, not recommendations. Price tags "
               "compare today's price with the Quality & Value screening DCF.")


def price_check_html(check: dict[str, Any], currency: str, price_date: str | None) -> str:
    words = {"low": ("Price looks LOW", "#26a69a", "more than 20 % below", "south_east"),
             "typical": ("Price looks TYPICAL", "#cfd8e3", "within 20 % of", "east"),
             "high": ("Price looks HIGH", "#f9a825", "more than 20 % above", "north_east")}
    title, color, rel, ico = words[check["zone"]]
    sym = "Rs " if currency == "INR" else ("$" if currency == "USD" else "")
    return (f'<div class="fsa-pcheck"><div class="v" style="color:{color}">'
            f'{ui.icon("price_check")}{title}{ui.icon(ico)}</div>'
            f'<div style="font-size:.82rem;color:#b8c2cf">Price {sym}{check["price"]:,.0f}'
            f'{" on " + escape(str(price_date)) if price_date else ""} is {rel} the screening '
            f'model value {sym}{check["fair"]:,.0f}.</div>'
            f'<div class="fsa-meter"><i style="left:calc({check["position"] * 100:.1f}% - 3px)"></i></div>'
            f'<div class="fsa-meter-l"><span>low (&lt; {sym}{check["low_edge"]:,.0f})</span>'
            f'<span>typical</span><span>high (&gt; {sym}{check["high_edge"]:,.0f})</span></div></div>')


def swipe_card_html(row: pd.Series) -> str:
    score = _num(row.get("score"))
    ico, color = sector_style(row.get("sector"))
    pros = [p for p in (row.get("pros") or []) if isinstance(p, str)][:3]
    cons = [c for c in (row.get("cons") or []) if isinstance(c, str)][:2]
    big = (f'<div class="big" style="background:{ui.score_color(score)}">'
           f'{"N/A" if score is None else f"{score:.0f}"}<small>HEALTH /100</small></div>')
    grid = "".join(f"<div><b>{v}</b><span>{ui.icon(i)}{k}</span></div>" for i, k, v in (
        ("donut_large", "ROCE", _fmt(row.get("return_on_capital_employed"), "{:.1f}%")),
        ("account_balance", "Debt / equity", _fmt(row.get("debt_to_equity"), "{:.2f}")),
        ("trending_up", "Revenue CAGR", _fmt(row.get("revenue_cagr"), "{:+.1f}%")),
        ("sell", "P/E", _fmt(row.get("pe_meaningful"), "{:.1f}", "N/M"))))
    plist = "".join(f'<li class="pc">{escape(p)}</li>' for p in pros) or \
        '<li style="color:#8b97a8">no rule-based strengths</li>'
    clist = "".join(f'<li class="cc">{escape(c)}</li>' for c in cons) or \
        '<li style="color:#8b97a8">no rule-based weaknesses</li>'
    market = {"INR": "India", "USD": "US"}.get(str(row.get("currency") or ""), "")
    return (f'<div class="fsa-swipe"><div class="band" style="background:linear-gradient(135deg,'
            f'{color}66,{color}10 75%)">{ui.icon(ico, color)}{big}</div><div class="in">'
            f'<div style="font-size:.72rem;letter-spacing:.06em;color:#8b97a8;text-transform:uppercase;'
            f'margin-top:.4rem">{escape(str(row.get("sector") or "-"))}'
            f'{" · " + market if market else ""}</div>'
            f'<h3>{escape(str(row["ticker"]))}</h3><div class="nm">{escape(str(row.get("name") or ""))}</div>'
            f'<div class="grid">{grid}</div>'
            f'<div class="lst" style="color:#7fd1c6">{ui.icon("thumb_up")}Strengths</div><ul>{plist}</ul>'
            f'<div class="lst" style="color:#ef9a9a;margin-top:.45rem">{ui.icon("error")}Watch-outs</div>'
            f'<ul>{clist}</ul><div class="tags">{_tags(row)}'
            f'<span style="font-size:.74rem;color:#8b97a8">{escape(str(row.get("headline") or ""))}'
            f'</span></div></div></div>')


def _go_compare(tickers: list[str]) -> None:
    st.session_state["peer_preset"] = list(tickers)
    ui.go_to("compare")


def render_discover(frame: pd.DataFrame, max_shortlist: int = 5) -> None:
    """Tinder-style deck: one company at a time; drag, arrow keys or buttons."""
    _html(CSS)
    _html(ui.section("Discover", "swipe right to shortlist, left to pass", kind="health"))
    chosen = st.session_state.get("discover_filters") or []
    with st.popover(f"Filters{f' · {len(chosen)}' if chosen else ''}", icon=":material/tune:"):
        active = st.pills("Deck filters", list(QUICK_FILTERS), selection_mode="multi",
                          key="discover_filters", label_visibility="collapsed",
                          format_func=lambda n: f":material/{FILTER_ICONS.get(n, 'tune')}: {n}")
    pool = apply_filters(frame, list(active or []))
    deck = [t for t in discover_order(frame) if t in set(pool["ticker"])]
    state = st.session_state.setdefault("discover", {"seen": [], "shortlist": []})
    remaining = [t for t in deck if t not in state["seen"]]
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        if not remaining:
            st.info("You have seen every company that matches these filters. Change the "
                    "filters or reset the deck.")
            if st.button("Reset deck", key="disc_reset", icon=":material/restart_alt:"):
                state["seen"] = []
                st.rerun()
        else:
            row = frame[frame["ticker"] == remaining[0]].iloc[0]
            st.caption(f"Card {len(deck) - len(remaining) + 1} of {len(deck)} · drag the card "
                       "or use the arrow keys")
            full = len(state["shortlist"]) >= max_shortlist
            event = _SWIPE_CARD(card=swipe_card_html(row),
                                css=ui.CSS.split("<style>", 1)[1].split("</style>", 1)[0]
                                + CSS.replace("<style>", "").replace("</style>", ""),
                                ticker=row["ticker"], can_like=not full,
                                key="discover_swipe", default=None)
            if apply_swipe(state, event, row["ticker"], max_shortlist):
                st.rerun()
            with st.container(key="swipe_actions"):
                b1, b2, b3, b4 = st.columns(4)
                with b1.container(key="disc_pass"):
                    if st.button("Pass", key="disc_pass_btn", width="stretch",
                                 icon=":material/close:"):
                        state["seen"].append(row["ticker"])
                        st.rerun()
                if b2.button("Undo", key="disc_undo", width="stretch", icon=":material/undo:",
                             disabled=not state["seen"]):
                    state["seen"].pop()
                    st.rerun()
                b3.button("Open", key="disc_open", width="stretch", icon=":material/open_in_new:",
                          on_click=_open, args=(row["ticker"],), help="Open in the Company tab")
                with b4.container(key="disc_like"):
                    if st.button("Shortlist", key="disc_like_btn", width="stretch",
                                 icon=":material/star:", disabled=full,
                                 help="Up to 5 - the Compare tab's limit"):
                        state["seen"].append(row["ticker"])
                        if row["ticker"] not in state["shortlist"]:
                            state["shortlist"].append(row["ticker"])
                        st.rerun()
    with right:
        _html(f'<div class="fsa-rail-h">{ui.icon("star", "#ffb300")}<b>Your shortlist</b>'
              f'<span class="s">{len(state["shortlist"])} / {max_shortlist}</span></div>')
        if not state["shortlist"]:
            st.caption("Swipe right on companies worth a deeper look. Compare them side by side "
                       "once you have two or more.")
        for t in list(state["shortlist"]):
            r = frame[frame["ticker"] == t]
            score = _num(r["score"].iloc[0]) if not r.empty else None
            ico, color = sector_style(r["sector"].iloc[0] if not r.empty else None)
            c1, c2 = st.columns([6, 1], vertical_alignment="center")
            c1.markdown(f'<div class="fsa-sl">{ui.icon(ico, color)}<div><b>{escape(t)}</b>'
                        f'<span class="n">{escape(str(r["name"].iloc[0]) if not r.empty else "")}</span>'
                        f'</div><span class="sc" style="background:{ui.score_color(score)}">'
                        f'{"N/A" if score is None else f"{score:.0f}"}</span></div>',
                        unsafe_allow_html=True)
            with c2.container(key="slrm_" + re.sub(r"[^A-Za-z0-9_-]", "_", t)):
                if st.button("Remove", key=f"disc_rm_{t}", icon=":material/close:",
                             help=f"Remove {t} from the shortlist"):
                    state["shortlist"].remove(t)
                    st.rerun()
        if len(state["shortlist"]) >= 2:
            st.button("Compare shortlist", key="disc_compare", type="primary", width="stretch",
                      icon=":material/compare_arrows:", on_click=_go_compare,
                      args=(list(state["shortlist"]),), help="Opens the Compare tab")
            st.download_button("Shortlist (CSV)",
                               frame[frame["ticker"].isin(state["shortlist"])][
                                   ["ticker", "name", "sector", "score", "val_label"]]
                               .to_csv(index=False), file_name="shortlist.csv",
                               mime="text/csv", key="disc_csv", icon=":material/download:",
                               width="stretch")
    st.caption("A browsing aid: the order is a fixed shuffle, not a ranking, and shortlisting "
               "is not a recommendation.")


def render_quick_screen(frame: pd.DataFrame) -> None:
    """Zomato chips with live counts + MakeMyTrip sort tabs showing each sort's leader."""
    _html(CSS)
    _html(ui.section("Quick filters", "tap chips to narrow the universe; counts update live",
                     kind="data"))
    current = st.session_state.get("quick_filters") or []
    counts = filter_counts(frame, list(current))
    active = st.pills("Quick filters", list(QUICK_FILTERS), selection_mode="multi",
                      key="quick_filters", label_visibility="collapsed",
                      format_func=lambda n: f":material/{FILTER_ICONS.get(n, 'tune')}: {n} · {counts[n]}")
    result = apply_filters(frame, list(active or []))
    st.caption(f"{len(result)} of {len(frame)} companies match. Counts show how many would "
               "remain if you add that chip.")
    if result.empty:
        return
    labels = [f":material/{SORT_ICONS[s]}: {s} · {sort_leader(result, s)}" for s in SORTS]
    for tab, sort in zip(st.tabs(labels), SORTS):
        with tab:
            shown = sort_frame(result, sort).head(25)
            cols = [c for c in ("ticker", "name", "sector", "score", "val_label", "revenue_cagr",
                                "return_on_capital_employed", "debt_to_equity", "headline")
                    if c in shown]
            st.dataframe(shown[cols].rename(columns={
                "ticker": "Ticker", "name": "Company", "sector": "Sector", "score": "Health",
                "val_label": "Valuation", "revenue_cagr": "Revenue CAGR %",
                "return_on_capital_employed": "ROCE %", "debt_to_equity": "D/E",
                "headline": "Quality & Value result"}).round(2),
                hide_index=True, width="stretch", height=330,
                column_config={"Health": st.column_config.ProgressColumn(
                    "Health", min_value=0, max_value=100, format="%.0f"),
                    "Ticker": st.column_config.TextColumn("Ticker", pinned=True)})


def render_price_check(row: pd.Series | None) -> None:
    if row is None:
        return
    check = price_check(row)
    if check is None:
        return
    _html(CSS)
    _html(price_check_html(check, str(row.get("currency") or ""),
                           row.get("price_date") if isinstance(row.get("price_date"), str)
                           else None))
    st.caption("Like a fare tracker: compares today's price with the Quality & Value "
               "screening DCF (fixed screening discount rate). A description, not advice - "
               "the full CAPM/WACC valuation is on the Quality & Value tab.")


def render_similar(frame: pd.DataFrame, ticker: str, peers: list[str]) -> None:
    """Amazon-style 'investors also look at' row and a compare-with-similar table."""
    if not peers:
        return
    _html(CSS)
    rows = frame.set_index("ticker").reindex(peers).dropna(how="all").reset_index()
    if rows.empty:
        return
    render_rail(Rail("peers", "Investors also look at",
                     "same industry and currency, closest revenue size", rows), f"peers_{ticker}")
    with st.expander(f"Compare {ticker} with similar companies", expanded=False,
                     icon=":material/compare_arrows:"):
        table = compare_table(frame, [ticker] + list(rows["ticker"][:4]))
        st.dataframe(table, width="stretch")
        st.button("Open full comparison", key=f"cmp_similar_{ticker}",
                  icon=":material/compare_arrows:", on_click=_go_compare,
                  args=([ticker] + list(rows["ticker"][:4]),))
