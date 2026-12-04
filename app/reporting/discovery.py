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
CSS = """<style>
.fsa-rcard {background: var(--fsa-surface); border: 1px solid var(--fsa-border);
  border-radius: 14px; padding: .75rem .8rem .7rem; height: 100%; min-height: 9.6rem;
  transition: transform .15s ease, border-color .15s ease; position: relative;}
.fsa-rcard:hover {transform: translateY(-3px); border-color: var(--fsa-border-strong);}
.fsa-rcard .sec {font-size: .66rem; letter-spacing: .06em; text-transform: uppercase;
  color: #8b97a8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 70%;}
.fsa-rcard .tk {font-weight: 800; font-size: 1.02rem; margin-top: .15rem;}
.fsa-rcard .nm {font-size: .78rem; color: #b8c2cf; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis;}
.fsa-rcard .facts {font-size: .74rem; color: #cfd8e3; margin-top: .45rem; line-height: 1.35;}
.fsa-pill {position: absolute; top: .65rem; right: .7rem; border-radius: 8px; padding: .12rem .45rem;
  font-weight: 800; font-size: .86rem; color: #0a0e17;}
.fsa-pill small {font-weight: 600; font-size: .62rem; opacity: .75;}
.fsa-vtag {display: inline-block; margin-top: .45rem; font-size: .66rem; font-weight: 700;
  border-radius: 999px; padding: .08rem .5rem; border: 1px solid;}
.fsa-rail-h {display: flex; align-items: baseline; gap: .6rem; margin: 1.1rem 0 .35rem;}
.fsa-rail-h b {font-size: 1.05rem;} .fsa-rail-h span {font-size: .8rem; color: #8b97a8;}
.fsa-swipe {background: linear-gradient(160deg, #162238, #111827 55%); border: 1px solid
  var(--fsa-border-strong); border-radius: 22px; padding: 1.3rem 1.4rem 1.1rem;
  box-shadow: 0 18px 40px rgba(0,0,0,.35);}
.fsa-swipe .top {display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem;}
.fsa-swipe h3 {margin: .1rem 0 0; font-size: 1.6rem;} .fsa-swipe .nm {color: #b8c2cf;}
.fsa-swipe .big {border-radius: 14px; padding: .35rem .7rem; font-weight: 900; font-size: 1.8rem;
  color: #0a0e17; text-align: center; line-height: 1.05;}
.fsa-swipe .big small {display: block; font-size: .62rem; font-weight: 700;}
.fsa-swipe .grid {display: grid; grid-template-columns: repeat(4, 1fr); gap: .5rem; margin: .9rem 0;}
.fsa-swipe .grid div {background: rgba(255,255,255,.04); border: 1px solid var(--fsa-border);
  border-radius: 10px; padding: .45rem .5rem;} .fsa-swipe .grid b {display: block; font-size: 1.05rem;}
.fsa-swipe .grid span {font-size: .68rem; color: #8b97a8;}
.fsa-swipe ul {margin: .2rem 0 0 1rem; padding: 0; font-size: .86rem;}
.fsa-swipe .pc {color: #26a69a;} .fsa-swipe .cc {color: #ef9a9a;}
.fsa-meter {margin: .4rem 0 .2rem; position: relative; height: 14px; border-radius: 999px;
  background: linear-gradient(90deg, #26a69a 0 33.3%, #8b97a8 33.3% 66.6%, #f9a825 66.6% 100%);}
.fsa-meter i {position: absolute; top: -5px; width: 4px; height: 24px; border-radius: 2px;
  background: #fff; box-shadow: 0 0 0 2px #0a0e17;}
.fsa-meter-l {display: flex; justify-content: space-between; font-size: .7rem; color: #8b97a8;}
.fsa-pcheck {border: 1px solid var(--fsa-border); border-radius: 14px; padding: .8rem 1rem;
  background: var(--fsa-surface);}
.fsa-pcheck .v {font-size: 1.05rem; font-weight: 800;}
@media (max-width: 640px) {.fsa-swipe .grid {grid-template-columns: repeat(2, 1fr);}}
</style>"""


def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def _pill(score: float | None) -> str:
    if score is None:
        return '<span class="fsa-pill" style="background:#5d6b7e">N/A</span>'
    return (f'<span class="fsa-pill" style="background:{ui.score_color(score)}">{score:.0f}'
            f'<small>/100</small></span>')


def _fmt(v: Any, fmt: str, dash: str = "–") -> str:
    n = _num(v)
    return dash if n is None else fmt.format(n)


def card_html(row: pd.Series) -> str:
    """Compact company card: sector, ticker, name, rating pill, two facts, valuation tag."""
    label = row.get("val_label") if isinstance(row.get("val_label"), str) else "Not enough data"
    color = VAL_COLORS.get(label, "#5d6b7e")
    facts = (f"ROCE {_fmt(row.get('return_on_capital_employed'), '{:.0f}%')} · "
             f"D/E {_fmt(row.get('debt_to_equity'), '{:.2f}')}<br>"
             f"Growth {_fmt(row.get('revenue_cagr'), '{:+.1f}%/yr')}")
    return (f'<div class="fsa-rcard"><div class="sec">{escape(str(row.get("sector") or "-"))}</div>'
            f'{_pill(_num(row.get("score")))}<div class="tk">{escape(str(row["ticker"]))}</div>'
            f'<div class="nm">{escape(str(row.get("name") or ""))}</div>'
            f'<div class="facts">{facts}</div>'
            f'<span class="fsa-vtag" style="color:{color};border-color:{color}">'
            f'{escape(label)}</span></div>')


def _open(ticker: str) -> None:
    st.session_state["selected"] = ticker


def render_rail(rail: Rail, key: str) -> None:
    """A Netflix-style row: title, card strip, previous / next arrows."""
    pages = max(1, math.ceil(len(rail.rows) / CARDS_PER_PAGE))
    page = int(st.session_state.get(f"rail_{key}", 0)) % pages
    head, prev, nxt = st.columns([10, 1, 1], vertical_alignment="bottom")
    head.markdown(f'<div class="fsa-rail-h"><b>{escape(rail.title)}</b>'
                  f'<span>{escape(rail.subtitle)} · {len(rail.rows)}</span></div>',
                  unsafe_allow_html=True)
    if pages > 1:
        if prev.button("‹", key=f"railp_{key}", width="stretch", help="Previous"):
            st.session_state[f"rail_{key}"] = (page - 1) % pages
            st.rerun()
        if nxt.button("›", key=f"railn_{key}", width="stretch", help="More"):
            st.session_state[f"rail_{key}"] = (page + 1) % pages
            st.rerun()
    chunk = rail.rows.iloc[page * CARDS_PER_PAGE:(page + 1) * CARDS_PER_PAGE]
    cols = st.columns(CARDS_PER_PAGE)
    for col, (_, row) in zip(cols, chunk.iterrows()):
        with col:
            _html(card_html(row))
            st.button("Open", key=f"open_{key}_{row['ticker']}", width="stretch",
                      on_click=_open, args=(row["ticker"],),
                      help=f"Make {row['ticker']} the selected company (see the Company tab)")


def render_rails(frame: pd.DataFrame) -> None:
    _html(CSS)
    rails = build_rails(frame)
    if not rails:
        return
    _html(ui.section("Browse collections", "curated rows - Open selects a company for the "
                     "Company tab", kind="data"))
    for rail in rails:
        render_rail(rail, rail.key)
    st.caption("Collections are filters on stored results, not recommendations. "
               "'Price below model value' uses the screening DCF of the Quality & Value tab.")


def price_check_html(check: dict[str, Any], currency: str, price_date: str | None) -> str:
    words = {"low": ("Price looks LOW", "#26a69a", "more than 20 % below"),
             "typical": ("Price looks TYPICAL", "#cfd8e3", "within 20 % of"),
             "high": ("Price looks HIGH", "#f9a825", "more than 20 % above")}
    title, color, rel = words[check["zone"]]
    sym = "Rs " if currency == "INR" else ("$" if currency == "USD" else "")
    return (f'<div class="fsa-pcheck"><div class="v" style="color:{color}">{title}</div>'
            f'<div style="font-size:.82rem;color:#b8c2cf">Price {sym}{check["price"]:,.0f}'
            f'{" on " + escape(str(price_date)) if price_date else ""} is {rel} the screening '
            f'model value {sym}{check["fair"]:,.0f}.</div>'
            f'<div class="fsa-meter"><i style="left:calc({check["position"] * 100:.1f}% - 2px)"></i></div>'
            f'<div class="fsa-meter-l"><span>low (&lt; {sym}{check["low_edge"]:,.0f})</span>'
            f'<span>typical</span><span>high (&gt; {sym}{check["high_edge"]:,.0f})</span></div></div>')


def swipe_card_html(row: pd.Series) -> str:
    score = _num(row.get("score"))
    pros = [p for p in (row.get("pros") or []) if isinstance(p, str)][:3]
    cons = [c for c in (row.get("cons") or []) if isinstance(c, str)][:2]
    label = row.get("val_label") if isinstance(row.get("val_label"), str) else "Not enough data"
    color = VAL_COLORS.get(label, "#5d6b7e")
    big = (f'<div class="big" style="background:{ui.score_color(score)}">'
           f'{"N/A" if score is None else f"{score:.0f}"}<small>HEALTH /100</small></div>')
    grid = "".join(f"<div><b>{v}</b><span>{k}</span></div>" for k, v in (
        ("ROCE", _fmt(row.get("return_on_capital_employed"), "{:.1f}%")),
        ("Debt / equity", _fmt(row.get("debt_to_equity"), "{:.2f}")),
        ("Revenue CAGR", _fmt(row.get("revenue_cagr"), "{:+.1f}%")),
        ("P/E", _fmt(row.get("pe_meaningful"), "{:.1f}", "N/M"))))
    plist = "".join(f'<li class="pc">{escape(p)}</li>' for p in pros) or \
        '<li style="color:#8b97a8">no rule-based strengths</li>'
    clist = "".join(f'<li class="cc">{escape(c)}</li>' for c in cons) or \
        '<li style="color:#8b97a8">no rule-based weaknesses</li>'
    return (f'<div class="fsa-swipe"><div class="top"><div>'
            f'<div style="font-size:.72rem;letter-spacing:.06em;color:#8b97a8;text-transform:uppercase">'
            f'{escape(str(row.get("sector") or "-"))} · {escape(str(row.get("currency") or ""))}</div>'
            f'<h3>{escape(str(row["ticker"]))}</h3><div class="nm">{escape(str(row.get("name") or ""))}</div>'
            f'</div>{big}</div><div class="grid">{grid}</div>'
            f'<div style="font-size:.78rem;font-weight:700">Strengths</div><ul>{plist}</ul>'
            f'<div style="font-size:.78rem;font-weight:700;margin-top:.4rem">Watch-outs</div><ul>{clist}</ul>'
            f'<span class="fsa-vtag" style="color:{color};border-color:{color}">{escape(label)}'
            f'</span> <span style="font-size:.74rem;color:#8b97a8">'
            f'{escape(str(row.get("headline") or ""))}</span></div>')


def render_discover(frame: pd.DataFrame, max_shortlist: int = 5) -> None:
    """Tinder-style deck: one company at a time; Pass, Shortlist, Undo; then Compare."""
    _html(CSS)
    _html(ui.section("Discover", "one company at a time - shortlist the ones worth a deeper "
                     "look", kind="health"))
    active = st.pills("Deck filters", list(QUICK_FILTERS), selection_mode="multi",
                      key="discover_filters", label_visibility="collapsed")
    pool = apply_filters(frame, list(active or []))
    deck = [t for t in discover_order(frame) if t in set(pool["ticker"])]
    state = st.session_state.setdefault("discover", {"seen": [], "shortlist": []})
    remaining = [t for t in deck if t not in state["seen"]]
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        if not remaining:
            st.info("You have seen every company that matches these filters. Change the "
                    "filters or reset the deck.")
            if st.button("Reset deck", key="disc_reset"):
                state["seen"] = []
                st.rerun()
        else:
            row = frame[frame["ticker"] == remaining[0]].iloc[0]
            st.caption(f"Card {len(deck) - len(remaining) + 1} of {len(deck)} matching companies"
                       " · drag the card or use the arrow keys")
            full = len(state["shortlist"]) >= max_shortlist
            event = _SWIPE_CARD(card=swipe_card_html(row),
                                css=CSS.replace("<style>", "").replace("</style>", ""),
                                ticker=row["ticker"], can_like=not full,
                                key="discover_swipe", default=None)
            if apply_swipe(state, event, row["ticker"], max_shortlist):
                st.rerun()
            b1, b2, b3, b4 = st.columns(4)
            if b1.button("✕ Pass", key="disc_pass", width="stretch"):
                state["seen"].append(row["ticker"])
                st.rerun()
            if b2.button("↶ Undo", key="disc_undo", width="stretch",
                         disabled=not state["seen"]):
                state["seen"].pop()
                st.rerun()
            b3.button("↗ Open", key="disc_open", width="stretch", on_click=_open,
                      args=(row["ticker"],), help="Select it for the Company tab")
            if b4.button("★ Shortlist", key="disc_like", type="primary", width="stretch",
                         disabled=full, help="Up to 5 - the Compare tab's limit"):
                state["seen"].append(row["ticker"])
                if row["ticker"] not in state["shortlist"]:
                    state["shortlist"].append(row["ticker"])
                st.rerun()
    with right:
        _html('<div class="fsa-rail-h"><b>Your shortlist</b>'
              f'<span>{len(state["shortlist"])} / {max_shortlist}</span></div>')
        if not state["shortlist"]:
            st.caption("Shortlisted companies appear here. Compare them side by side once you "
                       "have two or more.")
        for t in list(state["shortlist"]):
            r = frame[frame["ticker"] == t]
            score = _num(r["score"].iloc[0]) if not r.empty else None
            c1, c2 = st.columns([5, 1], vertical_alignment="center")
            c1.markdown(f"**{t}** · {escape(str(r['name'].iloc[0]) if not r.empty else '')[:34]}"
                        f" · {'N/A' if score is None else f'{score:.0f}/100'}")
            if c2.button("✕", key=f"disc_rm_{t}", help="Remove"):
                state["shortlist"].remove(t)
                st.rerun()
        if len(state["shortlist"]) >= 2:
            if st.button("⚖️ Compare shortlist", key="disc_compare", type="primary",
                         width="stretch"):
                st.session_state["peer_preset"] = list(state["shortlist"])
                st.success("Loaded into the ⚖️ Compare tab - open it and press Compare.")
            st.download_button("⬇ Shortlist (CSV)",
                               frame[frame["ticker"].isin(state["shortlist"])][
                                   ["ticker", "name", "sector", "score", "val_label"]]
                               .to_csv(index=False), file_name="shortlist.csv",
                               mime="text/csv", key="disc_csv")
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
                      format_func=lambda n: f"{n} · {counts[n]}")
    result = apply_filters(frame, list(active or []))
    st.caption(f"{len(result)} of {len(frame)} companies match. Counts show how many would "
               "remain if you add that chip.")
    if result.empty:
        return
    labels = [f"{s} · {sort_leader(result, s)}" for s in SORTS]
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
                    "Health", min_value=0, max_value=100, format="%.0f")})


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
    with st.expander(f"Compare {ticker} with similar companies", expanded=False):
        table = compare_table(frame, [ticker] + list(rows["ticker"][:4]))
        st.dataframe(table, width="stretch")
        st.caption("For the full side-by-side analysis use ⚖️ Compare -> 'Find peers'.")
