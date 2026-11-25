"""Plotly figures for the deck. Each figure exists to prove one slide's headline:

    fame    Maya's first instinct (director fame) misses most of 2019's biggest films
    learned Same clues, two goals: A and B learned opposite lessons
    years   Replaying six Januaries: each model beat director fame every year
    rules   Could a simpler rule do it? (cast fame gets close for audience; doc rule = B for acclaim)
    mix     No ten wins both goals: how the ten bids trade audience for acclaim

Returns plain JSON-able dicts (data + layout); deck/template.html draws them with Plotly.js.
"""
import json

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

BLUE, VIOLET, INK, RED, GREEN, GREY, LIGHT = "#2F7FE0", "#9323E8", "#000000", "#E3432B", "#2C7A4B", "#6E6E6E", "#CFCFCF"
FONT = "Archivo, Helvetica, Arial, sans-serif"
MONO = "Mono, ui-monospace, monospace"


def base(fig, w, h, **kw):
    kw.setdefault("showlegend", False)
    fig.update_layout(width=w, height=h, paper_bgcolor="#fff", plot_bgcolor="#fff",
                      font=dict(family=FONT, size=20, color=INK),
                      margin=dict(l=10, r=10, t=10, b=10), **kw)
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=INK, linewidth=2, ticks="",
                     tickfont=dict(family=MONO, size=16, color=INK))
    fig.update_yaxes(showgrid=True, gridcolor="#E6E6E6", zeroline=False, ticks="",
                     tickfont=dict(family=MONO, size=16, color=GREY))
    return fig


def to_json(fig):
    return json.loads(pio.to_json(fig, validate=False))


# ------------------------------------------------------------------ 1. director fame, 2019
def fame(core, year=2019):
    f = core[core.fest_year == year].sort_values(["dir_max_votes", "cast_max_votes"], ascending=False)
    f = f.reset_index(drop=True)
    f["fame"] = f.index + 1
    top = set(f.nlargest(10, "num_votes").film_id)
    f["top"] = f.film_id.isin(top)
    colors = [RED if t else (INK if r <= 10 else LIGHT) for t, r in zip(f.top, f.fame)]
    fig = go.Figure(go.Bar(x=f.fame, y=f.num_votes / 1000, marker_color=colors, marker_line_width=0,
                           width=0.78, hoverinfo="skip"))
    fig.add_vrect(x0=0.5, x1=10.5, fillcolor="#000", opacity=0.06, line_width=0, layer="below")
    fig.add_annotation(x=5.5, y=138, text="<b>HER TEN BIDS</b>", showarrow=False,
                       font=dict(family=MONO, size=16))
    hits = int((f.top & (f.fame <= 10)).sum())
    notes = [("I Am Mother", "<b>I Am Mother</b> · #2 film of the year<br>ranked 57th by fame · first feature", 150, -30, "left"),
             ("The Boy Who Harnessed the Wind", "<b>The Boy Who Harnessed the Wind</b> · #9<br>ranked 56th by fame · first feature", 60, 40, "left"),
             ("The Farewell", "<b>The Farewell</b><br>ranked 33rd by fame", 0, -50, "center"),
             ("Fighting with My Family", "<b>Fighting with My Family</b><br>11th: just missed", 110, -30, "left")]
    for title, text, ax, ay, xa in notes:
        r = f[f.title == title].iloc[0]
        fig.add_annotation(x=r.fame, y=r.num_votes / 1000, text=text, showarrow=True, arrowhead=0, arrowcolor=RED,
                           ax=ax, ay=ay, font=dict(size=17, color=INK), align=xa,
                           xanchor=xa if xa != "center" else "center", yanchor="bottom")
    base(fig, 1470, 540)
    fig.update_layout(bargap=0.15)
    fig.update_xaxes(title=dict(text="← most famous director            the 83 films of 2019, ordered by director fame            no earlier films →",
                                font=dict(family=MONO, size=15, color=GREY)), showticklabels=False, range=[0, 84])
    fig.update_yaxes(title=dict(text="IMDb votes (thousands)", font=dict(family=MONO, size=15, color=GREY)),
                     range=[0, 150], dtick=25)
    return to_json(fig), hits


# ------------------------------------------------------------------ 2. what each model learned
LEARNED = [("cast_mean_log_votes", "Famous cast (typical film)"), ("cast_log_max_votes", "Famous cast (best film)"),
           ("dir_log_max_votes", "Famous director"), ("dir_debut", "First-time director"),
           ("genre_horror", "Horror"), ("sec_midnight", "Midnight section"),
           ("is_doc", "Documentary"), ("runtime", "Longer runtime")]


def learned(coef):
    m = coef[coef.approach.isin(["A_ridge", "B_ridge"])].groupby(["approach", "feature"]).coef.mean()
    labels = [l for _, l in LEARNED][::-1]
    a = [float(m.get(("A_ridge", f), 0)) for f, _ in LEARNED][::-1]
    b = [float(m.get(("B_ridge", f), 0)) for f, _ in LEARNED][::-1]
    fig = go.Figure()
    for name, vals, col in [("B · acclaim", b, VIOLET), ("A · audience", a, BLUE)]:
        fig.add_trace(go.Bar(y=labels, x=vals, orientation="h", name=name, marker_color=col, hoverinfo="skip",
                             text=[f"{v:+.2f}".replace("-", "−") for v in vals], textposition="outside",
                             textfont=dict(family=MONO, size=14, color=GREY), cliponaxis=False))
    base(fig, 900, 560, barmode="group", bargap=0.28, bargroupgap=0.08, showlegend=True,
         legend=dict(orientation="h", x=0, y=1.08, font=dict(size=19), traceorder="reversed"))
    fig.update_xaxes(range=[-0.24, 0.36], showgrid=True, gridcolor="#E6E6E6", linecolor="#fff",
                     zeroline=True, zerolinecolor=INK, zerolinewidth=2, tickvals=[-0.2, -0.1, 0, 0.1, 0.2, 0.3],
                     ticktext=["−0.2", "−0.1", "0", "+0.1", "+0.2", "+0.3"],
                     title=dict(text="← lowers the prediction       raises it →", font=dict(family=MONO, size=15, color=GREY)))
    fig.update_yaxes(showgrid=False, tickfont=dict(family=FONT, size=19, color=INK))
    return to_json(fig)


# ------------------------------------------------------------------ 3. six Januaries
def years(res, test_years):
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.09)
    for col, (outcome, model, colr) in enumerate([("popularity", "A_ridge", BLUE), ("quality", "B_ridge", VIOLET)], 1):
        b, m = res["years"][outcome]["baseline"], res["years"][outcome][model]
        ys = [str(y) for y in test_years]
        for y, vb, vm in zip(ys, b, m):
            fig.add_trace(go.Scatter(x=[y, y], y=[vb * 100, vm * 100], mode="lines",
                                     line=dict(color=colr, width=5), opacity=.35, hoverinfo="skip"), 1, col)
        fig.add_trace(go.Scatter(x=ys, y=[v * 100 for v in b], mode="markers+text", hoverinfo="skip",
                                 marker=dict(size=18, color="#fff", line=dict(color=INK, width=3)),
                                 text=[f"{round(v * 100)}%".replace("-", "−") for v in b], textposition="bottom center",
                                 textfont=dict(family=MONO, size=14, color=GREY)), 1, col)
        fig.add_trace(go.Scatter(x=ys, y=[v * 100 for v in m], mode="markers+text", hoverinfo="skip",
                                 marker=dict(size=22, color=colr),
                                 text=[f"<b>{round(v * 100)}%</b>" for v in m], textposition="top center",
                                 textfont=dict(family=MONO, size=16, color=colr)), 1, col)
        fig.add_hline(y=0, line=dict(color=INK, width=1.5, dash="dot"), row=1, col=col)
    base(fig, 1470, 400)
    fig.update_yaxes(ticksuffix="%", dtick=25)
    fig.update_yaxes(range=[-8, 100], row=1, col=1)
    fig.update_yaxes(range=[-75, 85], row=1, col=2)
    for ax in ("x", "x2"):
        fig.add_annotation(x=1, y=2, xref=f"{ax} domain", yref="y" if ax == "x" else "y2", text="random ten",
                           showarrow=False, xanchor="right", yanchor="bottom", font=dict(family=MONO, size=14, color=GREY))
    return to_json(fig)


# ------------------------------------------------------------------ 4. simple rules
def rules(res):
    m, x = res["mean"], res["extra"]
    panels = [[("A · audience model", m["popularity"]["A_ridge"], BLUE),
               ("Rule: cast fame", x["cast_fame"]["p"], GREY),
               ("Director fame (baseline)", m["popularity"]["baseline"], INK),
               ("Rule: Premieres first", m["popularity"]["rule_premieres"], LIGHT)],
              [("Rule: docs by well-rated directors", m["quality"]["rule_doc_quality"], GREY),
               ("B · acclaim model", m["quality"]["B_ridge"], VIOLET),
               ("Rule: longest runtime", x["runtime"]["q"], LIGHT),
               ("Director fame (baseline)", m["quality"]["baseline"], INK)]]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.27)
    for col, rows in enumerate(panels, 1):
        labels = [r[0] for r in rows][::-1]
        vals = [r[1] * 100 for r in rows][::-1]
        fig.add_trace(go.Bar(y=labels, x=vals, orientation="h", marker_color=[r[2] for r in rows][::-1],
                             hoverinfo="skip", width=0.62, text=[f"<b>{round(v)}%</b>".replace("-", "−") for v in vals],
                             textposition=["outside" if v >= 0 else "inside" for v in vals],
                             insidetextanchor="middle",
                             textfont=dict(family=MONO, size=17, color=[INK if v >= 0 else "#fff" for v in vals]),
                             cliponaxis=False), 1, col)
    base(fig, 1470, 390)
    fig.update_xaxes(range=[-35, 85], zeroline=True, zerolinecolor=INK, zerolinewidth=2, linecolor="#fff",
                     showgrid=True, gridcolor="#E6E6E6", ticksuffix="%", dtick=20)
    fig.update_yaxes(showgrid=False, tickfont=dict(family=FONT, size=19, color=INK))
    return to_json(fig)


# ------------------------------------------------------------------ 5. the mix
def mix(res):
    d, m = res["dial"], res["mean"]
    fig = go.Figure()
    fp, fq = m["popularity"]["baseline"] * 100, m["quality"]["baseline"] * 100
    fig.add_shape(type="rect", x0=fp, x1=105, y0=fq, y1=105, fillcolor=GREEN, opacity=.08, line_width=0, layer="below")
    fig.add_annotation(x=103, y=80, text="<b>AHEAD OF DIRECTOR<br>FAME ON BOTH</b>", showarrow=False, xanchor="right",
                       yanchor="top", align="right", font=dict(family=MONO, size=14, color=GREEN))
    fig.add_trace(go.Scatter(x=[p["p"] * 100 for p in d], y=[p["q"] * 100 for p in d], mode="lines+markers",
                             line=dict(color=INK, width=2.5), hoverinfo="skip",
                             marker=dict(size=[24 if p["a"] == 7 else 15 if p["a"] in (0, 10, 5) else 9 for p in d],
                                         color=[GREEN if p["a"] == 7 else BLUE if p["a"] == 10 else VIOLET if p["a"] == 0 else INK for p in d],
                                         line=dict(color="#fff", width=2))))
    for a, txt, ax, ay, c in [(10, "<b>All ten from A</b>", 90, -6, BLUE), (0, "<b>All ten from B</b>", 80, -30, VIOLET),
                              (7, "<b>7 from A + 3 from B</b>", 70, -50, GREEN), (5, "5 + 5", -10, 38, INK)]:
        p = next(x for x in d if x["a"] == a)
        fig.add_annotation(x=p["p"] * 100, y=p["q"] * 100, text=txt, ax=ax, ay=ay, showarrow=True, arrowhead=0,
                           arrowcolor=c, font=dict(size=19, color=c))
    fig.add_trace(go.Scatter(x=[fp], y=[fq], mode="markers", hoverinfo="skip",
                             marker=dict(size=20, color="#fff", line=dict(color=INK, width=3))))
    fig.add_annotation(x=fp, y=fq, text="<b>Director fame</b>", ax=-110, ay=0, arrowhead=0, font=dict(size=19))
    for key, txt, ax, ay in [("oracle_popularity", "Best ten by votes,<br>in hindsight", -20, -60),
                             ("oracle_quality", "Best ten by rating,<br>in hindsight", -120, 14)]:
        x, y = m["popularity"][key] * 100, m["quality"][key] * 100
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", hoverinfo="skip",
                                 marker=dict(size=16, symbol="star", color=RED)))
        fig.add_annotation(x=x, y=y, text=txt, ax=ax, ay=ay, arrowhead=0, arrowcolor=RED,
                           font=dict(size=16, color=GREY))
    base(fig, 860, 560)
    fig.update_xaxes(range=[-40, 108], ticksuffix="%", dtick=25, showgrid=True, gridcolor="#E6E6E6",
                     zeroline=True, zerolinecolor=GREY, zerolinewidth=1,
                     title=dict(text="AUDIENCE: share of the votes gap closed →", font=dict(family=MONO, size=15, color=GREY)))
    fig.update_yaxes(range=[-40, 108], ticksuffix="%", dtick=25, zeroline=True, zerolinecolor=GREY, zerolinewidth=1,
                     title=dict(text="ACCLAIM: rating gap closed →", font=dict(family=MONO, size=15, color=GREY)))
    return to_json(fig)
