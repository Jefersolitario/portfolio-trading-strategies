"""Cumulative PnL charts: the portfolio as stacked areas with its total, and the monitored strategies as lines of their own."""
from __future__ import annotations

import html

import altair as alt
import polars as pl

# Fixed categorical order. A strategy keeps its colour whatever else is selected.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OTHER = "#8a8983"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
MAX_SERIES = len(PALETTE)


def colour_map(all_names: list[str]) -> dict[str, str]:
    """Colour by position in the full registry, not by rank in the current selection."""
    return {n: PALETTE[i] if i < MAX_SERIES else OTHER for i, n in enumerate(all_names)}


def fold_other(long: pl.DataFrame, colours: dict[str, str]) -> tuple[pl.DataFrame, dict[str, str]]:
    """More strategies than colours: keep the first seven, add the rest up as 'Other'."""
    names = [n for n in colours if n in set(long["strategy"].unique())]
    if len(names) <= MAX_SERIES:
        return long, {n: colours[n] for n in names}
    keep = names[: MAX_SERIES - 1]
    label = f"Other ({len(names) - len(keep)})"
    rest = (long.filter(~pl.col("strategy").is_in(keep)).group_by("date").agg(pl.col("cum_pnl").sum())
            .with_columns(pl.lit(label).alias("strategy"), pl.lit("other").alias("strategy_id")))
    long = pl.concat([long.filter(pl.col("strategy").is_in(keep)), rest.select(long.columns)])
    return long, {**{n: colours[n] for n in keep}, label: OTHER}


def _axes(dates: pl.Series, currency: str) -> tuple[alt.Axis, alt.Axis, bool]:
    """Money axis, time axis, and whether the record is so short that its days are drawn as points."""
    span = (dates.max() - dates.min()).days
    fmt, ticks = ("%Y", "year") if span > 800 else (("%b %Y", "month") if span > 100 else (("%d %b", "week") if span > 14 else ("%d %b", "day")))
    money = alt.Axis(format="$~s", title=f"Cumulative PnL ({currency})", gridColor=GRID, domain=False, tickSize=0, labelColor=INK2, titleColor=INK2)
    time = alt.Axis(title=None, grid=False, domainColor=GRID, tickColor=GRID, labelColor=INK2, format=fmt, tickCount=ticks, labelOverlap=True)
    return money, time, dates.n_unique() <= 10


def _zero_line() -> alt.Chart:
    return alt.Chart(pl.DataFrame({"y": [0.0]}).to_pandas()).mark_rule(color=INK2, strokeWidth=1).encode(y="y:Q")


def legend_html(used: dict[str, str], total: bool = False) -> str:
    """The legend as wrapping HTML, so it never squeezes the plot: one square per strategy, a black line for the total."""
    chip = '<span style="display:inline-block;margin:0 18px 6px 0;white-space:nowrap">{mark}{name}</span>'
    square = '<span style="display:inline-block;width:12px;height:12px;border-radius:2px;background:{colour};margin-right:6px"></span>'
    line = f'<span style="display:inline-block;width:18px;height:0;border-top:2px solid {INK};vertical-align:middle;margin-right:6px"></span>'
    chips = [chip.format(mark=square.format(colour=colour), name=html.escape(name)) for name, colour in used.items()]
    if total:
        chips.append(chip.format(mark=line, name="Portfolio total"))
    return f'<div style="line-height:1.6;color:{INK}">{"".join(chips)}</div>'


def stacked_cumulative(long: pl.DataFrame, colours: dict[str, str], currency: str = "USD") -> alt.Chart:
    """The portfolio alone: one stacked area per strategy and the total as a black line. The legend is `legend_html`."""
    alt.data_transformers.disable_max_rows()
    long, used = fold_other(long, colours)
    money, time, few = _axes(long["date"], currency)
    colour = alt.Color("strategy:N", scale=alt.Scale(domain=list(used), range=list(used.values())), legend=None)
    order = {n: i for i, n in enumerate(used)}
    df = long.with_columns(pl.col("strategy").replace_strict(order, default=99).alias("rank")).to_pandas()
    total = long.group_by("date").agg(pl.col("cum_pnl").sum().alias("total")).sort("date").to_pandas()
    # Vega-Lite stacks positive and negative values on separate sides of zero, so a losing strategy
    # sits below the axis instead of eating into the winners.
    areas = alt.Chart(df).mark_area(opacity=0.88, line={"strokeWidth": 2, "color": SURFACE}).encode(
        x=alt.X("date:T", axis=time), y=alt.Y("cum_pnl:Q", stack="zero", axis=money), color=colour, order=alt.Order("rank:Q"),
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("strategy:N", title="Strategy"),
                 alt.Tooltip("cum_pnl:Q", title="Cumulative PnL", format="$,.0f")])
    line = alt.Chart(total).mark_line(color=INK, strokeWidth=2, point={"color": INK, "size": 50} if few else False).encode(
        x="date:T", y="total:Q",
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("total:Q", title="Portfolio total", format="$,.0f")])
    return alt.layer(areas, _zero_line(), line).properties(height=360).configure_view(strokeWidth=0)


def monitor_lines(monitors: pl.DataFrame, colours: dict[str, str], currency: str = "USD") -> alt.Chart:
    """Monitored strategies in a chart of their own: one line each, never stacked, never added to the portfolio."""
    alt.data_transformers.disable_max_rows()
    used = monitor_colours(monitors, colours)
    money, time, few = _axes(monitors["date"], currency)
    colour = alt.Color("strategy:N", scale=alt.Scale(domain=list(used), range=list(used.values())), legend=None)
    lines = alt.Chart(monitors.to_pandas()).mark_line(strokeWidth=2, point={"size": 50} if few else False).encode(
        x=alt.X("date:T", axis=time), y=alt.Y("cum_pnl:Q", stack=None, axis=money), color=colour, detail="strategy:N",
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("strategy:N", title="Strategy"),
                 alt.Tooltip("cum_pnl:Q", title="Cumulative PnL", format="$,.0f")])
    return alt.layer(_zero_line(), lines).properties(height=260).configure_view(strokeWidth=0)


def monitor_colours(monitors: pl.DataFrame, colours: dict[str, str]) -> dict[str, str]:
    """Colour of each monitored strategy in the chart, in the registry's order."""
    present = set(monitors["strategy"].unique())
    return {name: colour for name, colour in colours.items() if name in present}
