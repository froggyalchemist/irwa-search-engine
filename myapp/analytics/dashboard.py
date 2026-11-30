"""
Dashboard: turns the analytics star schema into the KPIs, charts and tables shown on /dashboard.

AnalyticsData (analytics_data.py) only records events; this module only reads them.
Every chart function returns an Altair chart, or None when there is no data to show yet.
"""
import re
from dataclasses import asdict

import altair as alt
import pandas as pd
from nltk.corpus import stopwords

TABS = ["search", "content", "usage"]

METHOD_NAMES = {"our_score": "Our score", "tfidf": "TF-IDF", "bm25": "BM25", "word2vec": "Word2Vec"}

# Chart style: one hue for single-series charts (searches vs clicks use a second hue)
COLOR = "#257de0"
HEIGHT = 220
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
STOP_WORDS = set(stopwords.words("english"))


# ---------------------------------------------------------------------------
# Data: one DataFrame per table, with the joins the charts need
# ---------------------------------------------------------------------------

def _df(rows, columns) -> pd.DataFrame:
    return pd.DataFrame([asdict(row) for row in rows], columns=columns)


def build_frames(analytics, corpus) -> dict:
    """Converts the star schema into pandas DataFrames (facts joined with their dimensions)."""
    queries = _df(analytics.fact_queries,
                  ["query_id", "session_id", "query_text_id", "search_method", "n_results", "timestamp"])
    clicks = _df(analytics.fact_clicks,
                 ["click_id", "query_id", "session_id", "product_id", "rank", "timestamp", "dwell_time"])
    requests = _df(analytics.fact_requests,
                   ["request_id", "session_id", "path", "method", "status", "timestamp"])
    sessions = _df(analytics.dim_sessions.values(),
                   ["session_id", "browser", "os", "device", "ip", "country", "start_timestamp"])
    query_texts = _df(analytics.dim_queries.values(), ["query_text_id", "text", "n_terms"])

    # Optional values are stored as None: make those columns numeric (None -> NaN)
    for df, cols in [(queries, ["query_id", "n_results"]), (clicks, ["query_id", "rank", "dwell_time"])]:
        for col in cols:
            df[col] = pd.to_numeric(df[col])
    for df, col in [(queries, "timestamp"), (clicks, "timestamp"), (requests, "timestamp"),
                    (sessions, "start_timestamp")]:
        df[col] = pd.to_datetime(df[col])

    # A click comes from a search if its query exists and belongs to the same session
    clicks = clicks.merge(queries[["query_id", "session_id", "search_method"]],
                          on=["query_id", "session_id"], how="left")
    clicks["from_search"] = clicks["search_method"].notna()

    # Queries: add the query text and how many search clicks each search got
    queries = queries.merge(query_texts, on="query_text_id", how="left")
    clicks_per_query = clicks[clicks["from_search"]].groupby("query_id").size()
    queries["n_clicks"] = queries["query_id"].map(clicks_per_query).fillna(0).astype(int)
    queries["clicked"] = queries["n_clicks"] > 0
    queries["zero_results"] = queries["n_results"] == 0
    queries["method"] = queries["search_method"].map(METHOD_NAMES).fillna(queries["search_method"])
    clicks["method"] = clicks["search_method"].map(METHOD_NAMES)

    # Clicks: add the product attributes (dim_product is the corpus)
    products = pd.DataFrame([
        {"product_id": pid, "title": doc.title, "brand": doc.brand, "category": doc.category,
         "price": doc.selling_price, "rating": doc.average_rating, "discount": doc.discount}
        for pid, doc in corpus.items()
    ])
    clicks = clicks.merge(products, on="product_id", how="left")

    # Sessions: add their number of searches and their length (first to last request)
    searches_per_session = queries.groupby("session_id").size()
    sessions["n_searches"] = sessions["session_id"].map(searches_per_session).fillna(0).astype(int)
    span = requests.groupby("session_id")["timestamp"].agg(["min", "max"])
    sessions["length_s"] = sessions["session_id"].map((span["max"] - span["min"]).dt.total_seconds())

    return {"queries": queries, "clicks": clicks, "requests": requests,
            "sessions": sessions, "products": products}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _pct(part, total):
    return f"{part / total:.0%}" if total else "N/A"


def _count_axis(values: pd.Series) -> alt.Axis:
    """Axis for counts: whole numbers only, even when the counts are small."""
    top = int(values.max()) if len(values) else 1
    return alt.Axis(format="d", tickCount=max(1, min(top, 8)))


def _bar(df, x, y, x_title, y_title, sort=None, horizontal=False, tooltip=None):
    """Single-series bar chart in the dashboard style."""
    if horizontal:
        # fixed bar thickness, so a chart with few bars does not get very thick bars
        enc = dict(y=alt.Y(f"{x}:N", title=x_title, sort=sort or "-x", axis=alt.Axis(labelLimit=220)),
                   x=alt.X(f"{y}:Q", title=y_title, axis=_count_axis(df[y])))
        height = alt.Step(24)
    else:
        enc = dict(x=alt.X(f"{x}:N", title=x_title, sort=sort, axis=alt.Axis(labelAngle=0)),
                   y=alt.Y(f"{y}:Q", title=y_title, axis=_count_axis(df[y])))
        height = HEIGHT
    return (alt.Chart(df).mark_bar(color=COLOR, cornerRadiusEnd=4)
            .encode(**enc, tooltip=tooltip or [x, y])
            .properties(width="container", height=height))


def _duration(seconds):
    if pd.isna(seconds):
        return "N/A"
    return f"{seconds:.0f} s" if seconds < 60 else f"{seconds / 60:.1f} min"


def _bucket(n, top):
    """1, 2, ..., top-1, 'top+'"""
    return str(int(n)) if n < top else f"{top}+"


def _style(chart):
    """Recessive axes and grid, so the data stands out."""
    return (chart.configure_view(stroke=None)
            .configure_axis(labelColor="#666", titleColor="#666", gridColor="#eee",
                            domainColor="#ccc", tickColor="#ccc", labelFont=FONT,
                            titleFont=FONT, titleFontWeight="normal")
            .configure_legend(labelColor="#666", titleColor="#666", labelFont=FONT, titleFont=FONT))


# ---------------------------------------------------------------------------
# Tab 1: Search
# ---------------------------------------------------------------------------

def search_tab(f) -> dict:
    q, c = f["queries"], f["clicks"]
    sc = c[c["from_search"]]          # clicks that come from a search
    n = len(q)

    kpis = [
        ("Searches", n, "Submitted searches, including repeated ones."),
        ("Click rate", _pct(q["clicked"].sum(), n),
         "Searches with at least one product click. The rest were abandoned."),
        ("Zero-result rate", _pct(q["zero_results"].sum(), n), "Searches that returned no products."),
    ]
    charts, tables = {}, {}

    # Quality: clicked rank and dwell time
    ranked = sc.dropna(subset=["rank"])
    if not ranked.empty:
        ranks = ranked["rank"].apply(lambda r: _bucket(r, 11)).value_counts().rename_axis("Rank").reset_index(name="Clicks")
        order = [str(i) for i in range(1, 11)] + ["11+"]
        charts["rank"] = _bar(ranks, "Rank", "Clicks", "Position in the results list", "Clicks", sort=order)

    dwell = c.dropna(subset=["dwell_time"])
    if not dwell.empty:
        bands = ["< 10 s", "10–30 s", "30 s–2 min", "> 2 min"]
        dwell = pd.cut(dwell["dwell_time"], [0, 10, 30, 120, float("inf")], labels=bands, right=False)
        dwell = dwell.value_counts().reindex(bands, fill_value=0).rename_axis("Dwell time").reset_index(name="Clicks")
        charts["dwell"] = _bar(dwell, "Dwell time", "Clicks", "Time on the product page", "Clicks", sort=bands)

    # Problem queries: no results, or results but no click
    def problem_table(mask):
        t = q[mask].groupby("text").size().sort_values(ascending=False).head(5)
        return t.rename_axis("Query").reset_index(name="Times searched")
    tables["zero"] = problem_table(q["zero_results"])
    tables["no_click"] = problem_table(~q["zero_results"] & ~q["clicked"])

    # Methods: one row per method
    if n:
        rows = []
        for method, g in q.groupby("method"):
            mc = sc[sc["method"] == method]
            rows.append({
                "Method": method,
                "Searches": len(g),
                "Clicks per search": f"{g['n_clicks'].mean():.2f}",
                "Click rate": _pct(g["clicked"].sum(), len(g)),
                "Zero-result rate": _pct(g["zero_results"].sum(), len(g)),
                "Avg. clicked rank": f"{mc['rank'].mean():.1f}" if mc["rank"].notna().any() else "–",
            })
        tables["methods"] = pd.DataFrame(rows).sort_values("Searches", ascending=False)

    # Queries: top queries, top terms, length
    if n:
        top = q["text"].value_counts().head(10).rename_axis("Query").reset_index(name="Searches")
        charts["top_queries"] = _bar(top, "Query", "Searches", None, "Searches", horizontal=True)

        terms = [t for text in q["text"] for t in re.findall(r"\w+", text) if t not in STOP_WORDS]
        if terms:
            top_terms = pd.Series(terms).value_counts().head(10).rename_axis("Term").reset_index(name="Searches")
            charts["top_terms"] = _bar(top_terms, "Term", "Searches", None, "Searches", horizontal=True)

        q_len = q.assign(Terms=q["n_terms"].apply(lambda t: _bucket(t, 5)))
        by_len = q_len.groupby("Terms").agg(Searches=("query_id", "size"),
                                            avg_results=("n_results", "mean"),
                                            click_rate=("clicked", "mean")).reset_index()
        by_len["Avg. results"] = by_len["avg_results"].round(1)
        by_len["Click rate"] = (by_len["click_rate"] * 100).round(0)
        order = ["1", "2", "3", "4", "5+"]
        tip = ["Terms", "Searches", "Avg. results", "Click rate"]
        charts["length"] = _bar(by_len, "Terms", "Searches", "Number of terms", "Searches", sort=order, tooltip=tip)
        charts["length_click"] = (_bar(by_len, "Terms", "Click rate", "Number of terms", "Click rate (%)",
                                       sort=order, tooltip=tip)
                                  .encode(y=alt.Y("Click rate:Q", title="Click rate (%)",
                                                  scale=alt.Scale(domain=[0, 100]))))

    distinct = q["text"].nunique() if n else 0
    query_note = (f"{distinct} distinct queries; {_pct(n - distinct, n)} of searches repeat an earlier query."
                  if n else None)

    return {"kpis": kpis, "charts": charts, "tables": tables, "query_note": query_note}


# ---------------------------------------------------------------------------
# Tab 2: Content
# ---------------------------------------------------------------------------

def _price_bands(prices: pd.Series, catalogue: pd.Series) -> pd.Series:
    """Price bands at the catalogue quartiles, so each band holds a quarter of all products."""
    edges = catalogue.dropna().quantile([0, .25, .5, .75, 1]).round(0).tolist()
    edges[0], edges[-1] = float("-inf"), float("inf")
    labels = [f"< ₹{edges[1]:.0f}", f"₹{edges[1]:.0f}–{edges[2]:.0f}",
              f"₹{edges[2]:.0f}–{edges[3]:.0f}", f"> ₹{edges[3]:.0f}"]
    return pd.cut(prices, edges, labels=labels).astype(str).replace("nan", "Unknown")


def content_tab(f) -> dict:
    c, products = f["clicks"], f["products"]
    n = len(c)
    kpis = [
        ("Product clicks", n, "Visits to product pages, including direct visits."),
        ("Distinct products", c["product_id"].nunique() if n else 0, "Different products visited at least once."),
        ("From a search", _pct(c["from_search"].sum(), n), "Product visits that came from a results page."),
    ]
    charts = {}
    if n:
        top = (c.groupby(["product_id", "title"]).size().sort_values(ascending=False).head(10)
               .reset_index(name="Clicks"))
        top["Product"] = top["title"].str.slice(0, 40) + top["title"].str.len().gt(40).map({True: "…", False: ""})
        # different products can share a (shortened) title: number the repeats so they get their own bar
        repeat = top.groupby("Product").cumcount()
        top["Product"] += repeat.map(lambda k: f" ({k + 1})" if k else "")
        charts["top_products"] = _bar(top, "Product", "Clicks", None, "Clicks", horizontal=True,
                                      tooltip=["title", "product_id", "Clicks"])

        # Clicks by product attribute, one attribute at a time (chosen with a dropdown)
        attrs = pd.DataFrame({
            "Category": c["category"].fillna("Unknown"),
            "Brand": c["brand"].fillna("Unknown"),
            "Price": _price_bands(c["price"], products["price"]),
            "Rating": pd.cut(c["rating"], [0, 3, 4, 4.5, 5.01], right=False,
                             labels=["< 3", "3–4", "4–4.5", "4.5–5"]).astype(str).replace("nan", "No rating"),
            "Discount": pd.cut(c["discount"].fillna(0), [-1, 0, 20, 40, 101],
                               labels=["None", "1–20%", "21–40%", "> 40%"]).astype(str),
        })
        long = attrs.melt(var_name="Attribute", value_name="Value").value_counts().reset_index(name="Clicks")
        # keep the 10 most clicked values of each attribute (relevant for brands)
        long = long.sort_values("Clicks", ascending=False).groupby("Attribute").head(10)
        pick = alt.param(name="attribute", value="Category",
                         bind=alt.binding_select(options=list(attrs.columns), name="Group by "))
        charts["by_attribute"] = (
            _bar(long, "Value", "Clicks", None, "Clicks", horizontal=True,
                 tooltip=["Attribute", "Value", "Clicks"])
            .add_params(pick).transform_filter(alt.datum.Attribute == pick))
    return {"kpis": kpis, "charts": charts, "tables": {}}


# ---------------------------------------------------------------------------
# Tab 3: Usage
# ---------------------------------------------------------------------------

def usage_tab(f) -> dict:
    s, r = f["sessions"], f["requests"]
    n = len(s)
    median_len = s["length_s"].median() if n else float("nan")
    kpis = [
        ("Sessions", n, "Browser sessions, not unique people."),
        ("Searches per session", f"{s['n_searches'].median():.0f}" if n else "N/A", "Median over all sessions."),
        ("Sessions without search", _pct((s["n_searches"] == 0).sum(), n), "Sessions that never searched."),
        ("Session length", _duration(median_len),
         "Median time from first to last request."),
    ]
    charts = {}
    if not r.empty:
        hours = r["timestamp"].dt.hour.value_counts().reindex(range(24), fill_value=0)
        hours = hours.rename_axis("Hour").reset_index(name="Requests")
        charts["hours"] = _bar(hours, "Hour", "Requests", "Hour of the day", "Requests",
                               sort=list(range(24))).encode(x=alt.X("Hour:O", title="Hour of the day",
                                                                     axis=alt.Axis(labelAngle=0, values=list(range(0, 24, 3)))))
    if n:
        searches = s["n_searches"].apply(lambda k: _bucket(k, 5)).value_counts()
        order = ["0", "1", "2", "3", "4", "5+"]
        searches = searches.reindex(order, fill_value=0).rename_axis("Searches").reset_index(name="Sessions")
        charts["searches"] = _bar(searches, "Searches", "Sessions", "Searches in the session", "Sessions", sort=order)

        for col in ["browser", "os"]:
            counts = s[col].fillna("Unknown").value_counts().rename_axis(col.capitalize()).reset_index(name="Sessions")
            charts[col] = _bar(counts, col.capitalize(), "Sessions", None, "Sessions", horizontal=True)
    return {"kpis": kpis, "charts": charts, "tables": {}}


# ---------------------------------------------------------------------------
# Entry point used by the /dashboard route
# ---------------------------------------------------------------------------

def build_tab(tab: str, analytics, corpus) -> dict:
    """Computes one tab; charts are returned as Vega-Lite specs (dicts) ready for vega-embed."""
    frames = build_frames(analytics, corpus)
    data = {"search": search_tab, "content": content_tab, "usage": usage_tab}[tab](frames)
    data["charts"] = {k: _style(v).to_dict() for k, v in data["charts"].items()}
    data["tables"] = {k: v.to_html(index=False, classes="table table-sm", border=0, justify="left")
                      for k, v in data["tables"].items() if not v.empty}
    return data
