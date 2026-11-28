import json
from dataclasses import dataclass, asdict
from datetime import datetime
from itertools import count
from typing import Optional

import altair as alt
import httpagentparser
import pandas as pd
#from geoip2 import geolite2


# Clicks whose next request comes after this many seconds get no dwell time
# (the user most likely left and came back later).
MAX_DWELL_TIME_SECONDS = 30 * 60


# One dataclass per table in our star schema
# 1. Facts: request, query, and click
@dataclass
class Request:
    """fact_requests: one row per HTTP request."""
    request_id: int
    session_id: str
    path: str
    method: str
    status: int
    timestamp: datetime

@dataclass
class Query:
    """fact_queries: one row per query submitted by a user within a session."""
    query_id: int
    session_id: str
    query_text_id: int
    search_method: str
    n_results: int
    timestamp: datetime


@dataclass
class Click:
    """fact_clicks: one row per click of a user on a product."""
    click_id: int
    query_id: Optional[int]     # None if the product page was opened without coming from a search
    session_id: str
    product_id: str
    rank: Optional[int]         # position of the product in the results list (1 = first)
    timestamp: datetime
    dwell_time: Optional[float] = None  # seconds until the session's next request

# 2. Dimensions: query, dimension
@dataclass
class QueryText:
    """dim_query: one row per distinct (normalized) query text."""
    query_text_id: int
    text: str
    n_terms: int

@dataclass
class Session:
    """dim_session: one row per visitor session (Flask session cookie)."""
    session_id: str
    browser: str
    os: str
    device: str
    ip: str
    country: Optional[str]
    start_timestamp: datetime

class AnalyticsData:
    """
    In-memory persistence of the analytics star schema.
    Dimension tables are dicts keyed by their id, fact tables are lists of rows.
    """

    def __init__(self):
        # fact tables
        self.fact_queries: list[Query] = []
        self.fact_clicks: list[Click] = []
        self.fact_requests: list[Request] = []

        # dimension tables (dim_product is the corpus itself)
        self.dim_sessions: dict[str, Session] = {}
        self.dim_queries: dict[int, QueryText] = {}

        # helpers
        self.query_text_ids: dict[str, int] = {}     # normalized text -> query_text_id
        self.pending_clicks: dict[str, Click] = {}   # session_id -> click waiting for its dwell time
        self._query_text_ids = count(1)
        self._query_ids = count(1)
        self._click_ids = count(1)
        self._request_ids = count(1)

    # -----------------------------------------------------------------------
    # Recording methods (called from the Flask routes / hooks)
    # -----------------------------------------------------------------------
    def get_or_create_session(self, session_id: str, user_agent: str, ip: str) -> Session:
        """Returns the session row, creating it (with the parsed user agent) on its first request."""
        if session_id not in self.dim_sessions:
            agent = httpagentparser.detect(user_agent or "")

            # # City and country geolocation
            # match = geolite2.lookup(ip)
            # if match is not None:
            #     country = match.country
            #     city = match.city
            
            self.dim_sessions[session_id] = Session(
                session_id=session_id,
                browser=agent.get("browser", {}).get("name", "Unknown"),
                os=agent.get("os", {}).get("name", "Unknown"),
                device=None,
                ip=ip,
                country=None,
                start_timestamp=datetime.now(),
            )

            print(f"Created new session {session_id}...")
            print(self.dim_sessions[session_id])       

        return self.dim_sessions[session_id]

    def get_or_create_query_text(self, text: str) -> int:
        """Returns the query_text_id of a query text, creating the dim_query row if it is new."""
        normalized = " ".join(text.lower().split())
        if normalized not in self.query_text_ids:
            query_text_id = next(self._query_text_ids)
            self.query_text_ids[normalized] = query_text_id
            self.dim_queries[query_text_id] = QueryText(
                query_text_id=query_text_id,
                text=normalized,
                n_terms=len(normalized.split()),
            )
        return self.query_text_ids[normalized]

    def save_query(self, session_id: str, text: str, search_method: str) -> Query:
        """
        Stores a submitted query. n_results starts at 0: the query id is needed to build the
        result links, so the caller sets query.n_results once the search has run.
        """
        query = Query(
            query_id=next(self._query_ids),
            session_id=session_id,
            query_text_id=self.get_or_create_query_text(text),
            search_method=search_method,
            n_results=0,
            timestamp=datetime.now(),
        )
        self.fact_queries.append(query)

        print(f"Saved query {query.query_id}")
        
        return query

    def save_click(self, session_id: str, query_id: Optional[int], product_id: str,
                   rank: Optional[int]) -> Click:
        """Stores a click on a product and leaves it pending until the session's next request."""
        click = Click(
            click_id=next(self._click_ids),
            query_id=query_id,
            session_id=session_id,
            product_id=product_id,
            rank=rank,
            timestamp=datetime.now(),
        )
        self.fact_clicks.append(click)
        self.pending_clicks[session_id] = click
        
        print(f"Saved click {click.click_id} on product {click.product_id}")

        return click

    def close_pending_click(self, session_id: str) -> None:
        """
        Dwell time = time between a click and the session's next request.
        Must be called at the START of every request, before the route can register a new click.
        """
        click = self.pending_clicks.pop(session_id, None)
        if click is not None:
            elapsed = (datetime.now() - click.timestamp).total_seconds()
            click.dwell_time = elapsed if elapsed <= MAX_DWELL_TIME_SECONDS else None

            print(f"Dwell time of click {click.click_id}: {click.dwell_time:.2f} s")

    def save_request(self, session_id: str, path: str, method: str, status: int) -> Request:
        """Stores an HTTP request."""
        req = Request(
            request_id=next(self._request_ids),
            session_id=session_id,
            path=path,
            method=method,
            status=status,
            timestamp=datetime.now(),
        )
        self.fact_requests.append(req)
        return req

    # -----------------------------------------------------------------------
    # Reading methods (used by the stats / dashboard pages)
    # -----------------------------------------------------------------------

    def summary_metrics(self) -> dict:
        """Summarize all events recorded since this server started."""
        total_searches = len(self.fact_queries)
        queries_by_id = {query.query_id: query for query in self.fact_queries}
        clicked_queries = {
            click.query_id for click in self.fact_clicks
            if click.query_id in queries_by_id
            and click.session_id == queries_by_id[click.query_id].session_id
        }
        zero_result_searches = sum(query.n_results == 0 for query in self.fact_queries)
        return {
            "sessions": len(self.dim_sessions),
            "searches": total_searches,
            "product_clicks": len(self.fact_clicks),
            "zero_result_rate": zero_result_searches / total_searches if total_searches else None,
            "searches_with_clicks_rate": len(clicked_queries) / total_searches if total_searches else None,
        }

    @staticmethod
    def to_df(table) -> pd.DataFrame:
        """Converts a table (list of rows, or dict of rows) to a pandas DataFrame."""
        rows = table.values() if isinstance(table, dict) else table
        return pd.DataFrame([asdict(row) for row in rows])

    def clicks_per_product(self) -> dict[str, int]:
        """Number of clicks per product id."""
        counts: dict[str, int] = {}
        for click in self.fact_clicks:
            counts[click.product_id] = counts.get(click.product_id, 0) + 1
        return counts

    def plot_number_of_views(self):
        # Prepare data
        data = [{'Document ID': doc_id, 'Number of Views': n}
                for doc_id, n in self.clicks_per_product().items()]
        df = pd.DataFrame(data, columns=['Document ID', 'Number of Views'])
        # Create Altair chart
        chart = alt.Chart(df).mark_bar().encode(
            x='Document ID',
            y='Number of Views'
        ).properties(
            title='Number of Views per Document'
        )
        # Render the chart to HTML
        return chart.to_html()

class ClickedDoc:
    def __init__(self, doc_id, description, counter):
        self.doc_id = doc_id
        self.description = description
        self.counter = counter

    def to_json(self):
        return self.__dict__

    def __str__(self):
        """
        Print the object content as a JSON string
        """
        return json.dumps(self)
