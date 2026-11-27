import os
import uuid
from json import JSONEncoder

import httpagentparser  # for getting the user agent as json
from flask import Flask, render_template, session
from flask import request

from myapp.analytics.analytics_data import AnalyticsData, ClickedDoc
from myapp.search.load_corpus import load_corpus
from myapp.search.objects import Document, StatsDocument
from myapp.search.search_engine import SearchEngine
from myapp.generation.rag import RAGGenerator
from myapp.search.index import load_index_info
from dotenv import load_dotenv
load_dotenv()  # take environment variables from .env

import pandas as pd
from gensim.models import Word2Vec
from myapp.search.algorithms import initialize_search

# *** for using method to_json in objects ***
def _default(self, obj):
    return getattr(obj.__class__, "to_json", _default.default)(obj)
_default.default = JSONEncoder().default
JSONEncoder.default = _default
# end lines ***for using method to_json in objects ***


# instantiate the Flask application
app = Flask(__name__)

# random 'secret_key' is used for persisting data in secure cookie
app.secret_key = os.getenv("SECRET_KEY")
# open browser dev tool to see the cookies
app.session_cookie_name = os.getenv("SESSION_COOKIE_NAME")
# instantiate our search engine
search_engine = SearchEngine()
# instantiate our in memory persistence
analytics_data = AnalyticsData()
# instantiate RAG generator
rag_generator = RAGGenerator()

def _is_tracked(path: str) -> bool:
    """Static files (css, images...) are not stored as requests in the analytics."""
    return not path.startswith("/static")

@app.before_request
def track_session():
    """Runs before every request: assigns a session id and closes the previous click's dwell time."""
    if not _is_tracked(request.path):
        return
    if "session_id" not in session:
        session["session_id"] = uuid.uuid4().hex
    analytics_data.get_or_create_session(
        session["session_id"], request.headers.get("User-Agent"), request.remote_addr
    )
    # dwell time = time between a click and the session's next request
    analytics_data.close_pending_click(session["session_id"])


@app.after_request
def track_request(response):
    """Runs after every request (when the status code is known): stores it in fact_requests."""
    if _is_tracked(request.path) and "session_id" in session:
        analytics_data.save_request(
            session["session_id"], request.path, request.method, response.status_code
        )
    return response


# Home URL "/"
@app.route('/')
def index():
    """Shows the search page"""

    print("Starting home url /...")

    # The session id is now assigned in track_session() (before_request hook)
    
    return render_template('index.html', page_title="Welcome")


@app.route('/search', methods=['POST'])
def search_form_post():
    """Runs the search and shows the results"""
    
    # Get query text, user preferences and method
    search_query = request.form.get('search-query')
    user_preferences = request.form.get('user-preferences')
    method = request.form.get('search-method', 'our_score')  # default to 'our_score'

    # Store the query first: its id is needed to build the result links
    query = analytics_data.save_query(session["session_id"], search_query, method)
    search_id = query.query_id

    # Run the search and save number of retrieved items
    results = search_engine.search(search_query, search_id, corpus, index_df, fields, method=method)
    query.n_results = len(results)
    print(f"Searched for '{search_query}'({query.n_results} results)")
    print(f"Search ID: {search_id}")

    # Generate RAG response based on user query and retrieved results
    rag_response = rag_generator.generate_response(search_query, user_preferences, results)
    print(f"Generated RAG response...")

    return render_template('results.html', results_list=results, page_title="Results", found_counter=query.n_results, rag_response=rag_response)


@app.route('/doc_details', methods=['GET'])
def doc_details():
    """
    Show document details page
    """
    # get the query string parameters from request
    clicked_doc_id = request.args["pid"]

    # retrieve the document from the corpus
    doc = corpus[clicked_doc_id]

    # store the click in fact_clicks
    search_id = request.args.get("search_id", type=int)
    rank = request.args.get("rank", type=int)
    analytics_data.save_click(session["session_id"], search_id, clicked_doc_id, rank)
    print("Click in id={} (search_id={}, rank={})".format(clicked_doc_id, search_id, rank))
 
    return render_template('doc_details.html', page_title=doc.title, doc=doc)


@app.route('/stats', methods=['GET'])
def stats():
    """
    Show simple statistics example. ### Replace with yourdashboard ###
    :return:
    """

    docs = []
    for doc_id, count in analytics_data.clicks_per_product().items():
        row: Document = corpus[doc_id]
        doc = StatsDocument(pid=row.pid, title=row.title, description=row.description, url=row.url, count=count)
        docs.append(doc)
    
    # simulate sort by ranking
    docs.sort(key=lambda doc: doc.count, reverse=True)
    return render_template('stats.html', clicks_data=docs)


@app.route('/dashboard', methods=['GET'])
def dashboard():
    visited_docs = []
    for doc_id, count in analytics_data.clicks_per_product().items():
        d: Document = corpus[doc_id]
        doc = ClickedDoc(doc_id, d.description, count)
        visited_docs.append(doc)

    # simulate sort by ranking
    visited_docs.sort(key=lambda doc: doc.counter, reverse=True)

    for doc in visited_docs: print(doc)
    return render_template('dashboard.html', visited_docs=visited_docs)


# New route added for generating an examples of basic Altair plot (used for dashboard)
@app.route('/plot_number_of_views', methods=['GET'])
def plot_number_of_views():
    return analytics_data.plot_number_of_views()


if __name__ == "__main__":
    # load documents corpus into memory.
    full_path = os.path.realpath(__file__)
    path, filename = os.path.split(full_path)
    file_path = path + "/" + os.getenv("DATA_FILE_PATH")
    corpus = load_corpus(file_path)
    # Log first element of corpus to verify it loaded correctly:
    print("Corpus is loaded...")

    # load index into memory.
    full_path = os.path.realpath(__file__)
    path, filename = os.path.split(full_path)
    index_file_path = path + "/" + os.getenv("INDEX_FILE_PATH")
    index_df, fields = load_index_info(index_file_path)
    # Log first element of corpus to verify it loaded correctly:
    print("Index is loaded...")

    products_df = pd.read_json(file_path)
    for column in ["average_rating", "discount"]:
        products_df[column] = pd.to_numeric(products_df[column], errors="coerce")

    # load word2vec model
    word2vec_model = Word2Vec.load(os.getenv("WORD2VEC_MODEL_PATH"))
    print("Word2Vec model is loaded...")

    # initialize search parameters
    initialize_search(index_df, fields, products_df, word2vec_model)
    print("Search parameters initialized... ")

    app.run(port=8088, host="0.0.0.0", threaded=False, debug=os.getenv("DEBUG"), use_reloader=False)
