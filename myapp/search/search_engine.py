import random
import numpy as np

from myapp.search.objects import Document
from myapp.search.algorithms import search_in_corpus

def doc_ids_to_docs(corpus: dict, doc_ids: list[str], search_id) -> list[Document]:
    """"Turns a list of document PIDs into"""
    res = []
    for rank, doc_id in enumerate(doc_ids, start=1):
        doc = corpus[doc_id]
        # copy all fields (price, rating, images, stock...) so the results page can show them,
        # but point the url to our own details page instead of the original product url.
        # search_id and rank are passed along so the click can be stored in the analytics.
        res.append(doc.model_copy(update={
            "url": "doc_details?pid={}&search_id={}&rank={}".format(doc.pid, search_id, rank)
        }))
    return res

class SearchEngine:
    """Class that implements the search engine logic"""

    def search(self, search_query, search_id, corpus, index_df, fields, method="our_score"):
        results = []

        # Method can be TF-IDF, BM25, Our score, Word2Vec
        ranked_doc_ids = search_in_corpus(search_query, index_df, fields, method)
        results = doc_ids_to_docs(corpus, ranked_doc_ids, search_id)
        return results
