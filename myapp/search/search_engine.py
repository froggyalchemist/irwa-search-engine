import random
import numpy as np

from myapp.search.objects import Document
from myapp.search.algorithms import search_in_corpus


def dummy_search(corpus: dict, search_id, num_results=20):
    """
    Just a demo method, that returns random <num_results> documents from the corpus
    :param corpus: the documents corpus
    :param search_id: the search id
    :param num_results: number of documents to return
    :return: a list of random documents from the corpus
    """
    res = []
    doc_ids = list(corpus.keys())
    docs_to_return = np.random.choice(doc_ids, size=num_results, replace=False)
    for doc_id in docs_to_return:
        doc = corpus[doc_id]
        res.append(Document(pid=doc.pid, title=doc.title, description=doc.description,
                            url="doc_details?pid={}&search_id={}&param2=2".format(doc.pid, search_id), ranking=random.random()))
    return res

def doc_ids_to_docs(corpus: dict, doc_ids: list[str], search_id) -> list[Document]:
    """"Turns a list of document PIDs into"""
    res = []
    for doc_id in doc_ids:
        doc = corpus[doc_id]
        # copy all fields (price, rating, images, stock...) so the results page can show them,
        # but point the url to our own details page instead of the original product url
        res.append(doc.model_copy(update={
            "url": "doc_details?pid={}&search_id={}&param2=2".format(doc.pid, search_id)
        }))
    return res

class SearchEngine:
    """Class that implements the search engine logic"""

    def search(self, search_query, search_id, corpus, index_df, fields, method="our_score"):
        print("Search query:", search_query)

        results = []
        ### You should implement your search logic here:
        # TF-IDF, BM25, Our score, Word2Vec
        # Use our score as a default, and add a dropdown tab where you can choose which algorithm to use
        # v1: only our score
        # v2: add dropdown menu with other options // changed this to 4-button option
        # results = dummy_search(corpus, search_id, fields)  # replace with call to search algorithm

        ranked_doc_ids = search_in_corpus(search_query, index_df, fields, method)
        results = doc_ids_to_docs(corpus, ranked_doc_ids, search_id)
        return results
