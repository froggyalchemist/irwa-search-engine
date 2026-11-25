import os
import numpy as np
from myapp.search.index import create_index_tfidf
import ast
import os
import pandas as pd
from numpy import linalg as la
import math
from collections import defaultdict, Counter
from array import array
import nltk
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords

def build_terms(text):
    """
    Preprocess text removing stop words, stemming,
    transforming in lowercase and return the tokens of the text.

    :param text: to be preprocessed
    :returns: a list of tokens corresponding to the input text after the preprocessing
    """

    stemmer = PorterStemmer()
    tokenizer = RegexpTokenizer(r'\w+')             # keep only words & numbers, drop punctuation
    stop_words = set(stopwords.words("english"))
    for w in ['not', 'no']:
        stop_words.remove(w)                        # keep 'no' and 'not' to preserve meaning of sentences like "shirt with no sleeves"
    text= text.lower()                              # transform in lowercase
    text=  tokenizer.tokenize(text)                 # tokenize the text to get a list of terms
    text=[t for t in text if t not in stop_words]   # eliminate the stopwords
    text=[stemmer.stem(t) for t in text]            # perform stemming
    return text

# Rank matching products using field-weighted TF-IDF.
# (if all weights are equal the ranking result should be the same as regular TF-IDF)
def rank_documents(terms, docs, index, idf, tf, fields, field_weights):
    """
    Perform the ranking of the results of a search based on the tf-idf weights

    :param terms: list of query terms
    :param docs: list of documents, to rank, matching the query
    :param index: inverted index data structure
    :param idf: inverted document frequencies
    :param tf: term frequencies
    :param fields: list of fields where terms can be found (e.g ['title', 'description', ...])
    :param field_weights: list of weights for each field

    Returns:
    Print the list of ranked documents
    """
    
    # Empty query or no doc case
    if not terms or not docs:
        return []
    
    # Create dict with fields weights
    if len(field_weights) != len(fields):
        raise ValueError(f"Number of fields weights ({len(field_weights) }) must be the same as number of fields ({len(fields)})")
    weights = dict(zip(fields, field_weights))
    
    # I'm interested only on the element of the docVector corresponding to the query terms
    # The remaining elements would became 0 when multiplied to the query_vector
    doc_vectors = defaultdict(lambda: [0] * len(terms)) # I call doc_vectors[k] for a nonexistent key k, the key-value pair (k,[0]*len(terms)) will be automatically added to the dictionary
    query_vector = [0] * len(terms)

    # compute the norm for the query tf
    query_terms_count = Counter(terms)  # get the frequency of each term in the query.
    # Example: collections.Counter(["hello","hello","world"]) --> Counter({'hello': 2, 'world': 1})

    query_norm = la.norm(list(query_terms_count.values()))

    # Avoid duplicates in the query vector
    for termIndex, term in enumerate(query_terms_count):  #termIndex is the index of the term in the query
        if term not in index:
            continue

        ## Compute tf*idf(normalize TF as done with documents)
        query_vector[termIndex]=query_terms_count[term]/query_norm * idf[term] # query_vector[0] corresponds to the first term in the query

        # Generate doc_vectors for matching docs
        # index[term][field] contains [doc, positions] records.
        for field, postings in index[term].items():
            for doc, positions in postings:
                if doc in docs:

                    # Sum TF-IDF contributions from all fields
                    doc_vectors[doc][termIndex] += (
                        tf[term][field][doc] * idf[term] * weights[field]
                    )
        
    # Calculate the score of each doc

    # compute the cosine similarity between queyVector and each docVector:
    # HINT: you can use the dot product because in case of normalized vectors it corresponds to the cosine similarity
    # see np.dot
    doc_scores=[[np.dot(curDocVec, query_vector), doc] for doc, curDocVec in doc_vectors.items() ]
    doc_scores.sort(reverse=True)
    result_docs = [x[1] for x in doc_scores]
    return result_docs

# Conjunctive queries
def search(query, index):
    """
    The output is the list of documents that contain ALL of the query terms.
    So, we will get the list of documents for each query term, and take the intersection of them.

    :param query: Search query
    :param index: Index to use for the search
    :returns docs: List of document IDs that contain ALL of the query terms. 
    """
    query = build_terms(query)

    # Empty string case
    if not query:
        return []
    
    for i, term in enumerate(query):

        # term is not in index, there is no product with this query term
        if term not in index.keys():
            return []

        # store in term_pids the ids of the products that contain "term" in any field
        term_pids = set()
        for field in index[term].keys():
            for posting in index[term][field]:
                pid = posting[0]
                term_pids.add(pid)
        
        # docs = intersection of term_pids
        if i == 0:
            docs = term_pids
        else:
            docs = docs.intersection(term_pids)
            
    docs = list(docs)
    return docs

def search_tf_idf(query, index, tf, idf, fields, field_weights):
    """
    output is the list of documents that contain any of the query terms.
    So, we will get the list of documents for each query term, and take the union of them.
    """
    docs = search(query, index)
    query = build_terms(query)

    ranked_docs = rank_documents(query, docs, index, idf, tf, fields, field_weights)
    return ranked_docs



def search_in_corpus(query, index_df, fields):
    # TODO: fix this -> index shouldn't have to be created on each query
    # 1. create create_tfidf_index
    index, tf, df, idf = create_index_tfidf(index_df, num_documents=len(index_df), fields=fields)

    # 2. apply ranking
    equal_weights = np.array(len(fields)*[1/len(fields)])

    print("Searching using tf-idf...")
    ranked_docs = search_tf_idf(query, index, tf, idf, fields, equal_weights)
    return ranked_docs
