from dataclasses import fields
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

def bm25_score(pid, query, k1, b, doc_lengths, average_length, tf, idf):
    """
    Args:
        pid: product id
        query: query terms
        k1: hyper-param tuning weight of term frequency
        b: hyper-param tuning weight of document length
        doc_lengths: document length
        average_length: average document length over the collection
        tf: term frequency of the query in the document with pid
        idf: inverse document frequency of term

    Returns:
        BM25 score
    """
    rsv = 0
    for t in build_terms(query):
        term1 = idf[t]
        term2 = ( (k1 + 1)*tf[t][pid] ) / ( k1 * ( (1-b)+b * (doc_lengths[pid]/average_length)) + tf[t][pid] )
        rsv += term1 * term2

    return rsv

def search_bm25(query, k1, b, doc_lengths, average_length, tf, idf):
    """
    Args:
        query: query terms
        k1: hyper-param tuning weight of term frequency
        b: hyper-param tuning weight of document length
        doc_lengths: document length
        average_length: average document length over the collection
        tf: term frequency of the query in the document with pid
        idf: inverse document frequency of term

    Returns:
        ranked documents sorted by its BM25 scores
    """
    docs = search(query, index=index)

    doc_scores = []
    for pid in docs:
        rsv = bm25_score(pid, query, k1, b, doc_lengths, average_length, tf, idf)
        doc_scores.append((rsv, pid))
    
    doc_scores.sort(reverse=True)
    result_docs = [x[1] for x in doc_scores]
    return result_docs

def has_image_url(value):
    """"
    :param value: value to verify
    :returns: `True` if `value` is an image url (starts with https:// or http://) 
    """

    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return False
        
    return isinstance(value, list) and any(
        isinstance(url, str)
        and url.strip().startswith(("https://", "http://"))
        for url in value
    )

def title_coverage(query, title_terms):
    """Calculate a title coverage multiplier, returning 1.0 for missing values
    
    :param query: query terms
    :param title_terms: product titles after preprocessing
    :returns: query coverage factor: % of words in the query that are in the product's title
    """
    query_terms = set(build_terms(query))
    
    if len(query_terms) > 0:
        return len(query_terms.intersection(title_terms)) / len(query_terms)
    else:
        raise ValueError("Query is empty")
    
def our_score(pid, query, k1, b, doc_lengths, average_length, tf, idf, products_df, weights):
    """_summary_
    
    Args:
        pid: product id
        query: query terms
        k1: hyper-param tuning weight of term frequency
        b: hyper-param tuning weight of document length
        doc_lengths: document length
        average_length: average document length over the collection
        tf: term frequency of the query in the document with pid
        idf: inverse document frequency of term

    Returns:
        BM25 score
    """
    if len(weights) != 5:
        raise ValueError(f"Weights must be an array with 5 elements but it has {len(weights)}")

    bm25 = 0
    for t in build_terms(query):
        term1 = idf[t]
        term2 = ( (k1 + 1)*tf[t][pid] ) / ( k1 * ( (1-b)+b * (doc_lengths[pid]/average_length)) + tf[t][pid] )
        bm25 += term1 * term2

    #product = products_df[products_df['pid'] == pid]
    product = products_df.loc[[pid]] # faster than before

    normalized_rating = np.clip(product['average_rating'].values[0], 0, 5) / 5
    normalized_rating = 2.0 / 5 if pd.isna(normalized_rating) else normalized_rating

    discount = product['discount'].values[0]
    discount = 0 if pd.isna(discount) else discount

    our_score = (weights[0] * bm25 +
                 weights[1] * has_image_url(product['images'].values[0]) +
                 weights[2] * normalized_rating +
                 weights[3] * title_coverage(query, build_terms(product['title'].values[0])) +
                 weights[4] * discount
                 )

    return our_score

def search_our_score(query, k1, b, doc_lengths, average_length, tf, idf, products_df, weights):
    """#TODO document

    Args:
        query: query terms
        k1: hyper-param tuning weight of term frequency
        b: hyper-param tuning weight of document length
        doc_lengths: document length
        average_length: average document length over the collection
        tf: term frequency of the query in the document with pid
        idf: inverse document frequency of term

    Returns:
        ranked documents sorted by its BM25 scores
    """
    docs = search(query, index=index)

    doc_scores = []
    for pid in docs:
        rsv = our_score(pid, query, k1, b, doc_lengths, average_length, tf, idf, products_df, weights)
        doc_scores.append((rsv, pid))
    
    doc_scores.sort(reverse=True)
    result_docs = [x[1] for x in doc_scores]
    return result_docs

def search_word2vec(query, model, index, doc_vecs):
    # vectorize query
    query_terms = build_terms(query)
    query_vec = model.wv.get_mean_vector(
        query_terms,
        pre_normalize = False,
        post_normalize = True
    )
    
    # Return conjunctive query results 
    docs = set(search(query, index))
    
    # Assign each returned relevant document its score
    cosine_scores = doc_vecs.apply(
        lambda doc_vec: np.dot(query_vec, doc_vec)
    )
    
    # Assign each returned relevant document its score
    doc_scores = [
        (score, pid)
        for score, pid in list(zip(cosine_scores, doc_vecs.index))
        if pid in docs
    ]
    doc_scores.sort(reverse=True)
    ranked_docs = [pid for _, pid in doc_scores]

    return ranked_docs

# asked ChatGPT help for this function:
def initialize_search(index_df, fields, products_df, w2v_model):
    #global to keep our variables for future queries:
    global index, tf, idf
    global doc_lengths, average_length, bm25_tf
    global products, model, doc_vecs

    # TF-IDF index.
    index, tf, _, idf = create_index_tfidf(index_df, num_documents=len(index_df), fields=fields)

    # Original product metadata for our_score().
    products = products_df.set_index("pid", drop=False) #changed it from products_df because it was very slow.

    # Merge preprocessed fields for BM25.
    documents = index_df[fields].apply(lambda row: [term for field_terms in row for term in field_terms], axis=1)

    doc_lengths = dict(zip(index_df["pid"], documents.str.len()))
    average_length = documents.str.len().mean()

    # BM25 uses raw counts, not the normalized TF-IDF counts.
    bm25_tf = defaultdict(dict)

    for pid, terms in zip(index_df["pid"], documents):
        for term, count in Counter(terms).items():
            bm25_tf[term][pid] = count

    # Word2Vec model and document vectors.
    model = w2v_model

    indexed_products = index_df.set_index("pid")
    product_terms = (indexed_products["title"] + indexed_products["description"])

    doc_vecs = product_terms.apply(
        lambda terms: model.wv.get_mean_vector(
            terms,
            pre_normalize=False,
            post_normalize=True,
        )
    )

def search_in_corpus(query, index_df, fields, method = "our_score"):
    # TODO: fix this -> index shouldn't have to be created on each query
    k1 = 1.2
    b = 0.75  
    
    if method == "tfidf":
        print("Searching using tf-idf...")
        # apply ranking
        equal_weights = np.array(len(fields)*[1/len(fields)])

        return search_tf_idf(query, index, tf, idf, fields, equal_weights)

    elif method == "bm25":
        print("Searching using bm-25...")
        return search_bm25(query, k1, b, doc_lengths, average_length, bm25_tf, idf)

    elif method == "our_score":
        weights = [1, 0.2, 0.3, 0.8, 0.1]
        print("Searching using our score...")
        return search_our_score(query, k1, b, doc_lengths, average_length, bm25_tf, idf, products, weights)

    elif method == "word2vec":
        print("Searching using word2vec...")
        return search_word2vec(query, model, index, doc_vecs)

    else:
        raise ValueError("Unknown search method")
