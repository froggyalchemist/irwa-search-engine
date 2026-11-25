"""index.py
This module contains functions we defined in Part 2 
related to filtering and ranking, as well as
functions to load / save rankings to CSV files for evaluation
purposes
"""
import ast
import os
import pandas as pd
import numpy as np
from numpy import linalg as la
import math
from collections import defaultdict, Counter
from array import array
import nltk
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords

TEST_QUERIES = [
    "men's cotton checkered shirt",
    "women casual shirt linen",
    "black sports shoes",
    "soft jacket for women",
    "grey hoodie with pockets",
]

def load_index_info(filename):
    """
    Load preprocessed product fields from a CSV file for indexing.

    :param filename: Path to the CSV file accepted by pandas.read_csv.
    :returns: A tuple (index_info, fields). index_info is a DataFrame with
        parsed fields, sorted by 'pid' in ascending order and with its row
        index reset. fields lists all columns except 'pid' in CSV order.
    """

    index_info = pd.read_csv(filename)

    # List of fields, excluding 'pid': 'title', 'description', etc.
    fields = index_info.columns.to_list()
    fields.remove('pid')

    # Parse fields as lists of terms instead of plain strings
    for f in fields:
        index_info[f] = index_info[f].apply(ast.literal_eval)

    # Sort by PID
    index_info = index_info.sort_values('pid').reset_index(drop=True)

    return index_info, fields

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

def create_index_tfidf(index_df: pd.DataFrame, num_documents: int, fields: list):  
    """
    Implement the inverted index and compute tf, df and idf
    
    :param index_df: DataFrame storing pre-processed product information 
    :returns index: the inverted index (implemented through a nested Python dictionary) containing terms and fields as keys and the corresponding
    list of documents where these keys appears in (and the positions) as values.
    :returns tf: normalized term frequency for each term in each document
    :returns df: number of documents each term appear in
    :returns idf: inverse document frequency of each term
    """
    index = defaultdict(dict)
    # tf is also a dictionary of dictionaries e.g. tf["cotton"]["title"][pid] = TF value
    tf = defaultdict(lambda: defaultdict(dict)) 
    # tf = defaultdict(list)  # term frequencies of terms in documents (documents in the same order as in the main index)
    df = defaultdict(int)  # document frequencies of terms in the corpus
    idf = defaultdict(float)

    # Iterate over each row (products)
    for i, row in index_df.iterrows():
        pid = row['pid'] # Product's ID

        # Build index only for this product and field
        # E.g. ['solid', 'women'] --> 'solid': {'title': [pid, [0]]}, 'women': {'title': [pid, [1]]}
        current_product_index = {}

        # Iterate over fields in this row: title, description, brand, ...
        for field in fields:

            terms = row[field] # List of preprocessed terms

            for position, term in enumerate(terms):
                if term in current_product_index.keys():

                    if field in current_product_index[term].keys():
                        # if the term is already in the current_product_index for the current page (current_page_current_product_index)
                        # append the position to the corresponding list
                        current_product_index[term][field][1].append(position)
                    else:
                        current_product_index[term][field] = [pid, array('I',[position])]              
                
                else:
                    # term is not in the dictionary yet
                    current_product_index[term] = {field: [pid, array('I',[position])]} #'I' indicates unsigned int (int in Python)}
                        
        # Normalize term frequencies
        # Compute the denominator to normalize term frequencies.
        # norm is the same for all terms of a document.
        norm = 0
        for term in current_product_index.keys():
            # sum over all the fields for the current term to get the total frequency of the term in the current document
            norm += sum(
                len(posting[1])
                for posting in current_product_index[term].values()
            ) ** 2
        norm = math.sqrt(norm)

        for term in current_product_index.keys():
            for field, posting in current_product_index[term].items():
                # append the tf for current term (tf = term frequency in current doc/norm)
                tf[term][field][pid] = np.round(len(posting[1])/norm, 4) 
        
            df[term] += 1 # increment DF for current term
            
        # Merge the current product index with the main index
        for term, field_dict in current_product_index.items():
            for field, posting_page in field_dict.items():
                index[term].setdefault(field, []).append(posting_page)

    # Compute IDF using the df we calculated before
    for term in df:
        idf[term] = np.round(np.log(float(num_documents/df[term])), 4)

    return index, tf, df, idf
