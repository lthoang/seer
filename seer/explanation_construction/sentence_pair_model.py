from ..base_model.sse import load_vocab, sse_reader, compute_cost
from collections import OrderedDict


class SentencePair:
    def __init__(self, verbose=False):
        self.verbose = verbose
        if self.verbose:
            print('Init %s' % self.__class__.__name__)

    def compute_cost(self, sentences):
        raise NotImplementedError


class TfIdfSentencePair(SentencePair):
    def __init__(self, verbose=False):
        super().__init__(verbose)

    def compute_cost(self, sentences, pairs=None):
        from sklearn.metrics.pairwise import cosine_similarity
        from sklearn.feature_extraction.text import TfidfVectorizer
        X = TfidfVectorizer().fit_transform(sentences)
        similarities = (1 + cosine_similarity(X, X)) / 2
        costs = abs(1 - similarities)
        return costs


class SSESentencePair(SentencePair):
    def __init__(self, sse_model=None, tokens=None, word2id=None, batch_size=32, verbose=False):
        super().__init__(verbose)
        self.sse_model = sse_model
        self.tokens, self.word2id = tokens, word2id
        self.batch_size = batch_size

    def compute_cost(self, sentences, pairs=None):
        sentences = [sentence.split() for sentence in sentences]
        from itertools import permutations
        n_sentences = len(sentences)
        pairs = [(i, j)
                 for i, j in permutations(range(n_sentences), 2)] if pairs is None else pairs
        sentence_pairs = [(sentences[i], sentences[j], 0)
                          for i, j in pairs]
        costs = compute_cost(sentence_pairs, self.sse_model,
                             self.word2id, self.batch_size)
        import numpy as np
        result = np.ones((n_sentences, n_sentences)) - np.eye(n_sentences)
        for idx, (i, j) in enumerate(pairs):
            result[i, j] = costs[idx]
        return result
