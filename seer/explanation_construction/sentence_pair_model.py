# from ..base_model import sse
# from ..base_model import esim
# from ..base_model.esim.data_iterator import transform
from itertools import permutations
import numpy as np


class SentencePair:
    def __init__(self, verbose=False):
        self.verbose = verbose
        if self.verbose:
            print('Init %s' % self.__class__.__name__)

    def compute_cost(self, sentences, pairs=None):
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


# class SSESentencePair(SentencePair):
#     def __init__(self, model_path, vocab_path, batch_size=32, verbose=False):
#         super().__init__(verbose)
#         self.word2id, self.n_vocab = sse.load_vocab(vocab_path)
#         self.model = sse.sse_reader(model_path, self.word2id,
#                                     self.n_vocab, verbose=verbose)
#         self.batch_size = batch_size

#     def compute_cost(self, sentences, pairs=None):
#         sentences = [sentence.split() for sentence in sentences]
#         from itertools import permutations
#         n_sentences = len(sentences)
#         pairs = [(i, j)
#                  for i, j in permutations(range(n_sentences), 2)] if pairs is None else pairs
#         sentence_pairs = [(sentences[i], sentences[j], 0)
#                           for i, j in pairs]
#         costs = sse.compute_cost(sentence_pairs, self.model,
#                                  self.word2id, batch_size=self.batch_size,
#                                  verbose=self.verbose)
#         result = np.ones((n_sentences, n_sentences)) - np.eye(n_sentences)
#         for idx, (i, j) in enumerate(pairs):
#             result[i, j] = costs[idx]
#         return result


# class ESIMSentencePair(SentencePair):
#     def __init__(self, model_path, vocab_path, pretrained_embedding_dir=None, unit=300, batch_size=32, verbose=False):
#         super().__init__(verbose=verbose)
#         self.word2id, self.n_vocab = esim.load_vocab(vocab_path)
#         self.pretrained_emb = esim.init_pretrained_embedding(self.word2id, self.n_vocab,
#                                                              embedding_dir=pretrained_embedding_dir, wv_type=esim.WV_TYPE, unit=unit)
#         self.batch_size = batch_size
#         self.model = esim.esim_reader(model_path, unit, esim.NUM_CLASS,
#                                       self.n_vocab, unit, self.pretrained_emb, self.verbose)

#     def compute_cost(self, sentences, pairs=None):
#         sentences = [transform(sentence.split(), self.word2id, self.n_vocab)
#                      for sentence in sentences]
#         n_sentences = len(sentences)
#         pairs = [(i, j)
#                  for i, j in permutations(range(n_sentences), 2)] if pairs is None else pairs
#         sentence_pairs = [(sentences[i], sentences[j], 0) for i, j in pairs]

#         scores = esim.compute_contradiction_scores(sentence_pairs, self.model, self.word2id, self.n_vocab,
#                                                    batch_size=self.batch_size, verbose=self.verbose)

#         costs = np.ones((n_sentences, n_sentences)) - np.eye(n_sentences)
#         for idx, (i, j) in enumerate(pairs):
#             costs[i, j] = scores[idx]

#         return costs
