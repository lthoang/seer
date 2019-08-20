"""
input:
    sentence
    opinion position
    aspect position
    asc2v model
output:
    predicted opinion
"""

import argparse
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from .model_reader import ModelReader
from ..utils import to_one_hot, substitute_word
from tqdm import tqdm
from ..base_model.efm import EFMReader


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input', type=str, default='data/train.csv',
                        help='Input file that you want to contextualized opinion word')
    parser.add_argument('-p', '--preference_path', type=str, default='data/efm_result',
                        help='Base model for getting user aspect preference score')
    parser.add_argument('-m', '--model_path', type=str,
                        default='result/model.params', help='ASC2V model file path')
    parser.add_argument('-o', '--out', type=str,
                        default='dist/contextualized.csv', help='Output file path')
    parser.add_argument('--debug', action='store_true',
                        help='Debug with smaller data')
    return parser.parse_args()


class OpinionContextualizer():
    def __init__(self, model_path, preference):
        self.model_reader = ModelReader(model_path, -1)
        assert 'asc2v' in self.model_reader.params['model_type']
        opinion2index = self.model_reader.opinion2index
        self.word2index = self.model_reader.word2index
        self.aspect2index = self.model_reader.aspect2index
        self.candidates = [self.word2index[w]
                           for w in opinion2index.keys()
                           if w in self.word2index and w != '<UNK>']
        self.w_candidates = self.model_reader.w[self.candidates]
        self.index2word = {v: k
                           for k, v in self.word2index.items()}
        self.n_aspect = max(self.aspect2index.values()) + 1
        self.preference = preference

    def get_ranked_opinions(self, user, item, sentence, aspect_position, opinion_position, top_k=10):
        sentence = sentence.split()
        aspect_position = int(float(aspect_position))
        opinion_position = int(float(opinion_position))
        aspect = sentence[aspect_position]
        aspect_index = self.aspect2index.get(aspect, self.aspect2index['<UNK>'])
        aspect1hot = to_one_hot(aspect_index, self.n_aspect)
        score = self.preference.get_aspect_score(user, item, aspect)
        sentence_v = [self.word2index.get(word, self.word2index['<UNK>'])
                      for word in sentence]
        x = ([sentence_v], [opinion_position], [aspect1hot * score])
        similarity = cosine_similarity(
            self.model_reader.model.get_context_vector(x), self.w_candidates).reshape(len(self.candidates))
        ranked_ids = (-similarity).argsort()[0:top_k]
        ranked_candidates = np.array(self.candidates).take(ranked_ids)
        return [self.index2word[idx] for idx in ranked_candidates]


def contextualize(args):
    df = pd.read_csv(args.input)
    if args.debug:
        df = df[0:100]

    preference = EFMReader(args.preference_path)
    contextualizer = OpinionContextualizer(
        args.model_path, preference)

    tqdm.pandas(desc='Contextualizing')
    df['top k opinions'] = df.progress_apply(lambda row:
                                             contextualizer.get_ranked_opinions(row['reviewerID'],
                                                                                row['asin'],
                                                                                row['sentence'],
                                                                                row['aspect_pos'],
                                                                                row['opinion_pos']), axis=1)

    tqdm.pandas(desc='Getting top opinion')
    df['predicted opinion'] = df['top k opinions'].progress_apply(lambda x: x[0])

    df['original sentence'] = df['sentence']

    tqdm.pandas(desc='Substituting opinion')
    df['sentence'] = df.progress_apply(lambda row:
                                       substitute_word(row['sentence'], row['predicted opinion'], row['opinion_pos']), axis=1)

    print('Export to file')
    df.to_csv(args.out, index=False)


if __name__ == '__name__':
    contextualize(parse_arguments())
