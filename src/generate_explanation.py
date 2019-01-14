from util import *
from defs import *
from efm import EFMEvaluator
from mter import MTEREvaluator
from model_reader import ModelReader
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
import os
import re
import sys
import csv
import argparse
import pandas as pd
import numpy as np
import traceback

EXPLANATION_OUTPUT_HEADER = [
  'user',
  'item',
  'gt sentences',
  'template',
  'explanation',
  'efm explanation',
  'mter explanation'
]

EFM_TEMPLATE = 'You might be interested in %s, on which this product performs well'
MTER_TEMPLATE = 'Its %s is %s.'
MTER_ASPECT_TOP_K = 3
MTER_OPINION_TOP_K = 3

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', type=str, default='data', help='Input directory')
  parser.add_argument('-d', '--data', type=str, default='dist/sentence_selection_result.csv')
  parser.add_argument('-o', '--out', type=str, default='result', help='Ouput directory')
  parser.add_argument('-m', '--model', type=str, default='result/model.params', help='Context model for text completion task')
  parser.add_argument('-efm', '--efm_dir', type=str, default='data/efm_result')
  parser.add_argument('-mter', '--mter_dir', type=str, default='data/mter_result')
  parser.add_argument('--mter_aspect_top_k', type=int, default=3)
  parser.add_argument('--mter_opinion_top_k', type=int, default=3)
  return parser.parse_args()

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)

  train = pd.read_csv(os.path.join(args.indir, TRAIN_FILENAME))
  test = pd.read_csv(os.path.join(args.indir, TEST_FILENAME))

  target = pd.read_csv(args.data)

  model_reader = ModelReader(args.model, -1)
  assert model_reader.params['model_type'] in ['asc2v']
  candidates = [model_reader.word2index[w] for w in model_reader.opinion2index.keys() if w in model_reader.word2index]
  w_candidates = model_reader.w[candidates]
  index2word = {v:k for k,v in model_reader.word2index.items()}
  n_aspect = max(model_reader.aspect2index.values()) + 1
  efm = EFMEvaluator(args.indir, args.efm_dir)
  mter = MTEREvaluator(args.indir, args.mter_dir)
  mterIndex2Aspect = {v:k for k,v in mter.aspect2index.items()}

  with open(os.path.join(args.out, EXPLANATION_OUTPUT_FILENAME), 'w') as f:
    writer = csv.DictWriter(f, fieldnames=EXPLANATION_OUTPUT_HEADER)
    writer.writeheader()
    for user, item, gtSentences, selectedSentences, aspectPositions, opinionPositions in tqdm(zip(target['user'], target['item'], target['gt sentences'], target['selected'], target['pos_aspects'].map(str), target['pos_opinions'].map(str))):
      try:
        sentences = [sentence.strip() for sentence in selectedSentences.split('.')]
        opinionPositions = [int(float(position)) for position in re.sub("[\[\]]","", opinionPositions).split(',')]
        aspectPositions = [int(float(position)) for position in re.sub("[\[\]]","", aspectPositions).split(',')]
        generatedSentences = []
        for sentence, aspectPosition, opinionPosition in zip(sentences, aspectPositions, opinionPositions):
          sentence = sentence.split()
          aspect = sentence[aspectPosition]
          aspectIndex = model_reader.aspect2index[aspect] if aspect in model_reader.aspect2index else model_reader.aspect2index['<UNK>']
          aspect1hot = to_one_hot(aspectIndex, n_aspect)
          key = (item, aspect)
          score = efm.getItemAspectScore(key)
          sentence_v = []
          for word in sentence:
            if word in model_reader.word2index:
              sentence_v.append(model_reader.word2index[word])
            else:
              sentence_v.append(model_reader.word2index['<UNK>'])
          x = ([sentence_v], [opinionPosition], [aspect1hot * score])
          context_v = model_reader.model.get_context_vector(x)
          similarity = cosine_similarity(context_v, w_candidates)
          ranked_candidates = np.array(candidates).take((-similarity).argsort())
          predictedOpinion = index2word[ranked_candidates[0][0]]
          sentence[aspectPosition] = '<{}>'.format(sentence[aspectPosition])
          sentence[opinionPosition] = '[{}]'.format(predictedOpinion)
          generatedSentences.append(' '.join(sentence))
        generatedSentences = ' . '.join(generatedSentences)

        itemAspects = list(set(train[train['asin'] == item]['aspect'].tolist()))
        itemOpinions = list(set(train[train['asin'] == item]['opinion'].tolist()))
        # EFM explanation output
        efmTopAspect = train[train['asin'] == item].sort_values(by=['aspect_score_efm'], ascending=False).iloc[0]['aspect']
        efmExplanation = EFM_TEMPLATE % ('[{}]'.format(efmTopAspect))
        # MTER explanation output
        key = (user, item)
        mterTop3Aspects = mter.getTopKAspects(key, itemAspects, args.mter_aspect_top_k)
        mterExplanation = []
        for aspect in mterTop3Aspects:
          key = (user, item, aspect)
          mterTop3Opinions = mter.getTopKOpinions(key, itemOpinions, args.mter_opinion_top_k)
          mterExplanation.append(MTER_TEMPLATE % (aspect, '[{}]'.format(']['.join(mterTop3Opinions))))
        mterExplanation = ' '.join(mterExplanation)
        result = {
          'user': user,
          'item': item,
          'gt sentences': gtSentences,
          'template': selectedSentences,
          'explanation': generatedSentences,
          'efm explanation': efmExplanation,
          'mter explanation': mterExplanation
        }
        writer.writerow(result)
        print('Done generate explanation for user %s item %s' % (user, item), 'result:', result)
      except Exception:
        exc_type, exc_value, exc_traceback = sys.exc_info()
        print("*** print_tb:")
        traceback.print_tb(exc_traceback, limit=1, file=sys.stdout)
        print( "*** print_exception:")
        traceback.print_exception(exc_type, exc_value, exc_traceback, limit=2, file=sys.stdout)
  print('Done')

if __name__ == '__main__':
  main(parse_arguments())