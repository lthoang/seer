from util import *
from defs import *
from bleu import compute_bleu
from rouge import rouge
from efm import EFMEvaluator
from mter import MTEREvaluator
from metrics import pairs_coherence
from model_reader import ModelReader
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
from collections import Counter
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
  'reviewID',
  'gt sentences',
  'selected sentences',
  'explanation',
  'gt aspects',
  'aspects',
  'demand',
  'coverage',
  'gt coherence jaccard',
  'coherence jaccard',
  'gt coherence cosine',
  'coherence cosine',
  'bleu',
  'bleu_full',
  'aspect positions',
  'opinion positions',
  'selected reviews',
  'n_review',
  'n_sentence',
  'n_gt_sentences',
  'n_selected_reviews',
  'n_selected_sentences',
  'solve time',
  'total time',
  'objective value',
  'objective bound',
  'objective gap',
  'rouge_1/f_score',
  'rouge_1/r_score',
  'rouge_1/p_score',
  'rouge_2/f_score',
  'rouge_2/r_score',
  'rouge_2/p_score',
  'rouge_l/f_score',
  'rouge_l/r_score',
  'rouge_l/p_score'
]

EFM_EXPLANATION_THRESHOLD = 3.0
EFM_RECOMENDATION_TEMPLATE = 'You might be interested in [{}], on which this product performs well'
EFM_DISRECOMENDATION_TEMPLATE = 'You might be interested in [{}], on which this product performs poorly'
MTER_TEMPLATE = 'Its <{}> is [{}]'

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', type=str, default='data', help='Input directory')
  parser.add_argument('-t', '--target', type=str, default='dist/sentence_selection_result.csv')
  parser.add_argument('-s', '--strategy', default='sentence-selection-efm', choices=['sentence-selection-efm', 'sentence-selection-mter', 'efm', 'mter'])
  parser.add_argument('-o', '--out', type=str, default='result', help='Ouput directory')
  parser.add_argument('-m', '--model', type=str, default='result/model.params', help='Context model for text completion task')
  parser.add_argument('-efm', '--efm_dir', type=str, default='data/efm_result')
  parser.add_argument('-mter', '--mter_dir', type=str, default='data/mter_result')
  return parser.parse_args()

class ExplanationGenerator():
  def __init__(self, template_df, textCompletionModel):
    self.template_df = template_df
    self.textCompletionModel = textCompletionModel

  def getExplanation(self, user, item):
    template = self.template_df[(self.template_df['user'] == user) & (self.template_df['item'] == item)]
    assert len(template) == 1
    template = template.iloc[0]
    sentences = [sentence.strip() for sentence in template['selected sentences'].split('.')]
    aspectPositions = string2array(template['aspect positions'])
    opinionPositions = string2array(template['opinion positions'])
    explanation = []
    for sentence, aspectPosition, opinionPosition in zip(sentences, aspectPositions, opinionPositions):
      explanation.append(self.textCompletionModel.complete(user, item, sentence, aspectPosition, opinionPosition))
    aspects = string2array(str(template['aspects']))
    return ' . '.join(explanation), aspects

class EFMExplanationGenerator():
  def __init__(self, template_df, efm):
    self.template_df = template_df
    self.efm = efm

  def getExplanation(self, user, item):
    template = self.template_df[(self.template_df['user'] == user) & (self.template_df['item'] == item)]
    assert len(template) == 1
    template = template.iloc[0]
    explanation = []
    aspects = string2array(str(template['aspects']))
    coveredAspects = []
    for aspect in set(aspects):
      key = (item, aspect)
      score = self.efm.getItemAspectScore(key)
      if score >= EFM_EXPLANATION_THRESHOLD:
        explanation.append(EFM_RECOMENDATION_TEMPLATE.format(aspect))
      else:
        explanation.append(EFM_DISRECOMENDATION_TEMPLATE.format(aspect))
      coveredAspects.append(aspect)
    return ' . '.join(explanation), coveredAspects

class MTERExplanationGenerator():
  def __init__(self, train_df, template_df, mter):
    self.train_df = train_df
    self.template_df = template_df
    self.mter = mter

  def getExplanation(self, user, item):
    template = self.template_df[(self.template_df['user'] == user) & (self.template_df['item'] == item)]
    itemOpinions = list(set(self.train_df[self.train_df['asin'] == item]['opinion'].tolist()))
    assert len(template) == 1
    template = template.iloc[0]
    explanation = []
    aspects = string2array(str(template['aspects']))
    demand = Counter(aspects)
    coveredAspects = []
    for aspect, count in demand.items():
      key = (user, item, aspect)
      mterTopOpinions = self.mter.getTopKOpinions(key, itemOpinions, count)
      for opinion in mterTopOpinions:
        explanation.append(MTER_TEMPLATE.format(aspect, opinion))
        coveredAspects.append(aspect)
    return ' . '.join(explanation), coveredAspects

class TextCompletionModel():
  def __init__(self, modelPath, preference):
    self.model_reader = ModelReader(modelPath, -1)
    assert self.model_reader.params['model_type'] in ['asc2v', 'asc2v-mter']
    self.candidates = [self.model_reader.word2index[w] for w in self.model_reader.opinion2index.keys() if w in self.model_reader.word2index and w != '<UNK>']
    self.w_candidates = self.model_reader.w[self.candidates]
    self.index2word = {v:k for k,v in self.model_reader.word2index.items()}
    self.n_aspect = max(self.model_reader.aspect2index.values()) + 1
    self.preference = preference

  def complete(self, user, item, sentence, aspectPosition, opinionPosition):
    sentence = sentence.split()
    aspectPosition = int(float(aspectPosition))
    opinionPosition = int(float(opinionPosition))
    aspect = sentence[aspectPosition]
    aspectIndex = self.model_reader.aspect2index[aspect] if aspect in self.model_reader.aspect2index else self.model_reader.aspect2index['<UNK>']
    aspect1hot = to_one_hot(aspectIndex, self.n_aspect)
    key = (user, item, aspect)
    score = self.preference.getAspectScore(key)
    sentence_v = []
    for word in sentence:
      if word in self.model_reader.word2index:
        sentence_v.append(self.model_reader.word2index[word])
      else:
        sentence_v.append(self.model_reader.word2index['<UNK>'])
    x = ([sentence_v], [opinionPosition], [aspect1hot * score])
    context_v = self.model_reader.model.get_context_vector(x)
    similarity = cosine_similarity(context_v, self.w_candidates)
    ranked_candidates = np.array(self.candidates).take((-similarity).argsort())
    predictedOpinion = self.index2word[ranked_candidates[0][0]]
    sentence[aspectPosition] = '<{}>'.format(sentence[aspectPosition])
    sentence[opinionPosition] = '[{}]'.format(predictedOpinion)
    return ' '.join(sentence)

def removeMask(text):
  return re.sub(r"[\[\]\<\>\/]", " ", text)

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)

  if 'mter' in args.strategy:
    preference = MTEREvaluator(args.indir, args.mter_dir)
  elif 'efm' in args.strategy:
    preference = EFMEvaluator(args.indir, args.efm_dir)

  textCompletionModel = TextCompletionModel(args.model, preference)

  target = pd.read_csv(args.target)
  if 'sentence-selection' in args.strategy:
    generator = ExplanationGenerator(target, textCompletionModel)
  elif 'efm' == args.strategy:
    generator = EFMExplanationGenerator(target, preference)
  elif 'mter' == args.strategy:
    train = pd.read_csv(os.path.join(args.indir, TRAIN_FILENAME))
    train = train.reset_index()
    train['reviewID'] = train['reviewerID'].map(str) + '-' + train['asin'].map(str) + '-' + train['unixReviewTime'].map(str)
    train['instance'] = train['reviewID'].map(str) + '-' + train['sentence'].map(str)
    train.drop_duplicates('instance', inplace=True)
    generator = MTERExplanationGenerator(train, target, preference)

  with open(os.path.join(args.out, EXPLANATION_OUTPUT_FILENAME), 'w') as f:
    writer = csv.DictWriter(f, fieldnames=EXPLANATION_OUTPUT_HEADER)
    writer.writeheader()
    for _, row in tqdm(target.iterrows()):
      try:
        explanation, coveredAspects = generator.getExplanation(row['user'], row['item'])
        record = {'explanation': explanation}
        explanation = removeMask(explanation)
        explanationCoherenceJaccard = pairs_coherence(explanation.split('.'), sim_type='jaccard')
        explanationCoherenceCosine = pairs_coherence(explanation.split('.'), sim_type='cosine')
        bleuScore = compute_bleu([[row['gt sentences'].split()]], [explanation.split()], max_order=MAX_ORDER_BLEU)
        record.update(row)
        gtAspects = string2array(row['gt aspects'])
        coverage = len(lcs(sorted(gtAspects), sorted(coveredAspects))) / len(gtAspects) if len(gtAspects) > 0 else 0.0
        record['coverage'] = coverage
        record['coherence jaccard'] = explanationCoherenceJaccard
        record['coherence cosine'] = explanationCoherenceCosine
        record['bleu'] = bleuScore[0]
        record['bleu_full'] = bleuScore
        record['n_gt_sentences'] = len(row['gt sentences'].split('.'))
        record['n_selected_sentences'] = len(explanation.split('.'))
        record.update(rouge([explanation], [row['gt sentences']]))
        writer.writerow(record)
        print('Done generate explanation for user %s item %s' % (row['user'], row['item']), 'result:', record)
      except Exception:
        exc_type, exc_value, exc_traceback = sys.exc_info()
        print("*** print_tb:")
        traceback.print_tb(exc_traceback, limit=1, file=sys.stdout)
        print( "*** print_exception:")
        traceback.print_exception(exc_type, exc_value, exc_traceback, limit=2, file=sys.stdout)
  print('Done')

if __name__ == '__main__':
  main(parse_arguments())