from util import *
from defs import *
from bleu import compute_bleu
from rouge import rouge
from sentence_selection import getDemands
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
  'gt sentences',
  'template',
  'explanation',
  'efm_explanation',
  'mter_explanation',
  'gt coherence cosine',
  'template coherence cosine',
  'coherence cosine',
  'gt coherence jaccard',
  'template coherence jaccard',
  'coherence jaccard',
  'gt aspects',
  'aspects',
  'aspect coverage',
  'bleu',
  'geo_mean',
  'n-gram precisions',
  'bleu_full',
  'rouge_l/f_score',
  'comprehensive_coherence cosine',
  'comprehensive_coherence jaccard',
  'comprehensive_aspects',
  'comprehensive_aspect coverage',
  'comprehensive_bleu',
  'comprehensive_geo_mean',
  'comprehensive_n-gram precisions',
  'comprehensive_bleu_full',
  'comprehensive_rouge_l/f_score',
  'efm_coherence cosine',
  'efm_coherence jaccard',
  'efm_aspects',
  'efm_aspect coverage',
  'efm_bleu',
  'efm_geo_mean',
  'efm_n-gram precisions',
  'efm_bleu_full',
  'efm_rouge_l/f_score',
  'mter_coherence cosine',
  'mter_coherence jaccard',
  'mter_aspect coverage',
  'mter_aspects',
  'mter_bleu',
  'mter_geo_mean',
  'mter_n-gram precisions',
  'mter_bleu_full',
  'mter_rouge_l/f_score',
  'n_item_opinions',
  'max_aspect_demand_count',
  'gt_sentence_count',
  'sentence_count',
  'comprehensive_sentence_count',
  'efm_sentence_count',
  'mter_sentence_count',
]

EFM_RECOMENDATION_TEMPLATE = 'You might be interested in [%s], on which this product performs well'
EFM_DISRECOMENDATION_TEMPLATE = 'You might be interested in [%s], on which this product performs poorly'
MTER_TEMPLATE = 'Its %s is %s'

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', type=str, default='data', help='Input directory')
  parser.add_argument('-b', '--best_result_path', type=str, default='dist/sentence_selection_result.csv')
  parser.add_argument('-c', '--comprehensive_result_path', type=str, default='dist/review-selection-comprehensive/sentence_selection_result.csv')
  parser.add_argument('-o', '--out', type=str, default='result', help='Ouput directory')
  parser.add_argument('-m', '--model', type=str, default='result/model.params', help='Context model for text completion task')
  parser.add_argument('-efm', '--efm_dir', type=str, default='data/efm_result')
  parser.add_argument('-mter', '--mter_dir', type=str, default='data/mter_result')
  return parser.parse_args()

def textCompletion(user, item, sentences, aspectPositions, opinionPositions, model_reader, efm, candidates, w_candidates, index2word):
  n_aspect = max(model_reader.aspect2index.values()) + 1
  sentences = [sentence.strip() for sentence in sentences.split('.')]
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

  return generatedSentences

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)

  train = pd.read_csv(os.path.join(args.indir, TRAIN_FILENAME))
  train = train.reset_index()
  train['reviewID'] = train['reviewerID'].map(str) + '-' + train['asin'].map(str) + '-' + train['unixReviewTime'].map(str)
  train['instance'] = train['reviewID'].map(str) + '-' + train['sentence'].map(str)
  train.drop_duplicates('instance', inplace=True)
  test = pd.read_csv(os.path.join(args.indir, TEST_FILENAME))

  target = pd.read_csv(args.best_result_path)
  target['reviewID'] = target['user'].map(str) + '-' + target['item'].map(str)
  comprehensive = pd.read_csv(args.comprehensive_result_path)
  comprehensive['reviewID'] = comprehensive['user'].map(str) + '-' + comprehensive['item'].map(str)
  comprehensive = comprehensive.set_index(['reviewID'])
  target['comprehensive_template'] = target['reviewID'].map(comprehensive['selected'])
  target['comprehensive_aspects'] = target['reviewID'].map(comprehensive['aspects'])
  target['comprehensive_pos_aspects'] = target['reviewID'].map(comprehensive['pos_aspects'])
  target['comprehensive_pos_opinions'] = target['reviewID'].map(comprehensive['pos_opinions'])
  model_reader = ModelReader(args.model, -1)
  assert model_reader.params['model_type'] in ['asc2v']
  candidates = [model_reader.word2index[w] for w in model_reader.opinion2index.keys() if w in model_reader.word2index and w != '<UNK>']
  w_candidates = model_reader.w[candidates]
  index2word = {v:k for k,v in model_reader.word2index.items()}
  efm = EFMEvaluator(args.indir, args.efm_dir)
  mter = MTEREvaluator(args.indir, args.mter_dir)
  mterIndex2Aspect = {v:k for k,v in mter.aspect2index.items()}
  with open(os.path.join(args.out, EXPLANATION_OUTPUT_FILENAME), 'w') as f:
    writer = csv.DictWriter(f, fieldnames=EXPLANATION_OUTPUT_HEADER)
    writer.writeheader()
    for user, item, gtSentences, gtAspects, selectedSentences, selectedAspects, aspectPositions, opinionPositions, comprehensiveTemplate, comprehensiveAspects, comprehensiveAspectPositions, comprehensiveOpinionPositions \
      in tqdm(zip(target['user'], target['item'], target['gt sentences'], target['gt aspects'], target['selected'], target['aspects'], target['pos_aspects'].map(str), target['pos_opinions'].map(str), target['comprehensive_template'].map(str), target['comprehensive_aspects'].map(str), target['comprehensive_pos_aspects'].map(str), target['comprehensive_pos_opinions'].map(str))):
      try:
        gtAspects = gtAspects.split(',')
        selectedAspects = selectedAspects.split(',')
        comprehensiveAspects = comprehensiveAspects.split(',')
        efmExplanationSentences = []
        mterExplanationSentences = []
        availableAspects = train[(train['asin'] == item)]['aspect'].tolist()
        aspect2demand = Counter(selectedAspects)
        itemOpinions = list(set(train[train['asin'] == item]['opinion'].tolist()))
        mterAspects = []
        for aspect, count in aspect2demand.items():
          # EFM explanation output
          key = (item, aspect)
          score = efm.getItemAspectScore(key)
          if score >= 3.0:
            efmExplanationSentences.append(EFM_RECOMENDATION_TEMPLATE % aspect)
          else:
            efmExplanationSentences.append(EFM_DISRECOMENDATION_TEMPLATE % aspect)

          # MTER explanation output
          key = (user, item, aspect)
          mterTopOpinions = mter.getTopKOpinions(key, itemOpinions, count)
          for i in range(count):
            if i >= len(mterTopOpinions):
              break
            mterExplanationSentences.append(MTER_TEMPLATE % (aspect, mterTopOpinions[i]))
            mterAspects.append(aspect)

        efmAspects = list(aspect2demand.keys())
        efmExplanation = ' . '.join(efmExplanationSentences)
        mterExplanation = ' . '.join(mterExplanationSentences)

        template = selectedSentences
        explanationSentences = textCompletion(user, item, selectedSentences, aspectPositions, opinionPositions, model_reader, efm, candidates, w_candidates, index2word)
        explanation = ' . '.join(explanationSentences)
        comprehensiveExplanationSentences = textCompletion(user, item, comprehensiveTemplate, comprehensiveAspectPositions, comprehensiveOpinionPositions, model_reader, efm, candidates, w_candidates, index2word)
        comprehensiveExplanation = ' . '.join(comprehensiveExplanationSentences)
        explanationAspects = selectedAspects

        aspectCoverage = len(lcs(sorted(gtAspects), sorted(explanationAspects))) / len(gtAspects) if len(gtAspects) > 0 else 0.0
        comprehensiveAspectCoverage = len(lcs(sorted(gtAspects), sorted(comprehensiveAspects))) / len(gtAspects) if len(gtAspects) > 0 else 0.0
        efmAspectCoverage = len(lcs(sorted(gtAspects), sorted(efmAspects))) / len(gtAspects) if len(gtAspects) > 0 else 0.0
        mterAspectCoverage = len(lcs(sorted(gtAspects), sorted(mterAspects))) / len(gtAspects) if len(gtAspects) > 0 else 0.0
        bleu_score = compute_bleu([[gtSentences.split()]], [re.sub("[\[\]\<\>\/]", " ", explanation).split()], max_order=MAX_ORDER_BLEU)
        comprehensiveBleuScore = compute_bleu([[gtSentences.split()]], [re.sub("[\[\]\<\>\/]", " ", comprehensiveExplanation).split()], max_order=MAX_ORDER_BLEU)
        efmBleuScore = compute_bleu([[gtSentences.split()]], [re.sub("[\[\]\<\>\/]", " ", efmExplanation).split()], max_order=MAX_ORDER_BLEU)
        mterBleuScore = compute_bleu([[gtSentences.split()]], [re.sub("[\[\]\<\>\/]", " ", mterExplanation).split()], max_order=MAX_ORDER_BLEU)
        explanationSentences = [s for s in re.sub("[\[\]\<\>\/]", " ", explanation).split('.') if len(s) > 0]
        efmExplanationSentences = [s for s in re.sub("[\[\]\<\>\/]", " ", efmExplanation).split('.') if len(s) > 0]
        mterExplanationSentences = [s for s in re.sub("[\[\]\<\>\/]", " ", mterExplanation).split('.') if len(s) > 0]
        gtCoherenceJaccard = pairs_coherence(gtSentences.split('.'), sim_type='jaccard')
        templateCoherenceJaccard = pairs_coherence(template.split('.'), sim_type='jaccard')
        explanationCoherenceJaccard = pairs_coherence(explanationSentences, sim_type='jaccard')
        comprehensiveExplanationCoherenceJaccard = pairs_coherence(comprehensiveExplanationSentences, sim_type='jaccard')
        efmExplanationCoherenceJaccard = pairs_coherence(efmExplanationSentences, sim_type='jaccard')
        mterExplanationCoherenceJaccard = pairs_coherence(mterExplanationSentences, sim_type='jaccard')
        gtCoherenceCosine = pairs_coherence(gtSentences.split('.'), sim_type='cosine')
        templateCoherenceCosine = pairs_coherence(template.split('.'), sim_type='cosine')
        explanationCoherenceCosine = pairs_coherence(explanationSentences, sim_type='cosine')
        comprehensiveExplanationCoherenceCosine = pairs_coherence(comprehensiveExplanationSentences, sim_type='cosine')
        efmExplanationCoherenceCosine = pairs_coherence(efmExplanationSentences, sim_type='cosine')
        mterExplanationCoherenceCosine = pairs_coherence(mterExplanationSentences, sim_type='cosine')
        result = {
          'user': user,
          'item': item,
          'gt sentences': gtSentences,
          'template': template,
          'explanation': explanation,
          'efm_explanation': efmExplanation,
          'mter_explanation': mterExplanation,
          'gt coherence cosine': gtCoherenceCosine,
          'template coherence cosine': templateCoherenceCosine,
          'coherence cosine': explanationCoherenceCosine,
          'gt coherence jaccard': gtCoherenceJaccard,
          'template coherence jaccard': templateCoherenceJaccard,
          'coherence jaccard': explanationCoherenceJaccard,
          'gt aspects': array2string(gtAspects),
          'aspects': array2string(explanationAspects),
          'aspect coverage': aspectCoverage,
          'bleu': bleu_score[0],
          'geo_mean': bleu_score[2],
          'n-gram precisions': array2string(bleu_score[1]),
          'bleu_full': bleu_score,
          'rouge_l/f_score': rouge(gtSentences, re.sub("[\[\]\<\>\/]", " ", explanation))['rouge_l/f_score'],
          'comprehensive_coherence cosine': comprehensiveExplanationCoherenceCosine,
          'comprehensive_coherence jaccard': comprehensiveExplanationCoherenceJaccard,
          'comprehensive_aspects': array2string(comprehensiveAspects),
          'comprehensive_aspect coverage': comprehensiveAspectCoverage,
          'comprehensive_bleu': comprehensiveBleuScore[0],
          'comprehensive_geo_mean': comprehensiveBleuScore[2],
          'comprehensive_n-gram precisions': comprehensiveBleuScore[1],
          'comprehensive_bleu_full': comprehensiveBleuScore,
          'comprehensive_rouge_l/f_score': rouge(gtSentences, re.sub("[\[\]\<\>\/]", " ", comprehensiveExplanation))['rouge_l/f_score'],
          'efm_coherence cosine': efmExplanationCoherenceCosine,
          'efm_coherence jaccard': efmExplanationCoherenceJaccard,
          'efm_aspects': array2string(efmAspects),
          'efm_aspect coverage': efmAspectCoverage,
          'efm_bleu': efmBleuScore[0],
          'efm_geo_mean': efmBleuScore[2],
          'efm_n-gram precisions': efmBleuScore[1],
          'efm_bleu_full': efmBleuScore,
          'efm_rouge_l/f_score': rouge(gtSentences, re.sub("[\[\]\<\>\/]", " ", efmExplanation))['rouge_l/f_score'],
          'mter_coherence cosine': mterExplanationCoherenceCosine,
          'mter_coherence jaccard': mterExplanationCoherenceJaccard,
          'mter_aspect coverage': mterAspectCoverage,
          'mter_aspects': array2string(mterAspects),
          'mter_bleu': mterBleuScore[0],
          'mter_geo_mean': mterBleuScore[2],
          'mter_n-gram precisions': mterBleuScore[1],
          'mter_bleu_full': mterBleuScore,
          'mter_rouge_l/f_score': rouge(gtSentences, re.sub("[\[\]\<\>\/]", " ", mterExplanation))['rouge_l/f_score'],
          'n_item_opinions': len(itemOpinions),
          'max_aspect_demand_count': max(aspect2demand.values()),
          'gt_sentence_count': len(gtSentences.split('.')),
          'sentence_count': len(explanationSentences),
          'comprehensive_sentence_count': len(comprehensiveExplanationSentences),
          'efm_sentence_count': len(efmExplanationSentences),
          'mter_sentence_count': len(mterExplanationSentences)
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