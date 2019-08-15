from ..common.defs import *
import os
import numpy as np
import pandas as pd
from collections import OrderedDict
from statistics import harmonic_mean

def approximationPerformanceReport(optPath, greedyPath, outdir):
  if not os.path.exists(outdir):
    os.makedirs(outdir)
  outPath = os.path.join(outdir, 'sentence_selection_approximation_performance.csv')
  summaryPath = os.path.join(outdir, 'summary_approximation_performance.csv')
  opt = pd.read_csv(optPath)
  greedy = pd.read_csv(greedyPath)
  ids = list(set(opt['reviewID']).intersection(set(greedy['reviewID'])))
  greedy = greedy.set_index(['reviewID'])
  combined = opt[opt['reviewID'].isin(ids)]
  combined['greedy selected sentences'] = combined['reviewID'].map(greedy['selected sentences'])
  combined['greedy aspects'] = combined['reviewID'].map(greedy['aspects'])
  combined['greedy coverage'] = combined['reviewID'].map(greedy['coverage'])
  combined['coverage ratio'] = combined['greedy coverage'] / combined['coverage']
  combined['greedy bleu'] = combined['reviewID'].map(greedy['bleu'])
  combined['greedy rouge_l/f_score'] = combined['reviewID'].map(greedy['rouge_l/f_score'])
  combined['greedy objective value'] = combined['reviewID'].map(greedy['objective value'])
  combined['objective value ratio'] = combined['greedy objective value'] / combined['objective value']
  combined['greedy solve time'] = combined['reviewID'].map(greedy['solve time'])
  combined['solve time ratio'] = combined['greedy solve time'] / combined['solve time']
  combined['greedy total time'] = combined['reviewID'].map(greedy['total time'])
  combined['total time ratio'] = combined['greedy total time'] / combined['total time']
  combined['greedy n_selected_reviews'] = combined['reviewID'].map(greedy['n_selected_reviews'])
  combined['greedy n_selected_sentences'] = combined['reviewID'].map(greedy['n_selected_sentences'])
  combined['n_selected_reviews ratio'] = combined['greedy n_selected_reviews'] / combined['n_selected_reviews']
  combined['n_selected_sentences ratio'] = combined['greedy n_selected_sentences'] / combined['n_selected_sentences']
  combined = combined[[
    'user',
    'item',
    'reviewID',
    'gt sentences',
    'selected sentences',
    'greedy selected sentences',
    'gt aspects',
    'aspects',
    'greedy aspects',
    'demand',
    'coverage',
    'greedy coverage',
    'coverage ratio',
    'bleu',
    'greedy bleu',
    'rouge_l/f_score',
    'greedy rouge_l/f_score',
    'objective value',
    'greedy objective value',
    'objective value ratio',
    'solve time',
    'greedy solve time',
    'solve time ratio',
    'total time',
    'greedy total time',
    'total time ratio',
    'n_selected_reviews',
    'greedy n_selected_reviews',
    'n_selected_reviews ratio',
    'n_selected_sentences',
    'greedy n_selected_sentences',
    'n_selected_sentences ratio',
    'n_review',
    'n_sentence'
    ]]
  combined.to_csv(outPath, index=False)
  pd.DataFrame(data=OrderedDict({
    'n_ids': [len(combined)],
    'n_selected_reviews ratio': [combined['n_selected_reviews ratio'].mean()],
    'n_selected_sentences ratio': [combined['n_selected_sentences ratio'].mean()],
    'coverage ratio': [combined['coverage ratio'].mean()],
    'objective value ratio': [combined['objective value ratio'].mean()],
    'solve time ratio': [combined['solve time ratio'].mean()],
    'total time ratio': [combined['total time ratio'].mean()],
  })).to_csv(summaryPath, index=False)

def compareAspectConstraintsReport(optPath, optNoAspectPath, outdir):
  if not os.path.exists(outdir):
    os.makedirs(outdir)
  outPath = os.path.join(outdir, 'explanations_compare_aspect_constraint.csv')
  summaryPath = os.path.join(outdir, 'summary_explanation_compare_aspect_constraint.csv')
  opt = pd.read_csv(optPath)
  optNoAspect = pd.read_csv(optNoAspectPath)
  ids = list(set(opt['reviewID']).intersection(set(optNoAspect['reviewID'])))
  optNoAspect = optNoAspect.set_index(['reviewID'])
  combined = opt[opt['reviewID'].isin(ids)]
  combined['0a explanation'] = combined['reviewID'].map(optNoAspect['explanation'])
  combined['0a aspects'] = combined['reviewID'].map(optNoAspect['aspects'])
  combined['0a coverage'] = combined['reviewID'].map(optNoAspect['coverage'])
  combined['0a bleu'] = combined['reviewID'].map(optNoAspect['bleu'])
  combined['0a rouge_l/f_score'] = combined['reviewID'].map(optNoAspect['rouge_l/f_score'])
  combined['0a objective value'] = combined['reviewID'].map(optNoAspect['objective value'])
  combined['0a solve time'] = combined['reviewID'].map(optNoAspect['solve time'])
  combined['0a total time'] = combined['reviewID'].map(optNoAspect['total time'])
  combined['0a n_selected_reviews'] = combined['reviewID'].map(optNoAspect['n_selected_reviews'])
  combined['0a n_selected_sentences'] = combined['reviewID'].map(optNoAspect['n_selected_sentences'])
  combined[[
    'user',
    'item',
    'reviewID',
    'gt sentences',
    'explanation',
    '0a explanation',
    'gt aspects',
    'aspects',
    '0a aspects',
    'demand',
    'coverage',
    '0a coverage',
    'bleu',
    '0a bleu',
    'rouge_l/f_score',
    '0a rouge_l/f_score',
    'objective value',
    '0a objective value',
    'solve time',
    '0a solve time',
    'n_selected_reviews',
    '0a n_selected_reviews',
    'n_selected_sentences',
    '0a n_selected_sentences',
    'n_review',
    'n_sentence'
    ]].to_csv(outPath, index=False)

def explanationsReport(gtPath, indirs, prefixes, outdir):
  if not os.path.exists(outdir):
    os.makedirs(outdir)
  outPath = os.path.join(outdir, 'explanations_eval.csv')
  directories = indirs.split(',')
  prefixes = prefixes.split(',')

  dfs = []
  ps = []
  for directory, prefix in zip(directories, prefixes):
    result_path = os.path.join(directory, EXPLANATION_OUTPUT_FILENAME)
    if os.path.exists(result_path):
      df = pd.read_csv(result_path)
      dfs.append(df)
      ps.append(prefix)
    else:
      print('WARN - File not found {}'.format(result_path))
  reviewIds = set(dfs[0]['reviewID'])
  for df in dfs:
    reviewIds = reviewIds.intersection(set(df['reviewID']))
  print('# avail ids', len(reviewIds))
  full = pd.DataFrame(data={'reviewID': list(reviewIds)})
  df = dfs[0].set_index(['reviewID'])
  full['user'] = full['reviewID'].map(df['user'])
  full['item'] = full['reviewID'].map(df['item'])
  full['gt sentences'] = full['reviewID'].map(df['gt sentences'])
  full['gt aspects'] = full['reviewID'].map(df['gt aspects'])
  full['demand'] = full['reviewID'].map(df['demand'])
  full['n_review'] = full['reviewID'].map(df['n_review'])
  full['n_sentence'] = full['reviewID'].map(df['n_sentence'])
  for prefix, df in zip(ps, dfs):
    print('Processing {}'.format(prefix))
    df = df.set_index(['reviewID'])
    col_explanation = '{} explanation'.format(prefix)
    col_aspects = '{} aspects'.format(prefix)
    col_coverage = '{} coverage'.format(prefix)
    col_bleu = '{} bleu'.format(prefix)
    col_rouge = '{} rouge_l/f_score'.format(prefix)
    col_harmean = '{} harmean'.format(prefix)
    col_n_selected_sentences = '{} n_selected_sentences'.format(prefix)
    full[col_explanation] = full['reviewID'].map(df['explanation'])
    full[col_aspects] = full['reviewID'].map(df['aspects'])
    full[col_coverage] = full['reviewID'].map(df['coverage'])
    full[col_bleu] = full['reviewID'].map(df['bleu'])
    full[col_rouge] = full['reviewID'].map(df['rouge_l/f_score'])
    full[col_harmean] = full.apply(lambda row: harmonic_mean([float(row[col_bleu]), float(row[col_rouge])]), axis=1)
    full[col_n_selected_sentences] = full['reviewID'].map(df['n_selected_sentences'])
  full.to_csv(outPath, index=False)
  

def explanationsReportCIKM(indirs, prefixes, outdir):
  if not os.path.exists(outdir):
    os.makedirs(outdir)
  outPath = os.path.join(outdir, 'explanations_eval.csv')
  directories = indirs.split(',')
  prefixes = prefixes.split(',')

  dfs = []
  ps = []
  for directory, prefix in zip(directories, prefixes):
    result_path = os.path.join(directory, EXPLANATION_OUTPUT_FILENAME)
    if os.path.exists(result_path):
      df = pd.read_csv(result_path)
      dfs.append(df)
      ps.append(prefix)
    else:
      print('WARN - File not found {}'.format(result_path))
  reviewIds = set(dfs[0]['reviewID'])
  for df in dfs:
    reviewIds = reviewIds.intersection(set(df['reviewID']))
  print('# avail ids', len(reviewIds))
  full = pd.DataFrame(data={'reviewID': list(reviewIds)})
  df = dfs[0].set_index(['reviewID'])
  full['user'] = full['reviewID'].map(df['user'])
  full['item'] = full['reviewID'].map(df['item'])
  full['gt sentences'] = full['reviewID'].map(df['gt sentences'])
  full['gt aspects'] = full['reviewID'].map(df['gt aspects'])
  full['demand'] = full['reviewID'].map(df['demand'])
  full['n_review'] = full['reviewID'].map(df['n_review'])
  full['n_sentence'] = full['reviewID'].map(df['n_sentence'])
  for prefix, df in zip(ps, dfs):
    print('Processing {}'.format(prefix))
    # df['average'] = df.apply(lambda row: np.mean([float(row['bleu_1']), float(row['bleu_2']), float(row['bleu_3']), float(row['bleu_4']), float(row['rouge_1/r_score']), float(row['rouge_l/r_score'])]), axis=1)
    # df['average'] = df.apply(lambda row: np.mean([float(row['bleu_1']), float(row['bleu_4']), float(row['rouge_1/r_score']), float(row['rouge_l/r_score'])]), axis=1)
    df['average'] = df.apply(lambda row: np.mean([float(row['bleu_1']), float(row['bleu_3']), float(row['rouge_1/r_score']), float(row['rouge_l/r_score'])]), axis=1)
    # df['harmean'] = df.apply(lambda row: harmonic_mean([float(row['bleu_1']), float(row['bleu_4']), float(row['rouge_1/r_score']), float(row['rouge_l/r_score'])]), axis=1)
    df['harmean'] = df.apply(lambda row: harmonic_mean([float(row['bleu_1']), float(row['bleu_3']), float(row['rouge_1/r_score']), float(row['rouge_l/r_score'])]), axis=1)
    df = df.set_index(['reviewID'])
    col_explanation = '{} explanation'.format(prefix)
    col_aspects = '{} aspects'.format(prefix)
    col_coverage = '{} coverage'.format(prefix)
    col_bleu_1 = '{} bleu_1'.format(prefix)
    col_bleu_2 = '{} bleu_2'.format(prefix)
    col_bleu_3 = '{} bleu_3'.format(prefix)
    col_bleu_4 = '{} bleu_4'.format(prefix)
    # col_rouge_1 = '{} rouge_1/f_score'.format(prefix)
    col_rouge_1_f = '{} rouge_1/f_score'.format(prefix)
    col_rouge_1_r = '{} rouge_1/r_score'.format(prefix)
    col_rouge_1_p = '{} rouge_1/p_score'.format(prefix)
    col_rouge_2_f = '{} rouge_2/f_score'.format(prefix)
    col_rouge_2_r = '{} rouge_2/r_score'.format(prefix)
    col_rouge_2_p = '{} rouge_2/p_score'.format(prefix)
    col_rouge_l_f = '{} rouge_l/f_score'.format(prefix)
    col_rouge_l_r = '{} rouge_l/r_score'.format(prefix)
    col_rouge_l_p = '{} rouge_l/p_score'.format(prefix)
    # col_rouge_1_p = '{} rouge_1/p_score'.format(prefix)
    # col_rouge_2 = '{} rouge_2/f_score'.format(prefix)
    # col_rouge_l = '{} rouge_l/f_score'.format(prefix)
    col_avg = '{} average'.format(prefix)
    col_harmean = '{} harmean'.format(prefix)
    col_n_selected_sentences = '{} n_selected_sentences'.format(prefix)
    full[col_explanation] = full['reviewID'].map(df['explanation'])
    full[col_aspects] = full['reviewID'].map(df['aspects'])
    full[col_coverage] = full['reviewID'].map(df['coverage'])
    full[col_bleu_1] = full['reviewID'].map(df['bleu_1'])
    full[col_bleu_2] = full['reviewID'].map(df['bleu_2'])
    full[col_bleu_3] = full['reviewID'].map(df['bleu_3'])
    # full[col_bleu_4] = full['reviewID'].map(df['bleu_4'])
    # full[col_rouge_1] = full['reviewID'].map(df['rouge_1/f_score'])
    # full[col_rouge_1_f] = full['reviewID'].map(df['rouge_1/f_score'])
    full[col_rouge_1_r] = full['reviewID'].map(df['rouge_1/r_score'])
    # full[col_rouge_1_p] = full['reviewID'].map(df['rouge_1/p_score'])
    # full[col_rouge_2_f] = full['reviewID'].map(df['rouge_2/f_score'])
    full[col_rouge_2_r] = full['reviewID'].map(df['rouge_2/r_score'])
    # full[col_rouge_2_p] = full['reviewID'].map(df['rouge_2/p_score'])
    # full[col_rouge_l_f] = full['reviewID'].map(df['rouge_l/f_score'])
    full[col_rouge_l_r] = full['reviewID'].map(df['rouge_l/r_score'])
    # full[col_rouge_l_p] = full['reviewID'].map(df['rouge_l/p_score'])
    # full[col_rouge_1_p] = full['reviewID'].map(df['rouge_1/p_score'])
    # full[col_rouge_2] = full['reviewID'].map(df['rouge_2/f_score'])
    # full[col_rouge_l] = full['reviewID'].map(df['rouge_l/f_score'])
    full[col_avg] = full['reviewID'].map(df['average'])
    full[col_harmean] = full['reviewID'].map(df['harmean'])
    full[col_n_selected_sentences] = full['reviewID'].map(df['n_selected_sentences'])
  full.to_csv(outPath, index=False)

def addCountColumnsToExplanations(indir):
  print('Executing {}'.format(indir))
  ssfile = os.path.join(indir, 'sentence_selection_result.csv')
  exfile = os.path.join(indir, 'explanations.csv')
  if not os.path.exists(ssfile):
    print('File not found {}'.format(ssfile))
  if not os.path.exists(exfile):
    print('File not found {}'.format(exfile))
  s = pd.read_csv(ssfile)
  e = pd.read_csv(exfile)
  s['id'] = s['user'].map(str) + '-' + s['item'].map(str)
  s = s.set_index(['id'])
  e['id'] = e['user'].map(str) + '-' + e['item'].map(str)
  e['review_count'] = e['id'].map(s['n_companies'])
  e['sentence_count'] = e['id'].map(s['n_facilities'])
  e.drop(columns=['id']).to_csv(exfile, index=False)
