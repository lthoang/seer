import os
import sys
import json
import argparse
import collections
import numpy as np
import six
import math
import chainer
from chainer.backends import cuda
import chainer.functions as F
import chainer.initializers as I
import chainer.links as L
import chainer.optimizers as O
from chainer import reporter, iterators, optimizers, serializers, training
from chainer.training import extensions, triggers
import matplotlib
matplotlib.use('Agg')

from nn import *
from util import readline_gzip, dump_json
from random_seed import set_random_seed
from data_loader import DataLoader
from defs import NEGATIVE_SAMPLING_NUM, IN_TO_OUT_UNITS_RATIO
from data_iterator import SentenceIterator, SentenceDynamicIterator, Aspect1HotSentimentSentenceIterator, Aspect1HotSentimentSentenceDynamicIterator, AspectSentimentSentenceIterator, AspectSentimentSentenceDynamicIterator

def convert_c2v(batch, device):
  if device >= 0:
    batch = cuda.to_gpu(batch)
  return batch

def convert_sc2v(batch, device):
  sentences, scores = batch
  if device >= 0:
    sentences = cuda.to_gpu(sentences)
    scores = cuda.to_gpu(scores)
  return sentences, scores

def convert_sc2v1(batch, device):
  sentences, aspects, scores = batch
  if device >= 0:
    sentences = cuda.to_gpu(sentences)
    aspects = cuda.to_gpu(aspects)
    scores = cuda.to_gpu(scores)
  return sentences, aspects, scores

def dump_vocab(filename, word2index):
  with open(filename, 'w') as f:
    for k, v in word2index.items():
      f.write('%s %d\n' % (k, v))

def export_params(args):
  with open('{}.params'.format(os.path.join(args.out, args.model_file)), 'w') as f:
    f.write('model_filename\t{}\n'.format(args.model_file))
    f.write('model_type\t{}\n'.format(args.context))
    f.write('unit\t{}\n'.format(args.unit))
    f.write('vocab_filename\t{}\n'.format(args.vocab_file))
    f.write('aspect_filename\t{}\n'.format(args.aspect_file))
    f.write('opinion_filename\t{}\n'.format(args.opinion_file))
    f.write('aspect_opinions_filename\t{}\n'.format(args.aspect_opinions_file))
    f.write('#\t{}\n'.format(' '.join(sys.argv)))

def get_dataset_iterator(args, data_loader):
  if args.context in ['c2v', 'c2v1', 'rsc2v', 'rsc2v1']:
    train_iter = SentenceDynamicIterator(data_loader, args.batchsize, True)
    val_iter = SentenceIterator(data_loader.get_validation_data(), args.batchsize, False)
  elif args.context in ['sc2v', 'osc2v', 'c2vs', 'sc2vs', 'sec2v', 'sec2va']:
    train_iter = Aspect1HotSentimentSentenceDynamicIterator(data_loader, args.batchsize, True)
    val_iter = Aspect1HotSentimentSentenceIterator(data_loader.get_validation_data(), args.batchsize, False)
  elif args.context in ['sc2v1', 'c2v1s', 'sec2v1']:
    train_iter = AspectSentimentSentenceDynamicIterator(data_loader, args.batchsize, True)
    val_iter = AspectSentimentSentenceIterator(data_loader.get_validation_data(), args.batchsize, False)
  return train_iter, val_iter

def get_context_model(args, data_loader):
  n_vocab = max(data_loader.word2index.values()) + 1
  n_aspect = max(data_loader.aspect2index.values()) + 1
  context_word_units = args.unit
  lstm_hidden_units = IN_TO_OUT_UNITS_RATIO * args.unit
  target_word_units = IN_TO_OUT_UNITS_RATIO * args.unit
  cs = [data_loader.trimmed_word2count[w] for w in range(len(data_loader.trimmed_word2count))]
  loss_func = L.NegativeSampling(target_word_units, cs, NEGATIVE_SAMPLING_NUM, args.ns_power)
  loss_func.W.data[...] = 0
  if args.context == 'c2v':
    model = Context2Vec(args.gpu, n_vocab, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context == 'c2v1':
    model = Context2VecSingleEmbedding(args.gpu, n_vocab, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context in ['sc2v', 'osc2v']:
    model = AspectSentiContext2Vec(args.gpu, n_vocab, n_aspect, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context == 'sc2v1':
    model = AspectSentiContext2VecSingleEmbedding(args.gpu, n_vocab, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context == 'c2vs':
    model = Context2VecAspectSenti(args.gpu, n_vocab, n_aspect, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context == 'c2v1s':
    model = Context2VecSingleEmbeddingAspectSenti(args.gpu, n_vocab, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context == 'rsc2v':
    model = RandomSentiContext2Vec(args.gpu, n_vocab, n_aspect, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context == 'rsc2v1':
    model = RandomAspectSentiContext2VecSingleEmbedding(args.gpu, n_vocab, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context == 'sc2vs':
    model = AspectSentiContext2VecSeq(args.gpu, n_vocab, n_aspect, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context == 'sec2v':
    model = AspectSentiConcatEmbeddingContext2Vec(args.gpu, n_vocab, n_aspect, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context == 'sec2v1':
    model = AspectSentiConcatEmbeddingContext2VecSingleEmbedding(args.gpu, n_vocab, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context == 'sec2va':
    model = AspectSentiConcatEmbeddingContext2VecAspectAttention(args.gpu, n_vocab, n_aspect, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  return model

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', default='data/text_completion', help='Input directory')
  parser.add_argument('-m', '--model_file', default='model', help='Model output filename')
  parser.add_argument('-g', '--gpu', type=int, default=-1, help='GPU ID (negative value indicates CPU)')
  parser.add_argument('-u', '--unit', type=int, default=300, help='Number of units')
  parser.add_argument('-b', '--batchsize', type=int, default=100, help='Number of examples in each mini-batch')
  parser.add_argument('-e', '--epoch', type=int, default=100, help='Max number of sweeps over the dataset to train')
  parser.add_argument('-p', '--patients', type=int, default=10, help='Counts to let the early stopping trigger be patient')
  parser.add_argument('-o', '--out', default='result', help='Directory to output the result')
  parser.add_argument('-r', '--resume', default='', help='Resume the training from snapshot')
  parser.add_argument('-c', '--context', default='sc2v', choices=['c2v', 'c2v1', 'sc2v', 'sc2v1', 'osc2v', 'c2vs', 'c2v1s', 'rsc2v', 'rsc2v1', 'sc2vs', 'sec2v', 'sec2v1', 'sec2va'])
  parser.add_argument('-t', '--trimfreq', default=0, type=int, help='minimum frequency for word in training')
  parser.add_argument('-np', '--ns_power', default=0.75, type=float, help='Negative sampling power')
  parser.add_argument('-do', '--dropout', default=0.0, type=float, help='NN dropout')
  parser.add_argument('-vf', '--vocab_file', default='vocab.dic', help='Vocabulary output filename')
  parser.add_argument('-af', '--aspect_file', default='aspects.dic', help='Aspect vocabulary output filename')
  parser.add_argument('-of', '--opinion_file', default='opinions.dic', help='Opinion vocabulary output filename')
  parser.add_argument('-ao', '--aspect_opinions_file', default='aspect_opinion.json', help='Aspect-opinion output filename')
  parser.add_argument('-rs', '--random_seed', type=int, default=1034, help='Random seed value')
  args = parser.parse_args()
  print('GPU:', args.gpu)
  print('# unit:', args.unit)
  print('# Minibatch-size:', args.batchsize)
  print('# epoch:', args.epoch)
  print('Seed value:', args.random_seed)
  print('Dropout:', args.dropout)
  print('Trimfreq:', args.trimfreq)
  print('NS power:', args.ns_power)
  print('Context:', args.context)
  print('Input directory:', args.indir)
  print('')
  return args

def main():
  args = parse_arguments()
  if not os.path.exists(args.out):
    os.makedirs(args.out)
  if args.gpu >= 0:
    cuda.check_cuda_available()
    cuda.get_device(args.gpu).use()
  set_random_seed(args.random_seed, (args.gpu,))
  export_params(args)
  rating_as_sentiment = True if args.context == 'osc2v' else False
  data_loader = DataLoader(args.indir, args.trimfreq, rating_as_sentiment)
  dump_vocab(os.path.join(args.out, args.vocab_file), data_loader.word2index)
  dump_vocab(os.path.join(args.out, args.aspect_file), data_loader.aspect2index)
  dump_vocab(os.path.join(args.out, args.opinion_file), data_loader.opinion2index)
  dump_json(data_loader.get_aspect_opinions(), os.path.join(args.out, args.aspect_opinions_file))

  train_iter, val_iter = get_dataset_iterator(args, data_loader)

  model = get_context_model(args, data_loader)

  optimizer = O.Adam()
  optimizer.setup(model)
  if args.gpu >= 0:
    model.to_gpu(args.gpu)

  if args.context in ['c2v', 'c2v1', 'rsc2v', 'rsc2v1']:
    convert = convert_c2v
  elif args.context in ['sc2v1', 'c2v1s', 'sec2v1']:
    convert = convert_sc2v1
  else:
    convert = convert_sc2v
  early_stop = triggers.EarlyStoppingTrigger(monitor='validation/main/loss', patients=args.patients, max_trigger=(args.epoch, 'epoch'))
  updater = training.updaters.StandardUpdater(train_iter, optimizer, converter=convert, device=args.gpu)
  trainer = training.Trainer(updater, stop_trigger=early_stop, out=args.out)
  trainer.extend(extensions.Evaluator(val_iter, model, converter=convert, device=args.gpu))
  trainer.extend(extensions.LogReport())
  trainer.extend(extensions.PrintReport(['epoch', 'main/loss', 'validation/main/loss', 'elapsed_time']))
  trainer.extend(extensions.PlotReport(['main/loss', 'validation/main/loss'], x_key='epoch', file_name='loss.png'))
  trainer.extend(extensions.ProgressBar())
  trainer.extend(extensions.snapshot_object(model, args.model_file), trigger=triggers.MinValueTrigger('validation/main/loss'))
  trainer.run()

if __name__ == '__main__':
  main()
