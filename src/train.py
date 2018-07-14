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
from chainer.training import extensions

from nn import Context2Vec, AspectSentiContext2Vec, Context2VecAspectSenti, RandomSentiContext2Vec, AspectSentiContext2VecSeq, AspectSentiConcatEmbeddingContext2Vec, AspectSentiConcatEmbeddingContext2VecAspectAttention
from util import readline_gzip, dump_json
from random_seed import set_random_seed
from data_loader import DataLoader
from defs import NEGATIVE_SAMPLING_NUM, IN_TO_OUT_UNITS_RATIO
from data_iterator import SentenceIterator, SentenceDynamicIterator, SentimentSentenceIterator, SentimentSentenceDynamicIterator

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

def dump_vocab(filename, word2index):
  with open(filename, 'w') as f:
    for k, v in word2index.items():
      f.write('%s %d\n' % (k, v))

def get_min_loss_validation_epoch(log_filename):
  best_epoch = None
  min_loss = 100000000
  with open(log_filename) as f:
    log = json.load(f)

    for record in log:
      if record['validation/main/loss'] < min_loss:
        min_loss = record['validation/main/loss']
        best_epoch = record['epoch']

  return best_epoch

def export_params(args):
  with open('{}.params'.format(os.path.join(args.out, args.model_prefix)), 'w') as f:
    f.write('model_prefix\t{}\n'.format(args.model_prefix))
    f.write('model_type\t{}\n'.format(args.context))
    f.write('deep\t{}\n'.format(args.deep))
    f.write('unit\t{}\n'.format(args.unit))
    best_epoch = get_min_loss_validation_epoch(os.path.join(args.out, 'log'))
    f.write('best_epoch\t{}\n'.format(best_epoch))
    f.write('best_model_filename\t{}_epoch_{}\n'.format(args.model_prefix, best_epoch))
    f.write('vocab_filename\t{}\n'.format(args.vocab_file))
    f.write('aspect_filename\t{}\n'.format(args.aspect_file))
    f.write('opinion_filename\t{}\n'.format(args.opinion_file))
    f.write('aspect_opinions_filename\t{}\n'.format(args.aspect_opinions_file))
    f.write('#\t{}\n'.format(' '.join(sys.argv)))

def get_dataset_iterator(args, data_loader):
  if args.context in ['c2v', 'rsc2v']:
    train_iter = SentenceDynamicIterator(data_loader, args.batchsize, True)
    test_iter = SentenceIterator(data_loader.get_test_data(), args.batchsize, False)
  elif args.context in ['sc2v', 'c2vs', 'sc2vs', 'sec2v', 'sec2va']:
    train_iter = SentimentSentenceDynamicIterator(data_loader, args.batchsize, True)
    test_iter = SentimentSentenceIterator(data_loader.get_test_data(), args.batchsize, False)
  return train_iter, test_iter

def get_context_model(args, data_loader):
  context_word_units = args.unit
  lstm_hidden_units = IN_TO_OUT_UNITS_RATIO * args.unit
  target_word_units = IN_TO_OUT_UNITS_RATIO * args.unit
  cs = [data_loader.trimmed_word2count[w] for w in range(len(data_loader.trimmed_word2count))]
  loss_func = L.NegativeSampling(target_word_units, cs, NEGATIVE_SAMPLING_NUM, args.ns_power)
  loss_func.W.data[...] = 0
  if args.context == 'c2v':
    model = Context2Vec(args.deep, args.gpu, max(data_loader.word2index.values()) + 1, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context == 'sc2v':
    model = AspectSentiContext2Vec(args.deep, args.gpu, max(data_loader.word2index.values()) + 1, max(data_loader.aspect2index.values()) + 1, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context == 'c2vs':
    model = Context2VecAspectSenti(args.deep, args.gpu, max(data_loader.word2index.values()) + 1, max(data_loader.aspect2index.values()) + 1, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context == 'rsc2v':
    model = RandomSentiContext2Vec(args.deep, args.gpu, max(data_loader.word2index.values()) + 1, max(data_loader.aspect2index.values()) + 1, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context == 'sc2vs':
    model = AspectSentiContext2VecSeq(args.deep, args.gpu, max(data_loader.word2index.values()) + 1, max(data_loader.aspect2index.values()) + 1, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context == 'sec2v':
    model = AspectSentiConcatEmbeddingContext2Vec(args.deep, args.gpu, max(data_loader.word2index.values()) + 1, max(data_loader.aspect2index.values()) + 1, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context == 'sec2va':
    model = AspectSentiConcatEmbeddingContext2VecAspectAttention(args.deep, args.gpu, max(data_loader.word2index.values()) + 1, max(data_loader.aspect2index.values()) + 1, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  return model

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('--indir', '-i', default='data/text_completion', help='Input directory')
  parser.add_argument('--trimfreq', '-tf', default=0, type=int, help='minimum frequency for word in training')
  parser.add_argument('--ns_power', '-p', default=0.75, type=float, help='Negative sampling power')
  parser.add_argument('--dropout', '-do', default=0.0, type=float, help='NN dropout')
  parser.add_argument('--vocab_file', '-v', default='vocab.dic', help='Vocabulary output filename')
  parser.add_argument('--aspect_file', '-as', default='aspects.dic', help='Aspect vocabulary output filename')
  parser.add_argument('--opinion_file', '-op', default='opinions.dic', help='Opinion vocabulary output filename')
  parser.add_argument('--aspect_opinions_file', '-ao', default='aspect_opinion.json', help='Aspect-opinion output filename')
  parser.add_argument('--model_prefix', '-m', default='model', help='Model output prefix filename')
  parser.add_argument('--gpu', '-g', type=int, default=-1, help='GPU ID (negative value indicates CPU)')
  parser.add_argument('--unit', '-u', type=int, default=300, help='Number of units')
  parser.add_argument('--batchsize', '-b', type=int, default=100, help='Number of examples in each mini-batch')
  parser.add_argument('--epoch', '-e', type=int, default=10, help='Number of sweeps over the dataset to train')
  parser.add_argument('--out', '-o', default='result', help='Directory to output the result')
  parser.add_argument('--resume', '-r', default='', help='Resume the training from snapshot')
  parser.add_argument('--debug', action='store_true', help='Use tiny datasets for quick run')
  parser.add_argument('--context', '-c', default='sc2v', choices=['c2v', 'sc2v', 'c2vs', 'rsc2v', 'sc2vs', 'sec2v', 'sec2va'])
  parser.add_argument('--deep', '-deep', default=True, help='Use deep NN architecture')
  parser.add_argument('--random_seed', '-rs', type=int, default=1034, help='Random seed value')
  args = parser.parse_args()
  print('GPU:', args.gpu)
  print('# unit:', args.unit)
  print('# Minibatch-size:', args.batchsize)
  print('# epoch:', args.epoch)
  print('Seed value:', args.random_seed)
  print('Deep:', args.deep)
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
  data_loader = DataLoader(args.indir, args.trimfreq, args.gpu)
  dump_vocab(os.path.join(args.out, args.vocab_file), data_loader.word2index)
  dump_vocab(os.path.join(args.out, args.aspect_file), data_loader.aspect2index)
  dump_vocab(os.path.join(args.out, args.opinion_file), data_loader.opinion2index)
  dump_json(data_loader.get_aspect_opinions(), os.path.join(args.out, args.aspect_opinions_file))

  train_iter, test_iter = get_dataset_iterator(args, data_loader)

  model = get_context_model(args, data_loader)

  optimizer = O.Adam()
  optimizer.setup(model)
  if args.gpu >= 0:
    model.to_gpu(args.gpu)

  convert = convert_c2v if args.context in ['c2v', 'rsc2v'] else convert_sc2v

  updater = training.updaters.StandardUpdater(train_iter, optimizer, converter=convert, device=args.gpu)
  trainer = training.Trainer(updater, (args.epoch, 'epoch'), out=args.out)
  trainer.extend(extensions.Evaluator(test_iter, model, converter=convert, device=args.gpu))
  trainer.extend(extensions.LogReport())
  trainer.extend(extensions.PrintReport(['epoch', 'main/loss', 'validation/main/loss', 'elapsed_time']))
  trainer.extend(extensions.ProgressBar())
  trainer.extend(extensions.snapshot_object(model, args.model_prefix + '_epoch_{.updater.epoch}'))
  trainer.run()

  export_params(args)

if __name__ == '__main__':
  main()
