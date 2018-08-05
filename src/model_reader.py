import os
import numpy as np
import chainer
from chainer.backends import cuda
import chainer.serializers as S
import chainer.links as L
from nn import *
from util import load_dict, load_json
from defs import NEGATIVE_SAMPLING_NUM, IN_TO_OUT_UNITS_RATIO

class ModelReader():
  def __init__(self, config_file, gpu=-1):
    self.gpu = gpu
    self.xp = cuda.cupy if gpu >= 0 else np
    self.params = self.read_config_file(config_file)
    self.w, self.word2index, self.index2word, self.aspect2index, self.opinion2index, self.aspect_opinions, self.model = self.read_model(self.params)

  def read_config_file(self, filename):
    params = {}
    config_path = filename[:filename.rfind('/') + 1]
    params['config_path'] = config_path
    with open(filename, 'r') as f:
      for line in f:
        if not line.startswith('#'):
          [param, value] = line.strip().split()
          params[param] = value
    return params

  def read_model(self, params):
    model_type = params['model_type'] if 'model_type' in params.keys() else 'c2v'
    return self.read_context2vec_model(params)

  def read_context2vec_model(self, params):
    vocab_file = os.path.join(params['config_path'], params['vocab_filename'])
    aspect_file = os.path.join(params['config_path'], params['aspect_filename'])
    opinion_file = os.path.join(params['config_path'], params['opinion_filename'])
    aspect_opinions_file = os.path.join(params['config_path'], params['aspect_opinions_filename'])
    model_file = os.path.join(params['config_path'], params['model_filename'])

    context_word_units = int(params['unit'])
    lstm_hidden_units = IN_TO_OUT_UNITS_RATIO * context_word_units
    target_word_units = IN_TO_OUT_UNITS_RATIO * context_word_units

    word2index = load_dict(vocab_file)
    aspect2index = load_dict(aspect_file)
    opinion2index = load_dict(opinion_file)
    aspect_opinions = load_json(aspect_opinions_file)
    index2word = {v:k for k,v in word2index.items()}

    n_vocab = max(word2index.values()) + 1
    n_aspect = max(aspect2index.values()) + 1

    cs = [1 for _ in range(len(word2index))] # dummy word counts - not used for eval
    loss_func = L.NegativeSampling(target_word_units, cs, NEGATIVE_SAMPLING_NUM) # dummy loss func - not used for eval

    if params['model_type'] == 'c2v':
      model = Context2Vec(self.gpu, n_vocab, context_word_units, lstm_hidden_units, target_word_units, loss_func, False)
    elif params['model_type'] == 'c2v1':
      model = Context2VecSingleEmbedding(self.gpu, n_vocab, context_word_units, lstm_hidden_units, target_word_units, loss_func, False)
    elif params['model_type'] == 'sc2v1':
      model = AspectSentiContext2VecSingleEmbedding(self.gpu, n_vocab, context_word_units, lstm_hidden_units, target_word_units, loss_func, False)
    elif params['model_type'] in ['sc2v', 'osc2v']:
      model = AspectSentiContext2Vec(self.gpu, n_vocab, n_aspect, context_word_units, lstm_hidden_units, target_word_units, loss_func, False)
    elif params['model_type'] == 'c2vs':
      model = Context2VecAspectSenti(self.gpu, n_vocab, n_aspect, context_word_units, lstm_hidden_units, target_word_units, loss_func, False)
    elif params['model_type'] == 'c2v1s':
      model = Context2VecSingleEmbeddingAspectSenti(self.gpu, n_vocab, context_word_units, lstm_hidden_units, target_word_units, loss_func, False)
    elif params['model_type'] == 'rsc2v':
      model = RandomSentiContext2Vec(self.gpu, n_vocab, n_aspect, context_word_units, lstm_hidden_units, target_word_units, loss_func, False)
    elif params['model_type'] == 'rsc2v1':
      model = RandomAspectSentiContext2VecSingleEmbedding(self.gpu, n_vocab, context_word_units, lstm_hidden_units, target_word_units, loss_func, False)
    elif params['model_type'] == 'sc2vs':
      model = AspectSentiContext2VecSeq(self.gpu, n_vocab, n_aspect, context_word_units, lstm_hidden_units, target_word_units, loss_func, False)
    elif params['model_type'] == 'sec2v':
      model = AspectSentiConcatEmbeddingContext2Vec(self.gpu, n_vocab, n_aspect, context_word_units, lstm_hidden_units, target_word_units, loss_func, False)
    elif params['model_type'] == 'sec2v1':
      model = AspectSentiConcatEmbeddingContext2VecSingleEmbedding(self.gpu, n_vocab, context_word_units, lstm_hidden_units, target_word_units, loss_func, False)
    elif params['model_type'] == 'sec2va':
      model = AspectSentiConcatEmbeddingContext2VecAspectAttention(self.gpu, n_vocab, n_aspect, context_word_units, lstm_hidden_units, target_word_units, loss_func, False)
    S.load_npz(model_file, model)
    w = model.loss_func.W.data
    return w, word2index, index2word, aspect2index, opinion2index, aspect_opinions, model