import numpy as np
import collections
from util import readline_gzip, parse_line, to_dict, to_one_hot

class DataLoader():
  def __init__(self, path, context_model=None):
    self.path = path
    self.context_model = context_model
    self.data, self.opinions, self.aspects = self._parse(path)
    self.opinion2count = collections.Counter(self.opinions)
    self.opinions_dic = to_dict(self.opinion2count.keys())
    self.aspects_dic = to_dict(self.aspects)

  def _parse(self, path):
    print('Parsing data from %s' % path)
    data = []
    opinions = []
    aspects = []
    for line in readline_gzip(path):
      parsed = parse_line(line)
      data.append(parsed)
      (sentence, opinion_pos, opinion, aspect_pos, aspect, score) = parsed
      opinions.append(opinion)
      aspects.append(aspect)
    print('Done parsing data from path %s' % path)
    return data, opinions, aspects

  def to_multiclass_classification_input(self):
    print('Converting data representation for multiclass classification with 1-hot encoding setting')
    results = []
    dic_size = len(self.aspects_dic)
    for (sentence, opinion_pos, opinion, aspect_pos, aspect, score) in self.data:
      temp_ = np.concatenate((
        to_one_hot(self.aspects_dic[aspect], dic_size),
        np.array([score], dtype=np.float32)
        ))
      if self.context_model is not None:
        context_v = self.context_model.model.context2vec(sentence, opinion_pos)
        temp_ = np.concatenate((temp_, context_v)).astype(np.float32)
      results.append((temp_, self.opinions_dic[opinion]))
    print('Done converting data representation for multiclass classificationwith with 1-hot encoding setting')
    return results

  def to_multiclass_classification_input_embedding(self):
    print('Converting data representation for multiclass classification with word embedding setting')
    results = []
    context2vec = self.context_model.model.context2vec
    w = self.context_model.model.loss_func.W.data
    word2index = self.context_model.model.word2index
    if self.context_model is None:
      raise Exception('Pre-trained context model is not specified!')
    for (sentence, opinion_pos, opinion, aspect_pos, aspect, score) in self.data:
      context_v = context2vec(sentence, opinion_pos)
      aspect_v = w[word2index[aspect]]
      temp_ = np.concatenate((context_v, aspect_v, [score])).astype(np.float32)
      results.append((temp_, self.opinions_dic[opinion]))
    print('Done converting data representation for multiclass classification with word embedding setting')
    return results

  def to_language_model_input(self):
    print('Converting data representation for language modeling')
    if self.context_model is None:
      raise Exception('Pre-trained context model is not specified!')
    results = []
    context2vec = self.context_model.model.context2vec
    w = self.context_model.model.loss_func.W.data
    word2index = self.context_model.model.word2index
    for (sentence, opinion_pos, opinion, aspect_pos, aspect, score) in self.data:
      context_v = context2vec(sentence, opinion_pos)
      aspect_v = w[word2index[aspect]]
      temp_ = np.concatenate((context_v, aspect_v, [score]))
      results.append((temp_, w[word2index[opinion]]))
    print('Done converting data representation for language modeling')
    return results