import chainer
from chainer import functions as F
from chainer import links as L
import chainer.initializers as I
from chainer import reporter, Variable
import math
from defs import Toks

class Context2Vec(chainer.Chain):
  """
  Context2Vec model
  """

  def __init__(self, gpu, n_vocab, n_units, hidden_units, out_units, loss_func, train=True, drop_ratio=0.0):
    super(Context2Vec, self).__init__()
    with self.init_scope():
      self.l2r_embed = L.EmbedID(n_vocab, n_units)
      self.r2l_embed = L.EmbedID(n_vocab, n_units)
      self.loss_func = loss_func
      self.l2r_1 = L.LSTM(n_units, hidden_units)
      self.r2l_1 = L.LSTM(n_units, hidden_units)
      self.l3 = L.Linear(2 * hidden_units, 2 * hidden_units)
      self.l4 = L.Linear(2 * hidden_units, out_units)

    if gpu >= 0:
      self.to_gpu()
    self.l2r_embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.l2r_embed.W.data.shape[0]), self.l2r_embed.W.data.shape).astype(self.xp.float32)
    self.r2l_embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.r2l_embed.W.data.shape[0]), self.r2l_embed.W.data.shape).astype(self.xp.float32)
    self.train = train
    self.drop_ratio = drop_ratio

  def __call__(self, sent):
    self.reset_state()
    loss = self._calculate_loss(sent)
    reporter.report({'loss': loss}, self)
    return loss

  def reset_state(self):
    self.l2r_1.reset_state()
    self.r2l_1.reset_state()

  def _contexts_rep(self, sent_arr):
    batch_size = len(sent_arr)

    bos = self.xp.full((batch_size, 1), Toks.BOS, dtype=self.xp.int32)
    eos = self.xp.full((batch_size, 1), Toks.EOS, dtype=self.xp.int32)

    l2r_sent = self.xp.hstack((bos, sent_arr))          # <bos> a b c
    r2l_sent = self.xp.hstack((eos, sent_arr[:, ::-1])) # <eos> c b a

    l2r_sent_h = []
    for i in range(l2r_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(l2r_sent[:, i])
      e = self.l2r_embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      h = self.l2r_1(e)
      l2r_sent_h.append(h)

    r2l_sent_h = []
    for i in range(r2l_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(r2l_sent[:, i])
      e = self.r2l_embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      h = self.r2l_1(e)
      r2l_sent_h.append(h)

    r2l_sent_h.reverse()

    sent_y = []
    for l2r_h, r2l_h in zip(l2r_sent_h, r2l_sent_h):
      bi_h = F.concat((l2r_h, r2l_h))
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          h1 = F.relu(self.l3(F.dropout(bi_h, ratio=self.drop_ratio)))
          y = self.l4(F.dropout(h1, ratio=self.drop_ratio))
      else:
        h1 = F.relu(self.l3(bi_h))
        y = self.l4(h1)
      sent_y.append(y)
    return sent_y

  def _calculate_loss(self, sent):
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    sent_y = self._contexts_rep(sent_arr)
    sent_x = []
    for i in range(sent_arr.shape[1]):
      x = Variable(sent_arr[:, i])
      sent_x.append(x)

    accum_loss = None
    for y,x in zip(sent_y, sent_x):
      loss = self.loss_func(y, x)
      accum_loss = accum_loss + loss if accum_loss is not None else loss

    return accum_loss

  def get_context_vector(self, x):
    sent, position = x
    self.reset_state()
    sent = [sent] # used for eval - no minibatching here for now
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    sent_y = self._contexts_rep(sent_arr)
    return sent_y[position].data[0]

class Context2VecSingleEmbedding(chainer.Chain):
  """
  Context2Vec with single embedding model
  """

  def __init__(self, gpu, n_vocab, n_units, hidden_units, out_units, loss_func, train=True, drop_ratio=0.0):
    super(Context2VecSingleEmbedding, self).__init__()
    with self.init_scope():
      self.embed = L.EmbedID(n_vocab, n_units)
      self.loss_func = loss_func
      self.l2r_1 = L.LSTM(n_units, hidden_units)
      self.r2l_1 = L.LSTM(n_units, hidden_units)
      self.l3 = L.Linear(2 * hidden_units, 2 * hidden_units)
      self.l4 = L.Linear(2 * hidden_units, out_units)

    if gpu >= 0:
      self.to_gpu()
    self.embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.embed.W.data.shape[0]), self.embed.W.data.shape).astype(self.xp.float32)
    self.train = train
    self.drop_ratio = drop_ratio

  def __call__(self, sent):
    self.reset_state()
    loss = self._calculate_loss(sent)
    reporter.report({'loss': loss}, self)
    return loss

  def reset_state(self):
    self.l2r_1.reset_state()
    self.r2l_1.reset_state()

  def _contexts_rep(self, sent_arr):
    batch_size = len(sent_arr)

    bos = self.xp.full((batch_size, 1), Toks.BOS, dtype=self.xp.int32)
    eos = self.xp.full((batch_size, 1), Toks.EOS, dtype=self.xp.int32)

    l2r_sent = self.xp.hstack((bos, sent_arr))          # <bos> a b c
    r2l_sent = self.xp.hstack((eos, sent_arr[:, ::-1])) # <eos> c b a

    l2r_sent_h = []
    for i in range(l2r_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(l2r_sent[:, i])
      e = self.embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      h = self.l2r_1(e)
      l2r_sent_h.append(h)

    r2l_sent_h = []
    for i in range(r2l_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(r2l_sent[:, i])
      e = self.embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      h = self.r2l_1(e)
      r2l_sent_h.append(h)

    r2l_sent_h.reverse()

    sent_y = []
    for l2r_h, r2l_h in zip(l2r_sent_h, r2l_sent_h):
      bi_h = F.concat((l2r_h, r2l_h))
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          h1 = F.relu(self.l3(F.dropout(bi_h, ratio=self.drop_ratio)))
          y = self.l4(F.dropout(h1, ratio=self.drop_ratio))
      else:
        h1 = F.relu(self.l3(bi_h))
        y = self.l4(h1)
      sent_y.append(y)
    return sent_y

  def _calculate_loss(self, sent):
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    sent_y = self._contexts_rep(sent_arr)
    sent_x = []
    for i in range(sent_arr.shape[1]):
      x = Variable(sent_arr[:, i])
      sent_x.append(x)

    accum_loss = None
    for y,x in zip(sent_y, sent_x):
      loss = self.loss_func(y, x)
      accum_loss = accum_loss + loss if accum_loss is not None else loss

    return accum_loss

  def get_context_vector(self, x):
    sent, position = x
    self.reset_state()
    sent = [sent] # used for eval - no minibatching here for now
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    sent_y = self._contexts_rep(sent_arr)
    return sent_y[position].data[0]

class AspectSentiContext2VecSingleEmbedding(chainer.Chain):
  """
  """

  def __init__(self, gpu, n_vocab, n_units, hidden_units, out_units, loss_func, train=True, drop_ratio=0.0):
    super(AspectSentiContext2VecSingleEmbedding, self).__init__()
    with self.init_scope():
      self.embed = L.EmbedID(n_vocab, n_units)
      self.loss_func = loss_func
      self.l1 = L.Linear(n_units + 1, n_units)
      self.l2r_1 = L.LSTM(n_units, hidden_units)
      self.r2l_1 = L.LSTM(n_units, hidden_units)
      self.l3 = L.Linear(2 * hidden_units, 2 * hidden_units)
      self.l4 = L.Linear(2 * hidden_units, out_units)

    if gpu >= 0:
      self.to_gpu()
    self.embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.embed.W.data.shape[0]), self.embed.W.data.shape).astype(self.xp.float32)
    self.train = train
    self.drop_ratio = drop_ratio

  def __call__(self, sent, aspect, score):
    self.reset_state()
    loss = self._calculate_loss(sent, aspect, score)
    reporter.report({'loss': loss}, self)
    return loss

  def reset_state(self):
    self.l2r_1.reset_state()
    self.r2l_1.reset_state()

  def _contexts_rep(self, sent_arr, aspect_arr, score_arr):
    batch_size = len(sent_arr)
    print(sent_arr.shape, aspect_arr.shape, score_arr.shape)
    bos = self.xp.full((batch_size, 1), Toks.BOS, dtype=self.xp.int32)
    eos = self.xp.full((batch_size, 1), Toks.EOS, dtype=self.xp.int32)

    l2r_sent = self.xp.hstack((bos, sent_arr))          # <bos> a b c
    r2l_sent = self.xp.hstack((eos, sent_arr[:, ::-1])) # <eos> c b a

    aspect_c = Variable(aspect_arr)
    aspect_e = self.embed(aspect_c)
    score_v = Variable(score_arr)
    aspect_senti_v = F.concat((aspect_e, score_v))
    if self.drop_ratio > 0:
      with chainer.using_config('train', self.train):
        aspect_senti_h = F.tanh(self.l1(F.dropout(aspect_senti_v, ratio=self.drop_ratio)))
    else:
      aspect_senti_h = F.tanh(self.l1(aspect_senti_v))

    self.l2r_1(aspect_senti_h)
    self.r2l_1(aspect_senti_h)

    l2r_sent_h = []
    for i in range(l2r_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(l2r_sent[:, i])
      e = self.embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      h = self.l2r_1(e)
      l2r_sent_h.append(h)

    r2l_sent_h = []
    for i in range(r2l_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(r2l_sent[:, i])
      e = self.embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      h = self.r2l_1(e)
      r2l_sent_h.append(h)

    r2l_sent_h.reverse()

    sent_y = []
    for l2r_h, r2l_h in zip(l2r_sent_h, r2l_sent_h):
      bi_h = F.concat((l2r_h, r2l_h))
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          h1 = F.relu(self.l3(F.dropout(bi_h, ratio=self.drop_ratio)))
          y = self.l4(F.dropout(h1, ratio=self.drop_ratio))
      else:
        h1 = F.relu(self.l3(bi_h))
        y = self.l4(h1)
      sent_y.append(y)
    return sent_y

  def _calculate_loss(self, sent, aspect, score):
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    aspect_arr = self.xp.asarray(aspect, dtype=self.xp.int32)
    score_arr = self.xp.asarray(score, dtype=self.xp.float32)
    sent_y = self._contexts_rep(sent_arr, aspect_arr, score_arr)
    sent_x = []
    for i in range(sent_arr.shape[1]):
      x = Variable(sent_arr[:, i])
      sent_x.append(x)

    accum_loss = None
    for y,x in zip(sent_y, sent_x):
      loss = self.loss_func(y, x)
      accum_loss = accum_loss + loss if accum_loss is not None else loss

    return accum_loss

  def get_context_vector(self, x):
    sent, position, aspect, score = x
    self.reset_state()
    sent_arr = self.xp.asarray([sent], dtype=self.xp.int32)
    aspect_arr = self.xp.asarray([aspect], dtype=self.xp.int32)
    score_arr = self.xp.asarray([score], dtype=self.xp.float32)
    sent_y = self._contexts_rep(sent_arr, aspect_arr, score_arr)
    return sent_y[position].data[0]

class AspectSentiContext2Vec(chainer.Chain):
  """
  Sentiment context model
  """

  def __init__(self, gpu, n_vocab, n_aspect, n_units, hidden_units, out_units, loss_func, train=True, drop_ratio=0.0):
    super(AspectSentiContext2Vec, self).__init__()
    with self.init_scope():
      self.l2r_embed = L.EmbedID(n_vocab, n_units)
      self.r2l_embed = L.EmbedID(n_vocab, n_units)
      self.l1 = L.Linear(n_aspect, n_units)
      self.loss_func = loss_func
      self.l2r_1 = L.LSTM(n_units, hidden_units)
      self.r2l_1 = L.LSTM(n_units, hidden_units)
      self.l3 = L.Linear(2 * hidden_units, 2 * hidden_units)
      self.l4 = L.Linear(2 * hidden_units, out_units)

    if gpu >= 0:
      self.to_gpu()
    self.l2r_embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.l2r_embed.W.data.shape[0]), self.l2r_embed.W.data.shape).astype(self.xp.float32)
    self.r2l_embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.r2l_embed.W.data.shape[0]), self.r2l_embed.W.data.shape).astype(self.xp.float32)
    self.train = train
    self.drop_ratio = drop_ratio

  def __call__(self, sent, aspect_senti):
    self.reset_state()
    loss = self._calculate_loss(sent, aspect_senti)
    reporter.report({'loss': loss}, self)
    return loss

  def reset_state(self):
    self.l2r_1.reset_state()
    self.r2l_1.reset_state()

  def _contexts_rep(self, sent_arr, aspect_senti_arr):
    batch_size = len(sent_arr)

    bos = self.xp.full((batch_size, 1), Toks.BOS, dtype=self.xp.int32)
    eos = self.xp.full((batch_size, 1), Toks.EOS, dtype=self.xp.int32)

    l2r_sent = self.xp.hstack((bos, sent_arr))          # <bos> a b c
    r2l_sent = self.xp.hstack((eos, sent_arr[:, ::-1])) # <eos> c b a

    aspect_senti_v = Variable(aspect_senti_arr)
    if self.drop_ratio > 0:
      with chainer.using_config('train', self.train):
        aspect_senti_h = F.tanh(self.l1(F.dropout(aspect_senti_v, ratio=self.drop_ratio)))
    else:
      aspect_senti_h = F.tanh(self.l1(aspect_senti_v))

    self.l2r_1(aspect_senti_h)
    self.r2l_1(aspect_senti_h)

    l2r_sent_h = []
    for i in range(l2r_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(l2r_sent[:, i])
      e = self.l2r_embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      h = self.l2r_1(e)
      l2r_sent_h.append(h)

    r2l_sent_h = []
    for i in range(r2l_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(r2l_sent[:, i])
      e = self.r2l_embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      h = self.r2l_1(e)
      r2l_sent_h.append(h)

    r2l_sent_h.reverse()

    sent_y = []
    for l2r_h, r2l_h in zip(l2r_sent_h, r2l_sent_h):
      bi_h = F.concat((l2r_h, r2l_h))
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          h1 = F.relu(self.l3(F.dropout(bi_h, ratio=self.drop_ratio)))
          y = self.l4(F.dropout(h1, ratio=self.drop_ratio))
      else:
        h1 = F.relu(self.l3(bi_h))
        y = self.l4(h1)
      sent_y.append(y)
    return sent_y

  def _calculate_loss(self, sent, aspect_senti):
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    aspect_senti_arr = self.xp.asarray(aspect_senti, dtype=self.xp.float32)
    sent_y = self._contexts_rep(sent_arr, aspect_senti_arr)
    sent_x = []
    for i in range(sent_arr.shape[1]):
      x = Variable(sent_arr[:, i])
      sent_x.append(x)

    accum_loss = None
    for y,x in zip(sent_y, sent_x):
      loss = self.loss_func(y, x)
      accum_loss = accum_loss + loss if accum_loss is not None else loss

    return accum_loss

  def get_context_vector(self, x):
    sent, position, aspect_senti = x
    self.reset_state()
    sent = [sent] # used for eval - no minibatching here for now
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    aspect_senti = [aspect_senti]
    aspect_senti_arr = self.xp.asarray(aspect_senti, dtype=self.xp.float32)
    sent_y = self._contexts_rep(sent_arr, aspect_senti_arr)
    return sent_y[position].data[0]

class Context2VecAspectSenti(chainer.Chain):
  """
  Sentiment context model
  """

  def __init__(self, gpu, n_vocab, n_aspect, n_units, hidden_units, out_units, loss_func, train=True, drop_ratio=0.0):
    super(Context2VecAspectSenti, self).__init__()
    with self.init_scope():
      self.l2r_embed = L.EmbedID(n_vocab, n_units)
      self.r2l_embed = L.EmbedID(n_vocab, n_units)
      self.loss_func = loss_func
      self.l2r_1 = L.LSTM(n_units, hidden_units)
      self.r2l_1 = L.LSTM(n_units, hidden_units)
      self.l3 = L.Linear(2 * hidden_units + n_aspect, 2 * hidden_units)
      self.l4 = L.Linear(2 * hidden_units, out_units)

    if gpu >= 0:
      self.to_gpu()
    self.l2r_embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.l2r_embed.W.data.shape[0]), self.l2r_embed.W.data.shape).astype(self.xp.float32)
    self.r2l_embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.r2l_embed.W.data.shape[0]), self.r2l_embed.W.data.shape).astype(self.xp.float32)
    self.train = train
    self.drop_ratio = drop_ratio

  def __call__(self, sent, aspect_senti):
    self.reset_state()
    loss = self._calculate_loss(sent, aspect_senti)
    reporter.report({'loss': loss}, self)
    return loss

  def reset_state(self):
    self.l2r_1.reset_state()
    self.r2l_1.reset_state()

  def _contexts_rep(self, sent_arr, aspect_senti_arr):
    batch_size = len(sent_arr)

    bos = self.xp.full((batch_size, 1), Toks.BOS, dtype=self.xp.int32)
    eos = self.xp.full((batch_size, 1), Toks.EOS, dtype=self.xp.int32)

    l2r_sent = self.xp.hstack((bos, sent_arr))          # <bos> a b c
    r2l_sent = self.xp.hstack((eos, sent_arr[:, ::-1])) # <eos> c b a


    l2r_sent_h = []
    for i in range(l2r_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(l2r_sent[:, i])
      e = self.l2r_embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      h = self.l2r_1(e)
      l2r_sent_h.append(h)

    r2l_sent_h = []
    for i in range(r2l_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(r2l_sent[:, i])
      e = self.r2l_embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      h = self.r2l_1(e)
      r2l_sent_h.append(h)

    r2l_sent_h.reverse()

    aspect_senti_v = Variable(aspect_senti_arr)

    sent_y = []
    for l2r_h, r2l_h in zip(l2r_sent_h, r2l_sent_h):
      bi_h = F.concat((aspect_senti_v, l2r_h, r2l_h))
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          h1 = F.relu(self.l3(F.dropout(bi_h, ratio=self.drop_ratio)))
          y = self.l4(F.dropout(h1, ratio=self.drop_ratio))
      else:
        h1 = F.relu(self.l3(bi_h))
        y = self.l4(h1)
      sent_y.append(y)
    return sent_y

  def _calculate_loss(self, sent, aspect_senti):
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    aspect_senti_arr = self.xp.asarray(aspect_senti, dtype=self.xp.float32)
    sent_y = self._contexts_rep(sent_arr, aspect_senti_arr)
    sent_x = []
    for i in range(sent_arr.shape[1]):
      x = Variable(sent_arr[:, i])
      sent_x.append(x)

    accum_loss = None
    for y,x in zip(sent_y, sent_x):
      loss = self.loss_func(y, x)
      accum_loss = accum_loss + loss if accum_loss is not None else loss

    return accum_loss

  def get_context_vector(self, x):
    sent, position, aspect_senti = x
    self.reset_state()
    sent = [sent] # used for eval - no minibatching here for now
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    aspect_senti = [aspect_senti]
    aspect_senti_arr = self.xp.asarray(aspect_senti, dtype=self.xp.float32)
    sent_y = self._contexts_rep(sent_arr, aspect_senti_arr)
    return sent_y[position].data[0]

class Context2VecSingleEmbeddingAspectSenti(chainer.Chain):
  """
  """

  def __init__(self, gpu, n_vocab, n_units, hidden_units, out_units, loss_func, train=True, drop_ratio=0.0):
    super(Context2VecSingleEmbeddingAspectSenti, self).__init__()
    with self.init_scope():
      self.embed = L.EmbedID(n_vocab, n_units)
      self.loss_func = loss_func
      self.l2r_1 = L.LSTM(n_units, hidden_units)
      self.r2l_1 = L.LSTM(n_units, hidden_units)
      self.l3 = L.Linear(2 * hidden_units + n_units + 1, 2 * hidden_units)
      self.l4 = L.Linear(2 * hidden_units, out_units)

    if gpu >= 0:
      self.to_gpu()
    self.embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.embed.W.data.shape[0]), self.embed.W.data.shape).astype(self.xp.float32)
    self.train = train
    self.drop_ratio = drop_ratio

  def __call__(self, sent, aspect, score):
    self.reset_state()
    loss = self._calculate_loss(sent, aspect, score)
    reporter.report({'loss': loss}, self)
    return loss

  def reset_state(self):
    self.l2r_1.reset_state()
    self.r2l_1.reset_state()

  def _contexts_rep(self, sent_arr, aspect_arr, score_arr):
    batch_size = len(sent_arr)

    bos = self.xp.full((batch_size, 1), Toks.BOS, dtype=self.xp.int32)
    eos = self.xp.full((batch_size, 1), Toks.EOS, dtype=self.xp.int32)

    l2r_sent = self.xp.hstack((bos, sent_arr))          # <bos> a b c
    r2l_sent = self.xp.hstack((eos, sent_arr[:, ::-1])) # <eos> c b a

    aspect_c = Variable(aspect_arr)
    aspect_e = self.embed(aspect_c)
    score_v = Variable(score_arr)
    aspect_senti_v = F.concat((aspect_e, score_v))

    l2r_sent_h = []
    for i in range(l2r_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(l2r_sent[:, i])
      e = self.embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      h = self.l2r_1(e)
      l2r_sent_h.append(h)

    r2l_sent_h = []
    for i in range(r2l_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(r2l_sent[:, i])
      e = self.embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      h = self.r2l_1(e)
      r2l_sent_h.append(h)

    r2l_sent_h.reverse()

    sent_y = []
    for l2r_h, r2l_h in zip(l2r_sent_h, r2l_sent_h):
      bi_h = F.concat((l2r_h, r2l_h, aspect_senti_v))
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          h1 = F.relu(self.l3(F.dropout(bi_h, ratio=self.drop_ratio)))
          y = self.l4(F.dropout(h1, ratio=self.drop_ratio))
      else:
        h1 = F.relu(self.l3(bi_h))
        y = self.l4(h1)
      sent_y.append(y)
    return sent_y

  def _calculate_loss(self, sent, aspect, score):
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    aspect_arr = self.xp.asarray(aspect, dtype=self.xp.int32)
    score_arr = self.xp.asarray(score, dtype=self.xp.float32)
    sent_y = self._contexts_rep(sent_arr, aspect_arr, score_arr)
    sent_x = []
    for i in range(sent_arr.shape[1]):
      x = Variable(sent_arr[:, i])
      sent_x.append(x)

    accum_loss = None
    for y,x in zip(sent_y, sent_x):
      loss = self.loss_func(y, x)
      accum_loss = accum_loss + loss if accum_loss is not None else loss

    return accum_loss

  def get_context_vector(self, x):
    sent, position, aspect, score = x
    self.reset_state()
    sent_arr = self.xp.asarray([sent], dtype=self.xp.int32)
    aspect_arr = self.xp.asarray([aspect], dtype=self.xp.int32)
    score_arr = self.xp.asarray([score], dtype=self.xp.float32)
    sent_y = self._contexts_rep(sent_arr, aspect_arr, score_arr)
    return sent_y[position].data[0]

class RandomSentiContext2Vec(chainer.Chain):
  """
  Random sentiment context model
  """

  def __init__(self, gpu, n_vocab, n_aspect, n_units, hidden_units, out_units, loss_func, train=True, drop_ratio=0.0):
    super(RandomSentiContext2Vec, self).__init__()
    with self.init_scope():
      self.l2r_embed = L.EmbedID(n_vocab, n_units)
      self.r2l_embed = L.EmbedID(n_vocab, n_units)
      self.l1 = L.Linear(n_aspect, n_units)
      self.loss_func = loss_func
      self.l2r_1 = L.LSTM(n_units, hidden_units)
      self.r2l_1 = L.LSTM(n_units, hidden_units)
      self.l3 = L.Linear(2 * hidden_units, 2 * hidden_units)
      self.l4 = L.Linear(2 * hidden_units, out_units)

    if gpu >= 0:
      self.to_gpu()
    self.l2r_embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.l2r_embed.W.data.shape[0]), self.l2r_embed.W.data.shape).astype(self.xp.float32)
    self.r2l_embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.r2l_embed.W.data.shape[0]), self.r2l_embed.W.data.shape).astype(self.xp.float32)
    self.train = train
    self.n_aspect = n_aspect
    self.drop_ratio = drop_ratio

  def __call__(self, sent):
    self.reset_state()
    loss = self._calculate_loss(sent)
    reporter.report({'loss': loss}, self)
    return loss

  def reset_state(self):
    self.l2r_1.reset_state()
    self.r2l_1.reset_state()

  def get_rand_senti_arr(self, batchsize):
    one_hot = self.xp.eye(self.n_aspect)[self.xp.random.choice(self.n_aspect, batchsize)].astype(self.xp.float32)
    rand = self.xp.random.random((batchsize, self.n_aspect)).astype(self.xp.float32)
    return one_hot * (rand * 4 + 1) # score range from 1 to 5

  def _contexts_rep(self, sent_arr):
    batch_size = len(sent_arr)
    rand_senti_arr = self.get_rand_senti_arr(batch_size)
    bos = self.xp.full((batch_size, 1), Toks.BOS, dtype=self.xp.int32)
    eos = self.xp.full((batch_size, 1), Toks.EOS, dtype=self.xp.int32)

    l2r_sent = self.xp.hstack((bos, sent_arr))          # <bos> a b c
    r2l_sent = self.xp.hstack((eos, sent_arr[:, ::-1])) # <eos> c b a

    rand_senti_v = Variable(rand_senti_arr)
    if self.drop_ratio > 0:
      with chainer.using_config('train', self.train):
        rand_senti_h = F.tanh(self.l1(F.dropout(rand_senti_v, ratio=self.drop_ratio)))
    else:
      rand_senti_h = F.tanh(self.l1(rand_senti_v))

    self.l2r_1(rand_senti_h)
    self.r2l_1(rand_senti_h)

    l2r_sent_h = []
    for i in range(l2r_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(l2r_sent[:, i])
      e = self.l2r_embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      h = self.l2r_1(e)
      l2r_sent_h.append(h)

    r2l_sent_h = []
    for i in range(r2l_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(r2l_sent[:, i])
      e = self.r2l_embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      h = self.r2l_1(e)
      r2l_sent_h.append(h)

    r2l_sent_h.reverse()

    sent_y = []
    for l2r_h, r2l_h in zip(l2r_sent_h, r2l_sent_h):
      bi_h = F.concat((l2r_h, r2l_h))

      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          h1 = F.relu(self.l3(F.dropout(bi_h, ratio=self.drop_ratio)))
          y = self.l4(F.dropout(h1, ratio=self.drop_ratio))
      else:
        h1 = F.relu(self.l3(bi_h))
        y = self.l4(h1)
      sent_y.append(y)
    return sent_y

  def _calculate_loss(self, sent):
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    sent_y = self._contexts_rep(sent_arr)
    sent_x = []
    for i in range(sent_arr.shape[1]):
      x = Variable(sent_arr[:, i])
      sent_x.append(x)

    accum_loss = None
    for y,x in zip(sent_y, sent_x):
      loss = self.loss_func(y, x)
      accum_loss = accum_loss + loss if accum_loss is not None else loss

    return accum_loss

  def get_context_vector(self, x):
    sent, position = x
    self.reset_state()
    sent = [sent] # used for eval - no minibatching here for now
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    sent_y = self._contexts_rep(sent_arr)
    return sent_y[position].data[0]

class RandomAspectSentiContext2VecSingleEmbedding(chainer.Chain):
  """
  """

  def __init__(self, gpu, n_vocab, n_units, hidden_units, out_units, loss_func, train=True, drop_ratio=0.0):
    super(RandomAspectSentiContext2VecSingleEmbedding, self).__init__()
    with self.init_scope():
      self.embed = L.EmbedID(n_vocab, n_units)
      self.loss_func = loss_func
      self.l1 = L.Linear(n_units + 1, n_units)
      self.l2r_1 = L.LSTM(n_units, hidden_units)
      self.r2l_1 = L.LSTM(n_units, hidden_units)
      self.l3 = L.Linear(2 * hidden_units, 2 * hidden_units)
      self.l4 = L.Linear(2 * hidden_units, out_units)

    if gpu >= 0:
      self.to_gpu()
    self.embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.embed.W.data.shape[0]), self.embed.W.data.shape).astype(self.xp.float32)
    self.train = train
    self.drop_ratio = drop_ratio
    self.n_vocab = n_vocab

  def __call__(self, sent):
    self.reset_state()
    loss = self._calculate_loss(sent)
    reporter.report({'loss': loss}, self)
    return loss

  def reset_state(self):
    self.l2r_1.reset_state()
    self.r2l_1.reset_state()

  def get_random_aspect_score_arrays(self, batchsize):
    aspect_arr = self.xp.reshape(self.xp.array([self.xp.random.randint(self.n_vocab)] * batchsize, dtype=self.xp.int32), (batchsize))
    score_arr = self.xp.random.random((batchsize, 1)).astype(self.xp.float32) * 4 + 1
    return aspect_arr, score_arr

  def _contexts_rep(self, sent_arr):
    batch_size = len(sent_arr)
    aspect_arr, score_arr = self.get_random_aspect_score_arrays(batch_size)
    bos = self.xp.full((batch_size, 1), Toks.BOS, dtype=self.xp.int32)
    eos = self.xp.full((batch_size, 1), Toks.EOS, dtype=self.xp.int32)

    l2r_sent = self.xp.hstack((bos, sent_arr))          # <bos> a b c
    r2l_sent = self.xp.hstack((eos, sent_arr[:, ::-1])) # <eos> c b a

    aspect_c = Variable(aspect_arr)
    aspect_e = self.embed(aspect_c)
    score_v = Variable(score_arr)
    aspect_senti_v = F.concat((aspect_e, score_v))
    if self.drop_ratio > 0:
      with chainer.using_config('train', self.train):
        aspect_senti_h = F.tanh(self.l1(F.dropout(aspect_senti_v, ratio=self.drop_ratio)))
    else:
      aspect_senti_h = F.tanh(self.l1(aspect_senti_v))

    self.l2r_1(aspect_senti_h)
    self.r2l_1(aspect_senti_h)

    l2r_sent_h = []
    for i in range(l2r_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(l2r_sent[:, i])
      e = self.embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      h = self.l2r_1(e)
      l2r_sent_h.append(h)

    r2l_sent_h = []
    for i in range(r2l_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(r2l_sent[:, i])
      e = self.embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      h = self.r2l_1(e)
      r2l_sent_h.append(h)

    r2l_sent_h.reverse()

    sent_y = []
    for l2r_h, r2l_h in zip(l2r_sent_h, r2l_sent_h):
      bi_h = F.concat((l2r_h, r2l_h))
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          h1 = F.relu(self.l3(F.dropout(bi_h, ratio=self.drop_ratio)))
          y = self.l4(F.dropout(h1, ratio=self.drop_ratio))
      else:
        h1 = F.relu(self.l3(bi_h))
        y = self.l4(h1)
      sent_y.append(y)
    return sent_y

  def _calculate_loss(self, sent):
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    sent_y = self._contexts_rep(sent_arr)
    sent_x = []
    for i in range(sent_arr.shape[1]):
      x = Variable(sent_arr[:, i])
      sent_x.append(x)

    accum_loss = None
    for y,x in zip(sent_y, sent_x):
      loss = self.loss_func(y, x)
      accum_loss = accum_loss + loss if accum_loss is not None else loss

    return accum_loss

  def get_context_vector(self, x):
    sent, position = x
    self.reset_state()
    sent_arr = self.xp.asarray([sent], dtype=self.xp.int32)
    sent_y = self._contexts_rep(sent_arr)
    return sent_y[position].data[0]

class AspectSentiContext2VecSeq(chainer.Chain):
  """
  Sentiment context model
  """

  def __init__(self, gpu, n_vocab, n_aspect, n_units, hidden_units, out_units, loss_func, train=True, drop_ratio=0.0):
    super(AspectSentiContext2VecSeq, self).__init__()
    with self.init_scope():
      self.l2r_embed = L.EmbedID(n_vocab, n_units)
      self.r2l_embed = L.EmbedID(n_vocab, n_units)
      self.l1 = L.Linear(n_aspect, hidden_units)
      self.loss_func = loss_func
      self.l2r_1 = L.LSTM(n_units + hidden_units, hidden_units)
      self.r2l_1 = L.LSTM(n_units + hidden_units, hidden_units)
      self.l3 = L.Linear(2 * hidden_units, 2 * hidden_units)
      self.l4 = L.Linear(2 * hidden_units, out_units)

    if gpu >= 0:
      self.to_gpu()
    self.l2r_embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.l2r_embed.W.data.shape[0]), self.l2r_embed.W.data.shape).astype(self.xp.float32)
    self.r2l_embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.r2l_embed.W.data.shape[0]), self.r2l_embed.W.data.shape).astype(self.xp.float32)
    self.train = train
    self.drop_ratio = drop_ratio

  def __call__(self, sent, aspect_senti):
    self.reset_state()
    loss = self._calculate_loss(sent, aspect_senti)
    reporter.report({'loss': loss}, self)
    return loss

  def reset_state(self):
    self.l2r_1.reset_state()
    self.r2l_1.reset_state()

  def _contexts_rep(self, sent_arr, aspect_senti_arr):
    batch_size = len(sent_arr)

    bos = self.xp.full((batch_size, 1), Toks.BOS, dtype=self.xp.int32)
    eos = self.xp.full((batch_size, 1), Toks.EOS, dtype=self.xp.int32)

    l2r_sent = self.xp.hstack((bos, sent_arr))          # <bos> a b c
    r2l_sent = self.xp.hstack((eos, sent_arr[:, ::-1])) # <eos> c b a

    aspect_senti_v = Variable(aspect_senti_arr)
    if self.drop_ratio > 0:
      with chainer.using_config('train', self.train):
        aspect_senti_h = F.tanh(self.l1(F.dropout(aspect_senti_v, ratio=self.drop_ratio)))
    else:
      aspect_senti_h = F.tanh(self.l1(aspect_senti_v))

    l2r_h = aspect_senti_h
    r2l_h = aspect_senti_h

    l2r_sent_h = []
    for i in range(l2r_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(l2r_sent[:, i])
      e = self.l2r_embed(c)
      e_h = F.concat((e, l2r_h))
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e_h = F.dropout(e_h, ratio=self.drop_ratio)
      l2r_h = self.l2r_1(e_h)
      l2r_sent_h.append(l2r_h)

    r2l_sent_h = []
    for i in range(r2l_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(r2l_sent[:, i])
      e = self.r2l_embed(c)
      e_h = F.concat((e, r2l_h))
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e_h = F.dropout(e_h, ratio=self.drop_ratio)
      r2l_h = self.r2l_1(e_h)
      r2l_sent_h.append(r2l_h)

    r2l_sent_h.reverse()

    sent_y = []
    for l2r_h, r2l_h in zip(l2r_sent_h, r2l_sent_h):
      bi_h = F.concat((l2r_h, r2l_h))
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          h1 = F.relu(self.l3(F.dropout(bi_h, ratio=self.drop_ratio)))
          y = self.l4(F.dropout(h1, ratio=self.drop_ratio))
      else:
        h1 = F.relu(self.l3(bi_h))
        y = self.l4(h1)
      sent_y.append(y)
    return sent_y

  def _calculate_loss(self, sent, aspect_senti):
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    aspect_senti_arr = self.xp.asarray(aspect_senti, dtype=self.xp.float32)
    sent_y = self._contexts_rep(sent_arr, aspect_senti_arr)
    sent_x = []
    for i in range(sent_arr.shape[1]):
      x = Variable(sent_arr[:, i])
      sent_x.append(x)

    accum_loss = None
    for y,x in zip(sent_y, sent_x):
      loss = self.loss_func(y, x)
      accum_loss = accum_loss + loss if accum_loss is not None else loss

    return accum_loss

  def get_context_vector(self, x):
    sent, position, aspect_senti = x
    self.reset_state()
    sent = [sent] # used for eval - no minibatching here for now
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    aspect_senti = [aspect_senti]
    aspect_senti_arr = self.xp.asarray(aspect_senti, dtype=self.xp.float32)
    sent_y = self._contexts_rep(sent_arr, aspect_senti_arr)
    return sent_y[position].data[0]

class AspectSentiConcatEmbeddingContext2Vec(chainer.Chain):
  """
  Sentiment context model
  """

  def __init__(self, gpu, n_vocab, n_aspect, n_units, hidden_units, out_units, loss_func, train=True, drop_ratio=0.0):
    super(AspectSentiConcatEmbeddingContext2Vec, self).__init__()
    with self.init_scope():
      self.l2r_embed = L.EmbedID(n_vocab, n_units)
      self.r2l_embed = L.EmbedID(n_vocab, n_units)
      self.l1 = L.Linear(n_aspect, n_units)
      self.loss_func = loss_func
      self.l2r_1 = L.LSTM(2 * n_units, hidden_units)
      self.r2l_1 = L.LSTM(2 * n_units, hidden_units)
      self.l3 = L.Linear(2 * hidden_units, 2 * hidden_units)
      self.l4 = L.Linear(2 * hidden_units, out_units)

    if gpu >= 0:
      self.to_gpu()
    self.l2r_embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.l2r_embed.W.data.shape[0]), self.l2r_embed.W.data.shape).astype(self.xp.float32)
    self.r2l_embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.r2l_embed.W.data.shape[0]), self.r2l_embed.W.data.shape).astype(self.xp.float32)
    self.train = train
    self.drop_ratio = drop_ratio

  def __call__(self, sent, aspect_senti):
    self.reset_state()
    loss = self._calculate_loss(sent, aspect_senti)
    reporter.report({'loss': loss}, self)
    return loss

  def reset_state(self):
    self.l2r_1.reset_state()
    self.r2l_1.reset_state()

  def _contexts_rep(self, sent_arr, aspect_senti_arr):
    batch_size = len(sent_arr)

    bos = self.xp.full((batch_size, 1), Toks.BOS, dtype=self.xp.int32)
    eos = self.xp.full((batch_size, 1), Toks.EOS, dtype=self.xp.int32)

    l2r_sent = self.xp.hstack((bos, sent_arr))          # <bos> a b c
    r2l_sent = self.xp.hstack((eos, sent_arr[:, ::-1])) # <eos> c b a

    aspect_senti_v = Variable(aspect_senti_arr)
    if self.drop_ratio > 0:
      with chainer.using_config('train', self.train):
        aspect_senti_h = F.tanh(self.l1(F.dropout(aspect_senti_v, ratio=self.drop_ratio)))
    else:
      aspect_senti_h = F.tanh(self.l1(aspect_senti_v))

    l2r_sent_h = []
    for i in range(l2r_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(l2r_sent[:, i])
      e = self.l2r_embed(c)
      a_e = F.concat((e, aspect_senti_h))
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          a_e = F.dropout(a_e, ratio=self.drop_ratio)
      h = self.l2r_1(a_e)
      l2r_sent_h.append(h)

    r2l_sent_h = []
    for i in range(r2l_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(r2l_sent[:, i])
      e = self.r2l_embed(c)
      a_e = F.concat((e, aspect_senti_h))
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          a_e = F.dropout(a_e, ratio=self.drop_ratio)
      h = self.r2l_1(a_e)
      r2l_sent_h.append(h)

    r2l_sent_h.reverse()

    sent_y = []
    for l2r_h, r2l_h in zip(l2r_sent_h, r2l_sent_h):
      bi_h = F.concat((l2r_h, r2l_h))

      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          h1 = F.relu(self.l3(F.dropout(bi_h, ratio=self.drop_ratio)))
          y = self.l4(F.dropout(h1, ratio=self.drop_ratio))
      else:
        h1 = F.relu(self.l3(bi_h))
        y = self.l4(h1)
      sent_y.append(y)
    return sent_y

  def _calculate_loss(self, sent, aspect_senti):
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    aspect_senti_arr = self.xp.asarray(aspect_senti, dtype=self.xp.float32)
    sent_y = self._contexts_rep(sent_arr, aspect_senti_arr)
    sent_x = []
    for i in range(sent_arr.shape[1]):
      x = Variable(sent_arr[:, i])
      sent_x.append(x)

    accum_loss = None
    for y,x in zip(sent_y, sent_x):
      loss = self.loss_func(y, x)
      accum_loss = accum_loss + loss if accum_loss is not None else loss

    return accum_loss

  def get_context_vector(self, x):
    sent, position, aspect_senti = x
    self.reset_state()
    sent = [sent] # used for eval - no minibatching here for now
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    aspect_senti = [aspect_senti]
    aspect_senti_arr = self.xp.asarray(aspect_senti, dtype=self.xp.float32)
    sent_y = self._contexts_rep(sent_arr, aspect_senti_arr)
    return sent_y[position].data[0]

class AspectSentiConcatEmbeddingContext2VecSingleEmbedding(chainer.Chain):
  """
  """

  def __init__(self, gpu, n_vocab, n_units, hidden_units, out_units, loss_func, train=True, drop_ratio=0.0):
    super(AspectSentiConcatEmbeddingContext2VecSingleEmbedding, self).__init__()
    with self.init_scope():
      self.embed = L.EmbedID(n_vocab, n_units)
      self.loss_func = loss_func
      self.l2r_1 = L.LSTM(2 * n_units + 1, hidden_units)
      self.r2l_1 = L.LSTM(2 * n_units + 1, hidden_units)
      self.l3 = L.Linear(2 * hidden_units + n_units + 1, 2 * hidden_units)
      self.l4 = L.Linear(2 * hidden_units, out_units)

    if gpu >= 0:
      self.to_gpu()
    self.embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.embed.W.data.shape[0]), self.embed.W.data.shape).astype(self.xp.float32)
    self.train = train
    self.drop_ratio = drop_ratio

  def __call__(self, sent, aspect, score):
    self.reset_state()
    loss = self._calculate_loss(sent, aspect, score)
    reporter.report({'loss': loss}, self)
    return loss

  def reset_state(self):
    self.l2r_1.reset_state()
    self.r2l_1.reset_state()

  def _contexts_rep(self, sent_arr, aspect_arr, score_arr):
    batch_size = len(sent_arr)

    bos = self.xp.full((batch_size, 1), Toks.BOS, dtype=self.xp.int32)
    eos = self.xp.full((batch_size, 1), Toks.EOS, dtype=self.xp.int32)

    l2r_sent = self.xp.hstack((bos, sent_arr))          # <bos> a b c
    r2l_sent = self.xp.hstack((eos, sent_arr[:, ::-1])) # <eos> c b a

    aspect_c = Variable(aspect_arr)
    aspect_e = self.embed(aspect_c)
    score_v = Variable(score_arr)
    aspect_senti_v = F.concat((aspect_e, score_v))

    l2r_sent_h = []
    for i in range(l2r_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(l2r_sent[:, i])
      e = self.embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      a_e = F.concat((e, aspect_senti_v))
      h = self.l2r_1(a_e)
      l2r_sent_h.append(h)

    r2l_sent_h = []
    for i in range(r2l_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(r2l_sent[:, i])
      e = self.embed(c)
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          e = F.dropout(e, ratio=self.drop_ratio)
      a_e = F.concat((e, aspect_senti_v))
      h = self.r2l_1(a_e)
      r2l_sent_h.append(h)

    r2l_sent_h.reverse()

    sent_y = []
    for l2r_h, r2l_h in zip(l2r_sent_h, r2l_sent_h):
      bi_h = F.concat((l2r_h, r2l_h, aspect_senti_v))
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          h1 = F.relu(self.l3(F.dropout(bi_h, ratio=self.drop_ratio)))
          y = self.l4(F.dropout(h1, ratio=self.drop_ratio))
      else:
        h1 = F.relu(self.l3(bi_h))
        y = self.l4(h1)
      sent_y.append(y)
    return sent_y

  def _calculate_loss(self, sent, aspect, score):
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    aspect_arr = self.xp.asarray(aspect, dtype=self.xp.int32)
    score_arr = self.xp.asarray(score, dtype=self.xp.float32)
    sent_y = self._contexts_rep(sent_arr, aspect_arr, score_arr)
    sent_x = []
    for i in range(sent_arr.shape[1]):
      x = Variable(sent_arr[:, i])
      sent_x.append(x)

    accum_loss = None
    for y,x in zip(sent_y, sent_x):
      loss = self.loss_func(y, x)
      accum_loss = accum_loss + loss if accum_loss is not None else loss

    return accum_loss

  def get_context_vector(self, x):
    sent, position, aspect, score = x
    self.reset_state()
    sent_arr = self.xp.asarray([sent], dtype=self.xp.int32)
    aspect_arr = self.xp.asarray([aspect], dtype=self.xp.int32)
    score_arr = self.xp.asarray([score], dtype=self.xp.float32)
    sent_y = self._contexts_rep(sent_arr, aspect_arr, score_arr)
    return sent_y[position].data[0]

class AspectSentiConcatEmbeddingContext2VecAspectAttention(chainer.Chain):
  """
  Sentiment context model
  """

  def __init__(self, gpu, n_vocab, n_aspect, n_units, hidden_units, out_units, loss_func, train=True, drop_ratio=0.0):
    super(AspectSentiConcatEmbeddingContext2VecAspectAttention, self).__init__()
    with self.init_scope():
      self.l2r_embed = L.EmbedID(n_vocab, n_units)
      self.r2l_embed = L.EmbedID(n_vocab, n_units)
      self.l1 = L.Linear(n_aspect, out_units)
      self.loss_func = loss_func
      self.l2r_1 = L.LSTM(n_units + out_units, hidden_units)
      self.r2l_1 = L.LSTM(n_units + out_units, hidden_units)
      self.l3 = L.Linear(2 * hidden_units, 2 * hidden_units)
      self.l4 = L.Linear(2 * hidden_units, out_units)

    if gpu >= 0:
      self.to_gpu()
    self.l2r_embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.l2r_embed.W.data.shape[0]), self.l2r_embed.W.data.shape).astype(self.xp.float32)
    self.r2l_embed.W.data = self.xp.random.normal(0, math.sqrt(1. / self.r2l_embed.W.data.shape[0]), self.r2l_embed.W.data.shape).astype(self.xp.float32)
    self.train = train
    self.drop_ratio = drop_ratio

  def __call__(self, sent, aspect_senti):
    self.reset_state()
    loss = self._calculate_loss(sent, aspect_senti)
    reporter.report({'loss': loss}, self)
    return loss

  def reset_state(self):
    self.l2r_1.reset_state()
    self.r2l_1.reset_state()

  def _contexts_rep(self, sent_arr, aspect_senti_arr):
    batch_size = len(sent_arr)

    bos = self.xp.full((batch_size, 1), Toks.BOS, dtype=self.xp.int32)
    eos = self.xp.full((batch_size, 1), Toks.EOS, dtype=self.xp.int32)

    l2r_sent = self.xp.hstack((bos, sent_arr))          # <bos> a b c
    r2l_sent = self.xp.hstack((eos, sent_arr[:, ::-1])) # <eos> c b a

    aspect_senti_v = Variable(aspect_senti_arr)
    if self.drop_ratio > 0:
      with chainer.using_config('train', self.train):
        aspect_senti_h = F.tanh(self.l1(F.dropout(aspect_senti_v, ratio=self.drop_ratio)))
    else:
      aspect_senti_h = F.tanh(self.l1(aspect_senti_v))

    l2r_sent_h = []
    for i in range(l2r_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(l2r_sent[:, i])
      e = self.l2r_embed(c)
      a_e = F.concat((e, aspect_senti_h))
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          a_e = F.dropout(a_e, ratio=self.drop_ratio)
      h = self.l2r_1(a_e)
      l2r_sent_h.append(h)

    r2l_sent_h = []
    for i in range(r2l_sent.shape[1]-1): # ignore the last word in the sentence
      c = Variable(r2l_sent[:, i])
      e = self.r2l_embed(c)
      a_e = F.concat((e, aspect_senti_h))
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          a_e = F.dropout(a_e, ratio=self.drop_ratio)
      h = self.r2l_1(a_e)
      r2l_sent_h.append(h)

    r2l_sent_h.reverse()

    sent_y = []
    for l2r_h, r2l_h in zip(l2r_sent_h, r2l_sent_h):
      bi_h = F.concat((l2r_h, r2l_h))
      if self.drop_ratio > 0:
        with chainer.using_config('train', self.train):
          h1 = F.relu(self.l3(F.dropout(bi_h, ratio=self.drop_ratio)))
          y = self.l4(F.dropout(h1, ratio=self.drop_ratio))
      else:
        h1 = F.relu(self.l3(bi_h))
        y = self.l4(h1)
      y = y + aspect_senti_h
      sent_y.append(y)
    return sent_y

  def _calculate_loss(self, sent, aspect_senti):
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    aspect_senti_arr = self.xp.asarray(aspect_senti, dtype=self.xp.float32)
    sent_y = self._contexts_rep(sent_arr, aspect_senti_arr)
    sent_x = []
    for i in range(sent_arr.shape[1]):
      x = Variable(sent_arr[:, i])
      sent_x.append(x)

    accum_loss = None
    for y,x in zip(sent_y, sent_x):
      loss = self.loss_func(y, x)
      accum_loss = accum_loss + loss if accum_loss is not None else loss

    return accum_loss

  def get_context_vector(self, x):
    sent, position, aspect_senti = x
    self.reset_state()
    sent = [sent] # used for eval - no minibatching here for now
    sent_arr = self.xp.asarray(sent, dtype=self.xp.int32)
    aspect_senti = [aspect_senti]
    aspect_senti_arr = self.xp.asarray(aspect_senti, dtype=self.xp.float32)
    sent_y = self._contexts_rep(sent_arr, aspect_senti_arr)
    return sent_y[position].data[0]