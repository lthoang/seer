import chainer
from chainer import functions as F
from chainer import links as L
import chainer.initializers as I
from chainer import reporter

class MLP(chainer.Chain):
  """
  Multi-layer Perceptron
  """

  def __init__(self, n_units, n_out, dropout_ratio=0.0, nonlinearity=F.relu):
    self.n_out = n_out
    self.n_units = n_units
    self.nonlinearity = nonlinearity
    self.dropout_ratio = dropout_ratio

    super(MLP, self).__init__()
    with self.init_scope():
      if n_units:
        hidden_layers = []
        for hout in n_units:
          hidden_layers.append(L.Linear(None, hout))
        self.hidden_layers = chainer.ChainList(*hidden_layers)
        self.output = L.Linear(None, n_out)
      else:
        self.output = L.Linear(None, n_out)

  def __call__(self, x):
    h = x
    if self.n_units:
      for l in self.hidden_layers:
        h = self.nonlinearity(l(F.dropout(h, ratio=self.dropout_ratio)))
    return self.output(F.dropout(h, ratio=self.dropout_ratio))

class ContinuousBoW(chainer.Chain):
  def __init__(self, n_vocab, n_units, loss_func):
    super(ContinuousBoW, self).__init__()

    with self.init_scope():
      self.embed = L.EmbedID(
        n_vocab, n_units, initialW=I.Uniform(1. / n_units)
      )
      self.loss_func = loss_func
  
  def __call__(self, x, contexts):
    e = self.embed(contexts)
    h = F.sum(e, axis=1) * (1. / contexts.shape[1])
    loss = self.loss_func(h, x)
    reporter.report({'loss': loss}, self)
    return loss


class SkipGram(chainer.Chain):
  def __init__(self, n_vocab, n_units, loss_func):
    super(SkipGram, self).__init__()
    with self.init_scope():
      self.embed = L.EmbedID(
        n_vocab, n_units, initialW=I.Uniform(1. / n_units)
      )
      self.loss_func = loss_func
  
  def __call__(self, x, contexts):
    e = self.embed(contexts)
    batch_size, n_context, n_units = e.shape
    x = F.broadcast_to(x[:, None], (batch_size, n_context))
    e = F.reshape(e, (batch_size * n_context, n_units))
    x = F.reshape(x, (batch_size * n_context,))
    loss = self.loss_func(e, x)
    reporter.report({'loss': loss}, self)
    return loss