import chainer
from chainer import functions as F
from chainer import links as L

class MLP(chainer.Chain):
  """
  Multi-layer Perceptron
  """

  def __init__(self, n_units, n_out, nonlinearity=F.relu):
    self.n_out = n_out
    self.n_units = n_units
    self.nonlinearity = nonlinearity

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
        h = self.nonlinearity(l(h))
    return self.output(h)
