import gzip

def readline_gzip(path):
  with gzip.open(path, 'rt') as f:
    for line in f:
      yield line

def readline(path):
  with open(path, 'r') as f:
    for line in f:
      yield line

def to_dict(values):
  value2index = {}
  for i, item in enumerate(set(values)):
    value2index[item] = i
  return value2index

def save_dict(values, path):
  value2index = {}
  with open(path, 'w') as f:
    for i, item in enumerate(set(values)):
      value2index[item] = i
      f.write('%s %d\n' % (item, i))
  return value2index