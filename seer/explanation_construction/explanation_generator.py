class ExplanationGenerator():
    def __init__(self, verbose=False):
        self.verbose = verbose
        if self.verbose:
            print('Init %s' % self.__class__.__name__)

    def generate(self, user, item, demand, candidates):
        raise NotImplementedError
