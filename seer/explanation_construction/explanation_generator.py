from ..base_model.efm import EFMReader
from ..base_model.mter import MTERReader

class ExplanationGenerator():
    def __init__(self, verbose=False):
        self.verbose = verbose
        if self.verbose:
            print('Init %s' % self.__class__.__name__)

    def generate(self, user, item, demand, candidates):
        raise NotImplementedError


class EFMExplanationGenerator(ExplanationGenerator):
    def __init__(self, preference, verbose=False):
        super().__init__(verbose=verbose)
        self.preference = preference

    @property
    def preference(self):
        return self.__preference

    @preference.setter
    def preference(self, input_preference):
        if input_preference is not None and not isinstance(input_preference, EFMReader):
            raise ValueError('preference required to be EFMReader but {}'.format(type(input_preference)))
        self.__preference = input_preference

    def generate(self, user, item, demand, candidates=None):
        """get user item aspect level sentiment
        for each demand aspect, compute estimate quality score
        if quality score >= 3 ==> perform well (otherwise perform poorly)
        """
        return super().generate(user, item, demand, candidates)


class MTERExplanationGenerator(ExplanationGenerator):
    def __init__(self, preference, verbose=False):
        super().__init__(verbose=verbose)
        self.preference = preference

    @property
    def preference(self):
        return self.__preference

    @preference.setter
    def preference(self, input_preference):
        if input_preference is not None and not isinstance(input_preference, MTERReader):
            raise ValueError('preference required to be MTERReader but {}'.format(type(input_preference)))
        self.__preference = input_preference

    def generate(self, user, item, demand, candidates=None):
        """Template: Its <aspect> is [opinion].
        get aspect-opinions
        for each aspect, return the opinion with highest score. For an aspect with demand > 1, get next opinion word in the ranked list
        """
        return super().generate(user, item, demand, candidates)
