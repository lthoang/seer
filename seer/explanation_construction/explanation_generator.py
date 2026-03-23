from ..base_model.efm import EFMReader
# from ..base_model.mter import MTERReader


EFM_EXPLANATION_TEMPLATE = 'You might be interested in %s , on which this product performs %s'
MTER_EXPLANATION_TEMPLATE = 'Its %s is %s'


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

    def generate(self, user, item, demand, candidates):
        """get user item aspect level sentiment
        for each demand aspect, compute estimate quality score
        if quality score >= 3 ==> perform well (otherwise perform poorly)
        """
        result = {'demand': demand, 'candidates': candidates}
        aspects = list(demand.keys())
        explanation = []
        for aspect in aspects:
            score = self.preference.get_aspect_quality(item, aspect)
            opinion = 'well' if score >= 3.0 else 'poorly'
            explanation.append(EFM_EXPLANATION_TEMPLATE % (aspect, opinion))
        result['selected_sentences'] = explanation
        result['selected_aspects'] = aspects
        return result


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

    def generate(self, user, item, demand, candidates):
        """Template: Its <aspect> is [opinion].
        get aspect-opinions
        for each aspect, return the opinion with highest score. For an aspect with demand > 1, get next opinion word in the ranked list
        """
        result = {'demand': demand, 'candidates': candidates}
        aspect_opinions = self.preference.aspect_opinions
        explanation = []
        aspects = []
        for aspect, count in demand.items():
            opinions = self.preference.get_top_k_opinions(user, item, aspect, aspect_opinions[aspect], top_k=count)
            for opinion in opinions:
                explanation.append(MTER_EXPLANATION_TEMPLATE % (aspect, opinion))
                aspects.append(aspect)
        result['selected_sentences'] = explanation
        result['selected_aspects'] = aspects
        return result
