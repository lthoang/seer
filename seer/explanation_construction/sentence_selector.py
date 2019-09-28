import time
import numpy as np
from itertools import combinations

from sklearn.metrics.pairwise import cosine_similarity
from summa import summarizer

from .explanation_generator import ExplanationGenerator
from .uflp_ext import (Company, Customer, Facility,
                       FacilityTypeDemand, solve_uflp_ext)


DUMMY_ASPECT = '<DUM>'
EPS = 1e-9


class SentenceSelector(ExplanationGenerator):
    def __init__(self, verbose=False):
        super().__init__(verbose=verbose)


class TextRankSentenceSelector(SentenceSelector):
    def __init__(self, verbose=False):
        super().__init__(verbose)

    def generate(self, user, item, demand, candidates):
        result = {'demand': demand, 'candidates': candidates}
        if len(candidates) > 0:
            cur_time = time.time()

            sentences = candidates['sentence'].tolist()
            totalDemand = sum(demand.values())
            totalSentences = len(sentences)
            ratio = 1. * totalDemand / totalSentences + EPS
            summary = summarizer.summarize(' . '.join(sentences), ratio=ratio)
            sentences = [s.strip()
                         for s in summary.strip().split('.') if len(s) > 0]

            result['selected_sentences'] = []
            result['selected_aspects'] = []
            result['selected_reviews'] = []
            for _, row in candidates.iterrows():
                if row['sentence'] in sentences:
                    if result['selected_sentences'].count(row['sentence']) >= sentences.count(row['sentence']):
                        continue
                    result['selected_sentences'].append(row['sentence'])
                    result['selected_aspects'].append(row['aspect'])
                    if row['id'] not in result['selected_reviews']:
                        result['selected_reviews'].append(row['id'])
            result['solve_time'] = time.time() - cur_time

        return result


class MIPSentenceSelector(SentenceSelector):
    def __init__(self, coherence_manager, sentence_pair_model,
                 alpha=0.5, strategy='mip-efm', verbose=False):
        super().__init__(verbose)
        if alpha > 1 or alpha < 0:
            raise ValueError('alpha must be in the range of [0.0, 1.0]')
        self.alpha = alpha
        self.coherence_manager = coherence_manager
        self.sentence_pair_model = sentence_pair_model
        self.strategy = strategy

    def _preprocessing(self, user, item, candidates, demand):
        facilityDemands = [FacilityTypeDemand(
            aspect, count, None) for aspect, count in demand.items()]
        # construct facilities & customers
        facilities = []
        customers = []
        reviews = set()
        for _, row in candidates.iterrows():
            record = (row['index'], row['aspect'], row['id'], row['sentence'],
                      (int(row['opinion_pos']), int(row['aspect_pos'])))
            facilities.append(Facility(*record))
            customers.append(Customer(*record))
            reviews.add((row['id'], row['reviewerID'], row['asin']))

        costs = self._compute_cost(facilities)

        companies = []
        for reviewID, reviewer, item in reviews:
            cost = self.coherence_manager.compute_cost(user, item, reviewer)
            companies.append(Company(reviewID, cost, None))
        return companies, facilities, customers, costs, facilityDemands

    def _compute_cost(self, facilities):
        '''
        Number of customers = number of facilities
        '''
        corpus = [facility.content for facility in facilities]
        type2ids = {}
        for idx, facitity in enumerate(facilities):
            ids = type2ids.setdefault(facitity.type, [])
            ids.append(idx)
        pairs = [(i, j)
                 for ids in type2ids.values()
                 for i in ids
                 for j in ids
                 if i != j]
        return self.sentence_pair_model.compute_cost(corpus, pairs)

    def generate(self, user, item, demand, candidates):
        result = {'demand': demand, 'candidates': candidates}

        if len(candidates) > 0:
            (companies, facilities, customers, costs,
             facilityDemands) = self._preprocessing(
                 user, item, candidates, demand)
            log_verbose = 'Normal' if self.verbose else 'Quiet'
            solution, selectedFacilities, selectedCompanies = \
                solve_uflp_ext(companies, facilities, customers,
                               facilityDemands, costs, self.alpha, log_verbose)

            result['selected_aspects'] = [facilities[i].type
                                          for i in selectedFacilities]
            result['objective_value'] = solution.get_objective_values(
            )[0] if solution.get_objective_values() is not None else None
            result['objective_bound'] = solution.get_objective_bounds(
            )[0] if solution.get_objective_bounds() is not None else None
            result['objective_gap'] = solution.get_objective_gaps(
            )[0] if solution.get_objective_gaps() is not None else None
            result['selected_sentences'] = [facilities[i].content
                                            for i in selectedFacilities]
            result['selected_reviews'] = [companies[i].name
                                          for i in selectedCompanies]
            result['solve_time'] = solution.get_solve_time()

        return result


class MIPNoAspectSentenceSelector(MIPSentenceSelector):
    def generate(self, user, item, demand, candidates):
        result = {'demand': demand, 'candidates': candidates}
        if len(candidates) > 0:
            companies, facilities, customers, costs, _ = self._preprocessing(
                user, item, candidates, demand)
            singleTypeFacilities = facilities.copy()
            totalDemand = sum(demand.values())
            singleTypeDemand = [FacilityTypeDemand(
                DUMMY_ASPECT, totalDemand, None)]
            for i in range(len(facilities)):
                singleTypeFacilities[i] = Facility(
                    facilities[i].name, DUMMY_ASPECT, facilities[i].company,
                    facilities[i].content, facilities[i].extra)
                customers[i] = Customer(
                    customers[i].name, DUMMY_ASPECT, customers[i].company,
                    customers[i].content, customers[i].extra)
            log_verbose = 'Normal' if self.verbose else 'Quiet'
            solution, selectedFacilities, selectedCompanies = \
                solve_uflp_ext(companies, facilities, customers,
                               facilityDemands, costs, self.alpha, log_verbose)

            result['selected_aspects'] = [facilities[i].type
                                          for i in selectedFacilities]
            result['objective_value'] = solution.get_objective_values(
            )[0] if solution.get_objective_values() is not None else None
            result['objective_bound'] = solution.get_objective_bounds(
            )[0] if solution.get_objective_bounds() is not None else None
            result['objective_gap'] = solution.get_objective_gaps(
            )[0] if solution.get_objective_gaps() is not None else None
            result['selected_sentences'] = [facilities[i].content
                                            for i in selectedFacilities]
            result['selected_reviews'] = [companies[i].name
                                          for i in selectedCompanies]
            result['solve_time'] = solution.get_solve_time()

        return result


class GreedySentenceSelector(MIPSentenceSelector):
    def __init__(self, coherence_manager, sentence_pair_model, alpha,
                 strategy='greedy', verbose=False):
        super().__init__(coherence_manager, sentence_pair_model, alpha,
                         strategy, verbose)

    def greedy_select_facilities(self, companies, facilities, customers,
                                 costs, demand):
        selectedFacilities = []
        selectedCompanies = []
        n_company = len(companies)
        n_facility = len(facilities)
        n_customer = len(customers)
        n_type = len(demand)
        company2index = {companies[i].name: i for i in range(n_company)}
        aspect2index = {a: i for i, a in enumerate(demand)}
        companyCosts = np.array([self.alpha * companies[i].cost
                                 for i in range(n_company)])
        costs = (1 - self.alpha) * costs
        d = np.zeros(n_type).astype(int)

        for aspect, count in demand.items():
            d[aspect2index[aspect]] = count
        companyFacilities = np.zeros((n_company, n_facility)).astype(int)
        typeFacilities = np.zeros((n_type, n_facility)).astype(int)
        facilityCustomers = np.zeros((n_facility, n_customer)).astype(int)

        for i in range(n_facility):
            companyFacilities[company2index[facilities[i].company], i] = 1
            typeFacilities[aspect2index[facilities[i].type], i] = 1
            for j in range(n_customer):
                if facilities[i].type == customers[j].type:
                    facilityCustomers[i, j] = 1

        non_covered_customers = np.array(range(n_customer))

        allCustomers = np.array(range(n_customer))

        def get_facilities_by_type(t):
            return np.where(typeFacilities[t] == 1)[0]

        def get_customers_by_type(t):
            return get_facilities_by_type(t)

        def get_facilities_by_company(t):
            return np.where(companyFacilities[t] == 1)[0]

        def get_facility_company(t):
            return np.where(companyFacilities[:, t] == 1)[0]

        def get_facilities_serving_costs(avaiFacilities, customer):
            return costs.take(avaiFacilities, axis=0).take([customer], axis=1)

        def get_min_serving_cost(avaiFacilities, customer):
            return min(get_facilities_serving_costs(avaiFacilities, customer))

        def get_same_type_facilities(customer):
            return np.where(facilityCustomers[:, customer] == 1)[0]

        def get_same_type_customers(facility):
            return get_same_type_facilities(Facility)

        # greedy set covering approximation
        cur_time = time.time()
        while len(non_covered_customers) > 0:
            selectedSet = None
            minAvgCost = 10e8
            for i in range(n_company):
                if i in selectedCompanies:
                    continue

                facilities_by_company = get_facilities_by_company(i)
                bestFacilities = []
                bestCustomersCoverage = []
                totalCoverage = EPS
                totalCost = 0

                for j in range(n_type):
                    if d[j] == 0:
                        continue
                    fixedCustomers = []
                    avail_facilities = np.intersect1d(facilities_by_company,
                                                      np.intersect1d(get_facilities_by_type(j), non_covered_customers))
                    avail_customers = np.intersect1d(get_customers_by_type(j),
                                                     non_covered_customers)

                    if len(avail_customers) == 0 or len(avail_facilities) == 0:
                        continue

                    if d[j] <= len(avail_facilities):
                        fixedCustomers = avail_customers
                        r = d[j]
                    else:
                        r = len(avail_facilities)

                    enumerateCustomers = np.setdiff1d(avail_customers,
                                                      fixedCustomers)
                    minAvgServingCost = 10e8
                    bestChoice = None

                    for choice in combinations(avail_facilities, r):
                        choice = list(choice)
                        if len(choice) == 0:
                            continue
                        coveredCustomers = fixedCustomers
                        costForFixedCustomers = sum([get_min_serving_cost(choice, k)
                                                     for k in coveredCustomers])
                        nCustomerCoverage = len(coveredCustomers)
                        if nCustomerCoverage > 0:
                            avgCost = (companyCosts[i] + costForFixedCustomers) / nCustomerCoverage
                            if avgCost < minAvgServingCost:
                                minAvgServingCost = avgCost
                                bestChoice = (choice,
                                              coveredCustomers.tolist(), costForFixedCustomers)

                        avgCosts = []
                        for k in enumerateCustomers:
                            avgCost = sum((costForFixedCustomers + get_min_serving_cost(choice, k))
                                          / (nCustomerCoverage + 1))
                            avgCosts.append(avgCost)

                        currentServingCost = costForFixedCustomers
                        for k in np.argsort(avgCosts).tolist():
                            nextCustomer = enumerateCustomers[k]
                            coveredCustomers = np.union1d(
                                coveredCustomers, [nextCustomer])
                            currentServingCost += min(costs.take(
                                choice, axis=0).take([nextCustomer], axis=1))
                            nCustomerCoverage += 1
                            avgCost = (
                                companyCosts[i] + currentServingCost) / nCustomerCoverage
                            if avgCost < minAvgServingCost:
                                minAvgServingCost = avgCost
                                bestChoice = (choice,
                                              coveredCustomers.tolist(), currentServingCost)

                    bestFacilities += bestChoice[0]
                    totalCoverage += len(bestChoice[1])
                    bestCustomersCoverage += bestChoice[1]
                    totalCost += sum(bestChoice[2])

                totalCost += companyCosts[i]
                avgCost = totalCost / totalCoverage
                if avgCost < minAvgCost:
                    minAvgCost = avgCost
                    selectedSet = (i, bestFacilities,
                                   bestCustomersCoverage, totalCost)

            selectedCompanies.append(selectedSet[0])
            selectedFacilities += selectedSet[1]
            non_covered_customers = np.setdiff1d(non_covered_customers,
                                                 selectedSet[2])
            d = d - np.sum(typeFacilities.take(selectedSet[1], axis=1), axis=1)

        if np.where(d >= 0)[0].size != d.size:
            raise ValueError('Demand and number of selected facilities must be equal but {} != {}'.format(
                np.where(d >= 0)[0].size, d.size))

        if 'local' in self.strategy and sum(d) > 0:
            while sum(d) > 0:
                for i in range(n_type):
                    while d[i] > 0:
                        avail_facilities = np.setdiff1d(get_facilities_by_type(i),
                                                        selectedFacilities)
                        bestDeltaCost = 10e8
                        promotedCustomer = None
                        promotedOwner = None
                        for facility in avail_facilities:
                            deltaCost = - get_min_serving_cost(
                                np.intersect1d(get_same_type_facilities(facility), selectedFacilities), facility)
                            facilityOwner = get_facility_company(facility)
                            deltaCost += companyCosts[facilityOwner] if facilityOwner not in selectedCompanies else 0
                            sameTypeCustomers = get_same_type_customers(facility)
                            for customer in sameTypeCustomers:
                                previousMinServingCost = get_min_serving_cost(
                                    np.intersect1d(get_same_type_facilities(customer), selectedFacilities), customer)
                                currentMinServingCost = get_min_serving_cost(
                                    np.intersect1d(get_same_type_facilities(customer), selectedFacilities + [facility]), customer)
                                if currentMinServingCost < previousMinServingCost:
                                    deltaCost += (previousMinServingCost -
                                                  currentMinServingCost)
                            if deltaCost < bestDeltaCost:
                                bestDeltaCost = deltaCost
                                promotedCustomer = facility
                                promotedOwner = facilityOwner
                        selectedFacilities.append(promotedCustomer)
                        if promotedOwner not in selectedCompanies:
                            selectedCompanies.append(promotedOwner)

                        d[i] -= 1

        totalCost = (sum(companyCosts.take(selectedCompanies)) +
                     sum([min(costs.take(np.intersect1d(get_same_type_facilities(k), selectedFacilities), axis=0).take([k], axis=1))
                          for k in allCustomers]))
        solve_time = time.time() - cur_time
        solution = {'objective_value': totalCost[0], 'solve_time': solve_time}

        return solution, selectedFacilities, selectedCompanies

    def generate(self, user, item, demand, candidates):
        result = {'demand': demand, 'candidates': candidates}
        if len(candidates) > 0:
            companies, facilities, customers, costs, _ = self._preprocessing(
                user, item, candidates, demand)
            solution, selectedFacilities, selectedCompanies = \
                self.greedy_select_facilities(companies, facilities, customers,
                                              costs, demand)
            result['selected_aspects'] = [facilities[i].type
                                          for i in selectedFacilities]
            result['selected_sentences'] = [facilities[i].content
                                            for i in selectedFacilities]
            result['selected_reviews'] = [companies[i].name
                                          for i in selectedCompanies]
            result['solve_time'] = solution.get('solve_time')
            result['objective_value'] = solution.get('objective_value')
        return result


class GreedyNoAspectSentenceSelector(GreedySentenceSelector):
    def generate(self, user, item, demand, candidates):
        result = {'demand': demand, 'candidates': candidates}
        companies, facilities, customers, costs, _ = self._preprocessing(
            user, item, candidates, demand)
        singleTypeFacilities = facilities.copy()
        totalDemand = sum(demand.values())
        for i in range(len(facilities)):
            singleTypeFacilities[i] = Facility(
                facilities[i].name, DUMMY_ASPECT, facilities[i].company,
                facilities[i].content, facilities[i].extra)
            customers[i] = Customer(
                customers[i].name, DUMMY_ASPECT, customers[i].company,
                customers[i].content, customers[i].extra)
        singleTypeDemand = {DUMMY_ASPECT: totalDemand}
        solution, selectedFacilities, selectedCompanies = \
            self.greedy_select_facilities(
                companies, singleTypeFacilities, customers,
                costs, singleTypeDemand)
        result['selected_aspects'] = [facilities[i].type
                                      for i in selectedFacilities]
        result['selected_reviews'] = [companies[i].name
                                      for i in selectedCompanies]
        result['selected_sentences'] = [facilities[i].content
                                        for i in selectedFacilities]
        result['solve_time'] = solution['solve_time']
        result['objective_value'] = solution['objective_value']
        return result
