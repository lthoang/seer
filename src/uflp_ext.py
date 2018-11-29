from docplex.cp.model import CpoModel
from collections import namedtuple
import numpy as np
TIME_LIMIT = 100

Company = namedtuple('company', ('name', 'cost'))
Facility = namedtuple('facility', ('name', 'type', 'company', 'content'))
Customer = namedtuple('customer', ('name', 'type', 'company', 'content'))
FacilityTypeDemand = namedtuple('facilityTypeDemand', ('type', 'demand'))


def solve_uflp_ext(companies, facilities, customers, facilityDemands, costs, alpha=0.5):
  assert alpha >= 0 and alpha <= 1 # ensure trace-off factor is between 0 and 1
  n_company = len(companies)
  n_facility = len(facilities)
  n_customer = len(customers)
  n_type = len(facilityDemands)

  mdl = CpoModel()

  customerSupplier = mdl.integer_var_list(n_customer, 0, n_facility - 1, 'customerSupplier')
  openFacility = mdl.integer_var_list(n_facility, 0, 1, 'openFacility')
  facilityType = mdl.integer_var_list(n_facility, 0, n_type, 'facilityType')
  customerType = mdl.integer_var_list(n_customer, 0, n_type - 1, 'customerType')
  openCompany = mdl.integer_var_list(n_company, 0, 1, 'openCompany')
  company2id = {companies[i].name:i for i in range(n_company)}
  type2id = {facilityDemands[i].type:i for i in range(n_type)}
  facilityCompany = [company2id[facilities[i].company] for i in range(n_facility)]

  validFacilityType = np.zeros((n_facility, n_type + 1))
  validFacilityType[:, n_type] = 1
  for i in range(n_facility):
    validFacilityType[i, type2id[facilities[i].type]] = 1

  for i in range(n_customer):
    mdl.add(mdl.element(openFacility, customerSupplier[i]) == 1)
    mdl.add(mdl.element(customerType, i) == mdl.element(facilityType, customerSupplier[i]))
    mdl.add(mdl.element(mdl.element(customerType, i), validFacilityType[i]) == 1)

  for i in range(n_facility):
    mdl.add(mdl.element(mdl.element(facilityType, i), validFacilityType[i]) == 1)

  for i in range(n_type):
    mdl.add(mdl.count(facilityType, i) == facilityDemands[i].demand)

  for i in range(n_facility):
    mdl.add(mdl.element(openCompany, mdl.element(facilityCompany, customerSupplier[i])) >= mdl.element(openFacility, i))

  # Objective
  total_cost = mdl.scal_prod(openCompany, [alpha * c.cost for c in companies])
  for i in range(n_customer):
      total_cost += mdl.element(customerSupplier[i], (1 - alpha) * costs[i])
  mdl.add(mdl.minimize(total_cost))

  #-----------------------------------------------------------------------------
  # Solve the model and display the result
  #-----------------------------------------------------------------------------

  # Solve model
  msol = mdl.solve(TimeLimit=TIME_LIMIT)

  selectedFacilities = []
  selectedCompanies = []
  if msol:
    selectedFacilities += [i for i in range(n_facility) if (msol[openFacility[i]] == 1 and msol[facilityType[i]] != n_type)]
    selectedCompanies += [i for i in range(n_company) if msol[openCompany[i]] == 1]
  return selectedFacilities, selectedCompanies

def main():
  companies = [
    Company('review1', 0.01),
    Company('review2', 0.02),
    Company('review3', 0.03)
  ]

  facilities = [
    Facility('s1', 'battery', 'review1', 'The battery life of this phone is good'),
    Facility('s2', 'battery', 'review2', 'This phone has very long battery life'),
    Facility('s3', 'battery', 'review3', 'The phone battery is not bad'),
    Facility('s4', 'screen', 'review1', 'The screen of this phone is wide'),
    Facility('s5', 'screen', 'review2', 'The phone\'s screen is fancy'),
    Facility('s6', 'screen', 'review3', 'I love the big screen'),
    Facility('s7', 'screen', 'review1', 'This big screen is a plus'),
    Facility('s8', 'cover', 'review2', '...')
  ]

  customers = [
    Customer('s1', 'battery', 'review1', 'The battery life of this phone is good'),
    Customer('s2', 'battery', 'review2', 'This phone has very long battery life'),
    Customer('s3', 'battery', 'review3', 'The phone battery is not bad'),
    Customer('s4', 'screen', 'review1', 'The screen of this phone is wide'),
    Customer('s5', 'screen', 'review2', 'The phone\'s screen is fancy'),
    Customer('s6', 'screen', 'review3', 'I love the big screen'),
    Customer('s7', 'screen', 'review1', 'This big screen is a plus'),
    Customer('s8', 'cover', 'review2', '...')
  ]

  facilityDemands = [
    FacilityTypeDemand('battery', 2),
    FacilityTypeDemand('screen', 2),
    FacilityTypeDemand('cover', 1),
  ]

  costs = np.array([
    [0.01, 1, 0.5, 0.5, 1, 1, 1, 1],
    [1, 0.02, 1, 1, 1, 1, 1, 1],
    [0.5, 1, 0.03, 1, 1, 1, 1, 1],
    [0.5, 1, 1, 0.015, 0.5, 1, 1, 1],
    [1, 1, 1, 0.5, 0.02, 1, 1, 1],
    [1, 1, 1, 1, 1, 0.03, 1, 1],
    [1, 1, 1, 1, 1, 1, 0.01, 1],
    [1, 1, 1, 1, 1, 1, 1, 0.02]
  ])

  selectedFacilities, selectedCompanies = solve_uflp_ext(companies, facilities, customers, facilityDemands, costs)
  for i in selectedFacilities:
    print(facilities[i])

if __name__ == '__main__':
  main()