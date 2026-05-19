import numpy as np
import random

S = 2   
W = 2   
C = 3   
supplier_capacity = np.array([200,150])
warehouse_capacity = np.array([120,100])
demand = np.array([90,80,70])
holding_cost = np.array([2,3])

penalty_unmet = np.array([50,50,50])

safety_stock  = np.array([10,10])

cost_SW = np.array([[4,6],
                    [5,3]])

cost_WC = np.array([[8,7,6],
                    [5,9,4]])

dim = S*W + W*C + W + C

lower_bound = np.zeros(dim)
upper_bound = np.ones(dim)*200

def fitness(vec):

    idx = 0
    SW = vec[idx:idx+S*W].reshape(S,W)
    idx += S*W

    WC = vec[idx:idx+W*C].reshape(W,C)
    idx += W*C

    INV = vec[idx:idx+W]
    idx += W

    UK = vec[idx:idx+C]

    cost = (np.sum(cost_SW*SW) +
            np.sum(cost_WC*WC) +
            np.sum(holding_cost*INV) +
            np.sum(penalty_unmet*UK))

    penalty = 0

    used_supplier = np.sum(SW, axis=1)
    penalty += 10000*np.sum(np.maximum(0, used_supplier - supplier_capacity))

    penalty += 10000*np.sum(np.maximum(0, INV - warehouse_capacity))

    shipped_to_customer = np.sum(WC, axis=0)
    demand_balance = shipped_to_customer + UK - demand
    penalty += 10000*np.sum(np.abs(demand_balance))

    incoming = np.sum(SW, axis=0)
    outgoing = np.sum(WC, axis=1)
    balance_error = incoming - outgoing - INV
    penalty += 10000*np.sum(np.abs(balance_error))

    penalty += 10000*np.sum(np.maximum(0, safety_stock - INV))

    return cost + penalty

pop_size = 20
gens = 100
F = 0.8
CR = 0.9
population = np.random.uniform(lower_bound, upper_bound, (pop_size, dim))
fitness_vals = np.array([fitness(ind) for ind in population])

for g in range(gens):
    new_population = []
    for i in range(pop_size):

        idxs = list(range(pop_size))
        idxs.remove(i)
        a,b,c = population[random.sample(idxs,3)]

        mutant = a + F*(b - c)
        mutant = np.clip(mutant, lower_bound, upper_bound)

        trial = np.copy(population[i])
        for j in range(dim):
            if random.random() < CR:
                trial[j] = mutant[j]

        if fitness(trial) < fitness_vals[i]:
            new_population.append(trial)
        else:
            new_population.append(population[i])

    population = np.array(new_population)
    fitness_vals = np.array([fitness(ind) for ind in population])

    print(f"Generation {g+1} Best Cost = {np.min(fitness_vals)}")


best = population[np.argmin(fitness_vals)]
idx=0
SW = best[idx:idx+S*W].reshape(S,W)
idx+=S*W
WC = best[idx:idx+W*C].reshape(W,C)
idx+=W*C
INV = best[idx:idx+W]
idx+=W
UK  = best[idx:idx+C]

print("\n===== FINAL OPTIMAL SOLUTION =====")
print("Best Cost =", fitness(best))

print("\nSupplier → Warehouse shipment:\n", SW)
print("\nWarehouse → Customer shipment:\n", WC)
print("\nWarehouse Inventory:\n", INV)
print("\nUnmet Demand:\n", UK)