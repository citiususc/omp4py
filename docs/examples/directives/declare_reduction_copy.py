import copy

from omp4py import *


@omp
def copies():
    # `declare reduction` with the name `__new__` defines how the variables of type `list` are copied
    omp("declare reduction(__new__ : list : omp_out = copy.deepcopy(omp_in))")
    typed: list = [[0]]                 # has the type: it is copied with the deepcopy above
    untyped = [[0]]                     # has no type: it is copied with the default (a shallow copy)
    with omp("parallel num_threads(1) firstprivate(typed, untyped)"):
        typed[0].append(1)
        untyped[0].append(1)
    return typed, untyped


print(copies())
