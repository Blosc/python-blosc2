#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

"""
Check fixed-width string operations against NumPy.
"""

import time

import numpy as np

import blosc2

# nparr = np.random.randint(low=0, high=128, size=(N, 10), dtype=np.uint32)
# nparr = nparr.view('S40').astype('U10')

N = int(1e5)
nparr = np.repeat(np.array(["josé", "pepe", "francisco"]), N)
cparams = blosc2.cparams_dflts
cparams["filters"][-1] = blosc2.Filter.SHUFFLE
cparams["filters_meta"][-1] = 0  # use default (typesize)
arr1 = blosc2.asarray(nparr)
print(f"cratio without filter: {arr1.cratio}")
cparams["filters_meta"][-1] = 4
arr1 = blosc2.asarray(nparr, cparams=cparams)
print(f"cratio with filter: {arr1.cratio}")

arr2 = blosc2.full(arr1.shape, "francisco", blocks=arr1.blocks, chunks=arr1.chunks)

for name, func, reference in (
    ("==", np.equal, np.equal),
    ("contains", blosc2.contains, lambda a, b: np.char.find(a, b) >= 0),
    ("startswith", blosc2.startswith, np.char.startswith),
    ("endswith", blosc2.endswith, np.char.endswith),
):
    expr = func(arr1, arr2)
    start = time.perf_counter()
    res = expr[()]
    print(f"{name} took {time.perf_counter() - start:.3f}s for MiniExpr")
    start = time.perf_counter()
    expected = reference(nparr, "francisco")
    print(f"{name} took {time.perf_counter() - start:.3f}s for NumPy")
    np.testing.assert_array_equal(res, expected)
