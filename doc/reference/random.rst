Random Functions
----------------
C-Blosc2 generates and compresses the samples for :class:`~blosc2.NDArray`
constructors. Each call reserves one :class:`numpy.random.SeedSequence`
child. Each chunk gets an independent PCG64 stream derived from that child.
Edge padding consumes no random numbers. Eligible ``random`` calls generate
samples directly in compression blocks. The other samplers use a bounded pool
of chunk buffers. Large chunks and registered storage callbacks use one
synchronous chunk at a time.

``examples/ndarray/random-constructor.py`` is a runnable walkthrough: basic draws,
reproducibility semantics, passing ``blosc2`` storage arguments through, a
vector-valued distribution, and a timing comparison against
``asarray(np.random...)``. Start there if you just want working code.

.. currentmodule:: blosc2.random

.. autosummary::

    default_rng
    Generator

.. autofunction:: blosc2.random.default_rng
.. autoclass:: blosc2.random.Generator
    :members:

NumPy compatibility
~~~~~~~~~~~~~~~~~~~
:class:`Generator` mirrors :class:`numpy.random.Generator` method-for-method: same
method names, same distribution parameters, same math. A few differences apply
consistently across the module:

- ``shape`` replaces numpy's ``size`` and is **required** (no implicit scalar draws),
  and keyword-only on every method except :meth:`~Generator.random`.
- There is no ``out=`` parameter — each call allocates its own destination
  :class:`~blosc2.NDArray`, filled chunk by chunk.
- Extra keyword arguments (``chunks``, ``cparams``, ``urlpath``, ...) are forwarded to
  :func:`blosc2.empty`.
- :meth:`~Generator.random` defaults to ``clevel=0`` for faster generation.
  Supply ``cparams={"clevel": 1}`` to compress the samples. Explicit storage
  settings and a changed global compression level take precedence. Other
  distributions use the usual compression defaults.
- The established seeded examples for ``random``, ``uniform``, ``integers``,
  ``normal`` and ``standard_normal`` retain their exact PCG64 sequences.
  For all distributions, the same build, seed, call order, shape and chunk
  grid give repeatable samples across worker counts. Changing the grid changes
  stream assignment. Floating-point kernels can round differently across
  platforms. For correlated multivariate normals, the native covariance
  factorization can give different seeded vectors from NumPy with the same
  distribution.
- :meth:`~Generator.gamma` and :meth:`~Generator.standard_gamma` rename numpy's
  distribution-shape parameter (itself called ``shape``) to ``shape_param``, and make it
  positional-only, to avoid colliding with the array-shape ``shape`` keyword.
- :meth:`~Generator.choice` only supports ``replace=True`` (numpy's default) and a 1-D
  or scalar-int ``a``; sampling without replacement, or along an axis of a
  multi-dimensional ``a``, needs whole-array coordination across chunks that this
  module doesn't do.
- The vector-valued distributions (:meth:`~Generator.dirichlet`,
  :meth:`~Generator.multinomial`, :meth:`~Generator.multivariate_hypergeometric`,
  :meth:`~Generator.multivariate_normal`) draw one length-``k`` vector per element:
  output shape is ``shape + (k,)``, and that trailing dimension is always kept whole
  within a chunk.
- :meth:`~Generator.permutation`, :meth:`~Generator.permuted`, and
  :meth:`~Generator.shuffle` use a single native stream and a full-sized scratch
  buffer to permute records across chunk boundaries. :meth:`~Generator.shuffle`
  additionally requires its argument to already be a :class:`~blosc2.NDArray`, since it
  mutates it in place and returns ``None``, matching numpy.

Coverage of :class:`numpy.random.Generator`'s public methods:

.. list-table::
   :header-rows: 1
   :widths: 25 10 45

   * - Method
     - Status
     - Notes
   * - ``beta``
     - ✅
     -
   * - ``binomial``
     - ✅
     -
   * - ``bytes``
     - ❌
     - returns raw ``bytes``, not an ``NDArray`` — outside this module's contract
   * - ``chisquare``
     - ✅
     -
   * - ``choice``
     - ✅
     - ``replace=True`` and 1-D/scalar ``a`` only
   * - ``dirichlet``
     - ✅
     - vector output, see above
   * - ``exponential``
     - ✅
     -
   * - ``f``
     - ✅
     -
   * - ``gamma``
     - ✅
     - distribution-shape parameter renamed ``shape_param``
   * - ``geometric``
     - ✅
     -
   * - ``gumbel``
     - ✅
     -
   * - ``hypergeometric``
     - ✅
     -
   * - ``integers``
     - ✅
     -
   * - ``laplace``
     - ✅
     -
   * - ``logistic``
     - ✅
     -
   * - ``lognormal``
     - ✅
     -
   * - ``logseries``
     - ✅
     -
   * - ``multinomial``
     - ✅
     - vector output, see above
   * - ``multivariate_hypergeometric``
     - ✅
     - vector output, see above
   * - ``multivariate_normal``
     - ✅
     - vector output, see above
   * - ``negative_binomial``
     - ✅
     -
   * - ``noncentral_chisquare``
     - ✅
     -
   * - ``noncentral_f``
     - ✅
     -
   * - ``normal``
     - ✅
     -
   * - ``pareto``
     - ✅
     -
   * - ``permutation``
     - ✅
     - single-threaded, full-materialization — see above
   * - ``permuted``
     - ✅
     - single-threaded, full-materialization — see above
   * - ``poisson``
     - ✅
     -
   * - ``power``
     - ✅
     -
   * - ``random``
     - ✅
     -
   * - ``rayleigh``
     - ✅
     -
   * - ``shuffle``
     - ✅
     - single-threaded, full-materialization; requires an ``NDArray`` — see above
   * - ``standard_cauchy``
     - ✅
     -
   * - ``standard_exponential``
     - ✅
     -
   * - ``standard_gamma``
     - ✅
     - distribution-shape parameter renamed ``shape_param``
   * - ``standard_normal``
     - ✅
     -
   * - ``standard_t``
     - ✅
     -
   * - ``triangular``
     - ✅
     -
   * - ``uniform``
     - ✅
     -
   * - ``vonmises``
     - ✅
     -
   * - ``wald``
     - ✅
     -
   * - ``weibull``
     - ✅
     -
   * - ``zipf``
     - ✅
     -
