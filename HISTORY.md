# 0.16.7

Fix `from_linked_vec` returning values outside the support of univariate distributions with two finite bounds, such as `Beta` and `Uniform`. With ForwardDiff this could make NUTS fail with a `DomainError`, for example when the value is used as the probability of a `Bernoulli`.

# 0.16.6

Fix product distribution coefficient names to match Turing chain names.

# 0.16.5

`hash` now agrees with `isequal` for `Shift`, `Scale`, `Inverse`, `Logit`, `TruncatedBijector`, `Permute`, `PlanarLayer`, `RadialLayer`, `InvertibleBatchNorm`, `Stacked`, `CDFBijector`, `QuantileBijector` and the elementwise, product and reshape vector wrappers when their fields hash consistently with `isequal`.

`isequal` on these legacy transforms follows Julia's rules for `NaN` and signed zero. For example, `isequal(Shift(NaN), Shift(NaN))` returns `true` and `isequal(Shift(0.0), Shift(-0.0))` returns `false`. `isequal` on `Stacked` returns `false` when the numbers of transforms differ, where it could previously throw `DimensionMismatch`.

Allow DocStringExtensions 0.10 alongside 0.9.

# 0.16.4

Fix loading of the ReverseDiff extension with ReverseDiff 1.18.8, which failed with `UndefVarError: pd_from_upper not defined`.

Fix ReverseDiff gradients of the inverse `PlanarLayer`, which errored with `tape has finished recording` on ReverseDiff 1.18.4 and later, and were wrong when a tape was reused at a new input.

Fix a `MethodError` when a ReverseDiff tape through the inverse `PlanarLayer` is reused at a new input and the layer parameters are not tracked.

Make the `link` and `invlink` doctests independent of how Distributions prints a distribution.

Fix a `MethodError` from `CorrBijector` and `VecCorrBijector` on Julia 1.13 when `cholesky` stores the factor as the lower triangle, as Mooncake forward mode does.

# 0.16.3

Allow LogExpFunctions 1.0.

# 0.16.2

Switch the root finder in `find_alpha` from ITP to A42, which avoids the `ConvergenceFailed` error raised when the ITP bracket stalls short of convergence.

# 0.16.1

Add Mooncake 0.6 forward-mode support for `find_alpha`, and widen Mooncake compat to include 0.6.

# 0.16.0

## Breaking changes

`ChainRulesCore` and `EnzymeCore` have been moved from direct dependencies to weak dependencies. Their integration code, including the `find_alpha` Enzyme rule and the `rrule`s previously defined in `src/chainrules.jl`, now lives in the new `BijectorsChainRulesCoreExt` and `BijectorsEnzymeCoreExt` package extensions. These extensions are only loaded when the user also loads `ChainRulesCore` or `EnzymeCore` themselves, so downstream packages that relied on Bijectors to pull in these packages transitively must now load them directly.

`DifferentiationInterface` has been removed from the package's direct dependencies. It is no longer used at runtime.

# 0.15.24

Export a few more functions from `Bijectors.VectorBijectors`, namely `scalar_to_scalar_bijector`, `TypedIdentity`, `Log`, and `Untruncate`.

# 0.15.23

Implement vector bijectors for `Distributions.MvTDist`.

# 0.15.22

Implement vector bijectors for `Bijectors.TransformedDistribution`.

# 0.15.21

Add compatibility with Roots.jl v3.

# 0.15.20

Export `Bijectors.VectorBijectors.has_constant_vec_bijector` to allow downstream packages to overload it.

# 0.15.19

Optimise performance of vector bijectors for products of univariate distributions.

# 0.15.18

Implemented vector bijectors for `Bijectors.OrderedDistribution`.

# 0.15.17

Adds a new module, `Bijectors.VectorBijectors`.
This module implements bijectors that _always_ return vectors as the output of a linking operation.
This provides additional guarantees over the existing Bijectors interface, which in general will return some collection of values that are in Euclidean space, but whose shape is not generally a vector (it could be a scalar or a multidimensional array).
The intention is to make it easier to implement bijectors that are compatible with libraries that use vector inputs, such as LogDensityProblems.jl (which is in turn heavily used in the Turing ecosystem).

Please see the documentation for further information.

# 0.15.16

Added compatibility with Mooncake.jl v0.5.

# 0.15.15

Fixed a case where calling various combinations of `VecCholeskyBijector`, `PDBijector`, `PDVecBijector`, and their inverses on a wrong input would cause a stack overflow instead of a more normal error.

# 0.15.14

Added a new documentation page describing how to implement custom bijectors (this release contains no code changes; it only exists to make sure that the 'stable' docs are updated).

# 0.15.13

Exports extra functionality that should probably have been exported, namely `ordered`, `isinvertible`, and `columnwise`, from Bijectors.jl.

The docs have been thoroughly restructured.

# 0.15.12

Improved implementation of the Enzyme rule for `Bijectors.find_alpha`.

# 0.15.11

Bijectors for ProductNamedTupleDistribution are now implemented.

`Bijectors.output_size` is now exported. This function provides information about the size of transformed variables. There are two main invocations:

  - `output_size(b, input_size::Tuple)` returns the size of the output of `b`, given an input that has size `input_size`.
  - `output_size(b, dist::Distribution)` returns the size of the output of `b`, given an input sampled from distribution `dist`. For most distributions this is implemented by calling `output_size(b, size(dist))`; however, ProductNamedTupleDistribution does not implement `size`, so this method is necessary.
