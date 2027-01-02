# This file provides bijectors for continuous univariate distributions which have support
# over arbitrary ranges `(a, b)`. In general, this file has to handle possibly infinite
# values. The reason for this is because of type stability: we can't, for example, return to
# a different bijector type in case we find that the bounds are infinite (which can only be
# determined at runtime). So there is some element of code repetition here: the case where
# both bounds are infinite is the same as `TypedIdentity`, and the case where only the upper
# bound is infinite is the same as `Exp` and `Log`.

using LogExpFunctions: logit, logistic, log1pexp

"""
    Truncate(a, b) <: ScalarToScalarBijector

Callable struct, defined such that `(::Truncate(a, b))(x)` converts `x` from `(-Inf, Inf)`
to `(a, b)`.
"""
struct Truncate{L<:Real,U<:Real} <: ScalarToScalarBijector
    lower::L
    upper::U
end
B.is_monotonically_increasing(t::Truncate) = !B.is_monotonically_decreasing(t)
B.is_monotonically_decreasing(t::Truncate) = !isfinite(t.lower) && isfinite(t.upper)
function (t::Truncate)(y::Real)
    lbounded, ubounded = isfinite(t.lower), isfinite(t.upper)
    return if lbounded && ubounded
        # Once `logistic(y)` saturates, rounding can push the result past a bound, and
        # ForwardDiff orders a `Dual` equal to a bound by its derivative.
        B._clamp(((t.upper - t.lower) * logistic(y)) + t.lower, t.lower, t.upper)
    elseif lbounded
        exp(y) + t.lower
    elseif ubounded
        t.upper - exp(y)
    else
        y
    end
end
function with_logabsdet_jacobian(t::Truncate, y::Real)
    lbounded, ubounded = isfinite(t.lower), isfinite(t.upper)
    return if lbounded && ubounded
        bma = t.upper - t.lower
        res = B._clamp((bma * logistic(y)) + t.lower, t.lower, t.upper)
        # Bijectors uses this:
        #    absy = abs(y)
        #    return log(bma) - absy - (2 * log1pexp(-absy))
        # but I checked and this is not any more numerically stable.
        logjac = log(bma) + y - (2 * log1pexp(y))
        res, logjac
    elseif lbounded
        exp(y) + t.lower, y
    elseif ubounded
        t.upper - exp(y), y
    else
        y, zero(y)
    end
end
inverse(t::Truncate) = Untruncate(t.lower, t.upper)

"""
   Untruncate(a, b) <: ScalarToScalarBijector

Callable struct, defined such that `(::Untruncate(a, b))(x)` maps a scalar `x` from `(a, b)`
to `(-Inf, Inf)`.

This is the appropriate scalar-to-scalar bijector for distributions which have support over
`(a, b)`.

!!! warning
    This does not check whether the input is a scalar in `(a, b)`.
"""
struct Untruncate{L<:Real,U<:Real} <: ScalarToScalarBijector
    lower::L
    upper::U
end
B.is_monotonically_increasing(t::Untruncate) = !B.is_monotonically_decreasing(t)
B.is_monotonically_decreasing(t::Untruncate) = !isfinite(t.lower) && isfinite(t.upper)
function (u::Untruncate)(x::Real)
    lbounded, ubounded = isfinite(u.lower), isfinite(u.upper)
    return if lbounded && ubounded
        logit((x - u.lower) / (u.upper - u.lower))
    elseif lbounded
        log(x - u.lower)
    elseif ubounded
        log(u.upper - x)
    else
        x
    end
end
function with_logabsdet_jacobian(u::Untruncate, x::Real)
    lbounded, ubounded = isfinite(u.lower), isfinite(u.upper)
    return if lbounded && ubounded
        bma = u.upper - u.lower
        xma = x - u.lower
        xma_over_bma = xma / bma
        logit(xma_over_bma), -log(xma_over_bma * (u.upper - x))
    elseif lbounded
        log_xma = log(x - u.lower)
        log_xma, -log_xma
    elseif ubounded
        log_bmx = log(u.upper - x)
        log_bmx, -log_bmx
    else
        x, zero(x)
    end
end
inverse(u::Untruncate) = Truncate(u.lower, u.upper)

# This is the fallback option for all other univariate continuous distributions.
function VectorBijectors.scalar_to_scalar_bijector(d::D.ContinuousUnivariateDistribution)
    return Untruncate(minimum(d), maximum(d))
end
