# `VectorBijectors.test_all` samples from the distribution, so it does not reach the values
# of `y` where `logistic(y)` rounds to 0 or 1.

@testset "VectorBijectors.Truncate at y=$y0 with bounds $bounds" for bounds in (
        (0.0, 1.0), (-0.1, 0.2)
    ),
    y0 in (-40.0, 40.0)

    lower, upper = bounds
    t = Bijectors.VectorBijectors.Truncate(lower, upper)
    for y in (y0, ForwardDiff.Dual(y0, 1.0), ForwardDiff.Dual(y0, -1.0))
        x, logjac = with_logabsdet_jacobian(t, y)
        @test lower <= x <= upper
        @test lower <= t(y) <= upper
        @test ForwardDiff.partials(logjac) ≈ -tanh(y0 / 2) * ForwardDiff.partials(y)
    end
end
