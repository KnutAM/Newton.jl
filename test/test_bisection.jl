using Newton: Bisection, StandardLogger

@testset "bisection" begin
    @testset "Typical bisection case" begin
        rf(x) = x^3 - 2x^2 + 1.2
        tol = 1e-6
        x, drdx, converged = newtonsolve(rf, Bisection(-1.0, 2); tol, maxiter = 10)
        @test converged
        @test abs(rf(x)) < tol
        @test drdx ≈ gradient(rf, x)

        # Make it fail (few iters)
        logger = StandardLogger(1.0)
        x, drdx, converged = newtonsolve(rf, Bisection(-1.0, 2); maxiter = 2, logger)
        @test !converged
        @test length(logger.residuals) == 2
    end

    bounds = Newton.Bisection(0.0, 1.0)
    @testset "Validate the bracket before accepting an endpoint" begin
        # Exact endpoints first
        for (xsol, f) in ((0.0, x -> x), (1.0, x -> x - 1))
            x, drdx, converged = newtonsolve(f, bounds)
            @test converged
            @test x == xsol
            @test drdx ≈ 1
        end

        # Both endpoints are below the default tolerance, but there is no root.
        @test_throws ArgumentError newtonsolve(x -> 1e-7 + zero(x), bounds)

        # The left endpoint is below the default tolerance, but the root is interior.
        x, drdx, converged = newtonsolve(x -> 1e-7 - x, bounds)
        @test converged
        @test isapprox(x, 1e-7; rtol=1e-8, atol=0)
        @test drdx == -1.0
    end

end