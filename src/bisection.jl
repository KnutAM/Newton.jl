"""
    Bisection(left, right)

Finite, ordered bounds for a safeguarded scalar Newton solve. The endpoint
residuals determine the orientation of the bracket for each solve.
"""
struct Bisection{T<:AbstractFloat}
    left::T
    right::T
    function Bisection(left::Real, right::Real)
        a, b = promote(float(left), float(right))
        check_no_dual(a)
        check_no_dual(b)
        isfinite(a) && isfinite(b) && a < b ||
            throw(ArgumentError("Bisection needs finite bounds with left < right"))
        return new{typeof(a)}(a, b)
    end
end

"""
    newtonsolve(rf, bounds::Bisection; tol=1.e-6, maxiter=100, [logger])

Find a scalar root in `bounds` using Newton steps safeguarded by bisection.
The endpoint residuals must have opposite signs unless an endpoint is an
exact root. Both increasing and decreasing crossings are supported. `tol`
is the absolute residual tolerance.

Returns `x, drdx, converged`, with `drdx` evaluated at `x`.
"""
function newtonsolve(rf::F, bounds::Bisection;
        tol=1.e-6, maxiter=100, logger=default_logger(bounds.left)) where F
    maxiter > 0 || throw(ArgumentError("maxiter must be positive"))
    reset_logger!(logger)

    x_left, x_right = bounds.left, bounds.right
    r_left, r_right = rf.((x_left, x_right))
    check_no_dual.((r_left, r_right))
    all(isfinite, (r_left, r_right)) || throw(ArgumentError("Bisection endpoint residuals must be finite"))

    x = if iszero(r_left)
        x_left
    elseif iszero(r_right)
        x_right
    else
        same_sign(r_left, r_right) &&
            throw(ArgumentError("Bisection endpoint residuals must have opposite signs"))
        midpoint(x_left, x_right)
    end
    
    previous_step = x_right - x_left
    local drdx
    for i in 1:maxiter
        r, drdx = _value_jacobian(rf, x)
        check_no_dual(r)
        err = abs(r)
        update_logger!(logger, err, r, x, drdx)
        isfinite(r) || break

        # drdx=Int => step = 0, not valid, so do bisection to progress
        # drdx=0 => step = ±Inf => bisection will happen anyways
        step = isfinite(drdx) ? r / drdx : oftype(x, Inf)

        if real(err) < tol
            return x, drdx, true
        end
        i == maxiter && break

        if same_sign(r, r_left)
            x_left = x
        else
            x_right = x
        end

        x_trial = x - step
        if !(x_left < x_trial < x_right) || abs(step) > previous_step / 2
            x_trial = midpoint(x_left, x_right)
        end
        x_left < x_trial < x_right || break
        previous_step = abs(x_trial - x)
        x = x_trial
    end

    report_logger(logger)
    return x, drdx, false
end

same_sign(a, b) = signbit(a) == signbit(b)
midpoint(a, b) = a / 2 + b / 2
