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
    newtonsolve(rf, bounds::Bisection; tol=1.e-6, rtol=0, maxiter=100, [logger])

Find a scalar root in `bounds` using Newton steps safeguarded by bisection.
The endpoint residuals must have opposite signs unless an endpoint is an
exact root. Both increasing and decreasing crossings are supported. `tol`
is the absolute residual tolerance. A positive `rtol` also requires a small
bracket width or estimated Newton correction relative to the root magnitude.

Returns `x, drdx, converged`, with `drdx` evaluated at `x`.
"""
function newtonsolve(rf::F, bounds::Bisection;
        tol=1.e-6, rtol=0, maxiter=100, logger=default_logger(bounds.left)) where F
    maxiter > 0 || throw(ArgumentError("maxiter must be positive"))
    reset_logger!(logger)

    left, right = bounds.left, bounds.right
    r_left, r_right = rf(left), rf(right)
    check_no_dual(r_left)
    check_no_dual(r_right)
    isfinite(r_left) && isfinite(r_right) ||
        throw(ArgumentError("Bisection endpoint residuals must be finite"))

    (x, converged) = if abs(r_left) < tol
        left, true
    elseif abs(r_right) < tol
        right, true
    else
        same_sign(r_left, r_right) &&
            throw(ArgumentError("Bisection endpoint residuals must have opposite signs"))
        midpoint(left, right), false
    end
    converged && return x, _value_jacobian(rf, x)[2], true

    previous_step = right - left
    local drdx
    for i in 1:maxiter
        r, drdx = _value_jacobian(rf, x)
        check_no_dual(r)
        err = abs(r)
        update_logger!(logger, err, r, x, drdx)
        isfinite(r) || break

        step = isfinite(drdx) && !iszero(drdx) ? r / drdx : oftype(x, Inf)
        xtol = rtol * abs(x)
        if iszero(r) || (err < tol && (iszero(rtol) || min(abs(step), right - left) <= xtol))
            return x, drdx, true
        end
        i == maxiter && break

        if samesign(r, r_left)
            left = x
        else
            right = x
        end

        trial = x - step
        if !(left < trial < right) || abs(step) > previous_step / 2
            trial = midpoint(left, right)
        end
        left < trial < right || break
        previous_step = abs(trial - x)
        x = trial
    end

    report_logger(logger)
    return x, drdx, false
end


same_sign(a, b) = signbit(a) == signbit(b)
midpoint(left, right) = left/2 + right/2
