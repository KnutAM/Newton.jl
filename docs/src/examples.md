# Examples

## Bisection solver
```@example
using Newton: newtonsolve, FullLogger, Bisection
import CairoMakie as Plt

rf(x) = x^3 - 2x^2 + 1.2

logger_a = FullLogger(1.0)
logger_b = FullLogger(1.0)
logger_c = FullLogger(1.0)
x, drdx, converged = newtonsolve(rf, -0.5; logger = logger_a)
x, drdx, converged = newtonsolve(rf, 0.5; logger = logger_b)
x, drdx, converged = newtonsolve(rf, Bisection(-1.0, 20.0); logger = logger_c)

# Plot
fig = Plt.Figure(size = (1000, 400))
ax0 = Plt.Axis(fig[1, 3]; title = "rf(x)", xlabel = "x")
xv = range(-1, 2, 101)
Plt.lines!(ax0, xv, rf.(xv))
ax1 = Plt.Axis(fig[1:2,1]; yscale = log10, title = "residual", xlabel = "iteration")
Plt.lines!(ax1, abs.(logger_a.residuals))
Plt.lines!(ax1, abs.(logger_b.residuals))
Plt.lines!(ax1, abs.(logger_c.residuals))
ax2 = Plt.Axis(fig[1:2,2]; title = "x values", xlabel = "iteration")
Plt.lines!(ax2, logger_a.unknowns; label = "Standard, x0 = -0.5")
Plt.lines!(ax2, logger_b.unknowns; label = "Standard, x0 = +0.5")
Plt.lines!(ax2, logger_c.unknowns; label = "Bisection(-1, 20)")
Plt.lines!(ax2, [1, 100], [1, 1] * x; color = :black, linestyle = :dash, label = "solution")
Plt.Legend(fig[2,3], ax2)
fig
```