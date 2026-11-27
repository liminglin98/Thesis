##
using CSV, DataFrames
using Statistics
using Plots
using Dates
using Printf
using Random, Distributions
using LinearAlgebra
using Serialization

include(joinpath(@__DIR__, "common.jl"))
##
# =============================================================================
# BVAR with Minnesota Prior (Giannone, Lenza & Primiceri 2015)
# 7-variable system — monthly Chinese macro data
# Variables: gdp_yoy, ip_yoy, cpi_yoy, cmpi, m2_yoy, reer_yoy, usip_yoy
# Lags: p = 6  |  Wold horizon: H = 120
# =============================================================================

# ── Helper functions ─────────────────────────────────────────────────────────

function check_stability(A_list::Vector{Matrix{Float64}})
    p_loc = length(A_list)
    n_loc = size(A_list[1], 1)
    F = zeros(n_loc * p_loc, n_loc * p_loc)
    for L in 1:p_loc
        F[1:n_loc, (L-1)*n_loc+1 : L*n_loc] = A_list[L]
    end
    if p_loc > 1
        F[n_loc+1:end, 1:n_loc*(p_loc-1)] = Matrix(I, n_loc*(p_loc-1), n_loc*(p_loc-1))
    end
    ev = eigvals(F)
    max_mod = maximum(abs.(ev))
    println(@sprintf("\nCompanion matrix max eigenvalue modulus: %.4f  %s",
        max_mod, max_mod >= 1.0 ? "⚠ NOT STABLE" : "✓ Stable"))
    return ev
end

function compute_wold(A_list::Vector{Matrix{Float64}}, H::Int)
    p_loc = length(A_list)
    n_loc = size(A_list[1], 1)
    Psi = Matrix{Float64}[Matrix(I, n_loc, n_loc)]
    for h in 1:H
        Psi_h = zeros(n_loc, n_loc)
        for j in 1:min(h, p_loc)
            Psi_h .+= A_list[j] * Psi[h - j + 1]
        end
        push!(Psi, Psi_h)
    end
    return Psi
end

function compute_residuals_ltp(Y::Matrix{Float64}, A_list, c::Vector{Float64})
    T_loc, n_loc = size(Y)
    p_loc = length(A_list)
    resids = zeros(T_loc - p_loc, n_loc)
    for t in p_loc+1:T_loc
        y_hat = copy(c)
        for j in 1:p_loc
            y_hat .+= A_list[j] * Y[t - j, :]
        end
        resids[t - p_loc, :] = Y[t, :] - y_hat
    end
    return resids
end

function forecast_from(Y::Matrix{Float64}, A_list, c::Vector{Float64},
                       start_idx::Int, H_fc::Int)
    p_loc = length(A_list)
    history = [Y[start_idx - j + 1, :] for j in 1:p_loc]
    fc = zeros(H_fc, size(Y, 2))
    for h in 1:H_fc
        y_hat = copy(c)
        for j in 1:p_loc
            y_hat .+= A_list[j] * history[j]
        end
        fc[h, :] = y_hat
        pushfirst!(history, y_hat)
        pop!(history)
    end
    return fc
end

# ── CMPI artifact names ──────────────────────────────────────────────────────
const LTP_DATA_FILE = "china_longterm_data_cmpi.csv"
const BVAR_RESULTS_FILE = "bvar_results_cmpi.jls"

function cmpi_artifact_name(base::String)
    root, ext = splitext(base)
    return "$(root)_cmpi$(ext)"
end

# ── Load data once ───────────────────────────────────────────────────────────
df_raw = CSV.read(joinpath(DERIVED_DIR, LTP_DATA_FILE), DataFrame)
df_raw.date = Date.(df_raw.date)
sort!(df_raw, :date)

##
# ── Loop over sample periods ────────────────────────────────────────────────

for s in SAMPLES

println("\n", "="^70)
println("  LTP — Sample: $(s.start_date) to $(s.end_date)  [$(s.label)]")
println("="^70)

DIAG_DIR  = diagnostics_dir(s.label)
INTER_DIR = intermediate_dir(s.label)

var_syms  = [:realgdp_monthly_yoy, :IP_yoy, :cpi, :cmpi, :M2_growth, :reer_yoy, :US_IP_yoy]
var_labels = ["Real GDP", "IP", "CPI", "CMPI", "M2", "REER", "US IP"]
n = length(var_syms)

df_est = dropmissing(df_raw, var_syms)
df_est = sort(df_est, :date)
df_est = filter(r -> r.date >= s.start_date && r.date <= s.end_date, df_est)

T_full  = nrow(df_est)
Y_full  = Matrix{Float64}(df_est[:, var_syms])
dates_full = df_est.date

p = 6    # lags (Miranda-Agrippino et al. 2025)
H = 120  # Wold MA horizon (10 years)

# ── COVID dummies (only if sample includes COVID period) ─────────────────
covid_dates_all = [Date(2020,1,1), Date(2020,2,1), Date(2020,3,1), Date(2020,4,1),
                   Date(2021,1,1), Date(2021,2,1), Date(2021,3,1)]  # 2021 Q1: lockdown base effect
covid_dates = filter(d -> d >= s.start_date && d <= s.end_date, covid_dates_all)
n_covid = length(covid_dates)

# ── Build VAR regressor matrix ───────────────────────────────────────────
Teff = T_full - p
Y_dep = Y_full[p+1:end, :]
dates_est = dates_full[p+1:end]

k = 1 + n * p + n_covid

X = zeros(Teff, k)
X[:, 1] .= 1.0
for L in 1:p
    X[:, 1 + (L-1)*n+1 : 1 + L*n] = Y_full[p+1-L:end-L, :]
end
for (ci, cd) in enumerate(covid_dates)
    col = 1 + n*p + ci
    for t in 1:Teff
        X[t, col] = (dates_est[t] == cd) ? 1.0 : 0.0
    end
end

println(@sprintf("Variables:  %d", n))
println(@sprintf("Lags:       %d", p))
if n_covid > 0
    println(@sprintf("COVID dummies: %s", join(string.(covid_dates), ", ")))
end
println(@sprintf("Sample:     %s — %s  (Teff = %d)", dates_est[1], dates_est[end], Teff))
println(@sprintf("Regressors per equation: %d", k))

# ── OLS baseline ─────────────────────────────────────────────────────────
B_ols  = X \ Y_dep
U_ols  = Y_dep - X * B_ols
sigma2_ols = vec(var(U_ols, dims=1))

println("\nOLS residual std by variable:")
for j in 1:n
    println(@sprintf("  %-18s  %.4f", var_labels[j], sqrt(sigma2_ols[j])))
end

# ── Minnesota prior ──────────────────────────────────────────────────────
λ = 0.2
d = 1.0

B0 = zeros(k, n)
for j in 1:n
    B0[1 + j, j] = 1.0
end

Omega_diag = zeros(k, n)
for j in 1:n
    Omega_diag[1, j] = 100.0 * sigma2_ols[j]
    for L in 1:p
        for i in 1:n
            row = 1 + (L-1)*n + i
            Omega_diag[row, j] = (λ / L^d)^2 * (sigma2_ols[j] / sigma2_ols[i])
        end
    end
    for ci in 1:n_covid
        Omega_diag[1 + n*p + ci, j] = 100.0 * sigma2_ols[j]
    end
end

# ── Posterior ─────────────────────────────────────────────────────────────
B_post = zeros(k, n)
V_post = Vector{Matrix{Float64}}(undef, n)

XtX = X' * X

for j in 1:n
    Omega_j_inv = Diagonal(1.0 ./ Omega_diag[:, j])
    V_j_inv     = Omega_j_inv + XtX
    V_j         = Symmetric(inv(V_j_inv))
    b_j         = V_j * (Omega_j_inv * B0[:, j] + X' * Y_dep[:, j])
    B_post[:, j] = b_j
    V_post[j]    = Matrix(V_j)
end

U_post   = Y_dep - X * B_post
Sigma_u  = (U_post' * U_post) / Teff

println("\nPosterior Σ diagonal (residual variances):")
for j in 1:n
    println(@sprintf("  %-18s  %.6f", var_labels[j], Sigma_u[j,j]))
end

# ── Companion-form lag matrices ──────────────────────────────────────────
A_list = get_lag_matrices(B_post, n, p)
c_vec  = B_post[1, :]

# ── Stability check ─────────────────────────────────────────────────────
eigenvalues = check_stability(A_list)

# ── Wold MA coefficients ────────────────────────────────────────────────
Psi = compute_wold(A_list, H)

println("\nWold diagonal decay check (Ψ_h[j,j]):")
println(@sprintf("  %-18s  %8s  %8s  %8s  %8s  %8s",
    "Variable", "h=0", "h=12", "h=24", "h=60", "h=120"))
for j in 1:n
    println(@sprintf("  %-18s  %+8.4f  %+8.4f  %+8.4f  %+8.4f  %+8.4f",
        var_labels[j],
        Psi[1][j,j], Psi[13][j,j], Psi[25][j,j], Psi[61][j,j], Psi[121][j,j]))
end

# ── Reduced-form residuals ───────────────────────────────────────────────
residuals = compute_residuals_ltp(Y_full, A_list, c_vec)

# ── Multi-step forecast / interpolation diagnostic ──────────────────────
if s.label == "2025"
    # Full-sample run: compare the model's 2023-2025 recursive path against
    # realized data inside the sample instead of extrapolating beyond 2025.
    fc_start = Date(2023, 1, 1)
    fc_end = Date(2025, 12, 1)
    fc_start_idx = findfirst(d -> d >= fc_start, dates_full)
    H_fc = length(fc_start:Month(1):fc_end)
    fc = forecast_from(Y_full, A_list, c_vec, fc_start_idx - 1, H_fc)
    fc_dates = [fc_start + Month(h - 1) for h in 1:H_fc]
    fc_title = "GDP YoY: In-Sample Fit & 2023-2025 Recursive Path ($(s.label))"
else
    H_fc = 24
    fc = forecast_from(Y_full, A_list, c_vec, T_full, H_fc)
    fc_dates = [dates_full[end] + Month(h) for h in 1:H_fc]
    fc_title = "GDP YoY: In-Sample Fit & $(H_fc)-Month Forecast ($(s.label))"
end

# ── Plots ────────────────────────────────────────────────────────────────
##
p_wold = plot(0:H, [Psi[h+1][1,1] for h in 0:H],
    label=var_labels[1], linewidth=1.5,
    xlabel="Horizon (months)", ylabel="Ψ_h[j,j]",
    title="Wold Coefficient Diagonal Decay ($(s.label))")
for j in 2:n
    plot!(p_wold, 0:H, [Psi[h+1][j,j] for h in 0:H], label=var_labels[j], linewidth=1.5)
end
hline!([0], color=:black, linestyle=:dash, alpha=0.4, label="")
display(p_wold)
savefig(p_wold, joinpath(DIAG_DIR, cmpi_artifact_name("bvar_wold_decay.png")))
##
p_resid_plots = []
for j in 1:n
    plt = plot(dates_est, residuals[:, j],
        label="", color=:steelblue, linewidth=0.8,
        xlabel="Date", ylabel="Residual",
        title=var_labels[j])
    hline!([0], color=:black, linestyle=:dash, alpha=0.5, label="")
    push!(p_resid_plots, plt)
end
n_cols = 3
n_rows = ceil(Int, n / n_cols)
p_resid = plot(p_resid_plots...,
    layout=(n_rows, n_cols),
    size=(380*n_cols, 280*n_rows),
    plot_title="BVAR Reduced-Form Residuals ($(s.label))")
display(p_resid)
savefig(p_resid, joinpath(DIAG_DIR, cmpi_artifact_name("bvar_residuals.png")))
##
gdp_idx = 1
p_gdp = plot(dates_est, Y_dep[:, gdp_idx],
    label="Actual", color=:black, linewidth=1.5,
    xlabel="Date", ylabel="% YoY",
    title=fc_title)
plot!(p_gdp, dates_est, X * B_post[:, gdp_idx],
    label="Fitted (BVAR)", color=:blue, linestyle=:dash, linewidth=1.5)
actual_fc = dropmissing(df_raw, [:date, :realgdp_monthly_yoy])
actual_fc = filter(r -> r.date >= fc_dates[1] && r.date <= fc_dates[end], actual_fc)
if nrow(actual_fc) > 0
    plot!(p_gdp, actual_fc.date, actual_fc.realgdp_monthly_yoy,
        label="Actual (forecast period)", color=:black, linestyle=:dash,
        linewidth=1.5)
end
plot!(p_gdp, fc_dates, fc[:, gdp_idx],
    label="Forecast", color=:red, linestyle=:solid,
    linewidth=2)
hline!([0], color=:gray, linestyle=:dot, alpha=0.5, label="")
display(p_gdp)
savefig(p_gdp, joinpath(DIAG_DIR, cmpi_artifact_name("bvar_gdp_forecast.png")))

cpi_idx = 3
# Match Counterfactual_cmpi.jl: the baseline path used in the counterfactuals
# is a recursive forecast starting from the last observed month before 2023.
cpi_forecast_start = Date(2023, 1, 1)
cpi_forecast_end = s.label == "2025" ? s.end_date : maximum(df_raw.date)
H_cpi = max(0, length(cpi_forecast_start:Month(1):cpi_forecast_end))
cpi_fitted = X * B_post[:, cpi_idx]
cpi_plot_start = Date(2002, 1, 1)
actual_cpi = dropmissing(df_raw, [:date, :cpi])
actual_cpi = filter(r -> r.date >= cpi_plot_start && r.date <= cpi_forecast_end, actual_cpi)

cpi_fitted_df = DataFrame(date=dates_est, cpi_predicted=cpi_fitted)
cpi_fitted_df = filter(r -> r.date < cpi_forecast_start, cpi_fitted_df)
cpi_pred_parts = [cpi_fitted_df]
cpi_forecast_only = DataFrame(date=Date[], cpi_predicted=Float64[])
if H_cpi > 0
    cpi_forecast_anchor_idx = findlast(d -> d < cpi_forecast_start, dates_full)
    if isnothing(cpi_forecast_anchor_idx) || cpi_forecast_anchor_idx < p
        error("Cannot build CPI counterfactual-baseline forecast from $(cpi_forecast_start)")
    end
    cpi_fc = forecast_from(Y_full, A_list, c_vec, cpi_forecast_anchor_idx, H_cpi)
    cpi_fc_dates = [cpi_forecast_start + Month(h - 1) for h in 1:H_cpi]
    cpi_forecast_only = DataFrame(
        date=cpi_fc_dates,
        cpi_predicted=cpi_fc[:, cpi_idx],
    )
    push!(cpi_pred_parts, cpi_forecast_only)
end
cpi_pred_df = vcat(cpi_pred_parts...)
cpi_pred_df = filter(r -> r.date >= cpi_plot_start && r.date <= cpi_forecast_end, cpi_pred_df)

cpi_plot_df = leftjoin(
    DataFrame(date=sort(unique(vcat(actual_cpi.date, cpi_pred_df.date)))),
    actual_cpi[:, [:date, :cpi]],
    on=:date,
)
cpi_plot_df = leftjoin(cpi_plot_df, cpi_pred_df, on=:date)
rename!(cpi_plot_df, :cpi => :cpi_actual)
sort!(cpi_plot_df, :date)
CSV.write(joinpath(DIAG_DIR, cmpi_artifact_name("cpi_forecast_vs_actual_until_2026.csv")), cpi_plot_df)

actual_for_plot = dropmissing(cpi_plot_df, [:cpi_actual])
predicted_for_plot = dropmissing(cpi_plot_df, [:cpi_predicted])

p_cpi = plot(actual_for_plot.date, actual_for_plot.cpi_actual,
    label="Actual CPI", color=:black, linewidth=2,
    xlabel="Date", ylabel="% YoY",
    title="CPI YoY: Actual vs $(s.label)-Sample BVAR Baseline (2002-2026)")
plot!(p_cpi, predicted_for_plot.date, predicted_for_plot.cpi_predicted,
    label="Predicted CPI", color=:red, linewidth=2)
if nrow(cpi_forecast_only) > 0
    plot!(p_cpi, cpi_forecast_only.date, cpi_forecast_only.cpi_predicted,
        label="Counterfactual baseline from 2023", color=:red, linewidth=2, linestyle=:dash)
end
hline!(p_cpi, [0], color=:gray, linestyle=:dot, alpha=0.5, label="")
display(p_cpi)
savefig(p_cpi, joinpath(DIAG_DIR, cmpi_artifact_name("cpi_forecast_vs_actual_until_2026.png")))
##
# ── Save results ─────────────────────────────────────────────────────────
results = Dict(
    "A_list"         => A_list,
    "c"              => c_vec,
    "Sigma_u"        => Sigma_u,
    "Psi"            => Psi,
    "residuals"      => residuals,
    "variable_names" => var_labels,
    "dates"          => dates_est,
    "p"              => p,
    "H"              => H,
)
serialize(joinpath(INTER_DIR, BVAR_RESULTS_FILE), results)
println("\nResults saved to $(joinpath(INTER_DIR, BVAR_RESULTS_FILE))")

end  # for s in SAMPLES
