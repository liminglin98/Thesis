##
# =============================================================================
# COUNTERFACTUAL HISTORICAL SCENARIOS — LOSS FUNCTION APPROACH
# =============================================================================
#
# Following Wolf et al. (2025) — loss function counterfactual
#
# Method: minimize weighted loss L with anchored FR007 smoothing, solved in closed form.
#   L = λ_π ‖π - π*‖² + λ_y ‖y - y*‖² + λ_i ‖D_anch i - d_anchor‖² + λ_e ‖E_m ν‖²   (policy-induced REER y/y deviation from baseline)
#   (e = REER YoY, already a change measure; target 0 = no y/y appreciation/depreciation)
#
# Three targeting rules (all include anchored FR007 smoothing):
#   1. CPI only:          λ_π=1, λ_y=0, λ_i=1, λ_e=0
#   2. CPI + GDP:         λ_π=1, λ_y=1, λ_i=1, λ_e=0
#   3. CPI + GDP + REER:  λ_π=1, λ_y=1, λ_i=1, λ_e=1
#
# Year configurations (counterfactual start → estimation sample):
#   cfctl 2023 → sample 2022   (pre-deflation IRFs)
#   cfctl 2023 → sample 2025   (full-sample IRFs)
#
# =============================================================================

using LinearAlgebra, Statistics, Printf, Dates, Serialization, Plots, SparseArrays
import OSQP
using CSV, DataFrames

include(joinpath(@__DIR__, "common.jl"))

# =============================================================================
# 1) VARIABLE INDEX MAPPINGS
# =============================================================================

# BVAR ordering (LTP.jl): 7 variables
#   1: Real GDP YoY   2: IP YoY   3: CPI YoY   4: FR007
#   5: M2 YoY         6: REER YoY 7: US IP YoY
const gdp_idx   = 1
const ip_idx    = 2
const cpi_idx   = 3
const fr007_idx = 4
const reer_idx  = 6

# IRF ordering (RRShocks/HFIShocks): 5 variables
#   1: GDP   2: CPI   3: FR007   4: REER   5: IP
const irf_gdp_idx   = 1
const irf_cpi_idx   = 2
const irf_fr007_idx = 3
const irf_reer_idx  = 4
const irf_ip_idx    = 5

# =============================================================================
# 2) LOAD ACTUAL DATA (full sample, for overlay on all plots)
# =============================================================================

_df = CSV.read(joinpath(DERIVED_DIR, "china_longterm_data.csv"), DataFrame)
_df.date = Date.(_df.date); sort!(_df, :date)
_syms = [:realgdp_monthly_yoy, :IP_yoy, :cpi, :FR007, :M2_growth, :reer_yoy, :US_IP_yoy]
_df = dropmissing(_df, _syms)
const dates_actual = _df.date
const Y_actual     = Matrix{Float64}(_df[:, _syms])

# =============================================================================
# 3) SHARED FUNCTIONS
# =============================================================================

function forecast_from_date(Y, A_list, c, start_idx, H_fc)
    p_loc = length(A_list); n_loc = size(Y, 2)
    history = [Y[start_idx - j + 1, :] for j in 1:p_loc]
    fc = zeros(H_fc, n_loc)
    for h in 1:H_fc
        y_hat = copy(c)
        for j in 1:min(p_loc, length(history)); y_hat .+= A_list[j] * history[j]; end
        fc[h, :] = y_hat
        pushfirst!(history, y_hat); pop!(history)
    end
    return fc
end

function cpi_target_for_year(yr::Int)
    yr <= 2024 ? 3.0 : 2.0
end

function gdp_target_for_year(yr::Int)
    yr == 2021 ? 6.0 : 5.0
end

function announced_target_year(d::Date)
    month(d) >= 3 ? year(d) : year(d) - 1
end

function cpi_target_for_date(d::Date)
    cpi_target_for_year(announced_target_year(d))
end

function gdp_target_for_date(d::Date)
    gdp_target_for_year(announced_target_year(d))
end

# Shock timing.
#   "date0" (default, the specification in the paper): as in Caravello-McKay-Wolf, all policy
#       shocks are dated at the first counterfactual month, one per identified series; no
#       shock-size penalty in the main solve.
#   "sequence": a new shock in every month of the window, with the penalty. Not used in the
#       paper; run with SHOCK_TIMING=sequence, outputs go to outputs/robustness/sequence_shocks/.
const SHOCK_TIMING = get(ENV, "SHOCK_TIMING", "date0")
@assert SHOCK_TIMING in ("date0", "sequence")
const DATE0 = SHOCK_TIMING == "date0"
n_shock_dates(window::Int) = DATE0 ? 1 : window

# The loss is evaluated over the counterfactual window plus POST_WINDOW extra months, so that
# effects after the window still count. Only the window is reported.
const POST_WINDOW = 12
# Shock-size penalty λ_ν ‖ν ./ σ‖² (σ: s.d. of the identified shock, unit_shock_sd).
# PENALTY is the weight used in the penalised robustness solve.
const PENALTY = 1.0
const LAMBDA_NU = DATE0 ? 0.0 : PENALTY

# T_hor rows (months evaluated) × S columns (shock dates; S = T_hor by default).
function build_transmission_map(irf_col::Vector{Float64}, T_hor::Int, S::Int=T_hor)
    M = zeros(T_hor, S)
    for s in 1:S, h in s:T_hor
        lag = h - s + 1
        if lag <= length(irf_col)
            M[h, s] = irf_col[lag]
        end
    end
    return M
end

function build_two_shock_map(irf_col_1::Vector{Float64}, irf_col_2::Vector{Float64},
                             T_hor::Int, S::Int=T_hor)
    hcat(build_transmission_map(irf_col_1, T_hor, S),
         build_transmission_map(irf_col_2, T_hor, S))
end

function build_first_diff_matrix(T_hor::Int)
    D = zeros(T_hor - 1, T_hor)
    for t in 1:T_hor-1
        D[t, t] = -1.0; D[t, t+1] = 1.0
    end
    return D
end

function build_first_diff_matrix_anchored(T_hor::Int)
    # T x T lower-bidiagonal: first row anchors to last historical FR007.
    D = zeros(T_hor, T_hor)
    D[1, 1] = 1.0
    for t in 2:T_hor
        D[t, t-1] = -1.0
        D[t, t]   = 1.0
    end
    return D
end

function cnfctl_flexible(pi_base, y_base, i_base,
                         Pi_m, Y_m, I_m, E_m, IP_m, ip_base,
                         pi_target, y_target, i_hist_last::Float64,
                         λ_pi, λ_y, λ_i, λ_e;
                         e_base::AbstractVector{<:Real}, sign_restrict::Bool=false,
                         ν_scale::Union{Nothing,AbstractVector{<:Real}}=nothing, λ_ν::Real=0.0,
                         n_report::Int=length(pi_base))
    # Inputs may cover the window plus POST_WINDOW months (rows); paths are reported for 1:n_report.
    T = length(pi_base)
    @assert length(e_base) == T
    gap_pi = pi_target .- pi_base
    gap_y  = y_target  .- y_base

    # Anchored FR007 smoothing term:
    # D_anch * i_cnfctl ≈ d_anchor, where
    # d_anchor = [i_hist_last, 0, ..., 0]' enforces continuity at t=1 and smooth changes after.
    D_anch = build_first_diff_matrix_anchored(T)
    d_anchor = vcat([i_hist_last], zeros(T - 1))
    gap_i = d_anchor .- D_anch * i_base
    A_i = D_anch * I_m

    sq_pi = sqrt(λ_pi); sq_y = sqrt(λ_y); sq_i = sqrt(λ_i); sq_e = sqrt(λ_e)

    A_stack = vcat(sq_pi * Pi_m, sq_y * Y_m, sq_i * A_i, sq_e * E_m)
    # REER term penalizes only the policy-induced y/y deviation E_m ν (target 0), i.e.
    # exchange-rate instability created by policy itself; baseline REER movements are not penalized.
    b_stack = vcat(sq_pi * gap_pi, sq_y * gap_y, sq_i * gap_i, sq_e * zeros(T))
    if λ_ν > 0
        @assert ν_scale !== nothing && length(ν_scale) == size(Pi_m, 2)
        A_stack = vcat(A_stack, sqrt(λ_ν) * Matrix(Diagonal(1 ./ ν_scale)))
        b_stack = vcat(b_stack, zeros(length(ν_scale)))
    end

    if sign_restrict
        # A4(b): ease-only. Policy-induced FR007 deviation ≤ 0 in months where baseline CPI < target.
        rows = findall(pi_base .< pi_target)
        nu_tilde, n_bind = solve_ease_only(A_stack, b_stack, I_m[rows, :])
    else
        nu_tilde = A_stack \ b_stack
        n_bind = 0
    end
    pi_cnfctl = pi_base .+ Pi_m * nu_tilde
    y_cnfctl  = y_base  .+ Y_m  * nu_tilde
    i_cnfctl  = i_base  .+ I_m  * nu_tilde
    e_cnfctl  = E_m * nu_tilde   # policy-induced deviation; counterfactual path = e_base .+ e_cnfctl
    ip_cnfctl = ip_base .+ IP_m * nu_tilde

    L_pi = λ_pi * sum((pi_cnfctl .- pi_target).^2)
    L_y  = λ_y  * sum((y_cnfctl  .- y_target).^2)
    L_i  = λ_i  * sum((D_anch * i_cnfctl .- d_anchor).^2)
    L_e  = λ_e  * sum(e_cnfctl.^2)
    L_ν  = λ_ν > 0 ? λ_ν * sum((nu_tilde ./ ν_scale).^2) : 0.0

    R = 1:n_report
    return (pi_cnfctl=pi_cnfctl[R], y_cnfctl=y_cnfctl[R], i_cnfctl=i_cnfctl[R],
            e_cnfctl=e_cnfctl[R], ip_cnfctl=ip_cnfctl[R], nu_tilde=nu_tilde, n_bind=n_bind,
            loss=Dict("total"=>L_pi+L_y+L_i+L_e+L_ν, "pi"=>L_pi, "y"=>L_y, "i"=>L_i, "e"=>L_e, "nu"=>L_ν))
end

# min ‖Aν - b‖²  s.t.  Cν ≤ 0, via OSQP. Returns (ν, number of binding constraints).
function solve_ease_only(A::AbstractMatrix, b::AbstractVector, C::AbstractMatrix)
    size(C, 1) == 0 && return (A \ b, 0)
    P = sparse(triu(Matrix(A' * A)))
    q = -Vector(A' * b)
    m = OSQP.Model()
    OSQP.setup!(m; P=P, q=q, A=sparse(Matrix(C)), l=fill(-Inf, size(C, 1)), u=zeros(size(C, 1)),
                verbose=false, eps_abs=1e-10, eps_rel=1e-10, polish=true, max_iter=200_000)
    r = OSQP.solve!(m)
    string(r.info.status) in ("Solved", "Solved_inaccurate") || error("OSQP status $(r.info.status)")
    ν = r.x
    return (ν, count(>(-1e-6), C * ν))
end

function shift_left_with_zero(v::Vector{Float64})
    T = length(v)
    T == 1 && return [0.0]
    return vcat(v[2:end], 0.0)
end

function cnfctl_flexible_evol(Y, A_list, c,
                              narr_point, hfi_point,
                              fcst_date_idx::Int, fcst_hor::Int,
                              pi_target::Vector{Float64}, y_target::Vector{Float64},
                              λ_pi, λ_y, λ_i, λ_e;
                              σ_narr::Real, σ_hfi::Real, λ_ν::Real=LAMBDA_NU)
    # pi_target / y_target cover fcst_hor + POST_WINDOW months.
    @assert length(pi_target) == fcst_hor + POST_WINDOW
    pi_cf = zeros(fcst_hor)
    y_cf  = zeros(fcst_hor)
    i_cf  = zeros(fcst_hor)
    e_cf  = zeros(fcst_hor)
    ip_cf = zeros(fcst_hor)

    pi_base_roll = zeros(fcst_hor)
    y_base_roll  = zeros(fcst_hor)
    i_base_roll  = zeros(fcst_hor)
    e_base_roll  = zeros(fcst_hor)
    ip_base_roll = zeros(fcst_hor)

    L_pi = 0.0; L_y = 0.0; L_i = 0.0; L_e = 0.0

    prev_pi_base = Float64[]
    prev_y_base  = Float64[]

    max_roll = min(fcst_hor, size(Y, 1) - fcst_date_idx + 1)
    last_res = nothing
    last_base = nothing

    for t_simul in 1:max_roll
        start_idx_t = fcst_date_idx + t_simul - 1
        H_t = fcst_hor - t_simul + 1

        H_x = H_t + POST_WINDOW
        baseline_t = forecast_from_date(Y, A_list, c, start_idx_t - 1, H_x)
        pi_base_t = baseline_t[:, cpi_idx]
        y_base_t  = baseline_t[:, gdp_idx]
        i_base_t  = baseline_t[:, fr007_idx]
        e_base_t  = baseline_t[:, reer_idx]
        ip_base_t = baseline_t[:, ip_idx]

        Pi_t = build_two_shock_map(narr_point[:, irf_cpi_idx],   hfi_point[:, irf_cpi_idx],   H_x, H_t)
        Y_t  = build_two_shock_map(narr_point[:, irf_gdp_idx],   hfi_point[:, irf_gdp_idx],   H_x, H_t)
        I_t  = build_two_shock_map(narr_point[:, irf_fr007_idx], hfi_point[:, irf_fr007_idx], H_x, H_t)
        E_t  = build_two_shock_map(narr_point[:, irf_reer_idx],  hfi_point[:, irf_reer_idx],  H_x, H_t)
        IP_t = build_two_shock_map(narr_point[:, irf_ip_idx],    hfi_point[:, irf_ip_idx],    H_x, H_t)

        pi_target_t = pi_target[t_simul:end]
        y_target_t  = y_target[t_simul:end]
        if t_simul > 1
            # Forecast-revision gap: current baseline minus last-step baseline shifted by one month.
            pi_gap_t = pi_base_t .- prev_pi_base[2:end]
            y_gap_t  = y_base_t  .- prev_y_base[2:end]
            pi_target_t = pi_base_t .+ pi_gap_t
            y_target_t  = y_base_t  .+ y_gap_t
        end

        i_hist_last_t = t_simul == 1 ? Y[start_idx_t - 1, fr007_idx] : i_base_t[1]
        res_t = cnfctl_flexible(pi_base_t, y_base_t, i_base_t,
                                Pi_t, Y_t, I_t, E_t, IP_t, ip_base_t,
                                pi_target_t, y_target_t, i_hist_last_t,
                                λ_pi, λ_y, λ_i, λ_e; e_base=e_base_t,
                                ν_scale=vcat(fill(σ_narr, H_t), fill(σ_hfi, H_t)), λ_ν=λ_ν, n_report=H_t)
        last_res = res_t
        last_base = (pi=pi_base_t, y=y_base_t, i=i_base_t, e=e_base_t, ip=ip_base_t)

        pi_cf[t_simul] = res_t.pi_cnfctl[1]
        y_cf[t_simul]  = res_t.y_cnfctl[1]
        i_cf[t_simul]  = res_t.i_cnfctl[1]
        e_cf[t_simul]  = res_t.e_cnfctl[1]
        ip_cf[t_simul] = res_t.ip_cnfctl[1]

        pi_base_roll[t_simul] = pi_base_t[1]
        y_base_roll[t_simul]  = y_base_t[1]
        i_base_roll[t_simul]  = i_base_t[1]
        e_base_roll[t_simul]  = e_base_t[1]
        ip_base_roll[t_simul] = ip_base_t[1]

        L_pi += res_t.loss["pi"]
        L_y  += res_t.loss["y"]
        L_i  += res_t.loss["i"]
        L_e  += res_t.loss["e"]

        prev_pi_base = pi_base_t
        prev_y_base  = y_base_t
    end

    if max_roll < fcst_hor && last_res !== nothing
        rem = fcst_hor - max_roll
        pi_cf[max_roll+1:end] = last_res.pi_cnfctl[2:rem+1]
        y_cf[max_roll+1:end]  = last_res.y_cnfctl[2:rem+1]
        i_cf[max_roll+1:end]  = last_res.i_cnfctl[2:rem+1]
        e_cf[max_roll+1:end]  = last_res.e_cnfctl[2:rem+1]
        ip_cf[max_roll+1:end] = last_res.ip_cnfctl[2:rem+1]

        pi_base_roll[max_roll+1:end] = last_base.pi[2:rem+1]
        y_base_roll[max_roll+1:end]  = last_base.y[2:rem+1]
        i_base_roll[max_roll+1:end]  = last_base.i[2:rem+1]
        e_base_roll[max_roll+1:end]  = last_base.e[2:rem+1]
        ip_base_roll[max_roll+1:end] = last_base.ip[2:rem+1]
    end

    return (
        pi_cnfctl=pi_cf, y_cnfctl=y_cf, i_cnfctl=i_cf, e_cnfctl=e_cf, ip_cnfctl=ip_cf,
        pi_base_roll=pi_base_roll, y_base_roll=y_base_roll, i_base_roll=i_base_roll,
        e_base_roll=e_base_roll, ip_base_roll=ip_base_roll,
        loss=Dict("total"=>L_pi+L_y+L_i+L_e, "pi"=>L_pi, "y"=>L_y, "i"=>L_i, "e"=>L_e),
    )
end

function rule_slug(lbl::String)
    s = lowercase(lbl)
    s = replace(s, "+" => "plus")
    s = replace(s, r"[^a-z0-9]+" => "_")
    s = replace(s, r"_+" => "_")
    return strip(s, '_')
end

function save_rule_figure(method::String, sample::String, rule_label::String,
                          hist_dates, hist_data, actual_dates_window, actual_data,
                          cnfctl_dates, pi_target, y_target,
                          pi_base, y_base, i_base, e_base, ip_base,
                          pi_cf, y_cf, i_cf, e_cf, ip_cf,
                          out_dir)
    blue  = RGB(0.45, 0.62, 0.70)
    fig = plot(layout=(2, 3), size=(1500, 820), margin=5Plots.mm, plot_titlevspan=0.06,
        plot_title="$(uppercase(method)) | $(rule_label) | sample $(sample)")

    all_plot_dates = vcat(hist_dates, actual_dates_window)
    all_plot_data  = vcat(hist_data, actual_data)

    col_vars = [
        (idx=cpi_idx,  base=pi_base, cf=pi_cf, tgt=pi_target,  ctitle="CPI YoY (%)"),
        (idx=gdp_idx,  base=y_base,  cf=y_cf,  tgt=y_target,   ctitle="Real GDP YoY (%)"),
        (idx=fr007_idx,base=i_base,  cf=i_cf,  tgt=nothing,    ctitle="FR007 (%)"),
        (idx=reer_idx, base=e_base,  cf=(e_base .+ e_cf), tgt=nothing, ctitle="REER YoY (%)"),
        (idx=ip_idx,   base=ip_base, cf=ip_cf, tgt=nothing,    ctitle="IP YoY (%)"),
    ]

    for (sp, cv) in enumerate(col_vars)
        plot!(fig[sp], all_plot_dates, all_plot_data[:, cv.idx], color=:black, lw=2, label=(sp==1 ? "Data" : ""))
        plot!(fig[sp], cnfctl_dates, cv.base, color=:gray, lw=1.5, ls=:dash, label=(sp==1 ? "Forecast" : ""))
        if cv.tgt !== nothing
            plot!(fig[sp], cnfctl_dates, cv.tgt, color=:red, lw=1.5, ls=:dot, label=(sp==1 ? "Target" : ""))
        end
        plot!(fig[sp], cnfctl_dates, cv.cf, color=blue, lw=2.5, label=(sp==1 ? "Counterfact'l" : ""))
        hline!(fig[sp], [0], color=:gray, ls=:dot, alpha=0.3, label="")
        title!(fig[sp], cv.ctitle)
    end
    plot!(fig[6], framestyle=:none, grid=false, legend=false)

    fpath = joinpath(out_dir, "cnfctl_$(method)_$(rule_slug(rule_label))_s$(sample).png")
    savefig(fig, fpath)
    return fpath
end

# Per-draw policy-induced effects, averaged over the window (and over 2025), so that
# bands refer to the average effect rather than month-by-month quantiles.
# Columns: avg ΔCPI, avg ΔCPI in 2025, avg ΔFR007, avg ΔGDP (NaN if the solve failed).
function effect_draws(pi_bx, y_bx, i_bx, ip_bx, narr_draws, hfi_draws, n_draws_irf, fcst_hor,
                      pi_tx, y_tx, i_hist_last, λ_pi, λ_y, λ_i, λ_e;
                      e_base, idx25, sign_restrict::Bool=false, ν_scale, λ_ν)
    Tx = length(pi_bx); R = 1:fcst_hor
    out = fill(NaN, n_draws_irf, 4)
    for d in 1:n_draws_irf
        m(j) = build_two_shock_map(narr_draws[d,:,j], hfi_draws[d,:,j], Tx, n_shock_dates(fcst_hor))
        try
            r = cnfctl_flexible(pi_bx, y_bx, i_bx, m(irf_cpi_idx), m(irf_gdp_idx), m(irf_fr007_idx),
                                m(irf_reer_idx), m(irf_ip_idx), ip_bx, pi_tx, y_tx, i_hist_last,
                                λ_pi, λ_y, λ_i, λ_e; e_base=e_base, sign_restrict=sign_restrict,
                                ν_scale=ν_scale, λ_ν=λ_ν, n_report=fcst_hor)
            dπ = r.pi_cnfctl .- pi_bx[R]
            out[d, :] = [mean(dπ), mean(dπ[idx25]), mean(r.i_cnfctl .- i_bx[R]), mean(r.y_cnfctl .- y_bx[R])]
        catch
        end
    end
    return out
end

function nanquantile(X::Matrix{Float64}, q::Float64)
    [let v = filter(!isnan, X[t,:]); isempty(v) ? NaN : quantile(v, q) end
     for t in 1:size(X,1)]
end

function posterior_bands_flex(pi_base, y_base, i_base, ip_base,
                              narr_draws, hfi_draws, n_draws_irf, fcst_hor,
                              pi_target, y_target, i_hist_last::Float64,
                              λ_pi, λ_y, λ_i, λ_e;
                              e_base::AbstractVector{<:Real}, sign_restrict::Bool=false,
                              ν_scale=nothing, λ_ν::Real=0.0)
    # Baseline/targets may cover fcst_hor + POST_WINDOW rows; shocks on fcst_hor dates.
    Tx = length(pi_base)
    pi_d = zeros(fcst_hor, n_draws_irf)
    y_d  = zeros(fcst_hor, n_draws_irf)
    i_d  = zeros(fcst_hor, n_draws_irf)
    e_d  = zeros(fcst_hor, n_draws_irf)
    ip_d = zeros(fcst_hor, n_draws_irf)
    nv = 0
    for d in 1:n_draws_irf
        Pi_d  = build_two_shock_map(narr_draws[d,:,irf_cpi_idx],   hfi_draws[d,:,irf_cpi_idx],   Tx, n_shock_dates(fcst_hor))
        Y_d   = build_two_shock_map(narr_draws[d,:,irf_gdp_idx],   hfi_draws[d,:,irf_gdp_idx],   Tx, n_shock_dates(fcst_hor))
        I_d   = build_two_shock_map(narr_draws[d,:,irf_fr007_idx], hfi_draws[d,:,irf_fr007_idx], Tx, n_shock_dates(fcst_hor))
        E_d   = build_two_shock_map(narr_draws[d,:,irf_reer_idx],  hfi_draws[d,:,irf_reer_idx],  Tx, n_shock_dates(fcst_hor))
        IP_d  = build_two_shock_map(narr_draws[d,:,irf_ip_idx],    hfi_draws[d,:,irf_ip_idx],    Tx, n_shock_dates(fcst_hor))
        try
            res = cnfctl_flexible(pi_base, y_base, i_base, Pi_d, Y_d, I_d, E_d, IP_d, ip_base,
                                  pi_target, y_target, i_hist_last, λ_pi, λ_y, λ_i, λ_e;
                                  e_base=e_base, sign_restrict=sign_restrict,
                                  ν_scale=ν_scale, λ_ν=λ_ν, n_report=fcst_hor)
            pi_d[:,d] = res.pi_cnfctl; y_d[:,d] = res.y_cnfctl
            i_d[:,d]  = res.i_cnfctl;  e_d[:,d] = res.e_cnfctl
            ip_d[:,d] = res.ip_cnfctl
            nv += 1
        catch
            pi_d[:,d] .= NaN; y_d[:,d] .= NaN; i_d[:,d] .= NaN
            e_d[:,d]  .= NaN; ip_d[:,d] .= NaN
        end
    end
    println("  Valid draws: $nv / $n_draws_irf")
    return (;
        pi_med = nanquantile(pi_d, 0.50),
        pi_lb = nanquantile(pi_d, 0.16), pi_ub = nanquantile(pi_d, 0.84),
        y_med  = nanquantile(y_d,  0.50),
        y_lb  = nanquantile(y_d,  0.16), y_ub  = nanquantile(y_d,  0.84),
        i_med  = nanquantile(i_d,  0.50),
        i_lb  = nanquantile(i_d,  0.16), i_ub  = nanquantile(i_d,  0.84),
        e_med  = nanquantile(e_d,  0.50),
        e_lb  = nanquantile(e_d,  0.16), e_ub  = nanquantile(e_d,  0.84),
        ip_med = nanquantile(ip_d, 0.50),
        ip_lb = nanquantile(ip_d, 0.16), ip_ub = nanquantile(ip_d, 0.84),
    )
end

function posterior_bands_flex_evol(Y, A_list, c,
                                   narr_draws, hfi_draws, n_draws_irf,
                                   fcst_date_idx::Int, fcst_hor::Int,
                                   pi_target, y_target,
                                   λ_pi, λ_y, λ_i, λ_e; σ_narr::Real, σ_hfi::Real)
    pi_d = zeros(fcst_hor, n_draws_irf)
    y_d  = zeros(fcst_hor, n_draws_irf)
    i_d  = zeros(fcst_hor, n_draws_irf)
    e_d  = zeros(fcst_hor, n_draws_irf)
    ip_d = zeros(fcst_hor, n_draws_irf)
    nv = 0
    for d in 1:n_draws_irf
        narr_point_d = Matrix(narr_draws[d, :, :])
        hfi_point_d  = Matrix(hfi_draws[d, :, :])
        try
            res = cnfctl_flexible_evol(Y, A_list, c,
                                       narr_point_d, hfi_point_d,
                                       fcst_date_idx, fcst_hor,
                                       pi_target, y_target,
                                       λ_pi, λ_y, λ_i, λ_e; σ_narr=σ_narr, σ_hfi=σ_hfi)
            pi_d[:,d] = res.pi_cnfctl
            y_d[:,d]  = res.y_cnfctl
            i_d[:,d]  = res.i_cnfctl
            e_d[:,d]  = res.e_cnfctl
            ip_d[:,d] = res.ip_cnfctl
            nv += 1
        catch
            pi_d[:,d] .= NaN; y_d[:,d] .= NaN; i_d[:,d] .= NaN
            e_d[:,d]  .= NaN; ip_d[:,d] .= NaN
        end
    end
    println("  Valid evol draws: $nv / $n_draws_irf")
    return (;
        pi_med = nanquantile(pi_d, 0.50),
        pi_lb = nanquantile(pi_d, 0.16), pi_ub = nanquantile(pi_d, 0.84),
        y_med  = nanquantile(y_d,  0.50),
        y_lb  = nanquantile(y_d,  0.16), y_ub  = nanquantile(y_d,  0.84),
        i_med  = nanquantile(i_d,  0.50),
        i_lb  = nanquantile(i_d,  0.16), i_ub  = nanquantile(i_d,  0.84),
        e_med  = nanquantile(e_d,  0.50),
        e_lb  = nanquantile(e_d,  0.16), e_ub  = nanquantile(e_d,  0.84),
        ip_med = nanquantile(ip_d, 0.50),
        ip_lb = nanquantile(ip_d, 0.16), ip_ub = nanquantile(ip_d, 0.84),
    )
end

# =============================================================================
# 4) CONFIGURATION
# =============================================================================

# Year configurations: (counterfactual start, end, estimation sample label)
year_configs = [
    (cfctl_start=Date(2023,1,1), cfctl_end=Date(2025,12,1), sample="2022", n_hist=12),
    (cfctl_start=Date(2023,1,1), cfctl_end=Date(2025,12,1), sample="2025", n_hist=12),
]

# Optional robustness: IRF_SEGMENT=seg_2015_2022 swaps in subsample IRFs while
# keeping the 2022-sample BVAR baseline and shock-penalty scale, so only the
# transmission map changes. Outputs go to outputs/robustness/irf_<segment>/.
const IRF_SEGMENT = get(ENV, "IRF_SEGMENT", "")
if !isempty(IRF_SEGMENT)
    year_configs = filter(yc -> yc.sample == "2022", year_configs)
    println("IRF_SEGMENT=$(IRF_SEGMENT): IRFs from that segment, baseline from sample 2022")
end

# Targeting rules (rows in each figure): all include FR007 impact-jump smoothing
rules = [
    (label="CPI Targeting",       λ_π=1.0, λ_y=0.0, λ_i=1.0, λ_e=0.0),
    (label="CPI + GDP Targeting", λ_π=1.0, λ_y=1.0, λ_i=1.0, λ_e=0.0),
    (label="CPI + GDP + REER",    λ_π=1.0, λ_y=1.0, λ_i=1.0, λ_e=1.0),
    (label="More CPI Focused",       λ_π=2.0, λ_y=1.0, λ_i=1.0, λ_e=1.0),
]

# =============================================================================
# 5) MAIN LOOP — one combined 3×3 figure per year config
# =============================================================================

all_results = Dict{String, Any}()

for yc in year_configs

    println("\n", "="^70)
    println("  Loading estimation results: sample=$(yc.sample)")
    println("  Counterfactual: $(yc.cfctl_start) → $(yc.cfctl_end)")
    println("="^70)

    INTER_DIR = intermediate_dir(yc.sample)
    MAIN_DIR  = !DATE0 ? output_dir(joinpath("robustness", "sequence_shocks", yc.sample)) :
                isempty(IRF_SEGMENT) ? main_results_dir(yc.sample) :
                output_dir(joinpath("robustness", "irf_$(IRF_SEGMENT)"))
    IRF_DIR   = isempty(IRF_SEGMENT) ? INTER_DIR : intermediate_dir(IRF_SEGMENT)

    # --- Load BVAR baseline ---
    bvar = deserialize(joinpath(INTER_DIR, "bvar_results.jls"))
    A_list     = bvar["A_list"]
    c_vec      = bvar["c"]
    var_labels = bvar["variable_names"]
    n = size(A_list[1], 1)

    println("BVAR: $n variables, $(bvar["p"]) lags")

    # --- Load IRFs ---
    narr_data  = deserialize(joinpath(IRF_DIR, "narrative_irf_results.jls"))
    hfi_data   = deserialize(joinpath(IRF_DIR, "hfi_irf_ratechange.jls"))

    narr_point = narr_data["irf_point"]
    narr_draws = narr_data["irf_draws"]
    hfi_point  = hfi_data["irf_point"]
    hfi_draws  = hfi_data["irf_draws"]

    H_irf = min(narr_data["H"], hfi_data["H"])
    narr_point = narr_point[1:H_irf+1, :]
    hfi_point  = hfi_point[1:H_irf+1, :]
    narr_draws = narr_draws[:, 1:H_irf+1, :]
    hfi_draws  = hfi_draws[:, 1:H_irf+1, :]
    n_draws_irf = min(size(narr_draws, 1), size(hfi_draws, 1))

    println("IRFs: H=$H_irf, $n_draws_irf paired draws")
    @assert H_irf + 1 >= length(yc.cfctl_start:Month(1):yc.cfctl_end) + POST_WINDOW "IRF horizon shorter than counterfactual window + POST_WINDOW"

    # --- Baseline forecast setup ---
    fcst_date_idx = findfirst(d -> d >= yc.cfctl_start, dates_actual)
    fcst_hor      = length(yc.cfctl_start:Month(1):yc.cfctl_end)
    cnfctl_dates  = [yc.cfctl_start + Month(h-1) for h in 1:fcst_hor]

    fcst_ext = fcst_hor + POST_WINDOW
    baseline_ext = forecast_from_date(Y_actual, A_list, c_vec, fcst_date_idx - 1, fcst_ext)
    baseline_fc = baseline_ext[1:fcst_hor, :]
    ext_dates = [yc.cfctl_start + Month(h-1) for h in 1:fcst_ext]

    T_actual_avail = min(fcst_hor, size(Y_actual, 1) - fcst_date_idx + 1)
    actual_data  = Y_actual[fcst_date_idx:min(fcst_date_idx + T_actual_avail - 1, end), :]
    actual_dates_window = dates_actual[fcst_date_idx:min(fcst_date_idx + T_actual_avail - 1, end)]

    hist_start_idx = max(1, fcst_date_idx - yc.n_hist)
    hist_dates = dates_actual[hist_start_idx:fcst_date_idx-1]
    hist_data  = Y_actual[hist_start_idx:fcst_date_idx-1, :]
    i_hist_last = hist_data[end, fr007_idx]

    pi_base = baseline_fc[:, cpi_idx]
    y_base  = baseline_fc[:, gdp_idx]
    i_base  = baseline_fc[:, fr007_idx]
    e_base  = baseline_fc[:, reer_idx]
    ip_base = baseline_fc[:, ip_idx]
    println("  i_hist_last = $(i_hist_last),  i_base[1] = $(i_base[1]),  gap = $(i_base[1] - i_hist_last)")
    pi_target = [cpi_target_for_date(d) for d in cnfctl_dates]
    y_target  = [gdp_target_for_date(d) for d in cnfctl_dates]
    # Extended (window + POST_WINDOW) inputs used by the solver; *_base above are for reporting.
    pi_tx = [cpi_target_for_date(d) for d in ext_dates]
    y_tx  = [gdp_target_for_date(d) for d in ext_dates]
    pi_bx, y_bx, i_bx = baseline_ext[:, cpi_idx], baseline_ext[:, gdp_idx], baseline_ext[:, fr007_idx]
    e_bx, ip_bx = baseline_ext[:, reer_idx], baseline_ext[:, ip_idx]

    S = n_shock_dates(fcst_hor)
    Pi_m = build_two_shock_map(narr_point[:, irf_cpi_idx],   hfi_point[:, irf_cpi_idx],   fcst_ext, S)
    Y_m  = build_two_shock_map(narr_point[:, irf_gdp_idx],   hfi_point[:, irf_gdp_idx],   fcst_ext, S)
    I_m  = build_two_shock_map(narr_point[:, irf_fr007_idx], hfi_point[:, irf_fr007_idx], fcst_ext, S)
    E_m  = build_two_shock_map(narr_point[:, irf_reer_idx],  hfi_point[:, irf_reer_idx],  fcst_ext, S)
    IP_m = build_two_shock_map(narr_point[:, irf_ip_idx],    hfi_point[:, irf_ip_idx],    fcst_ext, S)

    # Penalty scale: s.d. of each identified shock in pp of FR007 (same units as nu).
    # Always from the estimation sample, so a segment run changes only the IRFs.
    # The raw instrument series below are kept for the diagnostics table only.
    narr_hist = Float64.(isempty(IRF_SEGMENT) ? narr_data["shock_series"] :
        deserialize(joinpath(INTER_DIR, "narrative_irf_results.jls"))["shock_series"])
    _hfi_df = CSV.read(joinpath(DERIVED_DIR, "hfi_core_data.csv"), DataFrame)
    _hfi_df.date = Date.(_hfi_df.date)
    _smp = SAMPLES[findfirst(s -> s.label == yc.sample, SAMPLES)]
    _hv = [x for (d, x) in zip(_hfi_df.date, _hfi_df.shock_policy_change)
           if !ismissing(x) && !isnan(x) && _smp.start_date <= d <= _smp.end_date]
    hfi_hist = Float64.(_hv)
    hfi_hist_nz = filter(!=(0.0), hfi_hist)
    σ_narr = deserialize(joinpath(INTER_DIR, "narrative_irf_results.jls"))["shock_sd"]
    σ_hfi  = deserialize(joinpath(INTER_DIR, "hfi_irf_ratechange.jls"))["shock_sd"]
    ν_scale = vcat(fill(σ_narr, S), fill(σ_hfi, S))
    SKW = (ν_scale=ν_scale, λ_ν=LAMBDA_NU)
    println(@sprintf("  Shock scales: σ_narr=%.3f  σ_hfi=%.3f  λ_ν=%.2f  POST_WINDOW=%d", σ_narr, σ_hfi, LAMBDA_NU, POST_WINDOW))

    println("  Horizon: $fcst_hor months, maps: $(size(Pi_m))")

    # --- Solve all 3 rules, collect scenario/evol results ---
    cfctl_year = string(year(yc.cfctl_start))
    rule_results = []  # Vector of (rule, scenario_res, scenario_bands, evol_res, evol_bands)

    for rule in rules
        key_scenario = "scenario_$(yc.sample)_$(cfctl_year)_$(rule.label)"
        key_evol = "evol_$(yc.sample)_$(cfctl_year)_$(rule.label)"

        println("\n", "#"^60)
        println("# $(rule.label)  |  cfctl $(cfctl_year) → sample $(yc.sample) [scenario]")
        println("#"^60)

        res = cnfctl_flexible(pi_bx, y_bx, i_bx, Pi_m, Y_m, I_m, E_m, IP_m, ip_bx,
                              pi_tx, y_tx, i_hist_last,
                              rule.λ_π, rule.λ_y, rule.λ_i, rule.λ_e; e_base=e_bx, SKW..., n_report=fcst_hor)

        println(@sprintf("  Loss: total=%.1f  π=%.1f  y=%.1f  jump=%.1f  e=%.1f",
            res.loss["total"], res.loss["pi"], res.loss["y"], res.loss["i"], res.loss["e"]))
        println(@sprintf("  CPI:   mean=%.2f%%  range=[%.2f, %.2f]",
            mean(res.pi_cnfctl), minimum(res.pi_cnfctl), maximum(res.pi_cnfctl)))
        println(@sprintf("  FR007: mean=%.2f%%  range=[%.2f, %.2f]",
            mean(res.i_cnfctl), minimum(res.i_cnfctl), maximum(res.i_cnfctl)))

        println("  Computing posterior bands...")
        bands = posterior_bands_flex(pi_bx, y_bx, i_bx, ip_bx,
                    narr_draws, hfi_draws, n_draws_irf, fcst_hor,
                    pi_tx, y_tx, i_hist_last,
                    rule.λ_π, rule.λ_y, rule.λ_i, rule.λ_e; e_base=e_bx, SKW...)

        evol_res = nothing; evol_bands = nothing
        if !DATE0
            println("\n", "#"^60)
            println("# $(rule.label)  |  cfctl $(cfctl_year) → sample $(yc.sample) [evol]")
            println("#"^60)
            evol_res = cnfctl_flexible_evol(Y_actual, A_list, c_vec,
                            narr_point, hfi_point,
                            fcst_date_idx, fcst_hor,
                            pi_tx, y_tx,
                            rule.λ_π, rule.λ_y, rule.λ_i, rule.λ_e; σ_narr=σ_narr, σ_hfi=σ_hfi)

            println(@sprintf("  Loss: total=%.1f  π=%.1f  y=%.1f  jump=%.1f  e=%.1f",
                evol_res.loss["total"], evol_res.loss["pi"], evol_res.loss["y"], evol_res.loss["i"], evol_res.loss["e"]))
            println(@sprintf("  CPI:   mean=%.2f%%  range=[%.2f, %.2f]",
                mean(evol_res.pi_cnfctl), minimum(evol_res.pi_cnfctl), maximum(evol_res.pi_cnfctl)))
            println(@sprintf("  FR007: mean=%.2f%%  range=[%.2f, %.2f]",
                mean(evol_res.i_cnfctl), minimum(evol_res.i_cnfctl), maximum(evol_res.i_cnfctl)))

            n_draws_evol_bands = min(n_draws_irf, 300)
            println("  Computing evol posterior bands... (draws=$(n_draws_evol_bands))")
            evol_bands = posterior_bands_flex_evol(Y_actual, A_list, c_vec,
                    narr_draws, hfi_draws, n_draws_evol_bands,
                            fcst_date_idx, fcst_hor,
                            pi_tx, y_tx,
                            rule.λ_π, rule.λ_y, rule.λ_i, rule.λ_e; σ_narr=σ_narr, σ_hfi=σ_hfi)
        end

        push!(rule_results, (rule=rule, scenario_res=res, scenario_bands=bands, evol_res=evol_res, evol_bands=evol_bands))

        all_results[key_scenario] = Dict(
            "cfctl_start" => yc.cfctl_start, "sample" => yc.sample,
            "variant" => "scenario",
            "rule" => rule.label, "lambdas" => (rule.λ_π, rule.λ_y, rule.λ_i, rule.λ_e),
            "cnfctl_dates" => cnfctl_dates,
            "res" => res, "bands" => bands,
            "baseline_fc" => baseline_fc,
            "pi_target" => pi_target, "y_target" => y_target,
        )

        DATE0 || (all_results[key_evol] = Dict(
            "cfctl_start" => yc.cfctl_start, "sample" => yc.sample,
            "variant" => "evol",
            "rule" => rule.label, "lambdas" => (rule.λ_π, rule.λ_y, rule.λ_i, rule.λ_e),
            "cnfctl_dates" => cnfctl_dates,
            "res" => evol_res, "bands" => evol_bands,
            "baseline_fc" => baseline_fc,
            "pi_target" => pi_target, "y_target" => y_target,
        ))

    end


    # =========================================================================
    # A4 diagnostics (robustness outputs only): ease-only solve, CPI-IRF
    # truncation bound, shock-size table, policy-induced effects.
    # =========================================================================
    ROB_DIR = DATE0 && isempty(IRF_SEGMENT) ? joinpath(output_dir("main_results"), "a4_diagnostics", yc.sample) : MAIN_DIR
    mkpath(ROB_DIR)

    # (c) Zero the leading horizons where the point CPI IRF is positive (price puzzle).
    lead_pos(v) = (j = findfirst(<=(0.0), v); j === nothing ? length(v) : j - 1)
    k_narr = lead_pos(narr_point[:, irf_cpi_idx])
    k_hfi  = lead_pos(hfi_point[:, irf_cpi_idx])
    println("\n[A4] CPI-IRF truncation: narrative first $k_narr horizons, HFI first $k_hfi horizons set to 0")
    narr_point_tr = copy(narr_point); narr_point_tr[1:k_narr, irf_cpi_idx] .= 0.0
    hfi_point_tr  = copy(hfi_point);  hfi_point_tr[1:k_hfi, irf_cpi_idx]  .= 0.0
    narr_draws_tr = copy(narr_draws); narr_draws_tr[:, 1:k_narr, irf_cpi_idx] .= 0.0
    hfi_draws_tr  = copy(hfi_draws);  hfi_draws_tr[:, 1:k_hfi, irf_cpi_idx]  .= 0.0
    Pi_tr = build_two_shock_map(narr_point_tr[:, irf_cpi_idx], hfi_point_tr[:, irf_cpi_idx], fcst_ext, S)
    rms(v) = sqrt(mean(v .^ 2))
    # Single-identification maps (narrative-only / HFI-only), S = fcst_hor shock dates.
    one_map(P, j) = build_transmission_map(P[:, j], fcst_ext, S)
    single = Dict(
        "narr_only" => (P=narr_point, σ=σ_narr),
        "hfi_only"  => (P=hfi_point,  σ=σ_hfi),
    )

    eff_rows = DataFrame()
    size_rows = DataFrame()
    a4_store = Dict{String, Any}()
    idx25 = findall(d -> year(d) == 2025, cnfctl_dates)

    for rr in rule_results
        rule = rr.rule
        specs = Dict{String, Any}()
        specs["unrestricted"] = rr.scenario_res
        XA = (pi_bx, y_bx, i_bx)
        specs["signrestr"] = cnfctl_flexible(XA..., Pi_m, Y_m, I_m, E_m, IP_m, ip_bx,
                                 pi_tx, y_tx, i_hist_last,
                                 rule.λ_π, rule.λ_y, rule.λ_i, rule.λ_e; e_base=e_bx, sign_restrict=true, SKW..., n_report=fcst_hor)
        specs["cpitrunc"] = cnfctl_flexible(XA..., Pi_tr, Y_m, I_m, E_m, IP_m, ip_bx,
                                 pi_tx, y_tx, i_hist_last,
                                 rule.λ_π, rule.λ_y, rule.λ_i, rule.λ_e; e_base=e_bx, SKW..., n_report=fcst_hor)
        for lv in (DATE0 ? (PENALTY, 0.1) : (0.0, 0.1))
            specs["lambda_nu_$(lv)"] = cnfctl_flexible(XA..., Pi_m, Y_m, I_m, E_m, IP_m, ip_bx,
                                 pi_tx, y_tx, i_hist_last,
                                 rule.λ_π, rule.λ_y, rule.λ_i, rule.λ_e; e_base=e_bx,
                                 ν_scale=ν_scale, λ_ν=lv, n_report=fcst_hor)
        end
        for (nm, sg) in single
            P = sg.P
            specs[nm] = cnfctl_flexible(XA..., one_map(P, irf_cpi_idx), one_map(P, irf_gdp_idx),
                                 one_map(P, irf_fr007_idx), one_map(P, irf_reer_idx), one_map(P, irf_ip_idx), ip_bx,
                                 pi_tx, y_tx, i_hist_last,
                                 rule.λ_π, rule.λ_y, rule.λ_i, rule.λ_e; e_base=e_bx,
                                 ν_scale=fill(sg.σ, S), λ_ν=LAMBDA_NU, n_report=fcst_hor)
        end
        # For truncated spec, the CPI path is evaluated with the truncated map (that is the bound).
        println(@sprintf("[A4] %-22s ease-only: %d binding constraints", rule.label, specs["signrestr"].n_bind))

        bands_sr = posterior_bands_flex(pi_bx, y_bx, i_bx, ip_bx,
                    narr_draws, hfi_draws, n_draws_irf, fcst_hor,
                    pi_tx, y_tx, i_hist_last,
                    rule.λ_π, rule.λ_y, rule.λ_i, rule.λ_e; e_base=e_bx, sign_restrict=true, SKW...)
        bands_tr = posterior_bands_flex(pi_bx, y_bx, i_bx, ip_bx,
                    narr_draws_tr, hfi_draws_tr, n_draws_irf, fcst_hor,
                    pi_tx, y_tx, i_hist_last,
                    rule.λ_π, rule.λ_y, rule.λ_i, rule.λ_e; e_base=e_bx, SKW...)
        a4_store[rule.label] = (specs=specs, bands_sr=bands_sr, bands_tr=bands_tr, bands_un=rr.scenario_bands)

        for (spec, r) in specs
            ν = r.nu_tilde; T = S
            νn = spec == "hfi_only" ? zeros(T) : ν[1:T]
            νh = spec == "narr_only" ? zeros(T) : spec == "hfi_only" ? ν[1:T] : ν[T+1:2T]
            d_pi = r.pi_cnfctl .- pi_base; d_y = r.y_cnfctl .- y_base
            d_i = r.i_cnfctl .- i_base;    d_e = r.e_cnfctl
            push!(eff_rows, (sample=yc.sample, rule=rule.label, spec=spec,
                cpi=mean(r.pi_cnfctl), gdp=mean(r.y_cnfctl), fr007=mean(r.i_cnfctl), reer=mean(e_base .+ d_e),
                d_cpi=mean(d_pi), d_gdp=mean(d_y), d_fr007=mean(d_i), d_reer=mean(d_e),
                d_cpi_2025=mean(d_pi[idx25]), d_fr007_2025=mean(d_i[idx25]),
                base_cpi=mean(pi_base), base_fr007=mean(i_base), n_bind=r.n_bind,
                loss=r.loss["total"], corr_narr_hfi=(length(ν) == 2T && T > 1 ? cor(νn, νh) : NaN)); cols=:union)
            push!(size_rows, (sample=yc.sample, rule=rule.label, spec=spec,
                narr_maxabs=maximum(abs.(νn)), narr_rms=rms(νn),
                hfi_maxabs=maximum(abs.(νh)), hfi_rms=rms(νh),
                hist_narr_sd=std(narr_hist), hist_narr_maxabs=maximum(abs.(narr_hist)),
                hist_hfi_sd=std(hfi_hist), hist_hfi_sd_nonzero=std(hfi_hist_nz),
                hist_hfi_maxabs=maximum(abs.(hfi_hist)),
                narr_shock_sd=σ_narr, hfi_shock_sd=σ_hfi,
                narr_maxabs_over_sd=maximum(abs.(νn)) / σ_narr,
                hfi_maxabs_over_sd=maximum(abs.(νh)) / σ_hfi); cols=:union)
        end

        for (spec, method) in (("signrestr", "signrestr"), ("cpitrunc", "cpitrunc"),
                               ("narr_only", "narronly"), ("hfi_only", "hfionly"))
            r = specs[spec]
            save_rule_figure(method, yc.sample, rule.label,
                hist_dates, hist_data, actual_dates_window, actual_data,
                cnfctl_dates, pi_target, y_target,
                pi_base, y_base, i_base, e_base, ip_base,
                r.pi_cnfctl, r.y_cnfctl, r.i_cnfctl, r.e_cnfctl, r.ip_cnfctl,
                ROB_DIR)
        end
    end

    CSV.write(joinpath(ROB_DIR, "a4_policy_effects_s$(yc.sample).csv"), eff_rows)
    CSV.write(joinpath(ROB_DIR, "a4_shock_size_s$(yc.sample).csv"), size_rows)

    # Posterior bands of the window-average policy-induced CPI effect, vs the CPI gap.
    let band_rows = DataFrame(), gap = mean(pi_target .- pi_base), gap25 = mean((pi_target .- pi_base)[idx25])
        q(v, p) = (w = filter(!isnan, v); isempty(w) ? NaN : quantile(w, p))
        band_specs = Any[("unrestricted", narr_draws, hfi_draws, false, LAMBDA_NU),
                         ("signrestr",    narr_draws, hfi_draws, true,  LAMBDA_NU),
                         ("cpitrunc",     narr_draws_tr, hfi_draws_tr, false, LAMBDA_NU)]
        DATE0 && push!(band_specs, ("lambda_nu_$(PENALTY)", narr_draws, hfi_draws, false, PENALTY))
        for rr in rule_results, (spec, ND, HD, sr, lam) in band_specs
            rule = rr.rule
            E = effect_draws(pi_bx, y_bx, i_bx, ip_bx, ND, HD, n_draws_irf, fcst_hor,
                             pi_tx, y_tx, i_hist_last, rule.λ_π, rule.λ_y, rule.λ_i, rule.λ_e;
                             e_base=e_bx, idx25=idx25, sign_restrict=sr, ν_scale=ν_scale, λ_ν=lam)
            v = E[:, 1]; v25 = E[:, 2]; nv = count(!isnan, v)
            push!(band_rows, (sample=yc.sample, rule=rule.label, spec=spec, valid_draws=nv,
                cpi_gap=gap, d_cpi_p05=q(v,0.05), d_cpi_p16=q(v,0.16), d_cpi_p50=q(v,0.50),
                d_cpi_p84=q(v,0.84), d_cpi_p95=q(v,0.95),
                share_gap_p50=q(v,0.50)/gap, share_gap_p84=q(v,0.84)/gap, share_gap_p95=q(v,0.95)/gap,
                prob_close_half_gap=count(x -> !isnan(x) && x >= gap/2, v) / max(nv, 1),
                cpi_gap_2025=gap25, d_cpi25_p16=q(v25,0.16), d_cpi25_p50=q(v25,0.50), d_cpi25_p84=q(v25,0.84),
                d_fr007_p16=q(E[:,3],0.16), d_fr007_p50=q(E[:,3],0.50), d_fr007_p84=q(E[:,3],0.84),
                d_gdp_p50=q(E[:,4],0.50)); cols=:union)
            println(@sprintf("[bands] %-20s %-12s ΔCPI p16/p50/p84 = %+.2f / %+.2f / %+.2f   gap = %.2f",
                rule.label, spec, q(v,0.16), q(v,0.50), q(v,0.84), gap))
        end
        CSV.write(joinpath(ROB_DIR, "a4_effect_bands_s$(yc.sample).csv"), band_rows)
    end

    # Comparison figure: rows = main rules, cols = CPI / FR007 / REER.
    let rr_main = [rr for rr in rule_results if rr.rule.label != "More CPI Focused"]
        nR = length(rr_main)
        figA = plot(layout=(nR, 3), size=(1500, 380 * nR), margin=5Plots.mm,
                    plot_title="Unrestricted vs. ease-only vs. price puzzle removed | sample $(yc.sample)")
        cols_spec = [
            (k=:pi, base=pi_base, tgt=pi_target, idx=cpi_idx,   title="CPI YoY (%)"),
            (k=:i,  base=i_base,  tgt=nothing,   idx=fr007_idx, title="FR007 (%)"),
            (k=:e,  base=e_base,  tgt=nothing,   idx=reer_idx,  title="REER YoY (%)"),
        ]
        for (ri, rr) in enumerate(rr_main)
            st = a4_store[rr.rule.label]
            for (ci, cs) in enumerate(cols_spec)
                sp = (ri - 1) * 3 + ci
                path(r) = cs.k == :pi ? r.pi_cnfctl : cs.k == :i ? r.i_cnfctl : e_base .+ r.e_cnfctl
                bnd(b, s) = getproperty(b, Symbol(string(cs.k), "_", s))
                eadd = cs.k == :e ? e_base : zeros(fcst_hor)
                plot!(figA[sp], vcat(hist_dates, actual_dates_window), vcat(hist_data, actual_data)[:, cs.idx],
                      color=:black, lw=2, label=(sp == 1 ? "Data" : ""))
                plot!(figA[sp], cnfctl_dates, cs.base, color=:gray, ls=:dash, lw=1.5, label=(sp == 1 ? "Baseline" : ""))
                cs.tgt === nothing || plot!(figA[sp], cnfctl_dates, cs.tgt, color=:red, ls=:dot, lw=1.5, label=(sp == 1 ? "Target" : ""))
                plot!(figA[sp], cnfctl_dates, bnd(st.bands_sr, "lb") .+ eadd,
                      fillrange=bnd(st.bands_sr, "ub") .+ eadd, fillalpha=0.2, lw=0, color=:darkorange, label="")
                plot!(figA[sp], cnfctl_dates, path(st.specs["unrestricted"]), color=RGB(0.45, 0.62, 0.70), lw=2.5,
                      label=(sp == 1 ? "Unrestricted" : ""))
                plot!(figA[sp], cnfctl_dates, path(st.specs["signrestr"]), color=:darkorange, lw=2.5,
                      label=(sp == 1 ? "Ease-only" : ""))
                plot!(figA[sp], cnfctl_dates, path(st.specs["cpitrunc"]), color=:purple, lw=2, ls=:dashdot,
                      label=(sp == 1 ? "CPI-IRF truncated" : ""))
                hline!(figA[sp], [0], color=:gray, ls=:dot, alpha=0.3, label="")
                title!(figA[sp], ci == 1 ? "$(rr.rule.label): $(cs.title)" : cs.title)
            end
        end
        savefig(figA, joinpath(ROB_DIR, "a4_diagnostics_s$(yc.sample).png"))
    end

    # Main figures exclude "More CPI Focused"; it is shown in a dedicated comparison figure below.
    main_rule_results = [rr for rr in rule_results if rr.rule.label != "More CPI Focused"]

    # --- Build combined n_rules×5 figure (rows=rules, cols=CPI/GDP/FR007/REER/IP) ---
    blue  = RGB(0.45, 0.62, 0.70)
    lblue = RGB(0.45, 0.62, 0.70)
    n_cols = 5
    n_rules = length(main_rule_results)

    fig = plot(layout=(n_rules, n_cols), size=(2200, 250 * n_rules + 50), margin=6Plots.mm,
        plot_title="Counterfactual from $(cfctl_year) — sample $(yc.sample)")

    # Continuous actual data line: history + counterfactual window (no gap)
    all_plot_dates = vcat(hist_dates, actual_dates_window)
    all_plot_data  = vcat(hist_data, actual_data)

    # Columns: CPI, GDP, FR007, REER, IP
    col_vars = [
        (idx=cpi_idx,   cnfctl=:pi_cnfctl, med=:pi_med, base=pi_base, e_adj=false, lb=:pi_lb, ub=:pi_ub, tgt=pi_target,  col_title="CPI YoY (%)"),
        (idx=gdp_idx,   cnfctl=:y_cnfctl,  med=:y_med,  base=y_base,  e_adj=false, lb=:y_lb,  ub=:y_ub,  tgt=y_target,   col_title="Real GDP YoY (%)"),
        (idx=fr007_idx, cnfctl=:i_cnfctl,  med=:i_med,  base=i_base,  e_adj=false, lb=:i_lb,  ub=:i_ub,  tgt=nothing,    col_title="FR007 (%)"),
        (idx=reer_idx,  cnfctl=:e_cnfctl,  med=:e_med,  base=e_base,  e_adj=true,  lb=:e_lb,  ub=:e_ub,  tgt=nothing,    col_title="REER YoY (%)"),
        (idx=ip_idx,    cnfctl=:ip_cnfctl, med=:ip_med, base=ip_base, e_adj=false, lb=:ip_lb, ub=:ip_ub, tgt=nothing,    col_title="IP YoY (%)"),
    ]

    for (r, rr) in enumerate(main_rule_results)
        rule = rr.rule
        for (c, cv) in enumerate(col_vars)
            sp = (r - 1) * n_cols + c

            # Actual data — one continuous line
            plot!(fig[sp], all_plot_dates, all_plot_data[:, cv.idx],
                color=:black, lw=2, label=(r==1 && c==1 ? "Data" : ""))

            # Baseline forecast
            plot!(fig[sp], cnfctl_dates, cv.base,
                color=:gray, lw=1.5, ls=:dash, label=(r==1 && c==1 ? "Forecast" : ""))

            # Target line (CPI and GDP only)
            if cv.tgt !== nothing
                plot!(fig[sp], cnfctl_dates, cv.tgt,
                    color=:red, lw=1.5, ls=:dot, label=(r==1 && c==1 ? "Target" : ""))
            end

            # 68% posterior bands
            bd_lb = getfield(rr.scenario_bands, cv.lb)
            bd_ub = getfield(rr.scenario_bands, cv.ub)
            # For REER, bands are deviations from baseline — add e_base
            if cv.e_adj
                bd_lb = cv.base .+ bd_lb
                bd_ub = cv.base .+ bd_ub
            end
            plot!(fig[sp], cnfctl_dates, bd_lb,
                fillrange=bd_ub, fillalpha=0.2, fillcolor=lblue, lw=0,
                label=(r==1 && c==1 ? "68%" : ""))

            # Counterfactual path: use posterior median to align with posterior band center.
            cnfctl_path = getfield(rr.scenario_bands, cv.med)
            if cv.e_adj
                cnfctl_path = cv.base .+ cnfctl_path
            end
            plot!(fig[sp], cnfctl_dates, cnfctl_path,
                color=blue, lw=2.5, label=(r==1 && c==1 ? "Counterfact'l" : ""))

            hline!(fig[sp], [0], color=:gray, ls=:dot, alpha=0.3, label="")

            # Set y-axis limits: use actual data range + counterfactual range, with padding
            all_vals = vcat(
                all_plot_data[:, cv.idx],
                cnfctl_path,
                cv.base,
                bd_lb, bd_ub,
            )
            all_vals = filter(!isnan, all_vals)
            if !isempty(all_vals)
                ylo, yhi = minimum(all_vals), maximum(all_vals)
                pad = 0.15 * max(yhi - ylo, 1.0)
                ylims!(fig[sp], (ylo - pad, yhi + pad))
            end

            # Title on row 1 only; ylabel on column 1 only
            if r == 1
                title!(fig[sp], cv.col_title)
            end
            if c == 1
                ylabel!(fig[sp], rule.label)
            end
        end
    end

    display(fig)
    fname_scenario = "cnfctl_scenario_$(cfctl_year)_s$(yc.sample).png"
    savefig(fig, joinpath(MAIN_DIR, fname_scenario))
    println("\n  Saved: $fname_scenario")

    # --- Per-rule scenario figures (one row each, labelled) ---
    for rr in main_rule_results
        rule = rr.rule
        rule_slug = replace(lowercase(rule.label), " " => "_", "+" => "plus")
        # 2 x 3 grid (CPI, GDP, FR007 / REER, IP, blank) so panels stay legible in the paper.
        fig_r = plot(layout=(2, 3), size=(1500, 820), margin=6Plots.mm, plot_titlevspan=0.06,
            plot_title="$(rule.label) — Counterfactual from $(cfctl_year), sample $(yc.sample)")
        for (c, cv) in enumerate(col_vars)
            plot!(fig_r[c], all_plot_dates, all_plot_data[:, cv.idx],
                color=:black, lw=2, label=(c==1 ? "Data" : ""))
            plot!(fig_r[c], cnfctl_dates, cv.base,
                color=:gray, lw=1.5, ls=:dash, label=(c==1 ? "Forecast" : ""))
            if cv.tgt !== nothing
                plot!(fig_r[c], cnfctl_dates, cv.tgt,
                    color=:red, lw=1.5, ls=:dot, label=(c==1 ? "Target" : ""))
            end
            bd_lb = getfield(rr.scenario_bands, cv.lb)
            bd_ub = getfield(rr.scenario_bands, cv.ub)
            if cv.e_adj
                bd_lb = cv.base .+ bd_lb
                bd_ub = cv.base .+ bd_ub
            end
            plot!(fig_r[c], cnfctl_dates, bd_lb,
                fillrange=bd_ub, fillalpha=0.2, fillcolor=lblue, lw=0,
                label=(c==1 ? "68%" : ""))
            cnfctl_path = getfield(rr.scenario_bands, cv.med)
            if cv.e_adj
                cnfctl_path = cv.base .+ cnfctl_path
            end
            plot!(fig_r[c], cnfctl_dates, cnfctl_path,
                color=blue, lw=2.5, label=(c==1 ? "Counterfact'l" : ""))
            hline!(fig_r[c], [0], color=:gray, ls=:dot, alpha=0.3, label="")
            all_vals = vcat(all_plot_data[:, cv.idx], cnfctl_path, cv.base, bd_lb, bd_ub)
            all_vals = filter(!isnan, all_vals)
            if !isempty(all_vals)
                ylo, yhi = minimum(all_vals), maximum(all_vals)
                pad = 0.15 * max(yhi - ylo, 1.0)
                ylims!(fig_r[c], (ylo - pad, yhi + pad))
            end
            title!(fig_r[c], cv.col_title)
        end
        plot!(fig_r[6], framestyle=:none, grid=false, legend=false)
        fname_r = "cnfctl_scenario_$(rule_slug)_$(cfctl_year)_s$(yc.sample).png"
        savefig(fig_r, joinpath(MAIN_DIR, fname_r))
        println("  Saved: $fname_r")
    end

    # --- Additional comparison figure: CPI+GDP+REER vs More CPI Focused ---
    wanted_labels = Set(["CPI + GDP + REER", "More CPI Focused"])
    cmp_results = [rr for rr in rule_results if rr.rule.label in wanted_labels]

    if length(cmp_results) == 2
        label_order = Dict("CPI + GDP + REER" => 1, "More CPI Focused" => 2)
        sort!(cmp_results, by = rr -> label_order[rr.rule.label])

        fig_cmp = plot(layout=(2, n_cols), size=(2200, 700), margin=6Plots.mm,
            plot_title="Scenario comparison from $(cfctl_year) — sample $(yc.sample)")

        for (r, rr) in enumerate(cmp_results)
            for (c, cv) in enumerate(col_vars)
                sp = (r - 1) * n_cols + c

                # Actual data — one continuous line
                plot!(fig_cmp[sp], all_plot_dates, all_plot_data[:, cv.idx],
                    color=:black, lw=2, label=(r==1 && c==1 ? "Data" : ""))

                # Baseline forecast
                plot!(fig_cmp[sp], cnfctl_dates, cv.base,
                    color=:gray, lw=1.5, ls=:dash, label=(r==1 && c==1 ? "Forecast" : ""))

                # Target line (CPI and GDP only)
                if cv.tgt !== nothing
                    plot!(fig_cmp[sp], cnfctl_dates, cv.tgt,
                        color=:red, lw=1.5, ls=:dot, label=(r==1 && c==1 ? "Target" : ""))
                end

                # 68% posterior bands
                bd_lb = getfield(rr.scenario_bands, cv.lb)
                bd_ub = getfield(rr.scenario_bands, cv.ub)
                if cv.e_adj
                    bd_lb = cv.base .+ bd_lb
                    bd_ub = cv.base .+ bd_ub
                end
                plot!(fig_cmp[sp], cnfctl_dates, bd_lb,
                    fillrange=bd_ub, fillalpha=0.2, fillcolor=lblue, lw=0,
                    label=(r==1 && c==1 ? "68%" : ""))

                # Counterfactual path: posterior median.
                cnfctl_path = getfield(rr.scenario_bands, cv.med)
                if cv.e_adj
                    cnfctl_path = cv.base .+ cnfctl_path
                end
                plot!(fig_cmp[sp], cnfctl_dates, cnfctl_path,
                    color=blue, lw=2.5, label=(r==1 && c==1 ? "Counterfact'l" : ""))

                hline!(fig_cmp[sp], [0], color=:gray, ls=:dot, alpha=0.3, label="")

                all_vals = vcat(
                    all_plot_data[:, cv.idx],
                    cnfctl_path,
                    cv.base,
                    bd_lb, bd_ub,
                )
                all_vals = filter(!isnan, all_vals)
                if !isempty(all_vals)
                    ylo, yhi = minimum(all_vals), maximum(all_vals)
                    pad = 0.15 * max(yhi - ylo, 1.0)
                    ylims!(fig_cmp[sp], (ylo - pad, yhi + pad))
                end

                if r == 1
                    title!(fig_cmp[sp], cv.col_title)
                end
                if c == 1
                    ylabel!(fig_cmp[sp], rr.rule.label)
                end
            end
        end

        display(fig_cmp)
        fname_cmp = "cnfctl_scenario_compare_focus_$(cfctl_year)_s$(yc.sample).png"
        savefig(fig_cmp, joinpath(MAIN_DIR, fname_cmp))
        println("  Saved: $fname_cmp")
    else
        println("  Warning: comparison figure skipped (required rules not found).")
    end

    if !DATE0
        # --- Build combined n_rulesx5 figure for evol (rows=rules, cols=CPI/GDP/FR007/REER/IP) ---
        fig_evol = plot(layout=(n_rules, n_cols), size=(2200, 250 * n_rules + 50), margin=6Plots.mm,
            plot_title="Counterfactual EVOL from $(cfctl_year) — sample $(yc.sample)")

        for (r, rr) in enumerate(main_rule_results)
            rule = rr.rule
            for (c, cv) in enumerate(col_vars)
                sp = (r - 1) * n_cols + c

                # Actual data — one continuous line
                plot!(fig_evol[sp], all_plot_dates, all_plot_data[:, cv.idx],
                    color=:black, lw=2, label=(r==1 && c==1 ? "Data" : ""))

                # Evol rolling baseline forecast
                if cv.idx == cpi_idx
                    base_evol = rr.evol_res.pi_base_roll
                elseif cv.idx == gdp_idx
                    base_evol = rr.evol_res.y_base_roll
                elseif cv.idx == ip_idx
                    base_evol = rr.evol_res.ip_base_roll
                elseif cv.idx == fr007_idx
                    base_evol = rr.evol_res.i_base_roll
                else
                    base_evol = rr.evol_res.e_base_roll
                end
                plot!(fig_evol[sp], cnfctl_dates, base_evol,
                    color=:gray, lw=1.5, ls=:dash, label=(r==1 && c==1 ? "Forecast" : ""))

                # Target line (CPI and GDP only)
                if cv.tgt !== nothing
                    plot!(fig_evol[sp], cnfctl_dates, cv.tgt,
                        color=:red, lw=1.5, ls=:dot, label=(r==1 && c==1 ? "Target" : ""))
                end

                # 68% posterior bands for evol
                bd_lb = getfield(rr.evol_bands, cv.lb)
                bd_ub = getfield(rr.evol_bands, cv.ub)
                if cv.e_adj
                    bd_lb = base_evol .+ bd_lb
                    bd_ub = base_evol .+ bd_ub
                end
                plot!(fig_evol[sp], cnfctl_dates, bd_lb,
                    fillrange=bd_ub, fillalpha=0.2, fillcolor=lblue, lw=0,
                    label=(r==1 && c==1 ? "68%" : ""))

                # Evol counterfactual path: use posterior median to align with posterior band center.
                cnfctl_path = getfield(rr.evol_bands, cv.med)
                if cv.e_adj
                    cnfctl_path = base_evol .+ cnfctl_path
                end
                plot!(fig_evol[sp], cnfctl_dates, cnfctl_path,
                    color=blue, lw=2.5, label=(r==1 && c==1 ? "Counterfact'l" : ""))

                hline!(fig_evol[sp], [0], color=:gray, ls=:dot, alpha=0.3, label="")

                # Set y-axis limits: use actual data range + counterfactual range, with padding
                all_vals = vcat(
                    all_plot_data[:, cv.idx],
                    cnfctl_path,
                    base_evol,
                    bd_lb, bd_ub,
                )
                all_vals = filter(!isnan, all_vals)
                if !isempty(all_vals)
                    ylo, yhi = minimum(all_vals), maximum(all_vals)
                    pad = 0.15 * max(yhi - ylo, 1.0)
                    ylims!(fig_evol[sp], (ylo - pad, yhi + pad))
                end

                # Title on row 1 only; ylabel on column 1 only
                if r == 1
                    title!(fig_evol[sp], cv.col_title)
                end
                if c == 1
                    ylabel!(fig_evol[sp], rule.label)
                end
            end
        end

        display(fig_evol)
        fname_evol = "cnfctl_evol_$(cfctl_year)_s$(yc.sample).png"
        savefig(fig_evol, joinpath(MAIN_DIR, fname_evol))
        println("  Saved: $fname_evol")
    end
end

# =============================================================================
# 6) SAVE
# =============================================================================

DATE0 && isempty(IRF_SEGMENT) && serialize(joinpath(intermediate_dir("2025"), "counterfactual_results.jls"), Dict(
    "results" => all_results,
    "rules"   => [(r.label, r.λ_π, r.λ_y, r.λ_i, r.λ_e) for r in rules],
    "year_configs" => [(yc.cfctl_start, yc.cfctl_end, yc.sample) for yc in year_configs],
))
println("\n✓ All counterfactual results saved.")
println("✓ Counterfactual analysis complete.")
