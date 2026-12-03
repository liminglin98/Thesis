# =============================================================================
# Shared utility functions for BVAR/SVAR analysis
# =============================================================================

using LinearAlgebra, Dates

# --- Path configuration ---
const PROJECT_ROOT = dirname(dirname(@__DIR__))
const DERIVED_DIR  = joinpath(PROJECT_ROOT, "Data", "derived")

# --- COVID dummies (one per month; shared by the forecasting BVARs and the IRF VARs) ---
# Default: Jan–Apr 2020 (lockdown) and Jan–Mar 2021 (y/y base effect).
# COVID_WIDE=1: robustness with every month Jan 2020 – Jun 2021; all outputs then go
# to outputs/robustness/covid_wide/ instead of outputs/.
const COVID_WIDE = get(ENV, "COVID_WIDE", "") == "1"
const COVID_DATES = COVID_WIDE ?
    [Date(2020, 1, 1) + Month(m) for m in 0:17] :
    [Date(2020,1,1), Date(2020,2,1), Date(2020,3,1), Date(2020,4,1),
     Date(2021,1,1), Date(2021,2,1), Date(2021,3,1)]
const OUTPUT_ROOT = COVID_WIDE ? joinpath(PROJECT_ROOT, "outputs", "robustness", "covid_wide") :
                                 joinpath(PROJECT_ROOT, "outputs")

"COVID dummy columns for the estimation dates (only dates inside the sample get a column)."
function covid_dummies(dates_est::AbstractVector{Date})
    used = filter(d -> d in dates_est, COVID_DATES)
    D = [dt == cd ? 1.0 : 0.0 for dt in dates_est, cd in used]
    return reshape(D, length(dates_est), length(used)), used
end

# --- Sample periods ---
const SAMPLES = [
    (start_date=Date(2002,1,1), end_date=Date(2025,12,1), label="2025"),
    (start_date=Date(2002,1,1), end_date=Date(2022,12,1), label="2022"),
]

# Extra segmented windows for shock IRF diagnostics.
const SHOCK_SEGMENTS = [
    (start_date=Date(2002,1,1), end_date=Date(2015,12,1), label="seg_2002_2015"),
    (start_date=Date(2015,1,1), end_date=Date(2022,12,1), label="seg_2015_2022"),
]

function output_dir(subfolder::String)
    d = joinpath(OUTPUT_ROOT, subfolder)
    mkpath(d)
    return d
end

# --- Categorized output directories (with sample subfolder) ---
function intermediate_dir(sample::String)
    d = joinpath(OUTPUT_ROOT, "intermediate", sample)
    mkpath(d)
    return d
end

function main_results_dir(sample::String)
    d = joinpath(OUTPUT_ROOT, "main_results", sample)
    mkpath(d)
    return d
end

function diagnostics_dir(sample::String)
    d = joinpath(OUTPUT_ROOT, "diagnostics", sample)
    mkpath(d)
    return d
end

function robustness_dir(sample::String)
    d = joinpath(OUTPUT_ROOT, "robustness", sample)
    mkpath(d)
    return d
end

# --- VAR lag matrices ---

function get_lag_matrices(B::Matrix{Float64}, n::Int, p::Int)
    A = Vector{Matrix{Float64}}(undef, p)
    for L in 1:p
        rows = 1 + (L-1)*n+1 : 1 + L*n
        A[L] = transpose(B[rows, :])
    end
    return A
end

# --- Wold / MA coefficient computation ---

function compute_ma(A::Vector{Matrix{Float64}}, n::Int, p::Int, H::Int)
    C = [zeros(n, n) for _ in 0:H]
    C[1] = Matrix(I, n, n)
    for h in 1:H
        Ch = zeros(n, n)
        for L in 1:min(p, h)
            Ch .+= A[L] * C[h - L + 1]
        end
        C[h + 1] = Ch
    end
    return C
end

# --- IRF computation ---

function compute_irfs(C::Vector{Matrix{Float64}}, b::Vector{Float64}, H::Int)
    n_loc = length(b)
    irf = zeros(H + 1, n_loc)
    for h in 0:H
        irf[h + 1, :] = C[h + 1] * b
    end
    return irf
end

# --- IV identification ---

function iv_identify(U::Matrix{Float64}, z::Vector{Float64},
                     policy_col::Int, gdp_col::Int)
    Teff_loc, n_loc = size(U)
    u_policy = U[:, policy_col]

    gamma_hat = (z' * z) \ (z' * u_policy)
    u_hat = z .* gamma_hat

    SS_res = sum((u_policy .- u_hat).^2)
    SS_tot = sum((u_policy .- mean(u_policy)).^2)
    R2 = 1.0 - SS_res / SS_tot
    F_stat = R2 / (1.0 - R2) * (Teff_loc - 2)

    denom = u_hat' * u_hat
    if denom < 1e-14
        return nothing, 0.0, 0.0
    end

    b_rel = zeros(n_loc)
    for j in 1:n_loc
        b_rel[j] = (u_hat' * U[:, j]) / denom
    end

    if abs(b_rel[policy_col]) < 1e-10
        return nothing, F_stat, gamma_hat
    end
    b_rel ./= b_rel[policy_col]

    return b_rel, F_stat, gamma_hat
end

# --- Size of the identified shock ---
# s.d. of the structural shock in the units of the IRFs (1 = +1pp of the policy variable on
# impact), b = impact vector from iv_identify, U = VAR residuals. Assumes invertibility:
# var(shock) = 1 / (b' inv(Sigma_u) b). The instrument's own s.d. is in different units.
function unit_shock_sd(U::AbstractMatrix, b::AbstractVector)
    S = Symmetric(U' * U / size(U, 1))
    return 1 / sqrt(b' * (S \ b))
end

# --- Robust Cholesky ---

function safe_cholesky(A::AbstractMatrix{<:Real}; jitter0::Float64 = 1e-10, max_tries::Int = 8)
    A_sym = 0.5 .* (Matrix(A) + Matrix(A)')
    nA = size(A_sym, 1)
    for t in 0:max_tries
        jitter = jitter0 * (10.0^t)
        A_try = A_sym + jitter * I(nA)
        F = cholesky(Symmetric(A_try); check=false)
        if issuccess(F)
            return F
        end
    end
    error("safe_cholesky failed even after jitter escalation")
end

function make_spd(A::AbstractMatrix{<:Real}; jitter0::Float64 = 1e-10, max_tries::Int = 8)
    A_sym = 0.5 .* (Matrix(A) + Matrix(A)')
    nA = size(A_sym, 1)
    for t in 0:max_tries
        jitter = jitter0 * (10.0^t)
        A_try = A_sym + jitter * I(nA)
        F = cholesky(Symmetric(A_try); check=false)
        if issuccess(F)
            return Matrix(Symmetric(A_try))
        end
    end
    error("make_spd failed even after jitter escalation")
end
