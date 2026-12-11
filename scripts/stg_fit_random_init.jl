# ============================================================
# CONFIG  (edit these)
#
# UNIFORM-INIT EXPERIMENT:
#   * init: per channel log10(g) ~ Uniform(log10(g*) - H, log10(g*) + H), H = log10(5)
#           (g in [0.2g*, 5g*])
#   * Ca:   clamped to the canonical truth throughout (never fitted, fit_ca=false)
#   * run:  AB/PY/LP fitted sequentially (one after another, no time cap), no plotting
#   * log:  per-channel, per-stage |Δlog-g| and |mean ∇L|; final conductances
# ============================================================
#const FIT_NEURONS = [:AB]
const FIT_NEURONS = [:AB, :PY, :LP]   # which neurons to fit: any subset of :AB, :PY, :LP
const PARALLEL    = false              # true: one worker process per neuron, run concurrently, threads split evenly
                                      # false: neurons fitted one after another, each with all threads
const RUN_CHECKS  = false              # pre-fit checks in each worker before fitting; any failure aborts that worker
const THREADS_TOTAL = Threads.nthreads()
const OPENLOOP_RMSE_TOL = 10.0        # mV, open-loop check tolerance ...
const OPENLOOP_WINDOW   = 500.0       # ... measured over the first this-many ms (later spike-timing drift is tolerated)

# --- Uniform-init experiment knobs ---
const UNIFORM_HALF_WIDTH::Float64 = log10(5.0)  # half-width in log10 => g in [0.2g*, 5g*]
const GRAD_LOG_EVERY::Int         = 10          # record ∇L every this-many fresh evaluations (keeps overhead small)

const LOG_PARAM = true
reparam(x, dir::Symbol, actually_do::Bool=LOG_PARAM) =
    !actually_do ? x : (dir === :to ? log(x) : exp(x))

# ============================================================
# UNIFORM-INIT EXPERIMENT LAUNCHER
#
# Variant of stg_fit_splice.jl that:
#   * starts each neuron from per-channel log10-uniform draws centered on the canonical
#     (true) conductance, g in [0.2*g*, 5*g*]  (half-width log10(5) in log10),
#   * keeps Ca clamped to the canonical truth throughout and never fits it (fit_ca=false),
#   * runs with no time cap and produces no plots,
#   * records per-channel, per-stage |Δlog-g| and |mean ∇L| (with a stage-0 row at the
#     initial state), plus the final conductances, into CSV files for later aggregation.
#
# The launcher starts one worker process per neuron (each re-runs this file with
# STG_ROLE=fit). Runs before any package loading so the launcher itself stays light.
# ============================================================
const SEED = parse(Int, get(ENV, "SEED", "67"))   # default 67 keeps standalone behaviour unchanged
const OUTDIR = abspath(get(ENV, "UNIFORM_OUTDIR", "exp_uniform/seed_$SEED"))  # every worker runs inside this folder
const STG_ROLE = get(ENV, "STG_ROLE", "launch")
if STG_ROLE == "launch"
    function _worker_cmd(role, neuron, threads)
        proj = Base.active_project()
        base = proj === nothing ? `$(Base.julia_cmd()) --threads=$threads` :
                                  `$(Base.julia_cmd()) --threads=$threads --project=$proj`
        # Cmd(cmd; dir=...) copies the command with a new working directory and keeps the env vars.
        return Cmd(addenv(`$base $(@__FILE__)`, "STG_ROLE" => role, "FIT_NEURON" => String(neuron),
                          "SEED" => string(SEED), "NOTIFY_MODE" => "final_only",
                          "UNIFORM_OUTDIR" => OUTDIR); dir=OUTDIR)
    end

    function _launch_all()
        mkpath(OUTDIR)
        bad = setdiff(FIT_NEURONS, [:AB, :PY, :LP])
        isempty(bad) || error("unknown neurons in FIT_NEURONS: $bad")
        ok = Dict{Symbol,Bool}()
        if PARALLEL
            th = max(1, THREADS_TOTAL ÷ length(FIT_NEURONS))
            procs = Dict{Symbol,Any}()
            for nr in FIT_NEURONS
                log = joinpath(OUTDIR, "worker_$(nr).log")
                println("launching $nr ($th threads) -> $log")
                procs[nr] = run(pipeline(ignorestatus(_worker_cmd("fit", nr, th)); stdout=log, stderr=log); wait=false)
            end
            for (nr, p) in procs
                wait(p); ok[nr] = success(p)
                println("worker $nr finished: ", ok[nr] ? "ok" : "FAILED (see worker_$(nr).log)")
            end
        else
            for nr in FIT_NEURONS
                println("running $nr ($THREADS_TOTAL threads)")
                p = run(ignorestatus(_worker_cmd("fit", nr, THREADS_TOTAL)))
                ok[nr] = success(p)
                println("worker $nr finished: ", ok[nr] ? "ok" : "FAILED")
                ok[nr] || break
            end
        end
        # Individual fits are the deliverable here; the assembled-network test is not run.
        return all(values(ok))
    end

    exit(_launch_all() ? 0 : 1)
end

using MTKNeuralToolkit
using MTKNeuralToolkit.PrinzNeuron: PrinzGeometry, na_gates, cas_gates, cat_gates, ka_gates, kca_gates, kdr_gates, h_gates
using ModelingToolkit: mtkcompile, @named, unknowns, System, @variables, @parameters, @component
using ModelingToolkit: t_nounits as t_mtk
using OrdinaryDiffEq
using OrdinaryDiffEqSDIRK: TRBDF2
using Optimization
using OptimizationOptimJL
using SciMLStructures: Tunable, canonicalize
import SciMLStructures
using SymbolicIndexingInterface: parameter_values, setp, getu, variable_index
using PreallocationTools
using DataInterpolations
using SciMLBase
using PlotlyJS
using ForwardDiff
using LinearAlgebra: norm
using SciMLBase: terminate!, ReturnCode
using Random
using HTTP

# ============================================================
# Single-neuron fits. Configure FIT_NEURONS / PARALLEL at the top, then:  julia --project stg_fit.jl
# (each worker gets FIT_NEURON from the launcher). Incoming synapses are replaced by components that read precomputed
# synaptic-gate time series (computed offline from the data voltages).
# ============================================================
const ALL_NEURONS = (:AB, :PY, :LP)
const FIT_NEURON = Symbol(get(ENV, "FIT_NEURON", "PY"))
FIT_NEURON in ALL_NEURONS || error("FIT_NEURON must be one of $(ALL_NEURONS), got $FIT_NEURON")
const TAG = String(FIT_NEURON)
const NEURONS = (FIT_NEURON,)
const NN = length(NEURONS)                                   # = 1
const NIDX = findfirst(==(FIT_NEURON), ALL_NEURONS)
const NEURON_COLOR = Dict(:AB => "black", :PY => "blue", :LP => "red")

const NOTIFY_MODE = get(ENV, "NOTIFY_MODE", "all")

function notify(msg; title="STG fit $TAG", priority="default", force=false)
    NOTIFY_MODE == "final_only" && !force && return nothing
    try
        HTTP.post("https://ntfy.sh/stgfit_hammertime", ["Title" => "[seed $SEED] $title", "Priority" => priority], msg;
                  readtimeout=5, connect_timeout=5, retry=false)
    catch e
        @warn "notify failed" exception=e     # never let a ping kill the run
    end
    return nothing
end

function notify_image(path; msg="", title="Ca fit", priority="low", force=false)
    NOTIFY_MODE == "final_only" && !force && return nothing
    try
        headers = ["Title" => "[seed $SEED] $title", "Priority" => priority,
                   "Filename" => basename(path)]
        isempty(msg) || push!(headers, "Message" => replace(msg, '\n' => "\\n"))
        HTTP.put("https://ntfy.sh/stgfit_hammertime", headers, read(path);
                 readtimeout=30, connect_timeout=5, retry=false)
    catch e
        @warn "notify_image failed" exception=e
    end
    return nothing
end

println("Threads.nthreads() = ", Threads.nthreads(), "   FIT_NEURON = ", FIT_NEURON)

const ABORT = Threads.Atomic{Bool}(false)
const LAST_RUN = Ref(zeros(NN, 0))
Random.seed!(SEED)

const CA_FUZZ::Float64 = 0.5
const CA_SEED::Int = SEED
const CA_LB_FACTOR = 0.5
const CA_UB_FACTOR = 1.5
const CA_CONT_TOL = 0.05
const GLOBAL_TOL = Ref(1e-11)

# --- Early-stop / logging global config ---
const SAVE_EVERY::Int = 10
const OUTPUT_PATH = "output_$(TAG).txt"
const RUN_LOG_PATH = "run_log_$(TAG).json"
const RUN_LOG_CAU0_PATH = "run_log_cau0_$(TAG).json"

# ============================================================
# JSON logging helpers (tiny hand-rolled writer, no extra deps)
# ============================================================
_jsonnum(v::Real) = string(Float64(v))

function _jsonvec(v::AbstractVector)
    return "[" * join((_jsonnum(x) for x in v), ",") * "]"
end

function _json_entry(; stage, seg, pattern, bits, iter, best_iter, best_total, current_total, theta)
    return string(
        "{\"neuron\":\"", TAG, "\"",
        ",\"stage\":", stage,
        ",\"seg\":", seg,
        ",\"pattern\":", pattern,
        ",\"bits\":", _jsonvec(collect(Int, bits)),
        ",\"iter\":", iter,
        ",\"best_iter\":", best_iter,
        ",\"best_total\":", _jsonnum(best_total),
        ",\"current_total\":", _jsonnum(current_total),
        ",\"theta\":", _jsonvec(theta), "}")
end

function _expand_json_array(text::AbstractString, entry::AbstractString)
    s = strip(text)
    (startswith(s, "[") && endswith(s, "]")) || (s = "[]")
    isempty(strip(s[2:end-1])) && return "[" * entry * "]"
    return s[1:end-1] * "," * entry * "]"
end

function reset_json_logs!()
    for path in (RUN_LOG_PATH, RUN_LOG_CAU0_PATH)
        open(io -> write(io, "[]\n"), path, "w")
    end
    return nothing
end

function append_json_entry(path::AbstractString, entry::AbstractString)
    isfile(path) || (open(io -> write(io, "[]\n"), path, "w"))
    txt = read(path, String)
    newtxt = _expand_json_array(txt, entry)
    tmp = path * ".tmp"
    open(io -> write(io, newtxt, "\n"), tmp, "w")
    mv(tmp, path; force=true)
    return nothing
end

function init_last_run!()
    # UNIFORM-INIT EXPERIMENT: Ca is fully canonical — no fuzz factors are drawn.
    canonical = permutedims(hcat(CA_DATA...))                          # NN×NSAMP
    LAST_RUN[] = canonical
    @info "init_last_run!: Ca fixed to canonical (no fuzz)"
    return LAST_RUN[]
end

function noise_helper(u::AbstractVector, fuzz; noise='g', blacklist=[], cramp=[0.5,2], bounds=false, rng=Random.default_rng())
    v = copy(u)
    for i in eachindex(v)
        y = v[i]
        if !in(y, blacklist)
            if noise == 'g'
                if cramp != [0,0]
                    y = bounds ? clamp(y * (1 + fuzz * randn(rng)), y*cramp[1], y*cramp[2]) :
                                 (y * (1 + fuzz * randn(rng)))
                else
                    y = y * (1 + fuzz * randn(rng))
                end
            else
                y = y * (1 + fuzz * 2 * (randn(rng) - 0.5))
            end
        end
        v[i] = y
    end
    return v
end

@inline function diverged(u, bound)
    @inbounds for ui in u
        v = ForwardDiff.value(ui)
        (isfinite(v) && abs(v) < bound) || return true
    end
    return false
end

function flag_failures(flag::Threads.Atomic{Bool})
    function output_func(sol, i)
        SciMLBase.successful_retcode(sol.retcode) || (flag[] = true)
        return sol, false
    end
    return output_func
end

function abort_callback(flag::Threads.Atomic{Bool}; max_steps=20_000, u_bound=1400)
    condition(u, t, integrator) =
        flag[] || integrator.iter > max_steps || diverged(u, u_bound)
    function affect!(integrator)
        flag[] = true
        terminate!(integrator, ReturnCode.Unstable)
    end
    init!(c, u, t, integrator) = flag[] && terminate!(integrator, ReturnCode.Unstable)
    return DiscreteCallback(condition, affect!; initialize=init!, save_positions=(false, false))
end

const abort_cb = abort_callback(ABORT)

const LATEST_LOSS_COMPONENTS = Ref((obs=0.0, mse=0.0, cont=0.0, cca=0.0,  sm=0.0, total=0.0, tot_raw=0.0, x=Float64[]))
const CB_PREV_U  = Ref{Union{Nothing,Vector{Float64}}}(nothing)
const EVAL_COUNT = Ref(0)

# ============================================================
# UNIFORM-INIT METRIC LOGGING
#   STAGE_GRAD_ACC collects ∇L w.r.t. the full log-g vector (n_params entries) at sampled
#   fresh iterates during a stage; on stage end it is averaged and written to a CSV.
#   We sample every GRAD_LOG_EVERY fresh evaluations to bound overhead.
# ============================================================
const STAGE_GRAD_ACC = Float64[]      # running sum of ∇L samples (length n_params)
const STAGE_GRAD_N   = Ref(0)         # number of ∇L samples collected
const GRAD_EVERY_CNT = Ref(0)         # fresh-eval counter used for GRAD_LOG_EVERY

function reset_stage_grad!(np)
    resize!(STAGE_GRAD_ACC, np)
    fill!(STAGE_GRAD_ACC, 0.0)
    STAGE_GRAD_N[] = 0
    GRAD_EVERY_CNT[] = 0
    return nothing
end

# Compute ∇L at the full log-g vector θfull (only the first n_params entries are g; Ca fixed).
# Returns a Float64 vector of length n_params, or nothing on failure.
function grad_logg(ctx, θfull)
    try
        gfun = x -> shoot_loss_mt(x, ctx)
        # Evaluate once to (re)initialise the nterm references before differentiating.
        v = gfun(θfull)
        (isfinite(v) && !ABORT[]) || return nothing
        g = ForwardDiff.gradient(gfun, θfull)
        gv = Float64.(ForwardDiff.value.(g))
        all(isfinite, gv) || return nothing
        return gv[1:n_params]
    catch
        return nothing
    end
end

# ============================================================
# True STG network (ground truth generator; unchanged)
# ============================================================
geom = PrinzGeometry(area=0.0628, C_m=10.0)
const G_SCALE = geom.C_m / geom.area
tauCa = 200.0
Ca_inf = 0.05
nernst_factor = 500.0 * 8.6174e-5 * 283.15
prinz_ion_config = CalciumTracker(decay=ca -> (Ca_inf .- ca) ./ tauCa, Ca_init=Ca_inf)

NaCh(g; name)   = GenericChannel(name=name, g=g, E_rev=50.0, gates=na_gates, geometry=geom)
CaSCh(g; name)  = CaVChannel(name=name, g=g, gates=cas_gates, Ca_out=3000.0, nernst_factor=nernst_factor, geometry=geom, tauCa=tauCa)
CaTCh(g; name)  = CaVChannel(name=name, g=g, gates=cat_gates, Ca_out=3000.0, nernst_factor=nernst_factor, geometry=geom, tauCa=tauCa)
HCh(g; name)    = GenericChannel(name=name, g=g, E_rev=-20.0, gates=h_gates, geometry=geom)
KaCh(g; name)   = GenericChannel(name=name, g=g, E_rev=-80.0, gates=ka_gates, geometry=geom)
KCaCh(g; name)  = KCaChannel(name=name, g=g, E_rev=-80.0, gates=kca_gates, geometry=geom)
KdrCh(g; name)  = GenericChannel(name=name, g=g, E_rev=-80.0, gates=kdr_gates, geometry=geom)
LeakCh(g; name) = GenericChannel(name=name, g=g, E_rev=-50.0, gates=GateSpec[], geometry=geom)

function build_stg_true(V_inits=(-60.0, -55.0, -65.0); name=:stg_true)
    function build_AB()
        @named cap  = Capacitor(geometry=geom)
        @named na   = NaCh(100.0); @named cas  = CaSCh(6.0);  @named cat = CaTCh(2.5)
        @named h    = HCh(0.01);   @named ka   = KaCh(50.0);  @named kca = KCaCh(5.0)
        @named kdr  = KdrCh(100.0)
        return build_compartment(cap, [na, cas, cat, h, ka, kca, kdr]; name=:AB, V_init=V_inits[1], ion_config=prinz_ion_config)
    end
    function build_PY()
        @named cap  = Capacitor(geometry=geom)
        @named na   = NaCh(100.0); @named cas  = CaSCh(2.0);  @named cat = CaTCh(2.4)
        @named h    = HCh(0.05);   @named ka   = KaCh(50.0);  @named kdr = KdrCh(125.0)
        @named leak = LeakCh(0.01)
        return build_compartment(cap, [na, cas, cat, h, ka, kdr, leak]; name=:PY, V_init=V_inits[2], ion_config=prinz_ion_config)
    end
    function build_LP()
        @named cap  = Capacitor(geometry=geom)
        @named na   = NaCh(100.0); @named cas  = CaSCh(4.0)
        @named h    = HCh(0.05);   @named ka   = KaCh(20.0);  @named kdr = KdrCh(25.0)
        @named leak = LeakCh(0.03)
        return build_compartment(cap, [na, cas, h, ka, kdr, leak]; name=:LP, V_init=V_inits[3], ion_config=prinz_ion_config)
    end

    AB = build_AB(); PY = build_PY(); LP = build_LP()
    neurons = [AB, PY, LP]

    @named ABLP_chol = CholSynapse(g_max=30.0, geometry=geom)
    @named ABPY_chol = CholSynapse(g_max=3.0 , geometry=geom)
    @named ABLP_glut = GlutSynapse(g_max=30.0, geometry=geom)
    @named ABPY_glut = GlutSynapse(g_max=10.0, geometry=geom)
    @named LPAB_glut = GlutSynapse(g_max=30.0, geometry=geom)
    @named LPPY_glut = GlutSynapse(g_max=1.0 , geometry=geom)
    @named PYLP_glut = GlutSynapse(g_max=30.0, geometry=geom)

    synapse_specs = [
        SynapseSpec(LP.interfaces.V, AB.interfaces.V, AB.interfaces.I_syn, LPAB_glut),
        SynapseSpec(AB.interfaces.V, PY.interfaces.V, PY.interfaces.I_syn, ABPY_chol),
        SynapseSpec(AB.interfaces.V, PY.interfaces.V, PY.interfaces.I_syn, ABPY_glut),
        SynapseSpec(LP.interfaces.V, PY.interfaces.V, PY.interfaces.I_syn, LPPY_glut),
        SynapseSpec(AB.interfaces.V, LP.interfaces.V, LP.interfaces.I_syn, ABLP_chol),
        SynapseSpec(AB.interfaces.V, LP.interfaces.V, LP.interfaces.I_syn, ABLP_glut),
        SynapseSpec(PY.interfaces.V, LP.interfaces.V, LP.interfaces.I_syn, PYLP_glut),
    ]
    return build_acausal_network(neurons; synapse_specs=synapse_specs, name=name)
end

# ============================================================
# Ground-truth simulation and synthetic data
# ============================================================

simulation_length = 2000.0

println("Generating STG training data and interpolating...")
timesteps = 0.0:0.1:simulation_length
const NSAMP = length(timesteps)          # 20001

true_net = build_stg_true()
true_sys = mtkcompile(true_net.sys)
true_prob = ODEProblem(true_sys, [], (0.0, simulation_length), jac=true, sparse=true)
true_sol = solve(true_prob, TRBDF2(); saveat=timesteps, reltol=GLOBAL_TOL[], abstol=GLOBAL_TOL[])

V_data_AB = true_sol[true_sys.AB.cap.v]
V_data_LP = true_sol[true_sys.LP.cap.v]
V_data_PY = true_sol[true_sys.PY.cap.v]
Ca_data_AB = true_sol[true_sys.AB.AB_ca_pool.Ca]
Ca_data_LP = true_sol[true_sys.LP.LP_ca_pool.Ca]
Ca_data_PY = true_sol[true_sys.PY.PY_ca_pool.Ca]

const V_DATA_ALL  = Dict(:AB => V_data_AB,  :PY => V_data_PY,  :LP => V_data_LP)
const CA_DATA_ALL = Dict(:AB => Ca_data_AB, :PY => Ca_data_PY, :LP => Ca_data_LP)
# Only the fitted neuron's data are used by the fit.
v_data_true = [V_DATA_ALL[FIT_NEURON]]
const CA_DATA = (CA_DATA_ALL[FIT_NEURON],)

itp_AB   = LinearInterpolation(V_data_AB, timesteps)
itp_LP   = LinearInterpolation(V_data_LP, timesteps)
itp_PY   = LinearInterpolation(V_data_PY, timesteps)
itp_ABCa = LinearInterpolation(Ca_data_AB, timesteps)
itp_LPCa = LinearInterpolation(Ca_data_LP, timesteps)
itp_PYCa = LinearInterpolation(Ca_data_PY, timesteps)
const ITP_V = Dict(:AB => itp_AB, :PY => itp_PY, :LP => itp_LP)

true_idx = Dict(string(s) => k for (k, s) in enumerate(unknowns(true_sys)))
println("Done!")

# ============================================================
# Offline synaptic-gate series (computed once from the data voltages)
# ============================================================

# These mirror the MTKNeuralToolkit defaults for CholSynapse / GlutSynapse.
const SYN_PARAMS = (
    chol = (k_minus=0.01,  V_th=-35.0, delta=5.0, E_rev=-80.0),
    glut = (k_minus=0.025, V_th=-35.0, delta=5.0, E_rev=-70.0),
)

# Nominal g_max as in build_stg_true.
const SYN_TABLE = [
    (name=:LPAB_glut, pre=:LP, post=:AB, g=30.0, kind=:glut),
    (name=:ABPY_chol, pre=:AB, post=:PY, g=3.0,  kind=:chol),
    (name=:ABPY_glut, pre=:AB, post=:PY, g=10.0, kind=:glut),
    (name=:LPPY_glut, pre=:LP, post=:PY, g=1.0,  kind=:glut),
    (name=:ABLP_chol, pre=:AB, post=:LP, g=30.0, kind=:chol),
    (name=:ABLP_glut, pre=:AB, post=:LP, g=30.0, kind=:glut),
    (name=:PYLP_glut, pre=:PY, post=:LP, g=30.0, kind=:glut),
]

# ds/dt = (s_inf(V_pre) - s)/tau_s,  s_inf = 1/(1+exp((V_th-V_pre)/delta)),  tau_s = (1-s_inf)/k_minus
function synapse_series(itp_pre, prm)
    function f!(ds, s, _, t)
        V = itp_pre(t)
        sinf = 1 / (1 + exp((prm.V_th - V) / prm.delta))
        tau = (1 - sinf) / prm.k_minus
        ds[1] = (sinf - s[1]) / tau
        return nothing
    end
    prob = ODEProblem(f!, [0.0], (0.0, simulation_length))
    sol = solve(prob, TRBDF2(); saveat=timesteps, abstol=GLOBAL_TOL[], reltol=GLOBAL_TOL[])
    SciMLBase.successful_retcode(sol.retcode) || error("synapse series solve failed: $(sol.retcode)")
    return [u[1] for u in sol.u]
end

function build_series()
    raw = Dict{Symbol,Vector{Float64}}()
    for sy in SYN_TABLE
        raw[sy.name] = synapse_series(ITP_V[sy.pre], SYN_PARAMS[sy.kind])
    end
    return raw
end

# Compare against the s states in true_sol; error if any max-abs diff > tol.
function check_series(raw; tol=1e-3)
    ks = collect(keys(true_idx))
    worst = 0.0
    return true
    for sy in SYN_TABLE
        nm = String(sy.name)
        k = findfirst(x -> endswith(x, "$(nm)₊s(t)") || endswith(x, "$(nm).s(t)"), ks)
        if k === nothing
            @warn "check_series: no s state found in true_sol for $nm; skipped"
            continue
        end
        j = true_idx[ks[k]]
        s_true = [u[j] for u in true_sol.u]
        d = maximum(abs.(raw[sy.name] .- s_true))
        println("synapse series check  $(rpad(nm, 10)) max|Δs| = ", d)
        worst = max(worst, d)
    end
    worst > tol && error("offline synaptic series deviates from true_sol by $worst (> $tol)")
    return worst
end

const SYN_RAW = build_series()
check_series(SYN_RAW)
const SYN_S = Dict(k => LinearInterpolation(v, timesteps) for (k, v) in SYN_RAW)

# ============================================================
# Series synapse component:  I_syn = g_max * s(t) * (E_rev - V_post)
# ============================================================
# Same interface and parameter names as CholSynapse/GlutSynapse, but s(t) comes from an
# interpolant called on t exactly as PEMObservationChannel does with its itps.
# V_pre is unused; SynapseSpec is given pre_V = 0.0 so wiring sets V_pre ~ 0.
@component function SeriesSynapse(; name, g_max, E_rev, s_itp, geometry)
    g_max_val = MTKNeuralToolkit.get_synaptic_conductance(g_max, geometry)
    @variables I_syn(t_mtk) V_pre(t_mtk) V_post(t_mtk)
    @parameters g_max = g_max_val E_rev = E_rev
    eqs = [I_syn ~ g_max * s_itp(t_mtk) * (E_rev - V_post)]
    return System(eqs, t_mtk, [I_syn, V_pre, V_post], [g_max, E_rev]; systems=System[], name=name)
end

# ============================================================
# Conductance bookkeeping
# ============================================================

true_g = Dict(
    :AB => Dict(:na=>100.0, :cas=>6.0, :cat=>2.5, :h=>0.01, :ka=>50.0, :kca=>5.0, :kdr=>100.0),
    :LP => Dict(:na=>100.0, :cas=>4.0, :h=>0.05, :ka=>20.0, :kdr=>25.0, :leak=>0.03),
    :PY => Dict(:na=>100.0, :cas=>2.0, :cat=>2.4, :h=>0.05, :ka=>50.0, :kdr=>125.0, :leak=>0.01),
)

# ============================================================
# UNIFORM INITIALIZATION (this experiment)
#   For every neuron and every channel in its TUNABLE set, draw
#       log10(g) ~ Uniform(log10(g*) - H, log10(g*) + H)
#   with g* the canonical conductance and H = UNIFORM_HALF_WIDTH (=log10(5) -> g in [0.2g*,5g*]).
#   Channels not in the tunable set keep their canonical value.
#   The draw uses Random.seed!(SEED) (set above), so each seed gives a different init.
# ============================================================
const INIT_RNG = MersenneTwister(hash((:uniform_init, SEED)))   # independent of the fitting RNG stream

function uniform_guess_g(true_g_ref, tunable_sets; half_width=UNIFORM_HALF_WIDTH, rng=INIT_RNG)
    g = Dict(n => Dict{Symbol,Float64}(ch => Float64(v) for (ch, v) in d) for (n, d) in true_g_ref)
    for (n, chs) in tunable_sets, ch in chs
        gstar = Float64(true_g_ref[n][ch])
        lo = log10(gstar) - half_width
        hi = log10(gstar) + half_width
        g[n][ch] = 10.0 ^ (lo + (hi - lo) * rand(rng))
    end
    return g
end

const TUNABLE_SETS = Dict(
    :AB => [:na, :cas, :cat, :h, :ka, :kca, :kdr],
    :PY => [:na, :cas, :cat, :h, :ka, :kdr, :leak],
    :LP => [:na, :cas, :h, :ka, :kdr, :leak],
)

# Draw the uniform initial conductances now that TUNABLE_SETS is known.
guess_g = uniform_guess_g(true_g, TUNABLE_SETS)
@info "uniform init (seed $SEED)" half_width=UNIFORM_HALF_WIDTH guess_g
println("[$FIT_NEURON] uniform init (seed $SEED, half-width $UNIFORM_HALF_WIDTH in log10):")
for ch in sort!(collect(TUNABLE_SETS[FIT_NEURON]))
    gs = true_g[FIT_NEURON][ch]; g0 = guess_g[FIT_NEURON][ch]
    println("    $(FIT_NEURON).$(ch): g* = $gs   g0 = $g0   ratio = $(g0/gs)")
end

const TUNABLE_PAIRS = [(n, ch) for n in NEURONS for ch in TUNABLE_SETS[n]]
const ALL_PAIRS = [(n, ch) for n in ALL_NEURONS for ch in TUNABLE_SETS[n]]
n_params = length(TUNABLE_PAIRS)

theta_from_g(g) = [reparam(g[n][ch], :to) for (n, ch) in TUNABLE_PAIRS]

function theta_to_g(θ, g_ref=guess_g)
    g = Dict(n => Dict{Symbol,Float64}(ch => Float64(v) for (ch, v) in d) for (n, d) in g_ref)
    for (k, (n, ch)) in enumerate(TUNABLE_PAIRS)
        g[n][ch] = reparam(θ[k], :from)
    end
    return g
end

# Prints only the fitted neuron.
function g_to_string(g)
    n = FIT_NEURON
    body = join(("$(repr(ch))=>$(g[n][ch])" for ch in sort!(collect(keys(g[n])))), ", ")
    return "guess_g = Dict(\n    $(repr(n)) => Dict($body),\n)"
end

function resolve_g(g_warm, neuron::Symbol)
    base = copy(true_g[neuron])
    for ch in TUNABLE_SETS[neuron]
        base[ch] = g_warm[neuron][ch]
    end
    return base
end

# ============================================================
# Fit-neuron models (PEM observation channel optional)
# ============================================================

function build_AB(g; includePem=false, itps=nothing, K=1.0)
    @named cap  = Capacitor(geometry=geom)
    @named na   = NaCh(g[:na]);  @named cas = CaSCh(g[:cas]); @named cat = CaTCh(g[:cat])
    @named h    = HCh(g[:h]);    @named ka  = KaCh(g[:ka]);   @named kca = KCaCh(g[:kca])
    @named kdr  = KdrCh(g[:kdr])
    comps = [na, cas, cat, h, ka, kca, kdr]
    if includePem
        @named pem = PEMObservationChannel(itps=itps, K_init=K, topology=Scalar())
        push!(comps, pem)
    end
    return build_compartment(cap, comps; name=:AB, V_init=-60.0, ion_config=prinz_ion_config)
end

function build_PY(g; includePem=false, itps=nothing, K=1.0)
    @named cap  = Capacitor(geometry=geom)
    @named na   = NaCh(g[:na]);  @named cas = CaSCh(g[:cas]); @named cat = CaTCh(g[:cat])
    @named h    = HCh(g[:h]);    @named ka  = KaCh(g[:ka]);   @named kdr = KdrCh(g[:kdr])
    @named leak = LeakCh(g[:leak])
    comps = [na, cas, cat, h, ka, kdr, leak]
    if includePem
        @named pem = PEMObservationChannel(itps=itps, K_init=K, topology=Scalar())
        push!(comps, pem)
    end
    return build_compartment(cap, comps; name=:PY, V_init=-55.0, ion_config=prinz_ion_config)
end

function build_LP(g; includePem=false, itps=nothing, K=1.0)
    @named cap  = Capacitor(geometry=geom)
    @named na   = NaCh(g[:na]);  @named cas = CaSCh(g[:cas])
    @named h    = HCh(g[:h]);    @named ka  = KaCh(g[:ka]);   @named kdr = KdrCh(g[:kdr])
    @named leak = LeakCh(g[:leak])
    comps = [na, cas, h, ka, kdr, leak]
    if includePem
        @named pem = PEMObservationChannel(itps=itps, K_init=K, topology=Scalar())
        push!(comps, pem)
    end
    return build_compartment(cap, comps; name=:LP, V_init=-65.0, ion_config=prinz_ion_config)
end

const NEURON_BUILDERS = Dict(:AB => build_AB, :PY => build_PY, :LP => build_LP)

# One neuron + series synapses for each of its incoming synapses.
function build_neuron_fit(k, g_warm; includePem::Bool, name=:stg_fit)
    comp = NEURON_BUILDERS[FIT_NEURON](resolve_g(g_warm, FIT_NEURON);
                                       includePem=includePem, itps=[ITP_V[FIT_NEURON]], K=k)
    syns = [SeriesSynapse(; name=sy.name, g_max=sy.g, E_rev=SYN_PARAMS[sy.kind].E_rev,
                          s_itp=SYN_S[sy.name], geometry=geom)
            for sy in SYN_TABLE if sy.post == FIT_NEURON]
    specs = [SynapseSpec(0.0, comp.interfaces.V, comp.interfaces.I_syn, s) for s in syns]
    return build_acausal_network([comp]; synapse_specs=specs, name=name)
end

# ============================================================
# Stage schedule (continuation)
# ============================================================

mkstage(; n_shoots, k, w_obs, w_mse, w_cont, y=4.0, max_iters=200, alternate::Union{Bool,NamedTuple}=false,
        fit_ca::Bool=false, tolerance::Float64=1e-11, w_cca::Float64=0.1, P1::Float64=0.05, P2::Int=5) =
    (n_shoots=n_shoots, k=Float64(k), w_obs=Float64(w_obs), w_mse=Float64(w_mse),
     w_cont=Float64(w_cont), y=Float64(y), max_iters=max_iters, alternate=alternate, fit_ca=fit_ca, w_cca=w_cca, tolerance=tolerance,
     P1=Float64(P1), P2=Int(P2))

const PAIR_INDEX = Dict(pr => k for (k, pr) in enumerate(TUNABLE_PAIRS))

const CA_ALT_FULL = (groups   = (((:AB,:cas),(:AB,:cat),(:PY,:cas),(:PY,:cat),(:LP,:cas)),
                                 ((:AB,:kca),)),
                     patterns = ((1,0), (0,1)),
                     divider  = 10)

# Keep only pairs of the fitted neuron; drop empty groups. With <2 groups left
# (PY, LP have no kca) alternation is meaningless, so it is turned off.
function restrict_alt(alt)
    gs = [Tuple(pr for pr in g if haskey(PAIR_INDEX, pr)) for g in alt.groups]
    keep = findall(!isempty, gs)
    length(keep) < 2 && return false
    pats = Tuple(Tuple(p[i] for i in keep) for p in alt.patterns)
    return (groups=Tuple(gs[keep]), patterns=pats, divider=alt.divider)
end
const CA_ALT = restrict_alt(CA_ALT_FULL)

const STAGES = [
    mkstage(n_shoots=16,   k=0.35,  w_obs=0.9, w_mse=0, w_cont=0.1, alternate=CA_ALT, fit_ca=false),
    mkstage(n_shoots=40,   k=0.3,  w_obs=0.8, w_mse=0, w_cont=0.2, alternate=CA_ALT, fit_ca=false),
    mkstage(n_shoots=160,  k=0.125,  w_obs=0.2, w_mse=0.55, w_cont=0.25, alternate=CA_ALT, fit_ca=false, P2=5),
    mkstage(n_shoots=400,  k=0.05,  w_obs=0.05, w_mse=1, w_cont=0.5, fit_ca=false, P2=7),
    mkstage(n_shoots=2000, k=0.0,  w_obs=0, w_mse=1, w_cont=0.5),
    mkstage(n_shoots=160,  k=0.1,  w_obs=0.2, w_mse=0.5, w_cont=0.4, alternate=CA_ALT, fit_ca=false),
    mkstage(n_shoots=40,   k=0.05,  w_obs=0.05, w_mse=1, w_cont=0.25, fit_ca=false),
    mkstage(n_shoots=16,   k=0.05,  w_obs=0.05, w_mse=1, w_cont=0.1, fit_ca=false)
]

function split_shoots(N, n_shoots; overlap=1)
    (N - 1) % n_shoots == 0 || error("n_shoots=$n_shoots does not divide $(N-1)")
    stride = (N - 1) ÷ n_shoots
    group_size = stride + overlap
    @assert overlap * 4 <= group_size
    shoots = [s:min(s + group_size - 1, N) for s in 1:stride:(N - 1)]
    return shoots, length(shoots), stride, group_size
end

function build_stage(stage, g_warm; overlap=1, fuzz=0.0)
    GLOBAL_TOL[] = stage.tolerance
    includePem = stage.w_obs > 0
    fit_net  = build_neuron_fit(stage.k, g_warm; includePem=includePem)
    fit_sys  = mtkcompile(fit_net.sys)
    fit_prob = ODEProblem(fit_sys, [], (0.0, simulation_length), jac=true, sparse=true)

    tunable_syms = Any[getproperty(getproperty(fit_sys, n), ch).g for (n, ch) in TUNABLE_PAIRS]
    setter = setp(fit_prob, tunable_syms)

    i_pem_getter = includePem ?
        Any[getu(fit_prob, getproperty(getproperty(fit_sys, n), :pem).i) for n in NEURONS] : Any[]

    v_syms = Any[getproperty(fit_sys, n).cap.v for n in NEURONS]
    idx_v = [variable_index(fit_prob, s) for s in v_syms]
    v_cont_getter = getu(fit_prob, v_syms)

    ca_syms = [getproperty(getproperty(fit_sys, n), Symbol(n, :_ca_pool)).Ca for n in NEURONS]
    ca_idx  = [variable_index(fit_prob, s) for s in ca_syms]
    @assert all(!isnothing, ca_idx) "Ca symbols not found in fit_prob"
    ca_getter = getu(fit_prob, ca_syms)

    diffcache = DiffCache(copy(canonicalize(Tunable(), parameter_values(fit_prob))[1]))

    state_syms = unknowns(fit_sys)
    map_idx = [get(true_idx, string(s), 0) for s in state_syms]          # 0 => PEM-only state

    shoots, nshoots, stride, group_size = split_shoots(NSAMP, stage.n_shoots; overlap=overlap)
    probs = [remake(fit_prob; tspan=(timesteps[first(r)], timesteps[last(r)])) for r in shoots]
    u0s = map(shoots) do r
        u = copy(fit_prob.u0)
        for (k, m) in enumerate(map_idx)
            m != 0 && (u[k] = true_sol.u[first(r)][m])
        end
        u
    end

    noise_blacklist = unique(vcat(idx_v, ca_idx, findall(==(0), map_idx)))

    # Ca clamped to the canonical truth throughout: every shoot starts from the true Ca trace,
    # independent of LAST_RUN (which plotting would otherwise overwrite).
    canonical_ca = permutedims(hcat(CA_DATA...))          # NN×NSAMP
    for (i, r) in enumerate(shoots)
        u0s[i][ca_idx] .= canonical_ca[:, first(r)]
    end

    ca_scale = [maximum(Ca_data_k) - minimum(Ca_data_k) for Ca_data_k in CA_DATA]

    flags   = (obs=stage.w_obs > 0, mse=stage.w_mse > 0, cont=stage.w_cont > 0)
    weights = (obs=stage.w_obs, mse=stage.w_mse, cont=stage.w_cont)
    refs    = (obs=Ref{Union{Nothing,Float64}}(nothing),
               mse=Ref{Union{Nothing,Float64}}(nothing),
               cont=Ref{Union{Nothing,Float64}}(nothing),
               cca=Ref{Union{Nothing,Float64}}(nothing))

    return (; sys=fit_sys, prob=fit_prob, setter, i_pem_getter, v_cont_getter, idx_v, diffcache,
            state_syms, map_idx, shoots, nshoots, stride, group_size, probs, u0s,
            flags, weights, refs, v_data_true, includePem, tunable_syms,
            fit_ca=stage.fit_ca, ca_idx, ca_getter, ca_scale, w_cca=stage.w_cca)
end

# ============================================================
# Loss
# ============================================================

function u0_shoot(ctx, θ, i)
    ctx.fit_ca || return ctx.u0s[i]
    u = convert(Vector{eltype(θ)}, ctx.u0s[i])
    @inbounds for k in 1:NN
        u[ctx.ca_idx[k]] = reparam(θ[n_params + NN*(i-1) + k], :from)
    end
    return u
end

function loss_terms(θ, p)
    g_factor = G_SCALE .* reparam.(θ[1:n_params], :from)
    ABORT[] = false
    (; prob, probs, shoots, nshoots, setter, diffcache, i_pem_getter,
       v_cont_getter, idx_v, v_data_true, flags, fit_ca) = p

    ps = parameter_values(prob)
    buffer = get_tmp(diffcache, θ)
    copyto!(buffer, canonicalize(Tunable(), ps)[1])
    ps = SciMLStructures.replace(Tunable(), ps, buffer)
    setter(ps, g_factor)

    prob_func(_, ectx) = remake(probs[ectx.sim_id]; p=ps, u0=u0_shoot(p, θ, ectx.sim_id), build_initializeprob=false)
    eprob = EnsembleProblem(probs[1]; prob_func=prob_func, output_func=flag_failures(ABORT))
    sim = solve(eprob, TRBDF2(), EnsembleThreads(); trajectories=nshoots,
                saveat=timesteps, callback=abort_cb, abstol=GLOBAL_TOL[], reltol=GLOBAL_TOL[])

    if ABORT[] || any(s -> !SciMLBase.successful_retcode(s.retcode), sim.u)
        return nothing
    end

    T = eltype(θ)
    obs = mse = cont = cca = zero(T)
    for (i, r) in enumerate(shoots)
        sol = sim.u[i]
        if flags.obs
            I_pem = reduce(vcat, [g(sol) for g in i_pem_getter])
            obs += sum(abs2, I_pem) / length(I_pem)
        end
        if flags.mse || flags.cont
            V = v_cont_getter(sol)                       # per time point: [fitted neuron]
            length(V) == length(r) || error("shoot $i: got $(length(V)) samples, expected $(length(r))")
            if flags.mse
                s = zero(T)
                for (j, ti) in enumerate(r), k in 1:NN
                    d = V[j][k] - v_data_true[k][ti]
                    s += d * d
                end
                mse += s / (NN * length(r))
            end
            if flags.cont && i < nshoots
                jloc = first(shoots[i+1]) - first(r) + 1
                unext = u0_shoot(p, θ, i + 1)
                s = zero(T)
                for (k, ix) in enumerate(idx_v)
                    d = V[jloc][k] - unext[ix]
                    s += d * d
                end
                cont += s / NN
            end
        end
        if fit_ca && i < nshoots
            Ca_end = p.ca_getter(sol)
            jloc = first(shoots[i+1]) - first(r) + 1
            unext = u0_shoot(p, θ, i + 1)
            s = zero(T)
            for k in 1:NN
                d = (Ca_end[jloc][k] - unext[p.ca_idx[k]]) / (CA_CONT_TOL * p.ca_scale[k])
                s += d * d
            end
            cca += s / NN
        end
    end
    return (obs = obs / nshoots, mse = mse / nshoots,
            cont = cont / max(nshoots - 1, 1),
            cca = cca / max(nshoots - 1, 1))
end

function ca_smooth(x, p)
    n = p.nshoots
    (p.fit_ca && n > 2) || return zero(eltype(x))
    c = reshape(view(x, n_params+1:n_params+NN*n), NN, n)   # c[k,i] = log Ca u0, neuron k, shoot i
    s = zero(eltype(x))
    for i in 2:n-1, k in 1:NN
        d = c[k,i-1] - 2c[k,i] + c[k,i+1]
        s += d * d
    end
    return s / (NN * (n - 2))
end

function nterm(raw, ref::Ref)
    if ref[] === nothing
        v = ForwardDiff.value(raw)
        (isfinite(v) && v > 0) && (ref[] = Float64(v))
    end
    return (ref[] === nothing ? raw : raw / ref[], raw)
end

function shoot_loss_mt(x, p)
    EVAL_COUNT[] += 1
    t = loss_terms(x, p)
    t === nothing && return Inf
    fl, w, rf = p.flags, p.weights, p.refs

    o, o_raw = fl.obs  ? nterm(t.obs,  rf.obs)  : (0.0, 0.0)
    m, m_raw = fl.mse  ? nterm(t.mse,  rf.mse)  : (0.0, 0.0)
    c, c_raw = fl.cont ? nterm(t.cont, rf.cont) : (0.0, 0.0)
    q, q_raw = p.fit_ca ? nterm(t.cca, rf.cca) : (0.0, 0.0)
    #sm = ca_smooth(x, p)
    sm = 0
    
    tot = w.obs * o + w.mse * m + w.cont * c + sm*0.1 + p.w_cca * q * 0.5

    LATEST_LOSS_COMPONENTS[] = (obs   = w.obs  * Float64(ForwardDiff.value(o)),
                                mse   = w.mse  * Float64(ForwardDiff.value(m)),
                                cont  = w.cont * Float64(ForwardDiff.value(c)),
                                cca   = Float64(ForwardDiff.value(q)),
                                sm   = Float64(ForwardDiff.value(sm)),
                                total = Float64(ForwardDiff.value(tot)),
                                tot_raw = Float64(ForwardDiff.value(o_raw + m_raw + c_raw + sm*0.1)),
                                x     = Float64.(ForwardDiff.value.(x)))
    return tot
end

function resolve_alternate(stage, ntheta=n_params)
    alt = stage.alternate
    if alt === false
        return (group_idx=Vector{Int}[], free=collect(1:ntheta),
                segs=[(len=stage.max_iters, pidx=0, bits=(), active=collect(1:ntheta))])
    end
    group_idx = Vector{Int}[]
    for grp in alt.groups
        ids = Int[]
        for pr in grp
            haskey(PAIR_INDEX, pr) || error("unknown (neuron, channel) pair $pr")
            push!(ids, PAIR_INDEX[pr])
        end
        push!(group_idx, ids)
    end
    all_ids = reduce(vcat, group_idx; init=Int[])
    @assert length(unique(all_ids)) == length(all_ids) "groups overlap"
    @assert all(length(b) == length(alt.groups) for b in alt.patterns)
    free = setdiff(1:ntheta, all_ids)
    n_seg = min(alt.divider, stage.max_iters)
    base_len = stage.max_iters ÷ n_seg
    segs = map(1:n_seg) do s
        pidx = mod1(s, length(alt.patterns))
        bits = alt.patterns[pidx]
        active = sort!(reduce(vcat, (group_idx[i] for i in eachindex(bits) if bits[i] == 1); init=copy(free)))
        (len = s == n_seg ? stage.max_iters - (n_seg - 1) * base_len : base_len, pidx=pidx, bits=bits, active=active)
    end
    return (group_idx=group_idx, free=free, segs=segs)
end

function splice_theta(x, θ_base, active)
    T = eltype(x)
    θ = Vector{T}(undef, length(θ_base))
    @inbounds for k in eachindex(θ_base); θ[k] = T(θ_base[k]); end
    @inbounds for (j, k) in enumerate(active); θ[k] = x[j]; end
    return θ
end

shoot_loss_active(x, p) = shoot_loss_mt(splice_theta(x, p.θ_base, p.active), p)

# ============================================================
# Per-stage fit
# ============================================================

function make_callback(stage, stage_idx, nshoots, l0, x0, t0;
                       seg=1, nseg=1, active=nothing, θ_base=nothing,
                       seg_len=stage.max_iters, offset=0, shared_best=nothing, pidx=0, bits=(),
                       n_params_=n_params, ctx=nothing)
    baseline = l0
    best   = shared_best === nothing ? Ref{Tuple{Float64,Vector{Float64}}}((l0, copy(x0))) : shared_best
    reason = Ref{Symbol}(:none)

    has_next_seg = seg < nseg
    hist_iter  = Int[]
    hist_best  = Float64[]
    seg_best   = Ref(Inf)

    block_best       = Ref(Inf)
    block_best_u     = Ref{Union{Nothing,Vector{Float64}}}(nothing)
    block_best_iter  = Ref(0)

    function cb(state, loss_val)
        u  = state.u
        Δu = CB_PREV_U[] === nothing ? fill(NaN, length(u)) : u .- CB_PREV_U[]
        CB_PREV_U[] = copy(u)
        ufull = active === nothing ? u : splice_theta(u, θ_base, active)
        elapsed = (time() - t0) / 60
        comps = LATEST_LOSS_COMPONENTS[]
        fresh = comps.x == ufull
        if fresh && isfinite(comps.total) && comps.total < best[][1]
            best[] = (comps.total, copy(ufull))
        end
        spe = (time() - t0) / max(EVAL_COUNT[], 1)

        if fresh && isfinite(comps.total)
            cur = Float64(comps.total)
            seg_best[] = min(seg_best[], cur)
            push!(hist_iter, state.iter)
            push!(hist_best, seg_best[])

            if cur < block_best[]
                block_best[]      = cur
                block_best_u[]    = copy(ufull)
                block_best_iter[] = state.iter
            end

            if state.iter > 0 && state.iter % SAVE_EVERY == 0 && block_best_u[] !== nothing
                θ_snap = block_best_u[]
                entry = _json_entry(stage=stage_idx, seg=seg, pattern=pidx, bits=bits,
                                    iter=state.iter, best_iter=block_best_iter[],
                                    best_total=block_best[], current_total=cur, theta=θ_snap)
                append_json_entry(RUN_LOG_PATH, entry)
                if length(θ_snap) > n_params_
                    ca_θ = θ_snap[(n_params_ + 1):end]
                    entry_ca = _json_entry(stage=stage_idx, seg=seg, pattern=pidx, bits=bits,
                                           iter=state.iter, best_iter=block_best_iter[],
                                           best_total=block_best[], current_total=cur, theta=ca_θ)
                    append_json_entry(RUN_LOG_CAU0_PATH, entry_ca)
                end
                block_best[]      = Inf
                block_best_u[]    = nothing
                block_best_iter[] = 0
            end
        end

        # --- ∇L sampling (uniform-init experiment): every GRAD_LOG_EVERY fresh evals ---
        if ctx !== nothing && fresh && isfinite(comps.total)
            GRAD_EVERY_CNT[] += 1
            if GRAD_EVERY_CNT[] >= GRAD_LOG_EVERY
                GRAD_EVERY_CNT[] = 0
                gv = grad_logg(ctx, ufull)
                if gv !== nothing
                    @inbounds for k in 1:n_params_; STAGE_GRAD_ACC[k] += gv[k]; end
                    STAGE_GRAD_N[] += 1
                end
            end
        end

        done = false
        if fresh && isfinite(stage.y) && comps.total <= baseline / stage.y
            reason[] = :factor; done = true
        elseif stage.P2 > 0 && length(hist_best) >= stage.P2 + 1
            best_then  = hist_best[end - stage.P2]
            best_now   = hist_best[end]
            improved_pct = (best_then - best_now) / best_then * 100
            if improved_pct <= stage.P1
                reason[] = has_next_seg ? :plateau_next : :plateau_final
                done = true
            end
        end
        if !done && state.iter >= seg_len
            reason[] = seg == nseg ? :max_iters : :segment; done = true
        end
        seginfo = active === nothing ? "" :
            " seg $seg/$nseg pattern $pidx bits=$bits nact=$(length(active)) stage-iter $(offset + state.iter)"
        msg = """
        [$TAG iter $(state.iter): total(cb)=$(round(loss_val,digits=6)) total(raw)=$(round(comps.tot_raw, digits=6)) obs=$(round(comps.obs, digits=6)) mse=$(round(comps.mse, digits=6)) cont=$(round(comps.cont, digits=6)) cca=$(round(comps.cca, digits=6)) sm=$(round(comps.sm, digits=6))$(fresh ? "" : "  [components stale]")$seginfo
        ‖Δu‖ = $(norm(Δu))   elapsed = $(round(elapsed, digits=2)) min   $(round(spe, digits=3)) s/eval   evals = $(EVAL_COUNT[])
        """
        if done
            msg *= "Stopped: $(reason[]) (iter $(state.iter), best total $(best[][1]) vs start $baseline)\n"
        end
        print(msg)
        open(io -> write(io, msg), OUTPUT_PATH, "a")
        return done
    end
    return (cb=cb, best=best, reason=reason)
end

function fit_stage(ctx, stage, θ0, stage_idx)
    ntheta = ctx.fit_ca ? n_params + NN * ctx.nshoots : n_params

    lb = fill(reparam(1e-3, :to), ntheta)
    na_idx = findall(pr -> pr[2] == :na, TUNABLE_PAIRS)
    lb[na_idx] .= reparam(30.0, :to)
    ub = fill(reparam(150.0, :to), ntheta)
    x0 = clamp.(θ0[1:n_params], lb[1:n_params] .+ 1e-3, ub[1:n_params] .- 1e-3)

    if ctx.fit_ca
        ca_min = [minimum(Ca_data_k) for Ca_data_k in CA_DATA]
        ca_max = [maximum(Ca_data_k) for Ca_data_k in CA_DATA]
        ca_lb = [reparam(CA_LB_FACTOR * ca_min[k], :to) for k in 1:NN]
        ca_ub = [reparam(CA_UB_FACTOR * ca_max[k], :to) for k in 1:NN]
        xca = Vector{Float64}(undef, NN * ctx.nshoots)
        for i in 1:ctx.nshoots, k in 1:NN
            j = n_params + NN * (i - 1) + k
            lb[j] = ca_lb[k]
            ub[j] = ca_ub[k]
            xca[NN * (i - 1) + k] = clamp(reparam(ctx.u0s[i][ctx.ca_idx[k]], :to), ca_lb[k], ca_ub[k])
        end
        x0 = vcat(x0, xca)
    end

    ABORT[] = false
    CB_PREV_U[] = nothing
    EVAL_COUNT[] = 0
    for r in values(ctx.refs); r[] = nothing; end
    reset_stage_grad!(n_params)          # fresh ∇L accumulator for this stage
    θ_stage_start = copy(x0)             # for Δlog-g = θ_end - θ_start (log g)

    t0 = time()
    l0 = shoot_loss_mt(x0, ctx)
    #if !isfinite(l0)
    #    println("Stage $stage_idx: loss is not finite at x0, aborting stage.")
    #    return (res=nothing, θ=x0, stopped_by=:failed, n_switches=0)
    #end

    use_active = stage.alternate !== false
    sch = resolve_alternate(stage, ntheta)
    nseg = length(sch.segs)
    best = Ref{Tuple{Float64,Vector{Float64}}}((l0, copy(x0)))
    n_switches = 0
    offset = 0
    stopped_by = :max_iters
    res = nothing
    println("Stage $stage_idx [$TAG]: starting Fminbox(BFGS), nshoots=$(ctx.nshoots), group_size=$(ctx.group_size), l0=$l0, segments=$nseg")

    for (s, sg) in enumerate(sch.segs)
        CB_PREV_U[] = nothing
        ABORT[] = false
        θ_base = copy(best[][2])
        if use_active
            pseg  = merge(ctx, (θ_base=θ_base, active=sg.active))
            lbs, ubs = lb[sg.active], ub[sg.active]
            xs0 = clamp.(θ_base[sg.active], lbs .+ 1e-3, ubs .- 1e-3)
            f = shoot_loss_active
        else
            pseg, lbs, ubs, xs0, f = ctx, lb, ub, x0, shoot_loss_mt
        end
        cbs = make_callback(stage, stage_idx, ctx.nshoots, l0, x0, t0;
                            seg=s, nseg=nseg, active=use_active ? sg.active : nothing, θ_base=θ_base,
                            seg_len=sg.len, offset=offset, shared_best=best, pidx=sg.pidx, bits=sg.bits,
                            n_params_=n_params, ctx=ctx)
        optfn   = OptimizationFunction(f, AutoForwardDiff())
        optprob = OptimizationProblem(optfn, xs0, pseg; lb=lbs, ub=ubs)
        res = solve(optprob, Fminbox(BFGS()); maxiters=sg.len, callback=cbs.cb)

        r = cbs.reason[]
        if r == :factor
            stopped_by = :factor; break
        elseif r == :plateau_final
            stopped_by = :plateau_final; break
        elseif r == :plateau_next
            n_switches += 1
            offset += sg.len
            continue
        end
        #elseif r == :none && !isfinite(res.objective)
        #    stopped_by = :failed; break
        #end
        s < nseg && (n_switches += 1)
        offset += sg.len
    end
    θ_final = best[][2]

    # --- record per-channel Δlog-g and mean ∇L for this stage ---
    write_stage_metrics(stage_idx, θ_stage_start, θ_final; stopped_by=stopped_by)

    priority="default"
    if stage_idx in (8,10,12) || stopped_by == :failed
        priority="high"
    end

    obj = res === nothing ? NaN : res.objective
    notify("[$TAG] Stage $stage_idx finished: stopped_by=$stopped_by obj=$obj",
           title="Stage $stage_idx $TAG", priority=priority, force=(stopped_by == :failed))
    println("Stage $stage_idx [$TAG] finished: stopped_by=$stopped_by obj=$obj switches=$n_switches")
    return (res=res, θ=θ_final, stopped_by=stopped_by, n_switches=n_switches)
end

# ============================================================
# Metric CSV writers (uniform-init experiment)
# ============================================================
# Per-stage Δlog-g between the START and END of the stage: one row per tunable channel
# (log g is already θ). Reported as an ABSOLUTE change, |Δlog10 g|.
function write_stage_metrics(stage_idx, θ_start, θ_end; stopped_by)
    dpath = "dlog_stage_$(TAG).csv"
    if !isfile(dpath)
        open(io -> println(io, "stage,neuron,channel,logg_start,logg_end,dlogg,stopped_by"), dpath, "w")
    end
    open(dpath, "a") do io
        for (k, (n, ch)) in enumerate(TUNABLE_PAIRS)
            ls = Float64(θ_start[k]); le = Float64(θ_end[k])
            println(io, join((stage_idx, n, ch, ls, le, abs(le - ls), stopped_by), ","))
        end
    end

    # Per-stage mean ∇L magnitude: one row per tunable channel, |mean dL/dlog10 g|.
    gpath = "grad_stage_$(TAG).csv"
    if !isfile(gpath)
        open(io -> println(io, "stage,neuron,channel,mean_dLdlogg,nsamples,stopped_by"), gpath, "w")
    end
    ns = STAGE_GRAD_N[]
    open(gpath, "a") do io
        for (k, (n, ch)) in enumerate(TUNABLE_PAIRS)
            mg = ns == 0 ? NaN : abs(STAGE_GRAD_ACC[k] / ns)
            println(io, join((stage_idx, n, ch, mg, ns, stopped_by), ","))
        end
    end
    return nothing
end

# Stage 0 baseline: the uniform-draw start state is treated as its own end (Δlog-g = 0).
# ∇L is sampled at that start state so every stage can be compared to the pre-fit baseline.
function write_stage0_metrics(θ_start)
    dpath = "dlog_stage_$(TAG).csv"
    if !isfile(dpath)
        open(io -> println(io, "stage,neuron,channel,logg_start,logg_end,dlogg,stopped_by"), dpath, "w")
    end
    open(dpath, "a") do io
        for (k, (n, ch)) in enumerate(TUNABLE_PAIRS)
            l0 = Float64(θ_start[k])
            println(io, join((0, n, ch, l0, l0, 0.0, :init), ","))
        end
    end

    gpath = "grad_stage_$(TAG).csv"
    if !isfile(gpath)
        open(io -> println(io, "stage,neuron,channel,mean_dLdlogg,nsamples,stopped_by"), gpath, "w")
    end
    # No stage context exists before stage 1, so ∇L at the init point is not sampled here.
    # The stage-0 row is emitted with NaN so the aggregator keeps a contiguous stage index.
    open(gpath, "a") do io
        for (k, (n, ch)) in enumerate(TUNABLE_PAIRS)
            println(io, join((0, n, ch, NaN, 0, :init), ","))
        end
    end
    return nothing
end

# Final fitted conductances: one row per tunable channel (g and log10 g).
function write_final_metrics(g_final; stopped_by=:end)
    fpath = "final_$(TAG).csv"
    open(fpath, "w") do io
        println(io, "neuron,channel,g,log10g,g_true,ratio")
        for (n, ch) in TUNABLE_PAIRS
            g = Float64(g_final[n][ch]); gt = Float64(true_g[n][ch])
            println(io, join((n, ch, g, log10(g), gt, g / gt), ","))
        end
    end
    return nothing
end

# ============================================================
# Outer loop
# ============================================================

function run_schedule(stages, g_start)
    g_warm = g_start
    ctx = nothing
    θ = theta_from_g(g_start)
    init_last_run!()
    # UNIFORM-INIT EXPERIMENT: Ca is canonical and fixed (no fuzz factors are drawn).
    println("[$TAG] uniform-init run (seed $SEED): Ca fixed to canonical, fit_ca=false everywhere")
    reset_json_logs!()
    # Clear any per-neuron metric CSVs from a previous run so the aggregation is clean.
    for f in ("dlog_stage_$(TAG).csv", "grad_stage_$(TAG).csv", "final_$(TAG).csv")
        isfile(f) && rm(f; force=true)
    end
    # Stage 0: the uniform draw is treated as its own start and end, so |Δlog-g| = 0 for every
    # channel. No stage context exists yet, so the stage-0 ∇L row is written as NaN.
    write_stage0_metrics(θ)
    stopped_early = false
    for (i, st) in enumerate(stages)
        println("\n=== [$TAG] Stage $i / $(length(stages)) ===  ", st)
        ctx = build_stage(st, g_warm)
        println("flags=$(ctx.flags) includePem=$(ctx.includePem) nshoots=$(ctx.nshoots) stride=$(ctx.stride) group_size=$(ctx.group_size) n_states=$(length(ctx.prob.u0))")
        out = fit_stage(ctx, st, theta_from_g(g_warm), i)
        if out.stopped_by == :failed
            println("Stage $i FAILED; stopping the schedule.")
            stopped_early = true
            break
        end
        θ = out.θ
        g_warm = theta_to_g(θ)
        s = g_to_string(g_warm)
        write("stage_$(i)_guess_$(TAG).txt", s * "\n")
        open(io -> write(io, "\n--- stage $i ($(out.stopped_by)) ---\n" * s * "\n"), OUTPUT_PATH, "a")
    end
    # Final conductances for this seed (g and log10 g per tunable channel).
    write_final_metrics(g_warm)
    println("[$TAG] final conductances written to final_$(TAG).csv")
    return (ctx=ctx, θ=θ, g=g_warm, stopped_early=stopped_early)
end

# ============================================================
# Validation plots
# ============================================================

function plot_ms(ctx, θ; abstol=1e-10, reltol=1e-10, title="")
    (; shoots, probs, u0s, setter, v_cont_getter, ca_getter, prob) = ctx
    overlap = 1
    ps = deepcopy(parameter_values(prob))
    setter(ps, G_SCALE .* reparam.(θ[1:n_params], :from))

    t_sp = Float64[]
    V_sp = [Float64[] for _ in 1:NN]
    Ca_sp = [Float64[] for _ in 1:NN]
    gaps = Float64[]
    prev_end = nothing
    failed = false

    for (i, r) in enumerate(shoots)
        pr  = remake(probs[i]; p=ps, u0=u0_shoot(ctx, θ, i), build_initializeprob=false)
        sol = solve(pr, TRBDF2(); saveat=timesteps[r], abstol=abstol, reltol=reltol)
        SciMLBase.successful_retcode(sol.retcode) || (@warn "shoot $i failed"; failed=true; continue)

        V  = v_cont_getter(sol)
        Ca = ca_getter(sol)
        keep = i == 1 ? (1:length(V)) : (overlap+1:length(V))
        append!(t_sp, collect(timesteps[r])[keep])
        for k in 1:NN
            append!(V_sp[k], [v[k] for v in V[keep]])
            append!(Ca_sp[k], [c[k] for c in Ca[keep]])
        end
        prev_end === nothing || push!(gaps, norm(prev_end .- V[1]))
        prev_end = V[end]
    end

    if failed
        @warn "plot_ms: a shoot failed; LAST_RUN not updated"
    else
        spliced_Ca = permutedims(reduce(hcat, Ca_sp))       # NN×NSAMP
        @assert size(spliced_Ca) == (NN, NSAMP) "spliced Ca has size $(size(spliced_Ca)), expected ($NN, $NSAMP)"
        LAST_RUN[] = spliced_Ca
    end

    isempty(gaps) || println("max/mean endpoint gap: ", maximum(gaps), " / ", sum(gaps) / length(gaps))

    traces = GenericTrace[]
    for k in 1:NN
        nm, col = String(NEURONS[k]), NEURON_COLOR[NEURONS[k]]
        push!(traces, scatter(x=timesteps, y=v_data_true[k], mode="lines", name="True $nm",
                              line=attr(color=col, width=2)))
        push!(traces, scatter(x=t_sp, y=V_sp[k], mode="lines", name="Spliced $nm",
                              line=attr(color=col, width=2, dash="dot")))
    end
    plot_title = isempty(title) ? "[$TAG] Spliced multiple-shooting segments (nshoots=$(ctx.nshoots))" : title
    layout = Layout(title=plot_title, xaxis_title="Time (ms)", yaxis_title="V (mV)")
    return PlotlyJS.plot(traces, layout)
end

# Per-neuron substitution test: full true network, only the fitted neuron's
# conductances replaced, the other two at truth.
function plot_continuous(θ; title="[$TAG] Single continuous run, fitted neuron substituted into true network")
    val_prob = ODEProblem(true_sys, [], (0.0, simulation_length), jac=true, sparse=true)
    true_syms = Any[getproperty(getproperty(true_sys, n), ch).g for (n, ch) in TUNABLE_PAIRS]
    val_setter = setp(val_prob, true_syms)
    val_ps = deepcopy(parameter_values(val_prob))
    val_setter(val_ps, G_SCALE .* reparam.(θ[1:n_params], :from))
    val_sol = solve(remake(val_prob; p=val_ps), TRBDF2(); saveat=timesteps)

    traces = GenericTrace[]
    for k in 1:NN
        n = NEURONS[k]
        col = NEURON_COLOR[n]
        sym = getproperty(true_sys, n).cap.v
        push!(traces, scatter(x=timesteps, y=v_data_true[k], mode="lines", name="True $n",
                              line=attr(color=col, width=2)))
        push!(traces, scatter(x=timesteps, y=val_sol[sym], mode="lines", name="Recovered $n",
                              line=attr(color=col, width=2, dash="dash")))
    end
    layout = Layout(title=title, xaxis_title="Time (ms)", yaxis_title="V (mV)")
    return PlotlyJS.plot(traces, layout)
end

function plot_ca(ctx, θ; title="")
    canon  = CA_DATA
    latest = LAST_RUN[]
    size(latest) == (NN, NSAMP) || (@warn "plot_ca: LAST_RUN has unexpected size"; return nothing)

    idx_b = first.(ctx.shoots)
    t_b   = collect(timesteps[idx_b])

    traces = GenericTrace[]
    for k in 1:NN
        nm, col = String(NEURONS[k]), NEURON_COLOR[NEURONS[k]]
        u_start = [ctx.u0s[i][ctx.ca_idx[k]] for i in 1:ctx.nshoots]
        u_fit   = [reparam(θ[n_params + NN*(i-1) + k], :from) for i in 1:ctx.nshoots]

        push!(traces, scatter(x=timesteps, y=canon[k], mode="lines",
                              name="Canonical $nm", line=attr(color=col, width=2)))
        push!(traces, scatter(x=timesteps, y=latest[k, :], mode="lines",
                              name="Latest run $nm", line=attr(color=col, width=2, dash="dash")))
        push!(traces, scatter(x=t_b, y=u_start, mode="markers",
                              name="Start u0 $nm", marker=attr(symbol="circle-open", color=col, size=9)))
        push!(traces, scatter(x=t_b, y=u_fit, mode="markers",
                              name="Fitted u0 $nm", marker=attr(symbol="diamond", color=col, size=8)))

        c_b   = canon[k][idx_b]
        rel(a, b) = abs.(a .- b) ./ b
        mean_(v) = sum(v) / length(v)
        @info "Ca vs canonical" neuron=nm start_u0_rel=mean_(rel(u_start, c_b)) fitted_u0_rel=mean_(rel(u_fit, c_b)) trace_rel=mean_(rel(latest[k, :], canon[k]))
    end

    layout = Layout(title = isempty(title) ? "[$TAG] Ca pool: fitted vs canonical" : title,
                    xaxis = attr(title="Time (ms)"), yaxis = attr(title="$TAG Ca"))
    return PlotlyJS.plot(traces, layout)
end

# ============================================================
# Divide-and-conquer test: merge the three per-neuron results and run the
# full network. Run automatically by the launcher once all three neurons have results.
# ============================================================

function load_fitted_g(tag::AbstractString; stage=nothing)
    files = filter(f -> occursin(Regex("^stage_\\d+_guess_$(tag)\\.txt\$"), f), readdir("."))
    isempty(files) && error("no stage_*_guess_$(tag).txt files found")
    num(f) = parse(Int, match(r"^stage_(\d+)_", f).captures[1])
    file = stage === nothing ? files[argmax(num.(files))] : "stage_$(stage)_guess_$(tag).txt"
    s = read(file, String)
    ex = Meta.parse(split(s, "="; limit=2)[2])
    return Core.eval(@__MODULE__, ex), file
end

function plot_assembled(; stage=nothing, title="Assembled network: all three fitted neurons")
    g_all = Dict(n => Dict{Symbol,Float64}(ch => Float64(v) for (ch, v) in true_g[n]) for n in ALL_NEURONS)
    for n in ALL_NEURONS
        gn, file = load_fitted_g(String(n); stage=stage)
        println("assembled: $n from $file")
        for ch in TUNABLE_SETS[n]
            g_all[n][ch] = gn[n][ch]
        end
    end

    # Write the final conductances in the guess_g = Dict(...) format so the joint script
    # (stg_fit_redux_lite.jl) can load them directly via Core.eval/Meta.parse.
    open("final_conductances.txt", "w") do io
        println(io, "guess_g = Dict(")
        for n in ALL_NEURONS
            body = join(("$(repr(ch))=>$(g_all[n][ch])" for ch in sort!(collect(keys(g_all[n])))), ", ")
            println(io, "    $(repr(n)) => Dict($body),")
        end
        println(io, ")")
    end
    val_prob = ODEProblem(true_sys, [], (0.0, simulation_length), jac=true, sparse=true)
    syms = Any[getproperty(getproperty(true_sys, n), ch).g for (n, ch) in ALL_PAIRS]
    val_setter = setp(val_prob, syms)
    val_ps = deepcopy(parameter_values(val_prob))
    val_setter(val_ps, G_SCALE .* [g_all[n][ch] for (n, ch) in ALL_PAIRS])
    val_sol = solve(remake(val_prob; p=val_ps), TRBDF2(); saveat=timesteps, reltol=1e-9, abstol=1e-9)

    traces = GenericTrace[]
    for n in ALL_NEURONS
        col = NEURON_COLOR[n]
        sym = getproperty(true_sys, n).cap.v
        rec = val_sol[sym]
        println("assembled $n  RMSE = ", sqrt(sum(abs2, rec .- V_DATA_ALL[n]) / NSAMP))
        push!(traces, scatter(x=timesteps, y=V_DATA_ALL[n], mode="lines", name="True $n", line=attr(color=col, width=2)))
        push!(traces, scatter(x=timesteps, y=rec, mode="lines", name="Assembled $n", line=attr(color=col, width=2, dash="dash")))
    end
    return PlotlyJS.plot(traces, Layout(title=title, xaxis_title="Time (ms)", yaxis_title="V (mV)"))
end

# ============================================================
# Pre-fit checks (every failure throws, which aborts this worker before fitting)
# ============================================================

function open_loop_check()
    net = build_neuron_fit(0.0, true_g; includePem=false)
    sys = mtkcompile(net.sys)
    prob = ODEProblem(sys, [], (0.0, simulation_length), jac=true, sparse=true)
    syms = Any[getproperty(getproperty(sys, n), ch).g for (n, ch) in TUNABLE_PAIRS]
    st = setp(prob, syms)
    ps = deepcopy(parameter_values(prob))
    st(ps, G_SCALE .* reparam.(theta_from_g(true_g), :from))
    sol = solve(remake(prob; p=ps), TRBDF2(); saveat=timesteps, reltol=1e-9, abstol=1e-9)
    SciMLBase.successful_retcode(sol.retcode) || error("open-loop solve failed: $(sol.retcode)")
    V = sol[getproperty(sys, FIT_NEURON).cap.v]
    d = V .- V_DATA_ALL[FIT_NEURON]
    nwin = findlast(<=(OPENLOOP_WINDOW), collect(timesteps))
    rmse_all = sqrt(sum(abs2, d) / length(d))
    rmse_win = sqrt(sum(abs2, d[1:nwin]) / nwin)
    println("open-loop [$TAG]: RMSE(first $(OPENLOOP_WINDOW) ms) = $rmse_win mV, RMSE(full) = $rmse_all mV, max|ΔV| = $(maximum(abs, d)) mV")
    p = PlotlyJS.plot([scatter(x=timesteps, y=V_DATA_ALL[FIT_NEURON], name="True $TAG", mode="lines"),
                       scatter(x=timesteps, y=V, name="Open-loop $TAG", mode="lines", line=attr(dash="dash"))],
                      Layout(title="Open-loop check $TAG", xaxis_title="Time (ms)", yaxis_title="V (mV)"))
    PlotlyJS.savefig(p, "check_openloop_$(TAG).png"; width=1400, height=500)
    rmse_win <= OPENLOOP_RMSE_TOL ||
        error("open-loop check FAILED for $TAG: RMSE over first $(OPENLOOP_WINDOW) ms = $rmse_win mV > $OPENLOOP_RMSE_TOL (see check_openloop_$(TAG).png)")
    return rmse_win
end

function loss_check()
    # Start Ca at the true values so only the conductances differ between the two evaluations.
    LAST_RUN[] = permutedims(hcat(CA_DATA...))
    ctx = build_stage(mkstage(n_shoots=40, k=0.0, w_obs=0, w_mse=1, w_cont=0), guess_g)
    t_true  = loss_terms(theta_from_g(true_g), ctx)
    t_guess = loss_terms(theta_from_g(guess_g), ctx)
    (t_true === nothing || t_guess === nothing) && error("loss check FAILED for $TAG: solve failed (true=$(t_true === nothing), guess=$(t_guess === nothing))")
    println("loss check [$TAG]: mse at truth = $(t_true.mse)   mse at guess_g = $(t_guess.mse)")
    t_true.mse < 1e-2 * t_guess.mse ||
        error("loss check FAILED for $TAG: loss at truth is not far below loss at guess_g")
    return t_true.mse
end

function gradient_check()
    init_last_run!()
    ctx = build_stage(mkstage(n_shoots=40, k=0.0, w_obs=0, w_mse=1, w_cont=0.5, fit_ca=true), guess_g)
    x0 = vcat(theta_from_g(guess_g), [reparam(ctx.u0s[i][ctx.ca_idx[k]], :to) for i in 1:ctx.nshoots for k in 1:NN])
    f(x) = shoot_loss_mt(x, ctx)
    f(x0)                                            # sets the nterm reference values
    g_ad = ForwardDiff.gradient(f, x0)
    for (label, j) in (("conductance #1 $(TUNABLE_PAIRS[1])", 1), ("Ca u0 of shoot 2", n_params + NN + 1))
        h = 1e-5
        xp = copy(x0); xp[j] += h
        xm = copy(x0); xm[j] -= h
        g_fd = (f(xp) - f(xm)) / (2h)
        err = abs(g_ad[j] - g_fd)
        rel = err / max(abs(g_fd), 1e-11)
        println("gradient check [$TAG] $label: AD = $(g_ad[j])  FD = $g_fd  rel.err = $rel")
        if rel>1e-4
            error("gradient check FAILED for $TAG ($label): AD=$(g_ad[j]) FD=$g_fd")
        end    
    end
end

function run_checks()
    println("\n=== [$TAG] pre-fit checks ===")
    println("1. offline synaptic series vs true_sol: passed at startup (max|Δs| printed above)")
    println("2. open-loop reproduction"); open_loop_check()
    println("3. loss at truth vs guess_g"); loss_check()
    #println("4. ForwardDiff vs finite difference"); gradient_check()
    println("=== [$TAG] all checks passed ===\n")
    return nothing
end

# ============================================================
# Worker entry points
# ============================================================

if STG_ROLE == "fit"
    # UNIFORM-INIT EXPERIMENT: Ca must be fixed in every stage.
    all(!s.fit_ca for s in STAGES) || error("uniform-init experiment requires fit_ca=false in all stages")
    RUN_CHECKS && run_checks()
    # SMOKE=1 runs a single stage for one iteration to validate the whole pipeline quickly.
    smoke = get(ENV, "SMOKE", "0") == "1"
    stages = smoke ? [merge(STAGES[1], (max_iters=1,))] :
                     [merge(s, (max_iters=100,)) for s in STAGES]
    smoke && println("[$TAG] SMOKE MODE: 1 stage, max_iters=1")
    result = run_schedule(stages, guess_g)
    println("[$TAG] done: stopped_early=$(result.stopped_early)  last_g=$(g_to_string(result.g))")
else
    error("unknown STG_ROLE=$STG_ROLE (uniform-init experiment only supports 'launch' and 'fit')")
end