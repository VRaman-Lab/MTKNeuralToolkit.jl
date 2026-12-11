using MTKNeuralToolkit
using MTKNeuralToolkit.PrinzNeuron: PrinzGeometry, na_gates, cas_gates, cat_gates, ka_gates, kca_gates, kdr_gates, h_gates
using ModelingToolkit: mtkcompile, @named, unknowns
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

const SEED = parse(Int, ENV["SEED"])

function notify(msg; title="STG fit", priority="default")
    try
        HTTP.post("https://ntfy.sh/stgfit_hammertime", ["Title" => "[seed $SEED] $title", "Priority" => priority], msg;
                  readtimeout=5, connect_timeout=5, retry=false)
    catch e
        @warn "notify failed" exception=e     # never let a ping kill the run
    end
    return nothing
end

function notify_image(path; msg="", title="Ca fit", priority="low")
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

println("Threads.nthreads() = ", Threads.nthreads())

const ABORT = Threads.Atomic{Bool}(false)
const LAST_RUN = Ref(zeros(3, 0))
Random.seed!(SEED)

const CA_FUZZ::Float64 = 0.5
const CA_SEED::Int = SEED
const CA_LB_FACTOR = 0.5
const CA_UB_FACTOR = 1.5
const CA_CONT_TOL = 0.05
const GLOBAL_TOL = Ref(1e-11)

# --- Early-stop / logging (P3) global config ---
const SAVE_EVERY::Int = 10          # P3: dump block-best params to json every SAVE_EVERY iterations
const RUN_LOG_PATH = "run_log.json"
const RUN_LOG_CAU0_PATH = "run_log_cau0.json"

# ============================================================
# JSON logging helpers (tiny hand-rolled writer, no extra deps)
# ============================================================
_jsonnum(v::Real) = string(Float64(v))

function _jsonvec(v::AbstractVector)
    return "[" * join((_jsonnum(x) for x in v), ",") * "]"
end

# Compact one-line JSON object for a block-best parameter snapshot.
function _json_entry(; stage, seg, pattern, bits, iter, best_iter, best_total, current_total, theta)
    return string(
        "{\"stage\":", stage,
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
    # text is either "[]" or "[{...},...]"; insert entry at the end.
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

# Append one entry to a JSON-array log file (read-modify-write; files are small).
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
    canonical = permutedims(hcat(Ca_data_AB, Ca_data_PY, Ca_data_LP))   # 3×NSAMP, AB/PY/LP rows
    factors = noise_helper(ones(3), CA_FUZZ; rng=MersenneTwister(CA_SEED), bounds=true)
    @info "init_last_run!: Ca fuzz factors" AB=factors[1] PY=factors[2] LP=factors[3]
    LAST_RUN[] = canonical .* factors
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
        return sol, false          # keep the full solution; no rerun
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

const LATEST_LOSS_COMPONENTS = Ref((obs=0.0, mse=0.0, cont=0.0, cca=0.0, total=0.0, tot_raw=0.0, x=Float64[]))
const CB_PREV_U  = Ref{Union{Nothing,Vector{Float64}}}(nothing)
const EVAL_COUNT = Ref(0)

# ============================================================
# True STG network: geometry and channel constructors, AB/PY/LP
# compartments, synapses, and assembly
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
true_sol = solve(true_prob, TRBDF2(); saveat=timesteps, reltol=1e-11, abstol=1e-11)

V_data_AB = true_sol[true_sys.AB.cap.v]
V_data_LP = true_sol[true_sys.LP.cap.v]
V_data_PY = true_sol[true_sys.PY.cap.v]
v_data_true = [V_data_AB, V_data_PY, V_data_LP]          # order: AB, PY, LP
Ca_data_AB = true_sol[true_sys.AB.AB_ca_pool.Ca]
Ca_data_LP = true_sol[true_sys.LP.LP_ca_pool.Ca]
Ca_data_PY = true_sol[true_sys.PY.PY_ca_pool.Ca]

itp_AB   = LinearInterpolation(V_data_AB, timesteps)
itp_LP   = LinearInterpolation(V_data_LP, timesteps)
itp_PY   = LinearInterpolation(V_data_PY, timesteps)
itp_ABCa = LinearInterpolation(Ca_data_AB, timesteps)
itp_LPCa = LinearInterpolation(Ca_data_LP, timesteps)
itp_PYCa = LinearInterpolation(Ca_data_PY, timesteps)

true_idx = Dict(string(s) => k for (k, s) in enumerate(unknowns(true_sys)))
println("Done!")

# ============================================================
# Conductance bookkeeping
# ============================================================

true_g = Dict(
    :AB => Dict(:na=>100.0, :cas=>6.0, :cat=>2.5, :h=>0.01, :ka=>50.0, :kca=>5.0, :kdr=>100.0),
    :LP => Dict(:na=>100.0, :cas=>4.0, :h=>0.05, :ka=>20.0, :kdr=>25.0, :leak=>0.03),
    :PY => Dict(:na=>100.0, :cas=>2.0, :cat=>2.4, :h=>0.05, :ka=>50.0, :kdr=>125.0, :leak=>0.01),
)

# Starting guess (warm start for stage 1)
guess_g = Dict(
    :AB => Dict(:cas=>8.0, :cat=>0.8, :h=>0.8, :ka=>80.0, :kca=>8.0, :kdr=>80.0, :na=>80.0),
    :LP => Dict(:cas=>8.0, :h=>0.8, :ka=>8.0, :kdr=>8.0, :leak=>0.8, :na=>80.0),
    :PY => Dict(:cas=>8.0, :cat=>8.0, :h=>0.8, :ka=>8.0, :kdr=>80.0, :leak=>0.8, :na=>80.0),
)

guess_g = Dict(
     :AB => Dict(:cas=>5.984725416364067, :cat=>2.245241753674162, :h=>0.01881771461287906, :ka=>43.4982996830084, :kca=>5.800840260101913, :kdr=>135.66226499230348, :na=>98.59097492515522),
     :LP => Dict(:cas=>4.487467038759995, :h=>0.03238456678462808, :ka=>22.2412836037811, :kdr=>20.929871299745834, :leak=>0.03206987306757611, :na=>87.86897217738674),
     :PY => Dict(:cas=>0.5683156739739778, :cat=>1.4136873758656368, :h=>0.07686781386521219, :ka=>23.267491520954408, :kdr=>149.97346835934297, :leak=>0.006804391256291466, :na=>32.00369890234294),
)

guess_g = Dict(
    :AB => Dict(:cas=>6.11204501112707, :cat=>1.7184256524601973, :h=>0.013155419152800905, :ka=>48.146453233404834, :kca=>5.289964289927572, :kdr=>84.46413393623287, :na=>92.79469650148985),
    :LP => Dict(:cas=>4.232440687416339, :h=>0.03135716444498538, :ka=>22.04057904104683, :kdr=>20.95385665736507, :leak=>0.0276799458487773, :na=>83.23845904705735),
    :PY => Dict(:cas=>0.7114037596768089, :cat=>1.5427137747546589, :h=>0.06217209252289752, :ka=>19.56574055507023, :kdr=>141.0000150406102, :leak=>0.00675816405556258, :na=>33.14999963834254),
)

guess_g = Dict(
    :AB => Dict(:cas=>4.310093884480743, :cat=>1.9416583562611436, :h=>0.012744702367162316, :ka=>34.567173101253005, :kca=>4.579699956291817, :kdr=>84.34366560440748, :na=>75.40132151148116),
    :LP => Dict(:cas=>7.888388254047339, :h=>0.0015164804619482658, :ka=>45.953024794823314, :kdr=>80.5972363608549, :leak=>0.03940281103961953, :na=>76.09929080070171),
    :PY => Dict(:cas=>0.3351017614609258, :cat=>2.8989012529942837, :h=>0.10209626805348442, :ka=>26.808608395373398, :kdr=>149.8127502946901, :leak=>0.003350576568788211, :na=>30.005332034578917),
)

# Override the hardcoded guesses with the conductances produced by the individual stage.
# Evaluates the text after the first "=" as Julia code (same trick as load_fitted_g).
guess_g = Core.eval(@__MODULE__, Meta.parse(split(read("final_conductances.txt", String), "="; limit=2)[2]))

const NEURONS = (:AB, :PY, :LP)
const TUNABLE_SETS = Dict(
    :AB => [:na, :cas, :cat, :h, :ka, :kca, :kdr],
    :PY => [:na, :cas, :cat, :h, :ka, :kdr, :leak],
    :LP => [:na, :cas, :h, :ka, :kdr, :leak],
)

const TUNABLE_PAIRS = [(n, ch) for n in NEURONS for ch in TUNABLE_SETS[n]]
n_params = length(TUNABLE_PAIRS)

theta_from_g(g) = [log(g[n][ch]) for (n, ch) in TUNABLE_PAIRS]

function theta_to_g(θ, g_ref=guess_g)
    g = Dict(n => Dict{Symbol,Float64}(ch => Float64(v) for (ch, v) in d) for (n, d) in g_ref)
    for (k, (n, ch)) in enumerate(TUNABLE_PAIRS)
        g[n][ch] = exp(θ[k])
    end
    return g
end

function g_to_string(g)
    lines = ["guess_g = Dict("]
    for n in sort!(collect(keys(g)))
        body = join(("$(repr(ch))=>$(g[n][ch])" for ch in sort!(collect(keys(g[n])))), ", ")
        push!(lines, "    $(repr(n)) => Dict($body),")
    end
    push!(lines, ")")
    return join(lines, "\n")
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

function build_stg_fit(k, g_warm; includePem::Bool, name=:stg_fit)
    AB = build_AB(resolve_g(g_warm, :AB); includePem=includePem, itps=[itp_AB], K=k)
    PY = build_PY(resolve_g(g_warm, :PY); includePem=includePem, itps=[itp_PY], K=k)
    LP = build_LP(resolve_g(g_warm, :LP); includePem=includePem, itps=[itp_LP], K=k)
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
# Stage schedule (continuation)
#   n_shoots : number of shooting segments (multiples of 16, divisors of 20000)
#   k        : PEM gain (only used when w_obs > 0)
#   w_obs    : weight of observer-current loss  (0 => term not computed, PEM not built)
#   w_mse    : weight of voltage MSE vs data    (0 => not computed)
#   w_cont   : weight of boundary continuity    (0 => not computed)
#   y        : stage ends when total loss <= initial / y   (Inf => never)
# ============================================================

#   P1, P2   : plateau stop — end the current run when best-so-far total has improved
#              by <= P1% over the last P2 iterations. P2=0 disables the check.
mkstage(; n_shoots, k, w_obs, w_mse, w_cont, y=4.0, max_iters=180, alternate::Union{Bool,NamedTuple}=false,
        fit_ca::Bool=false, tolerance::Float64=1e-11, w_cca::Float64=0.1, P1::Float64=0.1, P2::Int=8) =
    (n_shoots=n_shoots, k=Float64(k), w_obs=Float64(w_obs), w_mse=Float64(w_mse),
     w_cont=Float64(w_cont), y=Float64(y), max_iters=max_iters, alternate=alternate, fit_ca=fit_ca, w_cca=w_cca, tolerance=tolerance,
     P1=Float64(P1), P2=Int(P2))

const CA_ALT = (groups   = (((:AB,:cas),(:AB,:cat),(:PY,:cas),(:PY,:cat),(:LP,:cas)),
                            ((:AB,:kca),)),
                patterns = ((1,0), (0,1)),
                divider  = 10)

const STAGES = [
    mkstage(n_shoots=40,   k=0.15,  w_obs=0.7, w_mse=0.15, w_cont=0.15, alternate=CA_ALT, fit_ca=false, tolerance = 1e-11, P2=7),
    mkstage(n_shoots=16,   k=0.15,  w_obs=0.35, w_mse=0.5, w_cont=0.15, alternate=CA_ALT, fit_ca=false, tolerance = 1e-11, P2=7),
    #mkstage(n_shoots=800,  k=0.025,  w_obs=0.25, w_mse=0.5, w_cont=0.25, tolerance = 1e-10),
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
    fit_net  = build_stg_fit(stage.k, g_warm; includePem=includePem)
    fit_sys  = mtkcompile(fit_net.sys)
    fit_prob = ODEProblem(fit_sys, [], (0.0, simulation_length), jac=true, sparse=true)

    tunable_syms = Any[getproperty(getproperty(fit_sys, n), ch).g for (n, ch) in TUNABLE_PAIRS]
    setter = setp(fit_prob, tunable_syms)

    i_pem_getter = includePem ?
        Any[getu(fit_prob, getproperty(getproperty(fit_sys, n), :pem).i) for n in NEURONS] : Any[]

    v_syms = [fit_sys.AB.cap.v, fit_sys.PY.cap.v, fit_sys.LP.cap.v]      # AB, PY, LP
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

    # Gate-noise blacklist: continuous variables (V), Ca states, and any poked state index.
    noise_blacklist = unique(vcat(idx_v, ca_idx, findall(==(0), map_idx)))
    #u0s = noise_helper(u0s, 0.3; blacklist=noise_blacklist, rng=MersenneTwister(CA_SEED))

    # Ca boundary u0 from the running global (fuzzed canonical on first stage).
    for (i, r) in enumerate(shoots)
        u0s[i][ca_idx] .= LAST_RUN[][:, first(r)]
    end

    # Ca scale for continuity normalization: peak-to-peak of each neuron's canonical trace.
    ca_scale = [maximum(Ca_data_k) - minimum(Ca_data_k)
                for Ca_data_k in (Ca_data_AB, Ca_data_PY, Ca_data_LP)]

    flags   = (obs=stage.w_obs > 0, mse=stage.w_mse > 0, cont=stage.w_cont > 0)
    weights = (obs=stage.w_obs, mse=stage.w_mse, cont=stage.w_cont)
    refs    = (obs=Ref{Union{Nothing,Float64}}(nothing),
               mse=Ref{Union{Nothing,Float64}}(nothing),
               cont=Ref{Union{Nothing,Float64}}(nothing))

    return (; sys=fit_sys, prob=fit_prob, setter, i_pem_getter, v_cont_getter, idx_v, diffcache,
            state_syms, map_idx, shoots, nshoots, stride, group_size, probs, u0s,
            flags, weights, refs, v_data_true, includePem, tunable_syms,
            fit_ca=stage.fit_ca, ca_idx, ca_getter, ca_scale, w_cca=stage.w_cca)
end

# ============================================================
# Loss
# ============================================================

# u0 for shoot i: base u0, or with Ca entries overwritten by exp(θ) when fit_ca.
function u0_shoot(ctx, θ, i)
    ctx.fit_ca || return ctx.u0s[i]
    u = convert(Vector{eltype(θ)}, ctx.u0s[i])
    @inbounds for k in 1:3
        u[ctx.ca_idx[k]] = exp(θ[n_params + 3 * (i - 1) + k])
    end
    return u
end

function loss_terms(θ, p)
    g_factor = G_SCALE .* exp.(θ[1:n_params])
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
            V = v_cont_getter(sol)                       # per time point: [AB, PY, LP]
            length(V) == length(r) || error("shoot $i: got $(length(V)) samples, expected $(length(r))")
            if flags.mse
                s = zero(T)
                for (j, ti) in enumerate(r), k in 1:3
                    d = V[j][k] - v_data_true[k][ti]
                    s += d * d
                end
                mse += s / (3 * length(r))
            end
            if flags.cont && i < nshoots
                jloc = first(shoots[i+1]) - first(r) + 1
                unext = u0_shoot(p, θ, i + 1)
                s = zero(T)
                for (k, ix) in enumerate(idx_v)
                    d = V[jloc][k] - unext[ix]
                    s += d * d
                end
                cont += s / 3
            end
        end
        # Ca continuity (active whenever fit_ca), independent of w_cont.
        if fit_ca && i < nshoots
            Ca_end = p.ca_getter(sol)                    # per time point: [AB, PY, LP] Ca
            jloc = first(shoots[i+1]) - first(r) + 1
            unext = u0_shoot(p, θ, i + 1)
            s = zero(T)
            for k in 1:3
                d = (Ca_end[jloc][k] - unext[p.ca_idx[k]]) / (CA_CONT_TOL * p.ca_scale[k])
                s += d * d
            end
            cca += s / 3
        end
    end
    return (obs = obs / nshoots, mse = mse / nshoots,
            cont = cont / max(nshoots - 1, 1),
            cca = cca / max(nshoots - 1, 1))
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
    # Ca continuity: active whenever fit_ca; not normalized by nterm (its first value can be ~0).
    q, q_raw = p.fit_ca ? (p.w_cca * t.cca, t.cca) : (0.0, 0.0)
    tot = w.obs * o + w.mse * m + w.cont * c + q *0.06

    LATEST_LOSS_COMPONENTS[] = (obs   = w.obs  * Float64(ForwardDiff.value(o)),
                                mse   = w.mse  * Float64(ForwardDiff.value(m)),
                                cont  = w.cont * Float64(ForwardDiff.value(c)),
                                cca   = Float64(ForwardDiff.value(q)),
                                total = Float64(ForwardDiff.value(tot)),
                                tot_raw = Float64(ForwardDiff.value(o_raw + m_raw + c_raw)),
                                x     = Float64.(ForwardDiff.value.(x)))
    return tot
end

const PAIR_INDEX = Dict(pr => k for (k, pr) in enumerate(TUNABLE_PAIRS))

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
    free = setdiff(1:ntheta, all_ids)   # ntheta > n_params => Ca vars (n_params+1:ntheta) are free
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
                       n_params_=n_params)
    baseline = l0
    best   = shared_best === nothing ? Ref{Tuple{Float64,Vector{Float64}}}((l0, copy(x0))) : shared_best
    reason = Ref{Symbol}(:none)

    # --- plateau tracking (per segment, reset each make_callback call) ---
    has_next_seg = seg < nseg
    hist_iter  = Int[]       # iteration number at each fresh eval within this segment
    hist_best  = Float64[]   # best-so-far total at that iteration
    seg_best   = Ref(Inf)    # best-so-far total within this segment (monotone)

    # --- logging: block-local best within the last SAVE_EVERY iters ---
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

        # --- plateau + logging bookkeeping (only on fresh evals) ---
        if fresh && isfinite(comps.total)
            cur = Float64(comps.total)
            seg_best[] = min(seg_best[], cur)
            push!(hist_iter, state.iter)
            push!(hist_best, seg_best[])

            # block-best update (for json logging)
            if cur < block_best[]
                block_best[]      = cur
                block_best_u[]    = copy(ufull)
                block_best_iter[] = state.iter
            end

            # Every SAVE_EVERY iterations: dump block-best params to json.
            if state.iter > 0 && state.iter % SAVE_EVERY == 0 && block_best_u[] !== nothing
                θ_snap = block_best_u[]
                entry = _json_entry(stage=stage_idx, seg=seg, pattern=pidx, bits=bits,
                                    iter=state.iter, best_iter=block_best_iter[],
                                    best_total=block_best[], current_total=cur, theta=θ_snap)
                append_json_entry(RUN_LOG_PATH, entry)
                # Ca u0 thetas only on fit_ca stages (tail of theta).
                if length(θ_snap) > n_params_
                    ca_θ = θ_snap[(n_params_ + 1):end]
                    entry_ca = _json_entry(stage=stage_idx, seg=seg, pattern=pidx, bits=bits,
                                           iter=state.iter, best_iter=block_best_iter[],
                                           best_total=block_best[], current_total=cur, theta=ca_θ)
                    append_json_entry(RUN_LOG_CAU0_PATH, entry_ca)
                end
                # reset block
                block_best[]      = Inf
                block_best_u[]    = nothing
                block_best_iter[] = 0
            end
        end

        done = false
        # (1) factor stop
        if fresh && isfinite(stage.y) && comps.total <= baseline / stage.y
            reason[] = :factor; done = true
        # (2) plateau stop: no improvement > P1% over the last P2 iters
        elseif stage.P2 > 0 && length(hist_best) >= stage.P2 + 1
            best_then  = hist_best[end - stage.P2]
            best_now   = hist_best[end]
            improved_pct = (best_then - best_now) / best_then * 100
            if improved_pct <= stage.P1
                reason[] = has_next_seg ? :plateau_next : :plateau_final
                done = true
            end
        end
        # (3) hit segment length
        if !done && state.iter >= seg_len
            reason[] = seg == nseg ? :max_iters : :segment; done = true
        end

        seginfo = active === nothing ? "" :
            " seg $seg/$nseg pattern $pidx bits=$bits nact=$(length(active)) stage-iter $(offset + state.iter)"
        msg = """
        [iter $(state.iter): total(cb)=$(round(loss_val,digits=6)) total(raw)=$(round(comps.tot_raw, digits=6)) obs=$(round(comps.obs, digits=6)) mse=$(round(comps.mse, digits=6)) cont=$(round(comps.cont, digits=6)) cca=$(round(comps.cca, digits=6))$(fresh ? "" : "  [components stale]")
        ‖Δu‖ = $(norm(Δu))   elapsed = $(round(elapsed, digits=2)) min   $(round(spe, digits=3)) s/eval   evals = $(EVAL_COUNT[])
        """
        if done
            msg *= "Stopped: $(reason[]) (iter $(state.iter), best total $(best[][1]) vs start $baseline)\n"
        end
        print(msg)
        open(io -> write(io, msg), "output.txt", "a")
        return done
    end
    return (cb=cb, best=best, reason=reason)
end

function fit_stage(ctx, stage, θ0, stage_idx)
    ntheta = ctx.fit_ca ? n_params + 3 * ctx.nshoots : n_params

    lb = fill(log(1e-3), ntheta)
    na_idx = findall(pr -> pr[2] == :na, TUNABLE_PAIRS)
    lb[na_idx] .= log(30.0) 
    ub = fill(log(150.0), ntheta)
    x0 = clamp.(θ0[1:n_params], lb[1:n_params] .+ 1e-3, ub[1:n_params] .- 1e-3)

    if ctx.fit_ca
        # Ca bounds: log(CA_LB_FACTOR * min(Ca_data)) .. log(CA_UB_FACTOR * max(Ca_data)) per neuron.
        ca_min = [minimum(Ca_data_k) for Ca_data_k in (Ca_data_AB, Ca_data_PY, Ca_data_LP)]
        ca_max = [maximum(Ca_data_k) for Ca_data_k in (Ca_data_AB, Ca_data_PY, Ca_data_LP)]
        ca_lb = [log(CA_LB_FACTOR * ca_min[k]) for k in 1:3]
        ca_ub = [log(CA_UB_FACTOR * ca_max[k]) for k in 1:3]
        # Append log of Ca u0 (per shoot, per neuron order AB/PY/LP), clamped into bounds.
        xca = Vector{Float64}(undef, 3 * ctx.nshoots)
        for i in 1:ctx.nshoots, k in 1:3
            j = n_params + 3 * (i - 1) + k
            lb[j] = ca_lb[k]
            ub[j] = ca_ub[k]
            xca[3 * (i - 1) + k] = clamp(log(ctx.u0s[i][ctx.ca_idx[k]]), ca_lb[k], ca_ub[k])
        end
        x0 = vcat(x0, xca)
    end

    ABORT[] = false
    CB_PREV_U[] = nothing
    EVAL_COUNT[] = 0
    for r in values(ctx.refs); r[] = nothing; end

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
    println("Stage $stage_idx: starting Fminbox(BFGS), nshoots=$(ctx.nshoots), group_size=$(ctx.group_size), l0=$l0, segments=$nseg")

    for (s, sg) in enumerate(sch.segs)
        CB_PREV_U[] = nothing
        ABORT[] = false
        θ_base = copy(best[][2])                    # hand-off: stage-wide best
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
                            n_params_=n_params)
        optfn   = OptimizationFunction(f, AutoForwardDiff())
        optprob = OptimizationProblem(optfn, xs0, pseg; lb=lbs, ub=ubs)
        res = solve(optprob, Fminbox(BFGS()); maxiters=sg.len, callback=cbs.cb)

        r = cbs.reason[]
        if r == :factor
            stopped_by = :factor; break
        elseif r == :plateau_final
            stopped_by = :plateau_final; break
        elseif r == :plateau_next
            # early-exit this segment but keep the alternating schedule going
            n_switches += 1
            offset += sg.len
            continue
        elseif r == :none && !isfinite(res.objective)
            stopped_by = :failed; break
        end
        s < nseg && (n_switches += 1)
        offset += sg.len
    end
    θ_final = best[][2]

    priority="default"
    if stage_idx in (8,10,12) || stopped_by == :failed
        priority="high"
    end
    
    notify("Stage $stage_idx finished: stopped_by=$stopped_by obj=$(res.objective) retcode=$(res.retcode)", title="Stage $stage_idx", priority=priority)
    println("Stage $stage_idx finished: stopped_by=$stopped_by obj=$(res.objective) retcode=$(res.retcode) switches=$n_switches")
    return (res=res, θ=θ_final, stopped_by=stopped_by, n_switches=n_switches)
end

# ============================================================
# Outer loop
# ============================================================

function run_schedule(stages, g_start)
    g_warm = g_start
    ctx = nothing
    θ = theta_from_g(g_start)
    init_last_run!()
    reset_json_logs!()                 # fresh run_log.json + run_log_cau0.json every run
    for (i, st) in enumerate(stages)
        println("\n=== Stage $i / $(length(stages)) ===  ", st)
        ctx = build_stage(st, g_warm)
        println("flags=$(ctx.flags) includePem=$(ctx.includePem) nshoots=$(ctx.nshoots) stride=$(ctx.stride) group_size=$(ctx.group_size) n_states=$(length(ctx.prob.u0))")
        out = fit_stage(ctx, st, theta_from_g(g_warm), i)
        if out.stopped_by == :failed
            println("Stage $i FAILED; stopping the schedule.")
            break
        end
        θ = out.θ
        g_warm = theta_to_g(θ)
        s = g_to_string(g_warm)
        write("stage_$(i)_guess.txt", s * "\n")
        open(io -> write(io, "\n--- stage $i ($(out.stopped_by)) ---\n" * s * "\n"), "output.txt", "a")

        try
            plots = Any[plot_ms(ctx, θ, title="Stage $i: $(out.stopped_by)"),
                        plot_continuous(θ, title="Stage $i: Continuous")]
            tags  = ["msp", "cop"]
            if ctx.fit_ca
                push!(plots, plot_ca(ctx, θ; title="Stage $i: Ca pool"))
                push!(tags, "cap")
            end

            for (p, tag) in zip(plots, tags)
                p === nothing && continue                     # plot_ca can return nothing
                #display(p)
                png = "redux_st_$(i)_$(tag).png"
                PlotlyJS.savefig(p, png; width=1400, height=700)
                notify_image(png; title="STG fit st_$i: $tag",
                            msg="Stage $i/$(length(stages)) ($(out.stopped_by))")
            end
        catch e
            @warn "plotting/notify after stage $i failed" exception=(e, catch_backtrace())
        end
    end
    return (ctx=ctx, θ=θ, g=g_warm)
end

# ============================================================
# Validation plots
# ============================================================

function plot_ms(ctx, θ; abstol=1e-9, reltol=1e-9, title="")
    (; shoots, probs, u0s, setter, v_cont_getter, ca_getter, prob) = ctx
    overlap = 1
    ps = deepcopy(parameter_values(prob)) 
    setter(ps, G_SCALE .* exp.(θ[1:n_params]))

    t_sp = Float64[]
    V_sp = [Float64[] for _ in 1:3] 
    Ca_sp = [Float64[] for _ in 1:3]
    gaps = Float64[]
    prev_end = nothing
    failed = false

    for (i, r) in enumerate(shoots)
        pr  = remake(probs[i]; p=ps, u0=u0_shoot(ctx, θ, i), build_initializeprob=false)
        sol = solve(pr, TRBDF2(); saveat=timesteps[r], abstol=abstol, reltol=reltol)
        SciMLBase.successful_retcode(sol.retcode) || (@warn "shoot $i failed"; failed=true; continue)

        V  = v_cont_getter(sol)
        Ca = ca_getter(sol)                              # per time point: [AB, PY, LP] Ca, same keep logic
        keep = i == 1 ? (1:length(V)) : (overlap+1:length(V))
        append!(t_sp, collect(timesteps[r])[keep])
        for k in 1:3
            append!(V_sp[k], [v[k] for v in V[keep]])
            append!(Ca_sp[k], [c[k] for c in Ca[keep]])
        end
        prev_end === nothing || push!(gaps, norm(prev_end .- V[1]))
        prev_end = V[end]
    end

    # Update the running Ca global in every stage (fit or not), before any plotting/gap printout.
    if failed
        @warn "plot_ms: a shoot failed; LAST_RUN not updated"
    else
        spliced_Ca = permutedims(reduce(hcat, Ca_sp))       # 3×NSAMP
        @assert size(spliced_Ca) == (3, NSAMP) "spliced Ca has size $(size(spliced_Ca)), expected (3, $NSAMP)"
        #LAST_RUN[] = spliced_Ca
    end

    isempty(gaps) || println("max/mean endpoint gap: ", maximum(gaps), " / ", sum(gaps) / length(gaps))

    names  = ["AB", "PY", "LP"]
    cols   = ["black", "blue", "red"]
    traces = GenericTrace[]
    for k in 1:3
        push!(traces, scatter(x=timesteps, y=v_data_true[k], mode="lines", name="True $(names[k])",
                              line=attr(color=cols[k], width=2)))
        push!(traces, scatter(x=t_sp, y=V_sp[k], mode="lines", name="Spliced $(names[k])",
                              line=attr(color=cols[k], width=2, dash="dot")))
    end
    plot_title = isempty(title) ? "Spliced multiple-shooting segments (nshoots=$(ctx.nshoots))" : title
    layout = Layout(title=plot_title,
                    xaxis_title="Time (ms)", yaxis_title="V (mV)")
    return PlotlyJS.plot(traces, layout)
end

function plot_continuous(θ; title="Single continuous run, recovered conductances (no PEM)")
    val_prob = ODEProblem(true_sys, [], (0.0, simulation_length), jac=true, sparse=true)
    true_syms = Any[getproperty(getproperty(true_sys, n), ch).g for (n, ch) in TUNABLE_PAIRS]
    val_setter = setp(val_prob, true_syms)
    val_ps = deepcopy(parameter_values(val_prob))
    val_setter(val_ps, G_SCALE .* exp.(θ[1:n_params]))
    val_sol = solve(remake(val_prob; p=val_ps), TRBDF2(); saveat=timesteps)

    names = ["AB", "PY", "LP"]
    cols  = ["black", "blue", "red"]
    syms  = [true_sys.AB.cap.v, true_sys.PY.cap.v, true_sys.LP.cap.v]
    traces = GenericTrace[]
    for k in 1:3
        push!(traces, scatter(x=timesteps, y=v_data_true[k], mode="lines", name="True $(names[k])",
                              line=attr(color=cols[k], width=2)))
        push!(traces, scatter(x=timesteps, y=val_sol[syms[k]], mode="lines", name="Recovered $(names[k])",
                              line=attr(color=cols[k], width=2, dash="dash")))
    end
    layout = Layout(title=title,
                    xaxis_title="Time (ms)", yaxis_title="V (mV)")
    return PlotlyJS.plot(traces, layout)
end

function plot_ca(ctx, θ; title="")
    canon  = (Ca_data_AB, Ca_data_PY, Ca_data_LP)      # fixed canonical run
    latest = LAST_RUN[]                                 # 3×NSAMP, written by plot_ms
    size(latest) == (3, NSAMP) || (@warn "plot_ca: LAST_RUN has unexpected size"; return nothing)

    names = ["AB", "PY", "LP"]
    cols  = ["black", "blue", "red"]
    yref  = ["y3", "y2", "y"]                           # AB top, PY middle, LP bottom
    idx_b = first.(ctx.shoots)                          # sample index of each shoot start
    t_b   = collect(timesteps[idx_b])

    traces = GenericTrace[]
    for k in 1:3
        u_start = [ctx.u0s[i][ctx.ca_idx[k]] for i in 1:ctx.nshoots]
        u_fit   = [exp(θ[n_params + 3 * (i - 1) + k]) for i in 1:ctx.nshoots]

        push!(traces, scatter(x=timesteps, y=canon[k], mode="lines", yaxis=yref[k],
                              name="Canonical $(names[k])", line=attr(color=cols[k], width=2)))
        push!(traces, scatter(x=timesteps, y=latest[k, :], mode="lines", yaxis=yref[k],
                              name="Latest run $(names[k])", line=attr(color=cols[k], width=2, dash="dash")))
        push!(traces, scatter(x=t_b, y=u_start, mode="markers", yaxis=yref[k],
                              name="Start u0 $(names[k])",
                              marker=attr(symbol="circle-open", color=cols[k], size=9)))
        push!(traces, scatter(x=t_b, y=u_fit, mode="markers", yaxis=yref[k],
                              name="Fitted u0 $(names[k])",
                              marker=attr(symbol="diamond", color=cols[k], size=8)))

        c_b   = canon[k][idx_b]
        rel(a, b) = abs.(a .- b) ./ b
        mean_(v) = sum(v) / length(v)
        @info "Ca vs canonical" neuron=names[k] start_u0_rel=mean_(rel(u_start, c_b)) fitted_u0_rel=mean_(rel(u_fit, c_b)) trace_rel=mean_(rel(latest[k, :], canon[k]))
    end

    layout = Layout(title = isempty(title) ? "Ca pool: fitted vs canonical" : title,
                    xaxis  = attr(title="Time (ms)"),
                    yaxis  = attr(domain=[0.00, 0.30], title="LP Ca"),
                    yaxis2 = attr(domain=[0.35, 0.65], title="PY Ca", anchor="x"),
                    yaxis3 = attr(domain=[0.70, 1.00], title="AB Ca", anchor="x"))
    return PlotlyJS.plot(traces, layout)
end

# ============================================================
# Main
# ============================================================

trace_AB = scatter(x=timesteps, y=V_data_AB, mode="lines", name="True AB", line=attr(color="black", width=2))
trace_PY = scatter(x=timesteps, y=V_data_PY, mode="lines", name="True PY", line=attr(color="blue", width=2))
trace_LP = scatter(x=timesteps, y=V_data_LP, mode="lines", name="True LP", line=attr(color="red", width=2))
#display(PlotlyJS.plot([trace_AB, trace_PY, trace_LP],Layout(title="Ground truth", xaxis_title="Time (ms)", yaxis_title="V (mV)")))

stages = [merge(s, (max_iters=100,)) for s in STAGES]
result = run_schedule(stages, guess_g)
#if result.ctx !== nothing
#    display(plot_ms(result.ctx, result.θ))
#    display(plot_continuous(result.θ))
#end
