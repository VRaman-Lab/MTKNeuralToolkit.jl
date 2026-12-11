# ============================================================
# Multi-seed driver for the UNIFORM-INIT individual-fit experiment.
#
# For each seed it starts a fresh Julia process because the fit script holds a lot of global
# state and SEED is a typed const. Each seed runs the launcher in
# scripts/stg_fit_uniform_init.jl, which fits AB/PY/LP SEQUENTIALLY (one after another) with:
#   * per-channel log10-uniform init around the canonical conductance (g in [0.1g*,10g*]),
#   * Ca fixed to canonical (fit_ca=false),
#   * no time cap (each seed runs to completion).
#
# Output lands in exp_uniform/seed_<N>/ (stage_*_guess_<neuron>.txt, dlog_stage_<neuron>.csv,
# grad_stage_<neuron>.csv, final_<neuron>.csv).
#
# Usage (from the repo root):  julia --project scripts/run_uniform_seeds.jl
# ============================================================

using HTTP

# Scripts live next to this driver (scripts/); seed output goes under exp_uniform/ in the root.
const SCRIPT_DIR      = @__DIR__
const ROOT            = dirname(SCRIPT_DIR)
const LAUNCHER_SCRIPT = "stg_fit_uniform_init.jl"
const LAUNCHER_PATH   = joinpath(SCRIPT_DIR, LAUNCHER_SCRIPT)
const OUTROOT         = joinpath(ROOT, "exp_uniform")

const SEEDS      = collect(1:12)   # 12 seeds
const NTFY_TOPIC = "stgfit_hammertime"

# High-priority ping; never let a failed ping kill the run.
function ping(msg; title="STG uniform seeds", priority="high")
    try
        HTTP.post("https://ntfy.sh/$NTFY_TOPIC", ["Title" => title, "Priority" => priority], msg;
                  readtimeout=5, connect_timeout=5, retry=false)
    catch e
        @warn "ping failed" exception=e
    end
    return nothing
end

# Base julia command with the active project.
_julia_base(threads) = begin
    proj = Base.active_project()
    proj === nothing ? `$(Base.julia_cmd()) --threads=$threads` :
                       `$(Base.julia_cmd()) --threads=$threads --project=$proj`
end

const THREADS = Threads.nthreads()

# Start the launcher for one seed and wait for it to finish (no time cap).
function run_seed(seed)
    outdir = joinpath(OUTROOT, "seed_$seed")
    mkpath(outdir)
    log = joinpath(outdir, "launcher.log")

    println("\n=== [seed $seed] uniform-init fit -> $outdir ===")
    cmd = Cmd(addenv(`$(_julia_base(THREADS)) $LAUNCHER_PATH`,
                     "SEED" => string(seed), "UNIFORM_OUTDIR" => outdir); dir=ROOT)
    p = run(pipeline(ignorestatus(cmd); stdout=log, stderr=log); wait=false)

    wait(p)
    ok = success(p)
    println("seed $seed: ", ok ? "ok" : "FAILED (see $log)")
    ok || ping("Seed $seed: launcher FAILED (exit $(p.exitcode))"; title="STG seed $seed FAILED")
    return ok
end

function main()
    mkpath(OUTROOT)
    # Fresh start: remove old seed folders so aggregation only sees this run.
    for seed in SEEDS
        d = joinpath(OUTROOT, "seed_$seed")
        isdir(d) && rm(d; recursive=true, force=true)
    end
    results = Dict{Int,Bool}()
    for seed in SEEDS
        results[seed] = run_seed(seed)
    end
    println("\n=== summary ===")
    for seed in SEEDS
        println("seed $seed: ", results[seed] ? "ok" : "FAILED")
    end
    ping("Uniform-init experiment done. $(count(values(results)))/$(length(SEEDS)) seeds ok.";
         title="STG uniform done", priority="default")
    return all(values(results)) ? 0 : 1
end

exit(main())
