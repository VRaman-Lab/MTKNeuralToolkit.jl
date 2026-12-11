# ============================================================
# Multi-seed STG fitting driver.
#
# For each seed it starts a fresh Julia process for both phases, because CA_SEED is a typed
# const and the fit scripts hold a lot of global state.
#
#   Phase 1 (individual): the launcher runs from the repo root and writes into seed_<N>/.
#   Phase 2 (joint):      the joint script runs with seed_<N>/ as its working directory, so
#                         its relative paths (e.g. final_conductances.txt) land there too.
#
# If either phase fails, it sends a high-priority ping and moves on to the next seed.
#
# Usage (from the repo root):  julia --project scripts/run_seeds.jl
# ============================================================

using HTTP

# Set these to your scripts' actual filenames (resolved relative to this file's directory).
const JOINT_SCRIPT      = "stg_fit_redux_lite.jl"
const INDIVIDUAL_SCRIPT = "stg_fit_splice.jl"

const SEEDS = [3, 4, 5, 6]
const SEEDS = [1,2,3, 4, 5, 6,7,8]

const NTFY_TOPIC = "stgfit_hammertime"

# Directory containing this driver (scripts/). The fit scripts live here too.
const SCRIPT_DIR = @__DIR__
# Repo root (parent of scripts/). Seed folders and the individual launcher run from here.
const ROOT = dirname(SCRIPT_DIR)

const INDIVIDUAL_PATH = joinpath(SCRIPT_DIR, INDIVIDUAL_SCRIPT)
const JOINT_PATH      = joinpath(SCRIPT_DIR, JOINT_SCRIPT)

# High-priority ping; never let a failed ping kill the run.
function ping(msg; title="STG seeds", priority="high")
    try
        HTTP.post("https://ntfy.sh/$NTFY_TOPIC", ["Title" => title, "Priority" => priority], msg;
                  readtimeout=5, connect_timeout=5, retry=false)
    catch e
        @warn "ping failed" exception=e
    end
    return nothing
end

# Base julia command with the active project, mirroring the launcher's _worker_cmd.
function _julia_base(threads)
    proj = Base.active_project()
    return proj === nothing ? `$(Base.julia_cmd()) --threads=$threads` :
                              `$(Base.julia_cmd()) --threads=$threads --project=$proj`
end

const THREADS = Threads.nthreads()

function run_seed(seed)
    outdir = joinpath(ROOT, "nocafit/seed_$seed")
    mkpath(outdir)

    # --- Phase 1: individual launcher, from the repo root, writing into seed_<N>/ ---
    println("\n=== [seed $seed] individual phase ($INDIVIDUAL_SCRIPT) ===")
    cmd1 = Cmd(addenv(`$(_julia_base(THREADS)) $INDIVIDUAL_PATH`, "SEED" => string(seed)); dir=ROOT)
    p1 = run(ignorestatus(cmd1))
    if !success(p1)
        ping("Seed $seed: individual phase FAILED (exit $(p1.exitcode))"; title="STG seed $seed FAILED")
        println("seed $seed: individual phase FAILED; skipping joint phase")
        return false
    end
    # --- Phase 2: joint script, with seed_<N>/ as its working directory ---
    println("\n=== [seed $seed] joint phase ($JOINT_SCRIPT) ===")
    cmd2 = Cmd(addenv(`$(_julia_base(THREADS)) $JOINT_PATH`, "SEED" => string(seed)); dir=outdir)
    p2 = run(ignorestatus(cmd2))
    if !success(p2)
        ping("Seed $seed: joint phase FAILED (exit $(p2.exitcode))"; title="STG seed $seed FAILED")
        println("seed $seed: joint phase FAILED")
        return false
    end

    ping("Seed $seed: both phases OK"; title="STG seed $seed OK", priority="default")
    println("seed $seed: done")
    return true
end

function main()
    results = Dict{Int,Bool}()
    for seed in SEEDS
        results[seed] = run_seed(seed)
    end
    println("\n=== summary ===")
    for seed in SEEDS
        println("seed $seed: ", results[seed] ? "ok" : "FAILED")
    end
    return all(values(results)) ? 0 : 1
end

exit(main())
