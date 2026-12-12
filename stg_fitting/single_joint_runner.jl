using HTTP
const JOINT_SCRIPT      = "stg_fit_single.jl"
const INDIVIDUAL_SCRIPT = "stg_fit_joint.jl"

const SEEDS = [1]

const NTFY_TOPIC = "stgfit_hammertime"

const SCRIPT_DIR = @__DIR__
const ROOT = dirname(SCRIPT_DIR)

const INDIVIDUAL_PATH = joinpath(SCRIPT_DIR, INDIVIDUAL_SCRIPT)
const JOINT_PATH      = joinpath(SCRIPT_DIR, JOINT_SCRIPT)

function ping(msg; title="STG seeds", priority="high")
    try
        HTTP.post("https://ntfy.sh/$NTFY_TOPIC", ["Title" => title, "Priority" => priority], msg;
                  readtimeout=5, connect_timeout=5, retry=false)
    catch e
        @warn "ping failed" exception=e
    end
    return nothing
end

function _julia_base(threads)
    proj = Base.active_project()
    return proj === nothing ? `$(Base.julia_cmd()) --threads=$threads` :
                              `$(Base.julia_cmd()) --threads=$threads --project=$proj`
end

const THREADS = Threads.nthreads()

function run_seed(seed)
    outdir = joinpath(ROOT, "nocafit/seed_$seed")
    mkpath(outdir)
    println("\n=== [seed $seed] individual phase ($INDIVIDUAL_SCRIPT) ===")
    cmd1 = Cmd(addenv(`$(_julia_base(THREADS)) $INDIVIDUAL_PATH`, "SEED" => string(seed)); dir=ROOT)
    p1 = run(ignorestatus(cmd1))
    if !success(p1)
        ping("Seed $seed: individual phase FAILED (exit $(p1.exitcode))"; title="STG seed $seed FAILED")
        println("seed $seed: individual phase FAILED; skipping joint phase")
        return false
    end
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
