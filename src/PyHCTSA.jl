module PyHCTSA
export hctsa, hctsa90

using DimensionalData
using Reexport
using TimeseriesFeatures
using LinearAlgebra
using JSON
using PythonCall
using Preferences
import PythonCall: pynew, pycopy!
import Statistics: mean, std, cov

const pyhctsa = pynew()
const pyOperations = pynew()
const calculator = pynew()
const featurebindings = pynew()
const utils = pynew()
const yaml = pynew()
const numpy = pynew()
const pkgutil = pynew()
const numbers = pynew()

export hctsa, hctsa90

const PYTHON_LOG_LEVEL = let env_level = tryparse(Int, get(ENV, "PYTHON_LOG_LEVEL", ""))
    isnothing(env_level) ? Int(@load_preference("python_log_level", 50)) : env_level
end

const PYTHON_WARNING_LEVEL = let env_level = get(ENV, "PYTHON_WARNING_LEVEL", "")
    isempty(env_level) ? @load_preference("python_warning_level", "ignore") : env_level
end

DEFAULT_CHART() = Chart(ProgressLogger())

hctsa = nothing
hctsa90 = nothing

function __init__()
    pycopy!(pyhctsa, pyimport("pyhctsa"))
    pycopy!(pyOperations, pyimport("pyhctsa.operations"))
    pycopy!(calculator, pyimport("pyhctsa.calculator"))
    pycopy!(utils, pyimport("pyhctsa.utils"))
    pycopy!(yaml, pyimport("yaml"))
    pycopy!(numpy, pyimport("numpy"))
    pycopy!(numbers, pyimport("numbers"))

    # * Load all Operation submodules
    pycopy!(pkgutil, pyimport("pkgutil"))
    for modinfo in pkgutil.iter_modules(pyOperations.__path__)
        pyimport("pyhctsa.operations.$(modinfo.name)")
    end

    # * Kill python messages
    logging = pyimport("logging")
    logging.disable(PYTHON_LOG_LEVEL)
    warnings = pyimport("warnings")
    warnings.simplefilter(PYTHON_WARNING_LEVEL)
    # * Set PYTHON_LOG_LEVEL and PYTHON_WARNING_LEVEL in preferences or ENV before loading

    # * Build default feature set after Python modules are initialized
    global hctsa = build_ops()
    # * Restrict to the fastest 90% of mops (see test/analyze_feature_times.jl)
    global hctsa90 = load_hctsa90(hctsa)
    return hctsa
end

@reexport using TimeseriesFeatures

function py2dict(pd::Py)
    if pyisinstance(pd, pybuiltins.dict)
        return Dict(
            PythonCall.pyconvert(String, k) => py2dict(v)
                for (k, v) in pd.items()
        )
    elseif pyisinstance(pd, pybuiltins.list)
        return [py2dict(item) for item in pd]
    else
        # Base types: let PythonCall auto-convert
        return pyconvert(Any, pd)
    end
end
py2dict(pd::PyDict) = py2dict(Py(pd))
py2dict(x) = x

function _metadata_dependencies(mop::Dict)
    deps = haskey(mop, "dependencies") ?
        get(mop, "dependencies", String[]) :
        get(mop, "depedencies", String[])
    if isnothing(deps)
        return String[]
    elseif deps isa AbstractVector
        return String.(deps)
    elseif deps isa AbstractString
        return [String(deps)]
    else
        return String[]
    end
end

function description(mop::Dict)
    md = Dict{String, Any}()
    haskey(mop, "base_name") && (md["base_name"] = String(mop["base_name"]))
    if haskey(mop, "legacy_name") && !isnothing(mop["legacy_name"])
        md["legacy_name"] = String(mop["legacy_name"])
    end
    md["dependencies"] = _metadata_dependencies(mop)
    return JSON.json(md)
end

"One pyhctsa `FeatureCalculator` per configuration file, built once in each process; the empty path is pyhctsa's own file"
const calculators = Dict{String, Py}()
function feature_calculator(path = "")
    return PythonCall.GIL.@lock get!(calculators, path) do
        isempty(path) ? calculator.FeatureCalculator() : calculator.FeatureCalculator(path)
    end
end

"The configuration at `path` as pyhctsa parses it"
function python_config(path = "")
    file = pyconvert(String, pybuiltins.str(feature_calculator(path).config_path))
    return yaml.safe_load(read(file, String))
end

const RESCORED = ("decimate_ac1e", "decimate_ac1e-rank", "detrend")    # pyhctsa z-scores again after these
const zscored = Dict{String, Dict{String, Py}}()

"""
    zscored_functions(path = "")

The feature functions that pyhctsa calls on the z-scored series, by label and without that step:
they take the output of `numpy_zscore`, which a feature set shares between them. Functions that
z-score again after a `preprocess` step (`RESCORED`) are left out, and take the raw series.
"""
function zscored_functions(path = "")
    return PythonCall.GIL.@lock get!(zscored, path) do
        config = python_config(path)
        for (m, ops) in pylist(config.items())
            for (op, entry) in pylist(ops.items())
                configs = filter(collect(entry.get("configs", pylist()))) do c
                    pytruth(c.get("zscore", false)) && pyconvert(Any, c.get("preprocess")) ∉ RESCORED
                end
                foreach(c -> c["zscore"] = false, configs)
                isempty(configs) ? ops.pop(op) : (entry["configs"] = pylist(configs))
            end
            pytruth(ops) || config.pop(m)
        end
        pytruth(config) || return Dict{String, Py}()
        funcs = calculator.FeatureCalculator._from_config(config).feature_funcs
        # pyhctsa marks a function that does not z-score with `_raw`
        return Dict{String, Py}(replace(pyconvert(String, l), r"_raw(?!.*_raw)" => "") => f for (l, f) in funcs.items())
    end
end

"""
    mop_func(label, path = "")

A function that calls pyhctsa's own feature function `label`: on the z-scored series if
`zscored_functions` has it, otherwise on the raw one. pyhctsa applies every other key of the
configuration entry (`abs`, `preprocess`, `select`, `exclude`, `min_length`, ...).
"""
function mop_func(label::String, path::String = "")
    # Hold only strings, never a `Py`: the closure is serialized to Distributed workers, and each
    # worker looks the function up in its own calculator.
    return function f(x)
        x isa PyException && return x    # the series could not be z-scored
        try
            return PythonCall.GIL.@lock begin
                func = get(() -> feature_calculator(path).feature_funcs[label], zscored_functions(path), label)
                func(x)
            end
        catch e
            @debug "Error computing feature $label" exception = (e, catch_backtrace())
            return e
        end
    end
end

as_numpy(x) = Py(collect(Float64, x)).to_numpy(; copy = false)
# `SuperFeature`s, so that a feature set also shares them between functions with several outputs
const numpy_identity = SuperFeature(
    as_numpy, :numpy_identity,
    "𝐱 → 𝐱", ["normalization"], Identity
)

"pyhctsa's z-score of `x`, or the exception it raises if `x` is constant or contains NaN or Inf"
function z_score(x)
    y = as_numpy(x)
    try
        return PythonCall.GIL.@lock utils.z_score(y)
    catch e
        return e isa PyException ? e : rethrow()
    end
end
const numpy_zscore = SuperFeature(
    z_score, :numpy_zscore,
    "𝐱 → (𝐱 - μ(𝐱))/σ(𝐱)", ["normalization"], Identity
)

"""
    load_config(path = "")

The pyhctsa configuration at `path` (default: pyhctsa's own), as nested `Dict`s: operations module,
then operation, then entry.
"""
load_config(path = "") = py2dict(python_config(path))

"""
    build_mops([module_name]; path = "")

One `SuperFeature` per feature function of the pyhctsa configuration at `path` (default: pyhctsa's
own), optionally only those of one operations module, such as `"distribution"`. After editing the
file, restart Julia: each process keeps the calculator it has built.
"""
function build_mops(module_name = nothing; path = "")
    isempty(path) || (path = abspath(path))    # a Distributed worker may run in another folder
    # pyhctsa 2 keeps the names of the MATLAB toolbox (`legacy_name`) in a file of their own
    names_file = joinpath(dirname(pyconvert(String, pyhctsa.__file__)), "configurations", "hctsa_mapping.yaml")
    legacy = py2dict(yaml.safe_load(read(names_file, String)))
    entries = Dict(
        entry["base_name"] => (m, merge(get(get(legacy, m, Dict()), op, Dict()), entry))
            for (m, ops) in load_config(path) for (op, entry) in ops
    )
    labels = pyconvert(Vector{String}, pylist(feature_calculator(path).feature_funcs.keys()))
    mops = SuperFeature[]
    for label in labels
        # A label is the base name of its operation, then the parameter values
        base = argmax(length, filter(b -> startswith(label * "_", b * "_"), keys(entries)))
        m, entry = entries[base]
        isnothing(module_name) || m == module_name || continue
        input = haskey(zscored_functions(path), label) ? numpy_zscore : numpy_identity
        push!(mops, SuperFeature(mop_func(label, path), Symbol(label), description(entry), [m], input))
    end
    return SuperFeatureSet(mops)
end

function convert_op(mopval, mopname = "")
    if pyhasattr(mopval, "ndim") && pyhasattr(mopval, "size") && pyhasattr(mopval, "item")
        mopval = mopval.item()
    end

    if pyisinstance(mopval, pybuiltins.Exception)
        @debug "Feature $mopname returned a Python exception" exception = (
            mopval,
            catch_backtrace(),
        )
        return NaN
    elseif pyisinstance(mopval, pybuiltins.str)
        msg = try
            pyconvert(String, mopval)
        catch
            string(mopval)
        end
        @debug "Feature $mopname returned Python string output: $msg"
        return NaN
    elseif pyisinstance(mopval, numbers.Number)
        y = pyconvert(Float64, mopval)
        return isinf(y) ? NaN : y    # as pyhctsa's own `extract` does
    else
        try
            return pyconvert(Float64, mopval)
        catch e
            @debug "Failed to convert $mopname feature output to Float64. This probably means the `mopops.json` has incorrect fields for this mop:" exception = (
                e,
                catch_backtrace(),
            )
            @debug mopval
            return NaN
        end
    end
end
function convert_op(E::PyException, mopname = "")
    @debug "PyException in feature $mopname" exception = (E, catch_backtrace())
    return NaN
end
convert_op(x::Number, args...) = convert(Float64, x)

function _mop_output_keys(mopval)
    if pyisinstance(mopval, pybuiltins.dict)
        return pyconvert(Vector{String}, pybuiltins.list(mopval.keys()))
    end
    return String[]
end

function get_op(mopval, opname, mop)
    if mopval isa PyException || pyisinstance(mopval, pybuiltins.Exception)
        @debug "Feature $(getname(mop)).$opname returned an exception when extracting dict key" exception = (
            mopval,
            catch_backtrace(),
        )
        return NaN
    elseif pyisinstance(mopval, pybuiltins.dict)
        if haskey(mopval, opname)
            return convert_op(mopval[opname], opname)
        elseif haskey(mopval, "out")
            return convert_op(mopval["out"], opname)
        end
        @debug "$(getname(mop)) output has no key $opname. Valid keys: $(_mop_output_keys(mopval))"
        return NaN
    elseif pyisinstance(mopval, numbers.Number)
        return convert_op(mopval, opname)
    elseif pyisinstance(mopval, numpy.ndarray)
        @debug "$(getname(mop)) output $mopval is not subscriptable; maybe it errored and returned NaN?"
        return NaN
    else
        @debug "$(getname(mop)) output has unsupported container type for key extraction ($mopval)"
        return NaN
    end
end
get_op(opname, mop) = mopval -> get_op(mopval, opname, mop)

function mop_quality(y)
    return Q = map(y) do mopval
        if mopval isa PyException || pyisinstance(mopval, pybuiltins.Exception)
            return false
        elseif pyisinstance(mopval, pybuiltins.str)
            return false
        elseif pyisinstance(mopval, numbers.Number)
            return true
        elseif pyisinstance(mopval, numpy.ndarray)
            return true
        elseif pyisinstance(mopval, pybuiltins.dict)
            return true
        else
            return false
        end
    end
end

function cache_mopops(
        mops = build_mops(),
        path = joinpath(@__DIR__, "../assets/mopops.json")
    )
    x = rand(5000)
    y = mops(x, Union{Py, PyException})
    Q1 = mop_quality(y)
    mopops = map(y) do mopval
        if mopval isa PyException || pyisinstance(mopval, pybuiltins.Exception)
            return String[]
        elseif pyisinstance(mopval, numbers.Number) || pyisinstance(mopval, numpy.ndarray)
            return []
        else
            return _mop_output_keys(mopval)
        end
    end

    x = testdata(:test)
    y = mops(x, Union{Py, PyException})
    Q2 = mop_quality(y)
    test_mopops = map(y) do mopval
        if mopval isa PyException || pyisinstance(mopval, pybuiltins.Exception)
            return String[]
        elseif pyisinstance(mopval, numbers.Number) || pyisinstance(mopval, numpy.ndarray)
            return []
        else
            return _mop_output_keys(mopval)
        end
    end

    # * Join test mopops
    mopops = map(zip(mopops, test_mopops)) do (mopop, test_mopop)
        if isempty(mopop)
            test_mopop
        else
            mopop
        end
    end

    # base_names = map(mops |> collect) do mop
    #     JSON.parse(getdescription(mop))["base_name"]
    # end
    mopops = Dict(String.(getnames(mops)) .=> mopops)
    open(path, "w") do io
        JSON.print(io, mopops, 2)
    end
    Q = Q1 .| Q2 # False here means we didn't successfully capture the 'output mode' of the mop, so we can't reliably use it for inferring ops
    if !(all(Q))
        @debug "Some mops did not return valid outputs during caching, so their mopops may be incomplete or inaccurate. Consider running mopops caching with a different test input or checking for errors in mop execution."
    end
    return mopops, Q
end
function load_mopops(path = joinpath(@__DIR__, "../assets/mopops.json"))
    return open(path, "r") do io
        mopops = JSON.parse(read(io, String))
        return mopops
    end
end

function build_ops(mops = build_mops(), mopops = load_mopops())
    unlisted = filter(n -> !haskey(mopops, n), String.(getnames(mops)))
    isempty(unlisted) || @warn "Left out $(length(unlisted)) feature functions of pyhctsa $(pyhctsa.__version__) that assets/mopops.json does not list; rebuild it with `PyHCTSA.cache_mopops()`" unlisted
    return map(filter(mop -> haskey(mopops, String(getname(mop))), collect(mops))) do mop
        description = getdescription(mop)
        keywords = getkeywords(mop)
        name = getname(mop)
        #    base_name = JSON.parse(getdescription(mop))["base_name"]
        opnames = mopops[String(getname(mop))]
        if isempty(opnames)
            return [
                SuperFeature(
                    x -> convert_op(
                        ((getmethod ∘ getfeature)(mop))(x),
                        name
                    ), name,
                    description,
                    keywords, getsuper(mop)
                ),
            ]
            #    return [SuperFeature(convert_op, name, description, keywords, mop)]
        else
            return map(opnames) do opname
                SuperFeature(
                    get_op(opname, mop),
                    Symbol("$(name).$opname"),
                    description, keywords, mop
                )
            end
        end
    end |> Iterators.flatten |> collect |> Vector{SuperFeature} |> SuperFeatureSet
end

"""
    load_hctsa90(ops = hctsa, path = <assets/hctsa90.txt>)

Restrict the op-level feature set `ops` to those belonging to the fastest 90% of
mops. The asset `hctsa90.txt` lists one surviving *mop* base name per line (the
slowest 10% of mops were dropped; see `test/analyze_feature_times.jl`). Each op
is named `mop` or `mop.output`, so an op is kept when its leading `mop` token is
in the list.
"""
function load_hctsa90(
        ops = hctsa,
        path = joinpath(@__DIR__, "../assets/hctsa90.txt")
    )
    if !isfile(path)
        @warn "hctsa90 asset not found at $path; falling back to the full feature set. Generate it with test/analyze_feature_times.jl."
        return ops
    end
    keep = Set(filter(!isempty, strip.(readlines(path))))     # surviving mop base names
    # ops are named `mop` or `mop.output`; keep every op whose mop survived
    keep_names = filter(n -> first(split(String(n), '.')) ∈ keep, getnames(ops))
    return ops[keep_names]
end

include("Artifacts.jl")

end
