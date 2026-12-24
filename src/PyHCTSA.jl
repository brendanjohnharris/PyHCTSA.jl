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
const pyjson = pynew()
const itertools = pynew()
const legacy_names = pynew()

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
    pycopy!(pyjson, pyimport("json"))
    pycopy!(itertools, pyimport("itertools"))
    # pyhctsa 2 keeps the names of the MATLAB toolbox (`legacy_name`) in a file of their own
    pycopy!(legacy_names, python_config(_default_config_path("hctsa_mapping.yaml")))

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
    elseif pyisinstance(pd, calculator.RangeList)    # `!range`, which pyhctsa names differently from a list
        return range(pyconvert(Any, pd.start); step = pyconvert(Any, pd.step), length = length(pd))
    elseif pyisinstance(pd, pybuiltins.list)
        return [py2dict(item) for item in pd]
    else
        # Base types: let PythonCall auto-convert
        return pyconvert(Any, pd)
    end
end
py2dict(pd::PyDict) = py2dict(Py(pd))
py2dict(x) = x

"The reverse of `py2dict`"
dict2py(d::AbstractDict) = pydict(dict2py(k) => dict2py(v) for (k, v) in d)
dict2py(v::Union{AbstractVector, Tuple}) = pylist(map(dict2py, v))
dict2py(r::AbstractRange) = calculator.RangeList(pylist(r), first(r), last(r), step(r))
dict2py(s::Symbol) = Py(String(s))
dict2py(x) = Py(x)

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

function _default_config_path(name = "feature_config.yaml")
    pyhctsa_file = pyconvert(String, PyHCTSA.pyhctsa.__file__)
    cfg_path = normpath(joinpath(dirname(pyhctsa_file), "configurations", name))
    isfile(cfg_path) ||
        throw(ArgumentError("pyhctsa configuration file not found at $cfg_path"))
    return cfg_path
end
python_config(path = nothing) = yaml.safe_load(read(something(path, _default_config_path()), String))

"""
    load_config(path = nothing)

The pyhctsa configuration at `path` (default: pyhctsa's own), as nested `Dict`s: operations module,
then operation, then entry. A `!range` becomes a Julia range.
"""
load_config(path = nothing) = py2dict(python_config(path))

"The functions that pyhctsa built in this process, by the configuration (as JSON) they were built from"
const feature_funcs = Dict{String, Py}()

"""
    mop_func(label, config)

A function that calls the feature function that pyhctsa builds from `config`, the configuration of one
call written as JSON. Functions of the same call are identical (`===`), so they can be compared.
"""
function mop_func(label::String, config::String)
    # Hold only plain data, never a `Py`: the closure is serialized to Distributed workers, and
    # PythonCall's pickling of `Py` objects is not robust under the cluster's multithreaded/high-GC
    # conditions (UnicodeDecodeError/UnpicklingError/EOFError on workers). Each worker builds the
    # function itself.
    return function f(x)
        x isa PyException && return x    # the series could not be z-scored
        try
            return PythonCall.GIL.@lock begin
                func = get!(feature_funcs, config) do
                    only(calculator.FeatureCalculator._from_config(pyjson.loads(config)).feature_funcs.values())
                end
                func(x)
            end
        catch e
            @debug "Error computing feature $label" exception = (e, catch_backtrace())
            return e
        end
    end
end

# * Preprocessing features. As `SuperFeature`s, a feature set also shares them between functions with several outputs
as_numpy(x) = Py(convert(Vector{Float64}, collect(x))).to_numpy(; copy = false)    # `collect` first: it unwraps a DimArray

"pyhctsa's z-score of `x`, or the exception it raises if `x` is constant or contains NaN or Inf"
function z_score(x)
    y = as_numpy(x)
    try
        return PythonCall.GIL.@lock utils.z_score(y)
    catch e
        return e isa PyException ? e : rethrow()
    end
end
absolute(x) = x isa PyException ? x : numpy.abs(x)

const numpy_identity = SuperFeature(
    as_numpy, :numpy_identity,
    "𝐱 → 𝐱", ["normalization"], Identity
)
const numpy_zscore = SuperFeature(
    z_score, :numpy_zscore,
    "𝐱 → (𝐱 - μ(𝐱))/σ(𝐱)", ["normalization"], Identity
)
const numpy_abs = SuperFeature(
    absolute ∘ as_numpy, :abs,
    "𝐱 → |𝐱|", ["normalization"], Identity
)
const numpy_abs_zscore = SuperFeature(
    absolute ∘ z_score, :numpy_abs_zscore,
    "𝐱 → |(𝐱 - μ(𝐱))/σ(𝐱)|", ["normalization"], Identity
)
const RESCORED = ("decimate_ac1e", "decimate_ac1e-rank", "detrend")    # pyhctsa z-scores again after these
const NOT_PARAMETERS = ("zscore", "abs", "preprocess", "select", "exclude")    # settings that pyhctsa does not pass on

function superfeature_set(features)
    features = collect(SuperFeature, features)
    names = getname.(features)    # features are identified by their names
    allunique(names) ||
        throw(ArgumentError("Several features have the names $(unique(filter(n -> count(==(n), names) > 1, names)))"))
    return FeatureSet(features)
end

"""
    build_mops([config])
    build_mops(module_name[, path])
    build_mops(module_name, operations)
    build_mops(module_name, operation, entry)

One `SuperFeature` per feature function of a pyhctsa configuration: a whole one, as `load_config`
returns it (default: pyhctsa's own); one operations module, such as `"distribution"`; or one entry.
pyhctsa builds and names the functions. The series is z-scored in a shared step (`numpy_zscore`),
except for functions that z-score again after a `preprocess` step.
"""
function build_mops(module_name::String, func_name::String, mopconfig::Union{AbstractDict, Py})
    entry = dict2py(mopconfig)
    legacy = legacy_names.get(module_name, pydict()).get(func_name, pydict())
    info = description(py2dict(pydict(base_name = func_name) | legacy | entry))
    with(config) = pydict([(module_name, pydict([(func_name, entry | pydict(configs = pylist([config])))]))])
    mops = SuperFeature[]
    for config in entry.get("configs", pylist([pydict()]))
        labels = calculator.FeatureCalculator._from_config(with(config.copy())).feature_funcs    # empties `config`
        config = config.copy()
        preprocess = pyconvert(Any, config.get("preprocess"))
        do_zscore = preprocess ∉ RESCORED && pytruth(config.pop("zscore", false))
        do_absval = isnothing(preprocess) && pytruth(config.pop("abs", false))
        if do_zscore && do_absval
            super = numpy_abs_zscore
        elseif do_zscore
            super = numpy_zscore
        elseif do_absval
            super = numpy_abs
        else
            super = numpy_identity
        end
        params = filter(∉(NOT_PARAMETERS), pyconvert(Vector{String}, pylist(config)))
        lists = [pyisinstance(config[p], pybuiltins.list) ? config[p] : pylist([config[p]]) for p in params]
        for (label, values) in zip(pyconvert(Vector{String}, pylist(labels)), itertools.product(lists...))
            call = config | pydict(p => pylist([v]) for (p, v) in zip(params, values))    # one value per parameter
            json = pyconvert(String, pyjson.dumps(with(call); sort_keys = true))    # sorted: a `Dict` has no fixed order
            push!(mops, SuperFeature(mop_func(label, json), Symbol(label), info, [module_name], super))
        end
    end
    return superfeature_set(mops)
end
function build_mops(module_name::String, mopconfigs::Union{AbstractDict, Py})
    return superfeature_set(mop for (f, entry) in dict2py(mopconfigs).items() for mop in build_mops(module_name, pyconvert(String, f), entry))
end
function build_mops(mopconfigs::Union{AbstractDict, Py})
    return superfeature_set(mop for (m, ops) in dict2py(mopconfigs).items() for mop in build_mops(pyconvert(String, m), ops))
end
build_mops(module_name::String, path...) = build_mops(module_name, python_config(path...)[module_name])
build_mops() = build_mops(python_config())

function convert_op(mopval, mopname = "")
    if pyhasattr(mopval, "ndim") && pyhasattr(mopval, "size") && pyhasattr(mopval, "item")
        if pyconvert(Int, mopval.size) != 1
            @debug "Feature $mopname returned an array of $(mopval.size) values"
            return NaN
        end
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
    else
        try
            z = pyconvert(Number, mopval)
            y = isreal(z) ? Float64(z) : NaN
            return isinf(y) ? NaN : y    # as pyhctsa's own `extract` does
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

"The keys of a dict, or the positions in an array that pyhctsa splits (one dimension, at most 16 values)"
function _mop_output_keys(mopval)
    if pyisinstance(mopval, pybuiltins.dict)
        return pyconvert(Vector{String}, pybuiltins.list(mopval.keys()))
    elseif pyisinstance(mopval, numpy.ndarray) && pyconvert(Int, mopval.ndim) == 1 && length(mopval) <= 16
        return collect(0:(length(mopval) - 1))
    end
    return String[]
end

function get_op(mopval, opname, mopname)
    if mopval isa PyException || pyisinstance(mopval, pybuiltins.Exception)
        @debug "Feature $mopname.$opname returned an exception when extracting dict key" exception = (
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
        @debug "$mopname output has no key $opname. Valid keys: $(_mop_output_keys(mopval))"
        return NaN
    elseif pyisinstance(mopval, numbers.Number)
        return convert_op(mopval, opname)
    elseif pyisinstance(mopval, numpy.ndarray)
        @debug "$mopname output $mopval is not subscriptable; maybe it errored and returned NaN?"
        return NaN
    else
        @debug "$mopname output has unsupported container type for key extraction ($mopval)"
        return NaN
    end
end
function get_op(mopval, i::Integer, mopname)    # value `i` of an array, counted from 0
    if mopval isa PyException || i ∉ _mop_output_keys(mopval)
        @debug "$mopname output has no value $i: $mopval"
        return NaN
    end
    return convert_op(mopval[i], "$(mopname)_$i")
end
get_op(opname, mopname) = mopval -> get_op(mopval, opname, mopname)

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
        elseif pyisinstance(mopval, numbers.Number)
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
        elseif pyisinstance(mopval, numbers.Number)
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

"""
    build_ops([mops, mopops])

One feature per output of the functions in `mops`, which `mopops` lists (see `cache_mopops`): `mop`
for a number, `mop.key` for a key of a dict, and `mop_i` for a value of an array, counted from 0 as in
pyhctsa. The parent (`getsuper`) of a key or a value is its function, so a feature set runs the
function once per series.
"""
function build_ops(mops = build_mops(), mopops = load_mopops())
    unlisted = filter(n -> !haskey(mopops, n), String.(getnames(mops)))
    isempty(unlisted) || @warn "Left out $(length(unlisted)) feature functions whose outputs `mopops` does not list; list them with `mopops, _ = PyHCTSA.cache_mopops(mops, path)`" unlisted
    return map(filter(mop -> haskey(mopops, String(getname(mop))), collect(mops))) do mop
        description = getdescription(mop)
        keywords = getkeywords(mop)
        name = getname(mop)
        func = getmethod(getfeature(mop))
        #    base_name = JSON.parse(getdescription(mop))["base_name"]
        opnames = mopops[String(getname(mop))]
        if isempty(opnames)
            return [
                SuperFeature(
                    x -> convert_op(func(x), name), name,
                    description,
                    keywords, getsuper(mop)
                ),
            ]
            #    return [SuperFeature(convert_op, name, description, keywords, mop)]
        else
            return map(opnames) do opname
                SuperFeature(
                    get_op(opname, name),
                    Symbol(name, opname isa Integer ? "_" : ".", opname),
                    description, keywords, mop
                )
            end
        end
    end |> Iterators.flatten |> superfeature_set
end

"""
    load_hctsa90(ops = hctsa, path = <assets/hctsa90.txt>)

Restrict the op-level feature set `ops` to those belonging to the fastest 90% of
mops. The asset `hctsa90.txt` lists one surviving *mop* base name per line (the
slowest 10% of mops were dropped; see `test/analyze_feature_times.jl`). An op is
kept when it is itself in the list (a mop with one output), or when its parent is.
"""
function load_hctsa90(
        ops = hctsa,
        path = joinpath(@__DIR__, "../assets/hctsa90.txt")
    )
    if !isfile(path)
        @warn "hctsa90 asset not found at $path; falling back to the full feature set. Generate it with test/analyze_feature_times.jl."
        return ops
    end
    keep = Set(Symbol.(filter(!isempty, strip.(readlines(path)))))     # surviving mop base names
    return ops[findall(op -> getname(op) ∈ keep || getname(getsuper(op)) ∈ keep, collect(ops))]
end

include("Artifacts.jl")

end
