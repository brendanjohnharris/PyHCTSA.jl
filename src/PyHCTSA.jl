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

"""
    mop_func(label, path = "")

A function that calls pyhctsa's own feature function `label`. pyhctsa applies every key of the
configuration entry (`zscore`, `abs`, `preprocess`, `select`, `exclude`, `min_length`, ...), so
the function takes the raw time series.
"""
function mop_func(label::String, path::String = "")
    # Hold only strings, never a `Py`: the closure is serialized to Distributed workers, and each
    # worker looks the function up in its own calculator.
    return function f(x)
        try
            return PythonCall.GIL.@lock feature_calculator(path).feature_funcs[label](x)
        catch e
            @debug "Error computing feature $label" exception = (e, catch_backtrace())
            return e
        end
    end
end

as_numpy(x) = Py(collect(Float64, x)).to_numpy(; copy = false)
const numpy_identity = Feature(
    as_numpy ∘ Identity, :numpy_identity,
    "𝐱 → 𝐱", ["normalization"]
)

"""
    load_config(path = "")

The pyhctsa configuration at `path` (default: pyhctsa's own), as nested `Dict`s: operations module,
then operation, then entry.
"""
function load_config(path = "")
    file = pyconvert(String, pybuiltins.str(feature_calculator(path).config_path))
    return py2dict(yaml.safe_load(read(file, String)))
end

"""
    build_mops([module_name]; path = "")

One `SuperFeature` per feature function of the pyhctsa configuration at `path` (default: pyhctsa's
own), optionally only those of one operations module, such as `"distribution"`.
"""
function build_mops(module_name = nothing; path = "")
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
        push!(mops, SuperFeature(mop_func(label, path), Symbol(label), description(entry), [m], numpy_identity))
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

# function build_ops()
#     mops = PyHCTSA.build_mops()
#     x = rand(5000)
#     ops = map(collect(mops)) do mop
#         y = mop(x)
#         description = getdescription(mop)
#         keywords = getkeywords(mop)
#         name = getname(mop)
#         base_name = JSON.parse(getdescription(mop))["base_name"]
#         if isa(y, PyException)
#             return nothing # Inconclusive
#         elseif pyisinstance(y, pybuiltins.dict)
#             return map(y.keys()) do opname
#                        SuperFeature(get_op(opname, mop),
#                                     Symbol("$(name)_$opname"),
#                                     description, keywords, mop)
#                    end |> collect |> FeatureSet
#         else # mop is an op
#             return [SuperFeature(convert_op, name, description, keywords, mop)] |>
#                    FeatureSet
#         end
#     end
#     ops = filter(!isnothing, ops)
#     ops = Iterators.flatten(ops) .|> SuperFeature
#     return FeatureSet(ops)
# end

# const pyOperations = build_ops()

# include("metadata.jl")
# include("testdata.jl")

# nancheck(𝐱::AbstractVector) = length(𝐱) < 3 || any(isnan, 𝐱) || any(isinf, 𝐱)

# function __catchaMouse16(𝐱::AbstractVector, fName::Symbol)::Float64
#     nancheck(𝐱) && return NaN
#     _ccall(fName, Cdouble)(𝐱)
# end

# """
#     _catchaMouse16(𝐱::AbstractArray{Float64}, fName::Symbol)
#     _catchaMouse16(fName::Symbol, 𝐱::AbstractArray{Float64})
# Evaluate the feature `fName` on the single time series `𝐱`. See `PyHCTSA.featuredescriptions` for a summary of the 22 available time series features. Time series with NaN or Inf values will produce NaN feature values.

# # Examples
# ```julia
# 𝐱 = PyHCTSA.testdata[:test]
# PyHCTSA._catchaMouse16(𝐱, :AC_nl_035)
# ```
# """
# function _catchaMouse16(𝐱::AbstractVector, fName::Symbol)::Float64
#     __catchaMouse16(𝐱, fName)
# end
# function _catchaMouse16(X::AbstractMatrix, fName::Symbol)::Matrix{Float64}
#     mapslices(𝐱 -> __catchaMouse16(𝐱, fName), X, dims = [1])
# end

# const features = map(featurenames) do name
#     function feature(𝐱::AbstractVector{<:Real})::Float64
#         nancheck(𝐱) && return NaN
#         _ccall(name, Cdouble)(convert(Vector{Float64}, 𝐱))
#     end
# end

# """
# The set of PyHCTSA features without a preliminary z-score
# """
# catchaMouse16_raw = FeatureSet(features, featurenames, featuredescriptions, featurekeywords)

# """
#     catchaMouse16(𝐱::Vector)
#     catchaMouse16(X::Array)
#     catchaMouse16[featurename::Symbol](X::Array)
# Evaluate all features for a time series vector `𝐱` or the columns of an array `X`.
# `catchaMouse16` is a FeatureSet, which means it can be indexed by feature names (as symbols) to return a subset of the available features.
# `getnames(catchaMouse16)`, `getkeywords(catchaMouse16)` and `getdescriptions(catchaMouse16)` will also return feature names, keywords and descriptions respectively.
# Features are returned in a `FeatureArray`, in which array rows are annotated by feature names. A `FeatureArray` can be converted to a regular array with `Array(F)`.

# # Examples
# ```julia
# 𝐱 = PyHCTSA.testdata[:test]
# 𝐟 = catchaMouse16(𝐱)

# X = randn(100, 10)
# F = catchaMouse16(X)
# F = catchaMouse16[:AC_nl_035](X)
# ```
# """
# catchaMouse16 = SuperFeatureSet(features, featurenames, featuredescriptions,
#                                 featurekeywords, zᶠ)
# export catchaMouse16

# for f in featurenames
#     eval(quote
#              $f = catchaMouse16[$(Meta.quot(f))]
#              export $f
#          end)
# end

# """
#     AC_nl_035(x::AbstractVector{Union{Float64, Int}}) # For example
# An alternative to `catchaMouse16(:AC_nl_035](x)`.
# All features, such as `AC_nl_035`, are exported as Features and can be evaluated by calling their names.

# # Examples
# ```julia
# 𝐱 = PyHCTSA.testdata[:test]
# f = AC_nl_035(𝐱)
# ```
# """
# AC_nl_035

# """
#     c16
# The PyHCTSA feature set with shortened names; see [`catchaMouse16`](@ref).
# """
# c16 = SuperFeatureSet(features, short_featurenames, featuredescriptions, featurekeywords,
#                       zᶠ)
# export c16

end
