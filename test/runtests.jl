using Test
using TestItems
using TestItemRunner

@run_package_tests

@testsnippet Setup begin
    using PyHCTSA
    using JSON
    using PythonCall
    using TimeseriesFeatures

    "Create a small stable subset of a feature set."
    function first_subset(fs, n = 12)
        all = collect(fs)
        nkeep = min(n, length(all))
        return SuperFeatureSet(all[1:nkeep])
    end
end

@testitem "pyhctsa config loads" setup = [Setup] begin
    config = PyHCTSA.load_config()
    @test config isa Dict
    @test !isempty(config)
    @test haskey(config, "distribution")
    @test isfile(PyHCTSA._default_config_path())
end

@testitem "build_mops" setup = [Setup] begin
    mops = PyHCTSA.build_mops("distribution")
    @test length(mops) > 0

    x = randn(1024)
    y = mops(x, Any)
    @test length(y) == length(mops)
end

@testitem "build_ops from cached mop outputs" setup = [Setup] begin
    all_mops = PyHCTSA.build_mops("distribution")
    n = min(12, length(all_mops))
    subset = SuperFeatureSet(collect(all_mops)[1:n])

    tmp, io = mktemp()
    close(io)
    mopops, Q = PyHCTSA.cache_mopops(subset, tmp)
    @test mopops isa Dict
    @test length(mopops) == n

    ops = PyHCTSA.build_ops(subset, mopops)
    @test length(ops) >= n

    out = ops(randn(1024))
    @test length(out) == length(ops)
end

@testitem "metadata normalization" setup = [Setup] begin
    d = PyHCTSA.description(
        Dict(
            "base_name" => "foo",
            "legacy_name" => "bar",
            "dependencies" => ["numpy", "scipy"]
        )
    )
    parsed = JSON.parse(d)
    @test parsed["base_name"] == "foo"
    @test parsed["legacy_name"] == "bar"
    @test parsed["dependencies"] == ["numpy", "scipy"]
end

@testitem "py2dict recursively converts Python containers" setup = [Setup] begin
    pd = PythonCall.pydict()
    pd["a"] = 1
    pd["b"] = PythonCall.pylist([2, 3])
    inner = PythonCall.pydict()
    inner["c"] = "x"
    pd["inner"] = inner

    d = PyHCTSA.py2dict(pd)
    @test d isa Dict
    @test d["a"] == 1
    @test d["b"] == [2, 3]
    @test d["inner"]["c"] == "x"
end

@testitem "metadata dependency normalization variants" setup = [Setup] begin
    d1 = JSON.parse(
        PyHCTSA.description(
            Dict(
                "base_name" => "f",
                "dependencies" => ["a", "b"]
            )
        )
    )
    @test d1["dependencies"] == ["a", "b"]


    d3 = JSON.parse(
        PyHCTSA.description(
            Dict(
                "base_name" => "f",
                "dependencies" => "statsmodels"
            )
        )
    )
    @test d3["dependencies"] == ["statsmodels"]

    d4 = JSON.parse(PyHCTSA.description(Dict("base_name" => "f", "dependencies" => nothing)))
    @test d4["dependencies"] == String[]
end

@testitem "Reference values for pyhctsa 2.0.0" setup = [Setup] begin
    # AR(1) noise from an integer generator, so that Julia and Python build the same series
    function reference_series(n)
        s, y = 1, 0.0
        return map(1:n) do _
            s = (1103515245 * s + 12345) % 2147483648
            y = 0.7 * y + (s / 2147483648 - 0.5)
        end
    end

    mops = PyHCTSA.build_mops()
    @test length(mops) == 1091
    @test length(hctsa) == length(unique(getnames(hctsa))) == 6406
    @test Symbol("quantilogram_1.q10") ∉ getnames(hctsa)    # left out by `select`
    listed = Symbol.(readlines(joinpath(pkgdir(PyHCTSA), "assets", "hctsa90.txt")))
    @test listed ⊆ getnames(mops)

    reference = [    # one feature for each key of a configuration entry
        Symbol("ac_1") => 0.7404025322876284                               # zscore: True
        Symbol("mean_norm_raw") => -0.04265084705658811                    # zscore: False
        Symbol("ac_10_abs") => 0.022150380408004874                        # abs
        Symbol("ac_1_lindt") => 0.7395316971729442                         # detrend
        Symbol("automutual_info_stats_20_gaussian_diff1.ami1") => 0.004913572680585384    # diff1
        Symbol("fluctuation_analysis_dfa_1_mag.alpha") => 0.555986134198319     # zscore_abs
        Symbol("fluctuation_analysis_dfa_1_sign.alpha") => 0.6969223657816754   # zscore_sign
        Symbol("moving_threshold_0p1_0p1_dec.meanq") => 1.4082147412891441      # decimate_ac1e
        Symbol("binary_stats_diff_dec-rank.pupstat2") => -0.029652351738241312  # decimate_ac1e-rank
        Symbol("quantilogram_1.q05") => 0.3262105263157895                 # select
    ]
    y = hctsa[first.(reference)](reference_series(500))
    @test all(isapprox.(collect(y), last.(reference); rtol = 1.0e-6))

    # 40 samples are too few for `min_length` (first name) and `field_min_length` (second name)
    short = hctsa[[Symbol("moving_threshold_0p1_0p02.meanq"), Symbol("range_evolve.p1"), Symbol("range_evolve.p10")]]
    z = collect(short(reference_series(40)))
    @test isnan(z[1]) && isnan(z[2])
    @test z[3] ≈ 0.24708954788948811
end

@testitem "Preprocessing is shared" setup = [Setup] begin
    input(f) = getname(getsuper(f))
    @test input(hctsa[:ac_1]) == :numpy_zscore
    @test input(getsuper(hctsa[Symbol("quantilogram_1.q05")])) == :numpy_zscore
    @test input(hctsa[:ac_10_abs]) == :numpy_abs_zscore
    @test input(hctsa[:mean_norm_raw]) == :numpy_identity
    @test input(hctsa[:ac_1_lindt]) == :numpy_identity    # pyhctsa z-scores again after detrending

    fs = hctsa[[:ac_1, :ac_2, Symbol("quantilogram_1.q05"), Symbol("fluctuation_analysis_dfa_1_mag.alpha")]]
    n = Ref(0)
    z_score = PyHCTSA.utils.z_score
    counted = pyfunc(x -> (n[] += 1; z_score(x)))
    try
        PyHCTSA.utils.z_score = PyHCTSA.calculator.z_score = counted    # the shared step, and pyhctsa's own
        fs(randn(200))
    finally
        PyHCTSA.utils.z_score = PyHCTSA.calculator.z_score = z_score
    end
    @test n[] == 1    # for functions with one output and with several
end

@testitem "build_mops overload consistency" setup = [Setup] begin
    names(args...) = getnames(PyHCTSA.build_mops(args...))
    config = PyHCTSA.load_config()
    @test issetequal(names(config), names())    # includes functions named after a `!range`
    @test names("distribution") ⊆ names()
    @test names("distribution", PyHCTSA._default_config_path()) == names("distribution")
    @test issetequal(names("distribution", config["distribution"]), names("distribution"))
    @test names("distribution", "mean", config["distribution"]["mean"]) ⊆ names("distribution")
    @test_throws PyException PyHCTSA.build_mops("not_a_module")

    r = PyHCTSA.yaml.safe_load("!range [1, 6, 3]")    # 1, 4, 7: pyhctsa rounds the number of steps
    @test PyHCTSA.py2dict(r) == pyconvert(Vector, r) == pyconvert(Vector, PyHCTSA.dict2py(PyHCTSA.py2dict(r)))
end

@testitem "Custom configuration" setup = [Setup] begin
    using Serialization
    entry = Dict("base_name" => "ac", "ordered_args" => ["tau"], "configs" => [Dict("tau" => [1, 7], "zscore" => true)])
    mops = PyHCTSA.build_mops("correlation", "autocorr", entry)
    @test getnames(mops) == [:ac_1, :ac_7]
    entry["configs"][1]["tau"] = (1, 7)    # the same as a vector
    @test getnames(PyHCTSA.build_mops("correlation", "autocorr", entry)) == [:ac_1, :ac_7]
    entry["configs"] = repeat(entry["configs"], 2)
    @test_throws ArgumentError PyHCTSA.build_mops("correlation", "autocorr", entry)

    x = randn(200)
    io = IOBuffer()
    serialize(io, mops[2])
    empty!(PyHCTSA.feature_funcs)    # as on a new Distributed worker
    @test pyconvert(Float64, deserialize(seekstart(io))(x)) == hctsa[:ac_7](x)
end

@testitem "Functions of the same call are identical" setup = [Setup] begin
    func(f) = getmethod(getfeature(f))
    same(f, g = hctsa[getname(f)]) = func(f) === func(g) && func(getsuper(f)) === func(getsuper(g))
    entries = PyHCTSA.load_config()["entropy"]    # in another order than the default configuration
    @test all(same, PyHCTSA.build_ops(PyHCTSA.build_mops("entropy", entries)))

    ac = PyHCTSA.load_config()["correlation"]["autocorr"]
    ac["configs"] = [Dict("tau" => [7, 1], "zscore" => true)]    # part of pyhctsa's list, in another order
    @test all(same, PyHCTSA.build_ops(PyHCTSA.build_mops("correlation", "autocorr", ac)))

    entry = entries["sample_entropy"]
    entry["configs"] = [merge(c, Dict("theiler_win" => 0)) for c in entry["configs"] if haskey(c, "theiler_win")]
    changed = PyHCTSA.build_ops(PyHCTSA.build_mops("entropy", "sample_entropy", entry))
    @test getnames(changed) ⊆ getnames(hctsa) && !any(same, changed)    # the names do not show `theiler_win`
end

@testitem "Joined feature sets" setup = [Setup] begin
    config = PyHCTSA.load_config()
    @test getnames(hctsa + PyHCTSA.build_ops(PyHCTSA.build_mops("entropy", config["entropy"]))) == getnames(hctsa)

    # `quantilogram_1` with another `select`: each feature has the outputs of its own function
    entry = config["correlation"]["quantilogram"]
    entry["configs"] = [Dict("lag" => 1, "zscore" => true, "select" => ["q10"])]
    mops = PyHCTSA.build_mops("correlation", "quantilogram", entry)
    q05, q10 = hctsa[[Symbol("quantilogram_1.q05")]], PyHCTSA.build_ops(mops, Dict("quantilogram_1" => ["q10"]))
    x = randn(200)
    @test isequal(collect((q05 + q10)(x)), [collect(q05(x)); collect(q10(x))])
    @test_throws ArgumentError q05 + PyHCTSA.build_ops(mops, Dict("quantilogram_1" => ["q05"]))
end

@testitem "Labelled series" setup = [Setup] begin
    using PyHCTSA.DimensionalData
    x = randn(200)
    fs = hctsa[[:ac_1, :mean_norm_raw]]
    @test collect(fs(DimArray(x, (Ti(1:200),)))) == collect(fs(x))
end

@testitem "convert_op and get_op behavior" setup = [Setup] begin
    mops = PyHCTSA.build_mops("distribution")
    mop = collect(mops)[1]

    @test PyHCTSA.convert_op(1) == 1.0
    @test PyHCTSA.convert_op(1.25) == 1.25
    @test isnan(PyHCTSA.convert_op(Py("bad-output"), "bad-output"))
    @test isnan(PyHCTSA.convert_op(Py(Inf))) && isnan(PyHCTSA.convert_op(Py(-Inf)))
    @test isnan(PyHCTSA.convert_op(Py(1.0 + 2.0im))) && PyHCTSA.convert_op(Py(1.0 + 0.0im)) == 1.0
    @test isnan(PyHCTSA.convert_op(PyHCTSA.numpy.zeros(2))) && PyHCTSA.convert_op(PyHCTSA.numpy.ones(1)) == 1.0

    d1 = PythonCall.pydict()
    d1["answer"] = 4.0
    @test PyHCTSA.get_op(d1, "answer", mop) == 4.0

    d2 = PythonCall.pydict()
    d2["out"] = 5.0
    @test PyHCTSA.get_op(d2, "missing", mop) == 5.0

    d3 = PythonCall.pydict()
    d3["other"] = 6.0
    @test isnan(PyHCTSA.get_op(d3, "missing", mop))
    @test PyHCTSA.get_op(Py(7.0), "missing", mop) == 7.0
    @test isnan(PyHCTSA.get_op(Py(Inf), "missing", mop))

    for bad in (pybuiltins.ValueError("bad"), PythonCall.pylist([1, 2]))
        @test isnan(PyHCTSA.convert_op(bad, "bad"))
        @test isnan(PyHCTSA.get_op(bad, "missing", mop))
    end
    @test isnan(PyHCTSA.get_op(PyHCTSA.numpy.zeros(2), "missing", mop))
end

@testitem "Features that raise an exception give NaN" setup = [Setup] begin
    # pyhctsa cannot z-score a constant series
    fs = hctsa[[:ac_1, Symbol("quantilogram_1.q05")]]
    @test all(isnan, fs(ones(200)))
end

@testitem "mop_quality classification" setup = [Setup] begin
    d = PythonCall.pydict()
    d["x"] = 1
    vals = Any[1.0, Py(2), Py("bad"), d, pybuiltins.ValueError("bad"), PyHCTSA.numpy.zeros(2), PythonCall.pylist([1])]
    q = PyHCTSA.mop_quality(vals)
    @test q == [true, true, false, true, false, true, false]
end

@testitem "cache_mopops and load_mopops round-trip" setup = [Setup] begin
    all_mops = PyHCTSA.build_mops("distribution")
    subset = first_subset(all_mops, 8)

    tmp, io = mktemp()
    close(io)

    mopops, Q = PyHCTSA.cache_mopops(subset, tmp)
    @test mopops isa Dict
    @test length(mopops) == length(subset)
    @test Q isa AbstractVector{Bool}
    @test length(Q) == length(subset)

    loaded = PyHCTSA.load_mopops(tmp)
    @test loaded isa JSON.Object
    @test sort(string.(keys(loaded))) == sort(string.(keys(mopops)))

    # Most functions of this module have several outputs
    several, _ = PyHCTSA.cache_mopops(PyHCTSA.build_mops("medical"), tmp)
    packaged = PyHCTSA.load_mopops()
    @test any(!isempty, values(several))
    @test all(name -> several[name] == packaged[name], keys(several))
end

@testitem "hctsa90 falls back to all features without its asset" setup = [Setup] begin
    fs = @test_logs (:warn, r"hctsa90 asset not found") PyHCTSA.load_hctsa90(hctsa, tempname())
    @test length(fs) == length(hctsa)
end

@testitem "build_ops works with subset and mopops" setup = [Setup] begin
    all_mops = PyHCTSA.build_mops("distribution")
    subset = first_subset(all_mops, 10)

    tmp, io = mktemp()
    close(io)
    mopops, _ = PyHCTSA.cache_mopops(subset, tmp)

    ops = PyHCTSA.build_ops(subset, mopops)
    @test length(ops) >= length(subset)

    out_vec = ops(randn(1024))
    @test length(out_vec) == length(ops)

    out_mat = ops(randn(1024, 3))
    @test size(out_mat, 1) == length(ops)
end

@testitem "Array outputs" setup = [Setup] begin
    # For a list of lags in one call, `autocorr` returns an array
    entry = Dict("base_name" => "ac", "ordered_args" => ["tau"], "configs" => [Dict("tau" => [[1, 2, 3], collect(1:20)], "zscore" => true)])
    mops = PyHCTSA.build_mops("correlation", "autocorr", entry)
    path = tempname()
    PyHCTSA.cache_mopops(mops, path)
    ops = PyHCTSA.build_ops(mops, PyHCTSA.load_mopops(path))
    values = [:ac_1_to_3_0, :ac_1_to_3_1, :ac_1_to_3_2]
    @test getnames(ops) == [values; :ac_1_to_20]    # pyhctsa splits at most 16 values
    @test getsuper(ops[:ac_1_to_3_1]) == mops[:ac_1_to_3]

    x = randn(200)
    lags = collect(hctsa[[:ac_1, :ac_2, :ac_3]](x))
    @test [ops[v](x) for v in values] == lags    # each alone
    y = (hctsa[[:mean_norm_raw]] + ops)([x ones(200)])
    @test y[values, 1] == lags
    @test all(isnan, y[:ac_1_to_20, :])
    @test y[:mean_norm_raw, :] == hctsa[:mean_norm_raw].([x, ones(200)])
    @test all(isnan, y[values, 2])    # pyhctsa cannot z-score a constant series

    write(path, "ac_1_to_3")
    @test getnames(PyHCTSA.load_hctsa90(ops, path)) == values

    # One call for all values, and NaN where the array is shorter than listed
    n = Ref(0)
    f = SuperFeature(x -> (n[] += 1; PyHCTSA.as_numpy(x)), :f, "the series itself", ["test"], Identity)
    ops = PyHCTSA.build_ops(FeatureSet([f]), Dict("f" => [0, 1, 2]))
    @test ops([1, 2, 3]) == [1, 2, 3] && n[] == 1
    @test isequal(collect(ops([1, 2])), [1, 2, NaN])
    @test_throws ArgumentError PyHCTSA.build_ops(FeatureSet([f]), Dict("f" => [0, 0]))
end

@testitem "testdata API" setup = [Setup] begin
    for name in PyHCTSA.testnames
        x = PyHCTSA.testdata(name)
        @test x isa Vector{Float64}
        @test !isempty(x)
    end

    @test_throws ArgumentError PyHCTSA.testdata(:does_not_exist)
end

@testitem "Compare outputs with pyhctsa" setup = [Setup] begin
    include("val_check.jl")
end

# @testitem "Cast example" setup=[Setup] begin
#     using Asciicast
#     cast_readme(PyHCTSA)
# end
