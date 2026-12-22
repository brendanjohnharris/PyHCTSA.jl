#! /bin/bash
# -*- mode: julia -*-
#=
exec julia -t auto --startup-file=no --color=yes "${BASH_SOURCE[0]}" "$@"
=#
using PyHCTSA
using TimeseriesBase
using MoreMaps
using Statistics
using PythonCall
using DelimitedFiles

begin # * Parameters
    lengths = logrange(50, 10000, length = 20) .|> round .|> Int |> reverse |> Dim{:length}
    ar1(n) = accumulate((y, e) -> 0.98y + e, randn(n)) # on random walks, slow functions can give up early and look fast
    features = PyHCTSA.build_mops()
    features(ar1(500), Union{Py, PyException}) # warm up (precompile)
end

begin # * Time
    times = map(Chart(Iterators.product, QualityLogger(; nlogs = 1000), Sequential()), Feat(getnames(features)), lengths) do name, n
        try
            f = features[name]
            x = ar1(n) # a new series each time, or pyhctsa reuses what other functions computed on it
            t = @timed f(x)
            return t.time
        catch e
            @warn "Error computing feature $name for length $n" exception = (e, catch_backtrace())
            return NaN
        end
    end
    times = reverse(times, dims = 2)
end

begin # * Save timings to CSV
    # Wide table: one row per feature, one column per series length.
    # First column is the feature name, header row is the length values.
    outfile = joinpath(@__DIR__, "feature_times.csv")
    header = reshape(["feature"; string.(collect(lookup(times, 2)))], 1, :)
    table = hcat(string.(getnames(features)), Matrix(times))   # features x lengths, in Feat order
    open(outfile, "w") do io
        writedlm(io, header, ',')
        writedlm(io, table, ',')
    end
    @info "Wrote $(size(table, 1)) x $(length(lookup(times, 2))) timing table to $outfile"
end
