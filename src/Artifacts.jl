using DelimitedFiles
using Pkg.Artifacts

const test_url_base = "https://raw.githubusercontent.com/brendanjohnharris/catch22/8c76cabb12b9005990a357fd907c37ce8858510d/testData" # v0.4.0
const test_hash = Base.SHA1("33d3bd8c6d4d7a48b73ee83fff8de85b24adb2bf")

const testnames = [
    :test
    :test2
    :testInf
    :testInfMinus
    :testNaN
    :testShort
    :testSinusoid
]

function test_datadir()    # downloads the data the first time, so that the package loads offline
    artifact_exists(test_hash) && return artifact_path(test_hash)
    hash = create_artifact() do artifact_dir
        foreach(f -> download("$test_url_base/$f.txt", joinpath(artifact_dir, "$f.txt")), testnames)
    end
    return artifact_path(hash)
end

function _loaddata(x)
    return reduce(
        vcat,
        readdlm(
            normpath(joinpath(test_datadir(), String(x) * ".txt")), ' ', Float64,
            '\n'
        )
    )
end
function _loadoutput(x)
    file = normpath(joinpath(test_datadir(), String(x) * "_output.txt"))
    if isfile(file)
        out = readdlm(file, ',', comments = true)
        return Dict([Symbol(x[2][2:end]) => x[1] for x in eachrow(out)])
    else
        return nothing
    end
end

"""
    testdata(name::Symbol)

Load test data by name. The data is downloaded the first time it is requested.
Available datasets: $testnames

# Examples
```julia
data = testdata(:test)
data = testdata(:testSinusoid)
```
"""
function testdata(name::Symbol)
    if name ∉ testnames
        throw(ArgumentError("Unknown test dataset: $name. Available: $testnames"))
    end
    return _loaddata(name)
end
