# PyHCTSA.jl
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://brendanjohnharris.github.io/TimeseriesDocs.jl/dev/TimeseriesTools/analysis/features)
[![Build Status](https://github.com/brendanjohnharris/PyHCTSA.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/brendanjohnharris/PyHCTSA.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/brendanjohnharris/PyHCTSA.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/brendanjohnharris/PyHCTSA.jl)
[![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl)

PyHCTSA.jl brings the [_hctsa_](https://github.com/benfulcher/hctsa) feature library into Julia through [pyhctsa](https://github.com/dynamicsandneuralsystems/pyhctsa) and [TimeseriesFeatures.jl](https://github.com/brendanjohnharris/TimeseriesFeatures.jl).
These features work directly on [TimeseriesTools.jl](https://github.com/brendanjohnharris/TimeseriesTools.jl) arrays (see [Feature extraction and classification](https://brendanjohnharris.github.io/TimeseriesDocs.jl/dev/TimeseriesTools/analysis/features)).

See also: [Catch22.jl](https://github.com/brendanjohnharris/Catch22.jl); [CatchaMouse16.jl](https://github.com/brendanjohnharris/CatchaMouse16.jl)

## Installation
On first load, PyHCTSA.jl installs a Python environment of about 870 MB.

```julia
using Pkg
Pkg.add("PyHCTSA")
using PyHCTSA
```

## Quick Start
```julia
using PyHCTSA

# Single time series
x = randn(200)
y = hctsa(x)

# Multiple time series in columns
X = randn(200, 8)
Y = hctsa(X)

# Or select features
ops = hctsa[[:ac_1, :ac_2]]
A = ops(X)
```


## Advanced usage

### Parallel computation
PyHCTSA uses [MoreMaps.jl](https://github.com/brendanjohnharris/MoreMaps.jl) charts for parallel execution. `MoreMaps.QualityLogger()` is useful for tracking the proportion of good features across time series.

> [!WARNING]
> Evaluating features with `Chart(Threaded())` on multiple threads crashes Julia. Use the `Pmap()` backend for parallel execution.

```julia
using PyHCTSA
using MoreMaps
using Distributed

# Load required packages on all workers
addprocs(4)
@everywhere using PyHCTSA, MoreMaps

X = randn(100, 20)
Y = hctsa(X; chart = Chart(Pmap(), QualityLogger())) # Takes a few seconds each iter.
```


### Debug logging
Enable PyHCTSA debug logs in the current Julia session with `ENV["JULIA_DEBUG"] = "PyHCTSA"`; this will show errors in feature computation.
To view logging output from pyhctsa, set `ENV["PYTHON_LOG_LEVEL"] = "1"` before launching Julia (or set the `python_log_level` preference); this is passed to Python's `logging.disable`, so lower values show more (the default `50` suppresses everything up to `CRITICAL`).

Python warnings are controlled separately via `PYTHON_WARNING_LEVEL`, which is passed to Python's `warnings.simplefilter`. It defaults to `"ignore"` (warnings suppressed). Set `ENV["PYTHON_WARNING_LEVEL"] = "default"` before launching Julia (or set the `python_warning_level` preference) to show them; other accepted actions are `"error"`, `"always"`, `"module"`, and `"once"`.



## Core API
- `PyHCTSA.load_config(path=nothing)`: Load pyhctsa YAML config.
- `PyHCTSA.build_mops(...)`: Build master operations from config.
- `PyHCTSA.cache_mopops(mops, path)`: Cache mop output-key structure.
- `PyHCTSA.build_ops(mops, mopops)`: Build scalar operation set.
- `PyHCTSA.testdata(name)`: Load test datasets (downloaded on first use).


## Notes
- `hctsa` contains the 6406 features of pyhctsa 2.0.0; `hctsa90` contains the 5124 features from the fastest 90% of master operations.
- pyhctsa is licensed under GPL-3.0-or-later; PyHCTSA.jl is licensed under MIT.
