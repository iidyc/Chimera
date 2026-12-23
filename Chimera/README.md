# Chimera

Chimera is the C++/CUDA source tree for building and searching the Chimera document-token retrieval index. Experiment launchers, dataset pipelines, and environment scripts live at the repository root in `experiment/`, `data_curation/`, and `setup/`.

## Layout

- `cpp/app`: supported executable entry points
- `cpp/include`: shared public headers
- `cpp/src`: CPU-side implementation
- `cpp/cuda/include`: CUDA headers
- `cpp/cuda/src`: GPU index/search implementation and kernels
- `cpp/legacy`: retired versioned CPU/GPU implementations kept for reference
- `cpp/dep`: vendored header-only dependencies

Important current files:

- `CMakeLists.txt`
- `cpp/app/gpu_build.cpp`
- `cpp/app/gpu_search.cu`
- `cpp/app/cpu_search.cpp`
- `cpp/cuda/src/build_index.cu`
- `cpp/cuda/src/gpu_index.cu`
- `cpp/cuda/src/gpu_kernels.cu`
- `cpp/src/cpu_kernel.cpp`
- `cpp/include/doc_format.hpp`
- `cpp/include/clustered_format.hpp`

## Supported Targets

Default build targets:

- `gpu_build`: builds Chimera GPU index files.
- `gpu_search`: canonical GPU search binary.
- `gpu_search_nolut`: GPU search without LUT scoring.
- `gpu_search_nosum`: GPU search without sparse doc-score summation.
- `gpu_search_nolut_nosum`: combines no-LUT and no-sum behavior.
- `gpu_search_profile`: profiling build of the canonical GPU search path.
- `cpu_search`: canonical CPU search binary.

Legacy versioned targets such as `gpu_search_v6*`, `gpu_search_v7*`, `gpu_search_v9`, `cpu_search_v1`, and `cpu_search_v2` are gated behind `-DCHIMERA_ENABLE_LEGACY_TARGETS=ON` and source from `cpp/legacy`.

## Build

Use the root setup wrapper for a reproducible build:

```bash
setup/build_chimera.sh
```

Or configure directly:

```bash
cd Chimera

CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc" \
CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++" \
CUDACXX="$CONDA_PREFIX/bin/nvcc" \
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$CONDA_PREFIX"

cmake --build build --target gpu_build gpu_search gpu_search_nolut gpu_search_nosum gpu_search_nolut_nosum cpu_search -j 4
```

CPU-only build:

```bash
cmake -S Chimera -B Chimera/build-cpu -G Ninja \
  -DCHIMERA_ENABLE_GPU=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build Chimera/build-cpu --target cpu_search -j 4
```

## Index Formats

The current index is a directory of separate files, not one monolithic binary.

`doc_format` covers the document-ordered quantized payloads:

- `doc_1bit.bin`
- `doc_4bit.bin`
- `doc_4bit_ex.bin`

`clustered_format` covers the cluster-ordered stage-1 payload:

- `cluster_1bit.bin`

The full GPU index directory also includes:

- `ivf.bin`
- `index_metadata.json`
- `centroids.carga`
- `centroids.hnsw`
- `doclens.bin`

## Build An Index

Use the root dataset pipeline:

```bash
data_curation/chimera/build_index.sh --dataset lotte --n-clusters 2000000
```

Direct binary example:

```bash
Chimera/build/gpu_build \
  --index_dir dataset/lotte/gpu_search_2m \
  --doclens dataset/lotte/raw/doclens.bin \
  --data dataset/lotte/raw/embedding.bin \
  --n_clusters 2000000
```

`gpu_build` samples centroids, assigns token embeddings, builds IVF/CAGRA metadata, rotates and quantizes token embeddings, and writes the split index directory.

### FP16 Tensor Core assignment

For 128-dimensional embeddings on SM80 or newer, use the optional
`--assignment fp16-tensor` path. Build for the target GPU architecture.
The input is a **headerless**, row-major array of little-endian binary16
values in document order, with exactly 256 bytes per token. A file that
includes a shape header needs that header removed before use. The document
lengths file still begins with an int32 document count followed by one int32
length per document. Choose a fresh output directory for each build.

```bash
Chimera/build/gpu_build --assignment fp16-tensor \
  --index_dir dataset/msmarco/tensor_2m \
  --doclens dataset/msmarco/raw/doclens.bin \
  --data dataset/msmarco/raw/msmarco.doc.embeddings.fp16.fbin \
  --n_clusters 2000000
```

The builder uses seed 42 for both centroid sampling and the rotation.
Previously the builder recorded 42 for the rotation even though the flip
mask was random. For those indexes use the embedded mask for search.
Each visible GPU keeps a packed
copy of the sampled centroids and claims batches of up to 65,536 tokens.
The kernel uses FP16 inputs with FP32 accumulators and maximizes
`dot(x, c) - squared_norm(c) / 2` over all centroids. Equal computed scores
select the lowest centroid ID. At two million centroids the temporary
reduction buffer uses about 1.91 GiB per GPU.

Only assignment changes. The persisted routing graph still uses CAGRA,
and the existing rotator and code encoder consume floating-point rows.
Only the centroid table and individual rows are widened for those stages.
The same search executable reads both index variants. Assignment can differ
from approximate graph search, so evaluate recall separately. The metadata
records the assignment method. The default `--assignment cagra` retains the
original headered FP32 input and graph-based assignment.

To run the CUDA regression test, configure with `-DENABLE_TEST=ON`, build
the `test_tensor_assignment` target and run it on a compatible device.

## Run Search

Direct canonical GPU search:

```bash
Chimera/build/gpu_search \
  --query dataset/lotte/raw/query.bin \
  --gt dataset/lotte/raw/gt.tsv \
  --index dataset/lotte/gpu_search_2m \
  --k 100 \
  --nq -1 \
  --warmup 5 \
  --config-file profiling/gpu_search_config.csv
```

Run the benchmark launcher:

```bash
experiment/chimera/bench_gpu_search.sh \
  --dataset lotte \
  --version gpu_search \
  --config-file profiling/gpu_search_config.csv
```

Run the main experiment and ablations:

```bash
experiment/chimera/run_gpu_search_main_experiment.py --build
experiment/ablation/run_gpu_search_lut_ablation.py
experiment/ablation/run_gpu_search_recall95_ablation.py --build
```

## Notes

- `Q_DOCLEN` in `cpp/cuda/include/gpu_config.cuh` must match the query token length in `query.bin`.
- The canonical GPU path is implemented by `gpu_index.cu` and `gpu_kernels.cu`; older `gpu_index_v*` and `gpu_kernels_v*` files live under `cpp/legacy`.
- The canonical CPU path is implemented by `cpu_kernel.cpp`; older `cpu_kernel_v*` files live under `cpp/legacy`.
- The historical dataset directory name `gpu_mvr_2m` is still accepted by the dataset and benchmark scripts for compatibility with existing generated indexes.
