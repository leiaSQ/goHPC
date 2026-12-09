# goHPC

A real, double-precision linear-algebra layer in Go for programs that keep their large
arrays resident on whatever does the arithmetic. A solver or a propagator is written once
against `backend.Backend`, on opaque `Vector` handles, and runs unchanged on

| Backend | Build | What it is |
|---|---|---|
| `gonum` | default, pure Go | the host reference: gonum's BLAS and LAPACK |
| `openblas` | `-tags openblas` | the host with OpenBLAS and LAPACKE underneath |
| `cuda` | `-tags cuda` | one NVIDIA GPU, or several: cuBLAS, cuSOLVER and this package's kernels |
| `hip` | `-tags hip` | one AMD GPU: hipBLAS, hipSOLVER and the same kernels, translated by HIPIFY |
| distributed | `backend.NewDistributed` | a vector row-partitioned over several of the above, with peer-to-peer gathers |

```go
import "github.com/leiaSQ/goHPC/backend"

be, err := backend.New("gonum")      // or "cuda", "hip", "openblas"; backend.Available() lists them
x := be.Upload(host)                 // a Vector: resident from here on
be.Gemm(false, false, 1, a, b, 1, c) // BLAS-shaped calls on views of such handles
host = be.Download(x)
```

It is the compute layer of [ADCgo](https://github.com/leiaSQ/ADCgo) (algebraic
diagrammatic construction: block Lanczos on matrices of 10^7 rows over eight GPUs) and of
MCTDHgo (multiconfiguration time-dependent Hartree wavefunction propagation), and was
taken out of the first so that both, and anything else, can depend on it.

## The contract

Programs built on this package rely on four things, and changes are held to them.

1. **float64 only.** There is no complex entry point and there will not be one. A complex
   product is four real ones on pairs of real vectors, which is the caller's business
   and lets a real operator skip the imaginary half.
2. **Updates accumulate.** GEMV, GEMM and AXPY add into their output unless the call
   says otherwise: the shape of sigma = M x.
3. **New kernels are optional capabilities, with a fallback.** `Backend` does not grow.
   A backend that can do more says so by implementing a small interface, which callers
   find with a type assertion and do without when it is absent:
   `BatchedGemm`, `DiagPanelAdder`, `TensorKernels`, `BandEigKernels`, `PeerCopier`,
   `PanelScatterAdd`, `PartitionedDevices`, `HostData`, `DeviceMemory`.
4. **A program's own device kernels stay in the program.** `DeviceAccess` is the seam:
   it runs a kernel launcher on the OS thread that owns a device and hands out the
   device pointers behind resident vectors.

```go
// In the program, in a file built with -tags cuda (or hip) that links its own kernel objects:
dev, ok := be.(backend.DeviceAccess)
if !ok { /* host path */ }
dev.Launch("my_kernel", func() int {
    return int(C.my_kernel_launch(C.int(n),
        (*C.double)(dev.DevPtr(x)), (*C.double)(dev.DevPtr(y))))
})
```

A device backend embeds the host one, so it also satisfies `HostData` by promotion;
ask whether a backend's storage is on the host by what it is, not by that assertion.

## Building

The default build needs Go 1.26 and nothing else:

```sh
go test ./...
```

The `cuda` build links two kernel objects of this package's own (`tensor_kernels`,
`bandeig_kernels`) that `nvcc` has to compile first, next to their sources:

```sh
scripts/build_cuda_kernels            # in a checkout: writes backend/*.o
go build -tags cuda ./...
```

A program that takes this module from the module cache cannot do that there, the cache
being read-only. `scripts/build_cuda_kernels <dir>` copies the module into `<dir>` and
compiles there; the program is then built against the copy with a workspace file:

```sh
gohpc=$(go list -m -f '{{.Dir}}' github.com/leiaSQ/goHPC)
"$gohpc/scripts/build_cuda_kernels" .build/goHPC
printf 'go 1.26\nuse (\n\t.\n\t./.build/goHPC\n)\n' > .build/go.work
GOWORK=$PWD/.build/go.work go build -tags cuda ./...
```

`CUDA_HOME` (or the `CUDA_INSTALL_PATH` / `CUDA_ROOT` a module system sets) names the
toolkit; `GOHPC_GENCODE` the architectures to compile for (default sm_80, sm_86, sm_90).

The `hip` build links the same two kernels. Their only source is the CUDA one:
`scripts/build_hip_kernels` runs AMD's `hipify-perl` over each `.cu`, writes the
translation beside it as `<name>.hip.cpp` (git-ignored, never edited) and compiles that
with `hipcc`. It takes the same optional `<dir>` argument for a module in the cache, and
`--kernels a.cu b.cu ...` does the same for a program's own kernels.

```sh
scripts/build_hip_kernels             # hipify-perl + hipcc: writes backend/*.hip.o
go build -tags hip ./...
```

`ROCM_PATH` names the ROCm prefix (default `/opt/rocm`), `GOHPC_HIP_ARCH` the GPU
architectures (`gfx90a gfx942`; default the machine's own), `HIPCC` and `HIPIFY` the
tools. The kernels are compiled with `-ffp-contract=off`, which the banded eigensolver's
replay needs to stay bit-identical to the host. A kernel loads only on an architecture it
was compiled for, as the runtime reports it: do not run under `HSA_OVERRIDE_GFX_VERSION`
unless the kernels were built for the overridden architecture too.

Debugging switches, read from the environment (`ADCGO_`-prefixed names are still
honoured): `GOHPC_CUDA_STRICT=1` (`GOHPC_HIP_STRICT=1` on the hip build) synchronizes the device after every kernel launch, so
that an asynchronous fault is reported against the launch that caused it;
`GOHPC_DEV_ALLOC_TRACE=1` prints every device allocation and free;
`GOHPC_EIG_THREADS` sets the thread count of the banded eigensolver's replay kernel.

## Reduced-precision units

Package [`photonic`](photonic) is the host backend with a reduced-precision
matrix-vector unit beside it, for solvers that form their answer in float64 and take only
search directions from an inexact product. It is separate from `backend` and nothing
there depends on it.

- `be.Reduced(true)` sends the products with uploaded blocks (`GemvN`, `GemvT`, `GemmMat`,
  `GemmMatBatched`) to the unit; `be.Reduced(false)` returns them to float64. Everything
  else is the host backend's at all times.
- Operands cross to the unit as bfloat16 (8 significant bits), each block and each input
  column scaled to within [-1, 1]; scales and accumulation are float64.
- `bfloat16` (registered on import) is the unit in software. `qant` (`-tags qant`) binds
  one NPU of the Q.ANT native computing toolkit, v2.5; it needs the toolkit's headers,
  DLPack's (1.0 or later) and the toolkit's library, named by the build:
  `CGO_LDFLAGS="-l:libqant_native_computing_toolkit.so.2.5.0"`. `GOHPC_QANT_NPU` picks
  the NPU (default: the first suitable one).
- `go run ./photonic/cmd/unitprobe [-backend qant]` measures a unit's timing, equivalent
  bits and read-out noise.
- State: the software unit and the backend are tested without the tag. The `qant` binding
  passes `go test -tags qant ./photonic/` against the toolkit's v2.5.0 `cpu-backend`
  library (glibc 2.34 or later), which probes at 9.4 to 10.1 equivalent bits and no noise;
  the software unit probes at 10.1 to 10.6. It has not been run on photonic hardware.

## Past one node

[`docs/multinode_transport.md`](docs/multinode_transport.md) is the decision record for
extending the distributed backend across nodes: NCCL for the data plane with RCCL as
its drop-in, reductions gathered and summed serially in rank order so that results do not
depend on the partitioning, and a stream-based device layer as the prerequisite. It was
written inside ADCgo and its numbers are that program's. None of it is implemented yet.

## Licence

GNU Lesser General Public License, version 2.1; see [`LICENSE`](LICENSE).
