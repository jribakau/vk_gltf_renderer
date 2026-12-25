# Testing Framework

This directory contains the unit tests and benchmarks for the glTF renderer.

## Building Tests

Tests are **disabled by default** to keep the build clean. To enable them:

```bash
# Configure with testing enabled
cmake -B build -DBUILD_TESTING=ON

# Build everything including tests
cmake --build build

# Or build just the tests
cmake --build build --target vk_gltf_renderer_tests
cmake --build build --target vk_gltf_renderer_benchmarks
```

### Sample assets

Many tests load models from a [glTF-Sample-Assets](https://github.com/KhronosGroup/glTF-Sample-Assets)
checkout and **skip silently** (reported as passed/skipped, not failed) when it is absent. Point the
build at it with the `GLTF_SAMPLE_ASSETS_PATH` CMake cache variable; the configure summary prints the
value it picked up.

```bash
cmake -B build -DBUILD_TESTING=ON -DGLTF_SAMPLE_ASSETS_PATH=/path/to/glTF-Sample-Assets
```

The environment variable of the same name is only read when the cache entry does not exist yet, so
setting it after the first configure has no effect — pass `-D` (or delete the cache entry) instead.

### glTF 2.1 fixtures

`tests/gltf_2_1/generate_fixtures.py` writes small files into the build tree for the importer's and the
export's tests. Only the script is committed; the test build reruns it when it changes. This needs
Python 3 at configure time, otherwise those tests skip.

### Recorded output

`tests/golden/retained.txt` holds a digest of what the importer draws and what the clip player gives
(`tests/common/golden_digest.hpp`), recorded while both were still compared directly with the CPU glTF
scene they replaced. A changed number means the output moved; `FV_UPDATE_GOLDEN=1` rewrites the
entries a run reaches, once the change is understood.

## Running Tests

### Via CTest (recommended)
```bash
cd build
ctest -C Release --output-on-failure
```

> CTest runs the **unit tests** only (`vk_gltf_renderer_tests`, and `vk_gltf_renderer_bsdf_tests`:
> nvshaders' BSDF compiled as C++, its own executable because the header needs GLM's swizzles;
> both registered via `gtest_discover_tests`). The Google Benchmark microbenchmarks
> (`vk_gltf_renderer_benchmarks`) are not registered with CTest — run that executable directly
> (see [Running Benchmarks](#running-benchmarks)).

### Direct Execution

> Paths below assume a multi-config generator (Visual Studio). On single-config generators
> (Ninja/Makefiles, typical on Linux) the binaries are in `_bin/<Config>/` without the `.exe`
> suffix, e.g. `_bin/Release/vk_gltf_renderer_tests`.

```bash
# Run all tests
_bin/Release/vk_gltf_renderer_tests.exe

# Run with color output
_bin/Release/vk_gltf_renderer_tests.exe --gtest_color=yes

# Run specific test
_bin/Release/vk_gltf_renderer_tests.exe --gtest_filter=RetainedImport.*

# Run with verbose output
_bin/Release/vk_gltf_renderer_tests.exe --gtest_color=yes --gtest_print_time=1
```

### Render Tests (`tests/render/`)

The unit tests never render. Shader behavior is checked by Python scripts that write small glTF
scenes, render them with the built app in headless mode to a linear `.hdr`, and check the pixels.
They need a GPU, use only the Python standard library, and are not registered with CTest. Each one
exits non-zero on failure and leaves its scenes and images in the `--out` directory (default: the
system temp directory). Every check runs with both path-tracing techniques (`--ptTechnique`), since
each has its own shadow-ray implementation.

```bash
python tests/render/volume_scatter_punctual.py --exe _bin/Release/vk_gltf_renderer.exe
```

| Script | Verifies |
|---|---|
| `depth_of_field_plane.py` | The thin lens focuses on a plane: an emissive checkerboard facing a wide-angle camera at the focal distance is as sharp in the frame's corners as in its middle (the focal point was taken at the focal distance along each ray, a sphere, and the corners kept a quarter of the centre's contrast), the same scene turned as a whole (camera yawed and pitched) is as sharp (the camera's axis read through the transposed view matrix agrees only for an unturned camera), and focusing short of it blurs it |
| `firefly_clamp.py` | The firefly clamp (`ptFireflyClampMode` 1) cuts indirect light only: under a tight clamp a smooth sphere's highlight from a point light keeps its brightness (the whole-path clamp, mode 0, kept 0.2% of it), a floor lit only by a wall's bounce is darkened, and a front-lit skin slab keeps its brightness with the diffuse exit and without it (0.6% under the old clamp) |
| `raster_bounced_light.py` | The rasterizer's probes hold their light's energy and keep it in its room: a closed room whose walls glow settles at the emission over one minus the albedo, every bounce counted once; the sky lights nothing in a closed dark room; and it lights an open floor as it does with the probes off |
| `raster_many_lights.py` | The rasterizer's light culling loses no light: a floor under all of its lamps at once equals the sum of copies of it under a few at a time, at every pixel of a bare floor and on average with pillars, whose shadows the weaker lamps of a cluster share |
| `ray_offset.py` | A ray leaving a surface neither hits it again nor starts beyond what lies just above it: a 100 m ground quad keeps the shadow of a plate 0.5 mm over it (a step sized by the triangle once leaked light under it) and shows no self-shadowing, near the origin, 1 km away, tilted, scaled down 1000 times, and with its size in its vertices rather than its node's scale (without the hardware term of `safeOffsetRay`'s step, 45% of such a floor shadowed itself) |
| `skin_furnace.py` | Measured skin (`FV_materials_subsurface`) lit by a white furnace comes back at its colour map: a thick slab's front face within 10% of the base colour entered by the diffuse lobe, and within 2% entered by refraction with the head-on inversion (`ptSkinFaceOn`, `shaders/skin_albedo.h.slang`); the refraction entry under the direction-averaged inversion is printed, 6-15% short (`--technique` renders one technique) |
| `volume_scatter_punctual.py` | Point, spot and directional lights light a `KHR_materials_scatter` medium through next-event estimation at the scatter point (their pdf is `DIRAC`, which a `pdf <= 0` guard used to drop), a spot aimed away leaves it dark, and the light-selection pdf is right (two half-intensity lights give the same image as one) |
| `volume_transmittance.py` | Light that crosses a `KHR_materials_volume` medium is attenuated by it: an emitter inside an absorbing medium is dimmed by `exp(-sigma_t d)`, seen from outside the medium and from inside it (emission used to be added before the medium in front of it, and a camera path started in clear air wherever the camera was), a surface and its point light inside one by the camera and shadow segments (a shadow ray did not know it started inside, nor attenuate its last segment), a fog lit from just inside its boundary matches one lit from just outside, and an extinction given over a 0.2 mm `attenuationDistance` renders like the same extinction given over 1 m (a 1 mm floor once dropped all absorption of such media), and a lit fog scaled down to a fraction of a millimetre renders like the original (a fixed-length ray offset once skipped medium at every boundary, so small media came out brighter) |
| `volume_walk_exit.py` | A scatter walk's diffuse exit (`ptVolumeDiffuseExit`) divides out the albedo of the medium it walked in, not that of the surface it leaves through: a white two-sided card with no medium inside a back-lit skin slab adds no light (the walk meeting its back was divided by the 0.05 floor: 14 times the slab's brightness), and giving the slab's hidden faces a material of another albedo leaves the image as it was (it was divided by theirs: 4 times) |

### Struct layouts, and the gates over whole images

`test_struct_layout.cpp` holds where the host puts each field of the structs it shares with the
shaders (the path tracer's push constant, `SceneFrameInfo`, `GltfScene` and the tables it points at,
`GltfShadeMaterial`) to where the shaders read it. It compiles a small module that reads them as the
path tracer does, with the renderer's compiler settings, and compares the SPIR-V's `Offset`
decorations, field by field and by name, with `offsetof`, and each pointer's array stride with
`sizeof`. A field added to one of those structs and not to the test's lists fails by its name. Under
the scalar layout both use, float3 and pointers sit alike; a bool does not (1 byte against 4), as the
test's probe shows.

Two scripts in the app's `scripts/` draw whole images headless (`scripts/headless.py`: a photographed
dome, DLSS and the denoisers off, `.pfm` output, which keeps every bit of the accumulation's floats):

- `golden-gate.py`: did a change leave the image bit-identical? `--update` makes references from the
  build before the change, a plain run compares after it, with a map of any pixel that moved; `--twice`
  checks that a build repeats itself. Four views, about 20 s. The default physical sky differs from run
  to run, so the views don't use it.
- `noise-vs-reference.py`: one number for a sampling change. Relative MSE against a cached 4096-sample
  reference drawn with a seed of its own, at 4, 16, 64 and 256 samples, plain and with fireflies capped,
  the milliseconds a sample took, and the two candidates' RMSE ratio (`--a ptSampler=0 --b ptSampler=1`).

## Running Benchmarks

```bash
# Run all benchmarks
_bin/Release/vk_gltf_renderer_benchmarks.exe

# Run specific benchmark (substring match on the registered name)
_bin/Release/vk_gltf_renderer_benchmarks.exe --benchmark_filter=BM_RetainedImport

# Run with repetitions for statistical accuracy
_bin/Release/vk_gltf_renderer_benchmarks.exe --benchmark_repetitions=10
```

## Test Structure

```
tests/
├── CMakeLists.txt              # Test build configuration (authoritative list of test sources)
├── README.md                   # This file
├── test_main.cpp               # Test entry point
├── benchmark_main.cpp          # Benchmark entry point
├── test_bsdf_lobes.cpp         # nvshaders' BSDF on the CPU: every-lobe NEE, its MIS pair, sample vs eval, samples vs pdf, layered albedo, reciprocity (own exe)
├── figure/data/closure_baseline.json # real materials' closures (figure/tools/closure_probe); MaterialClosure.TheBaselineHolds lists what a change moved, FV_UPDATE_CLOSURE_BASELINE=1 rewrites it
├── render/                     # GPU render checks driven by Python (see Render Tests)
└── common/
    ├── test_utils.hpp          # Test utilities header
    ├── test_utils.cpp          # Test utilities implementation
    ├── fake_gpu_backend.*      # rs::GpuBackend without a GPU: shadow bytes, BLAS/TLAS state, a frame clock,
    │                           #   and the barriers its builds and the frame's shading need
    ├── fake_host_renderer.hpp  # HostRenderer without a GPU: FvHost's commands over a real retained scene
    ├── residency_oracle.*      # ResidencyOracle: rs::Residency's GPU state against the retained scene
    └── skin_reference.hpp      # A reference skinning the figure tests compare with
```

The figure viewer's own tests, by area (none needs a GPU):

| Files | What they cover |
|---|---|
| `figure/test_*.cpp` | The DAZ figure library: DSON parsing, formulas, morphs, skinning, pose, wardrobe, the collider, dForce, materials and presets (`test_materials*.cpp` by topic, their helpers in `materials_test_util.hpp`), eyes, hair strands, export |
| `test_fv_*.cpp` | The stream host: the protocol, FvHost's commands over `FakeHostRenderer` (`test_fv_host`, the undo fuzz and the kept scene among them), the history (`test_fv_journal`), the figure and prop feeds, the scene map, lighting, textures, model materials |
| `test_retained_*.cpp`, `test_fake_gpu_backend.cpp`, `test_scene_gpu_tables.cpp`, `test_scene_merger.cpp`, `test_material_cache.cpp`, `test_extensions_metadata.cpp`, `test_residency_vk_util.cpp` | The retained scene, its import and export, what a loaded file is merged and cached through, residency on the fake backend checked by the oracle, deformation, tangents, the fuzz (`test_retained_fuzz`) |
| `test_sobol.cpp`, `test_sample_schedule.cpp`, `test_denoiser_schedule.cpp`, `test_alias_table.cpp`, `test_aperture.cpp`, `test_thin_scatter.cpp`, `test_hair_bsdf.cpp`, `test_shadow_fit.cpp`, `test_light_clusters.cpp`, `test_gi_probes.cpp`, `test_ground.cpp`, `test_sun_position.cpp`, `test_environment_sky.cpp`, `test_sky_preset.cpp`, `test_variant_compile_job.cpp`, `test_frame_pacing.cpp`, `test_present_*.cpp` | The path tracer's and the frame loop's helpers, on the CPU |

`pnpm renderer:test` (from the app's folder; `native/setup.ps1 -Test`) builds both test executables and
runs them side by side, the dForce, collider and retained-fuzz suites each in a process of their own,
with `native/vk_gltf_renderer` as the working directory: the tests that read the test library find it
from there, and skip elsewhere.

> The list above is a snapshot; `tests/CMakeLists.txt` is the source of truth for
> which test files are built.

## Adding New Tests

### Unit Tests

1. Create a new test file (e.g., `test_mynewfeature.cpp`)
2. Add to `CMakeLists.txt`:
   ```cmake
   set(TEST_SOURCES
       ${TEST_COMMON_SOURCES}
       test_sobol.cpp
       test_mynewfeature.cpp  # Add here
   )
   ```
3. Write tests using GoogleTest:
   ```cpp
   #include <gtest/gtest.h>
   #include "common/test_utils.hpp"
   
   TEST(MyFeature, BasicTest) {
       ASSERT_TRUE(true);
   }
   ```

### Benchmarks

Add to `benchmark_main.cpp`:
```cpp
static void BM_MyOperation(benchmark::State& state) {
    for (auto _ : state) {
        // Your code to benchmark
        benchmark::DoNotOptimize(result);
    }
}
BENCHMARK(BM_MyOperation);
```

## Visual Studio Organization

Test dependencies (GoogleTest, Benchmark) are organized into the `External/` folder in the Solution Explorer to keep the main project clean.

## Dependencies

- **GoogleTest v1.14.0** - Unit testing framework
- **Google Benchmark v1.8.3** - Performance benchmarking

Both are automatically downloaded via CMake FetchContent when `BUILD_TESTING=ON`.

## CI/CD Integration

For continuous integration, add to your workflow:

```yaml
- name: Configure with testing
  run: cmake -B build -DBUILD_TESTING=ON

- name: Build tests
  run: cmake --build build --config Release

- name: Run tests
  run: ctest --test-dir build -C Release --output-on-failure
```
