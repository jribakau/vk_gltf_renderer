/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>
#include <utility>
#include <vector>

#include <nvslang/slang.hpp>

#include "scene_feature_detection.hpp"

namespace nvvkgltf {

/*-------------------------------------------------------------------------------------------------
# function applyRasterShaderMacros

> The macros CMake compiles the raster shaders with, for a file-based compile of them on the shared
> `nvslang::SlangCompiler` (motion vectors when DLSS is built in). Call after `clearMacros()`.
-------------------------------------------------------------------------------------------------*/
void applyRasterShaderMacros(nvslang::SlangCompiler& compiler);

/*-------------------------------------------------------------------------------------------------
# function appendPathTracerOptimalMacros

> Append scene-aware optimal-mode macros for path tracer recompiles.
>
> When "Optimize shader for current scene" is on, every `GLTF_USE_*` gate is set explicitly to
> `"0"` or `"1"` from `SceneFeatureSet`. Shader behavior uses
> `#if GLTF_USE_*` only; `MAT_EXT_*` remains the host/layout authority and must never be
> forced to `0` at runtime (that would change `GltfShadeMaterial` layout while the host
> uploads the all-on struct).
>
> Future backend option: once gates are constant branches inside the shader, behavior toggles
> can move to Vulkan specialization constants (see `gltf_pathtrace.slang` `USE_SER` /
> `USE_DLSS_TRANSP`) or Slang link-time constants to avoid per-scene Slang recompiles.
-------------------------------------------------------------------------------------------------*/
void appendPathTracerOptimalMacros(std::vector<std::pair<std::string, std::string>>& macros, const SceneFeatureSet& features);

/*-------------------------------------------------------------------------------------------------
# function appendPathTracerDlssShaderMacro

> Set the two path-tracer denoiser gates for every file compile (hot-reload and variant rebuild),
> both driven by runtime state independent of optimal mode:
>  - `USE_GUIDE_SHADER` from `SceneFeatureSet::eDlssGuide` (DLSS-RR active, moving or still): guide-buffer
>    capture code (albedo/normal shared by the denoisers).
>  - `USE_DLSS_SHADER` from `dlssActive`: DLSS's guide captures, compiled in for the frames DLSS
>    renders and DLSS-RR's still's (`PathTracer::makeVariantKey`; with the still on, DLSS renders frame 0). Within that
>    variant the guide writes still follow the per-frame `ePtUseDlss` flag (off while DLSS loads).
-------------------------------------------------------------------------------------------------*/
void appendPathTracerDlssShaderMacro(std::vector<std::pair<std::string, std::string>>& macros, const SceneFeatureSet& features, bool dlssActive);

}  // namespace nvvkgltf
