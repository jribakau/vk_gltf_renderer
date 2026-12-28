/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

//
// Scene-wide GPU tables derived from what draws, used by the
// retained one (rs::Residency): the punctual lights as the shaders read them, and the emissive
// triangles next-event estimation samples through a Vose alias table. Vulkan-free.
//

#include <cstdint>
#include <span>
#include <vector>

#include <glm/glm.hpp>
#include <tinygltf/tiny_gltf.h>

#include "shaders/gltf_scene_io.h.slang"

namespace nvvkgltf {

// A light at `world` (its node's world matrix). No light: a pure EXT_lights_ies light, whose profile
// shapes it and whose node sets its colour and intensity (the caller folds those in).
shaderio::GltfLight packLight(const tinygltf::Light* light, const glm::mat4& world);
// An EXT_lights_ies light, which stands alone: the profile reshapes a point light of the node's
// colour and multiplier (shaders/gltf_light_ies.h.slang)
shaderio::GltfLight packIesLight(const glm::mat4& world, int profile, float multiplier, const glm::vec3& color);

// One drawn surface that may emit: its render node and prim, its radiance (emissive factor, strength
// and a textured emitter's mean), and its triangles in world space through `world`. With
// `triangleLuminance`, each triangle (of `indices`, in order) is weighed by its own luminance there
// (a textured emitter's texels over it, times its factor), not by the radiance's.
struct Emitter
{
  uint32_t                   renderNodeID = 0;
  uint32_t                   renderPrimID = 0;
  glm::vec3                  radiance{0.f};
  bool                       doubleSided = false;
  glm::mat4                  world{1.f};
  std::span<const glm::vec3> positions;
  std::span<const uint32_t>  indices;
  std::span<const float>     triangleLuminance;
  const std::vector<shaderio::GlowLight>* boxes = nullptr;  // its glowBoxes, where the caller has them from before
};

struct EmissiveTable
{
  std::vector<shaderio::EmissiveTriangle> triangles;
  std::vector<shaderio::EmissiveGroup>    groups;             // the light tree, its cut first; empty: one table over every triangle
  uint32_t                                cutCount    = 0;    // GltfScene::numEmissiveGroups
  std::vector<shaderio::GlowLight>        glows;              // GltfScene::glowLights
  std::vector<int32_t>                    leafOfNode;         // GltfScene::emissiveLeafOfNode: [render node] -> leaf, -1 for none
  float                                   totalWeight = 0.f;  // GltfScene::emissiveTotalWeight
  float                                   meanLum     = 0.f;  // GltfScene::emissiveMeanLum
};

// Every triangle of the emitters that emit, each emitter's in order, weighted by area times its
// selection luminance (EmissiveTriangle::weight: the luminance with each emitter's mean pulled toward
// the area-weighted mean so a dim emitter is never starved; 0 for a degenerate or black triangle, which
// is never sampled), with a Vose alias table over those weights for O(1) selection. The area is of
// `Emitter::positions` under `world`: for a mesh a skin or a morph deforms on the GPU, its undeformed
// one, which the shader's pdfs do not rely on (emissiveTrianglePdf). With `maxCut` above 0, one leaf per emitter
// (shaderio::EmissiveGroup), each with an alias table of its own over its triangles, in a light tree
// (shaders/light_tree.h.slang) whose cut holds at most `maxCut` nodes; with 0, one table over all of
// them.
EmissiveTable buildEmissiveTable(std::span<const Emitter> emitters, int maxCut = 0);

// The boxes an emitter's light is taken to come from (shaderio::GlowLight), on the axes of its world matrix: one
// round all of it, or one round each of its parts where those are well apart. What `buildEmissiveTable` fills
// EmissiveTable::glows with.
std::vector<shaderio::GlowLight> glowBoxes(const Emitter& emitter);

// Rec. 709 luminance; must match the shader's luminance() (nvshaders/functions.h.slang) so the pdf's
// area term cancels
inline float emissiveLuminance(const glm::vec3& radiance)
{
  return 0.2126f * radiance.x + 0.7152f * radiance.y + 0.0722f * radiance.z;
}

// What a material is weighed by among the emitters: its emissive factor (strength included) times
// its emissive texture's mean (emissiveLightScale). An Emitter's radiance; black: it doesn't emit.
inline glm::vec3 emitterSelectionRadiance(const shaderio::GltfShadeMaterial& shade)
{
  return glm::max(shade.emissiveFactor, glm::vec3(0.0f)) * shade.emissiveLightScale;
}

}  // namespace nvvkgltf
