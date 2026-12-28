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
// The retained scene (daz-viewer docs/retained-scene-plan.md): what is drawn, as entities over an
// asset store, instead of one glTF model rebuilt on every structural edit. Vulkan-free: the
// residency layer turns its changes into GPU work; importers and the figure feed fill it; an
// exporter writes a glTF from it. Application-thread only (asserted in debug builds).
//
// Entities form the scene graph (a prop root, its nodes, bones). An entity may draw a mesh
// instance, carry a light or a camera. Records (meshes, materials, textures, skins, lights,
// cameras, clips) are shared by reference count: add*() hands the caller one reference, binding
// adds one, release() drops one, and a record goes with its last reference.
//
// It also keeps which shader features its materials need (features()), counted as instances and
// payloads change rather than found by a scan.
//

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <tinygltf/tiny_gltf.h>

#include <figure/materials/material.hpp>
#include <figure/materials/water.hpp>
#include <figure/subdiv/hd_edits.hpp>

#include "scene_feature_detection.hpp"
#include "scene_hair.hpp"
#include "scene_retained_handles.hpp"

namespace rs {

struct EntityTag;
struct MeshTag;
struct MaterialTag;
struct TextureTag;
struct SkinTag;
struct LightTag;
struct CameraTag;
struct ClipTag;
using EntityId   = Handle<EntityTag>;
using MeshId     = Handle<MeshTag>;
using MaterialId = Handle<MaterialTag>;
using TextureId  = Handle<TextureTag>;
using SkinId     = Handle<SkinTag>;
using LightId    = Handle<LightTag>;
using CameraId   = Handle<CameraTag>;
using ClipId     = Handle<ClipTag>;

// Who an object is to the host: its prop (the number of "p:N"; 0 for none) and its own index there
// (a figure's scene-graph index, a model file's index), so picks and edits map back without index
// arithmetic over a composed model.
struct OwnerTag
{
  uint32_t prop  = 0;
  int32_t  local = -1;
  bool     operator==(const OwnerTag&) const = default;
  auto     operator<=>(const OwnerTag&) const = default;
};

// A node's local transform as glTF has it: a matrix, or translation, rotation and scale.
struct Transform
{
  glm::vec3                translation{0.f};
  glm::quat                rotation{1.f, 0.f, 0.f, 0.f};
  glm::vec3                scale{1.f};
  std::optional<glm::mat4> matrix;

  // T * R * S, or the matrix (as tinygltf::utils::getNodeMatrix)
  glm::mat4 local() const;
  bool      operator==(const Transform&) const = default;
};

//--------------------------------------------------------------------------------------------------
// Records

// An opacity micromap (EXT_mesh_opacity_micromap): its pre-baked build inputs, in the layout
// VK_KHR_opacity_micromap builds from: the packed opacity bits, the per-triangle records
// (VkMicromapTriangleKHR, `triangleStride` bytes apart) and the usage histogram. Shared by the
// submeshes that index it.
struct OpacityMicromap
{
  struct Usage
  {
    uint32_t count = 0, subdivisionLevel = 0, format = 0;  // VkMicromapUsageKHR
    bool     operator==(const Usage&) const = default;
  };
  std::vector<unsigned char> data, triangles;
  uint32_t                   triangleStride = 8;
  std::vector<Usage>         usages;
  bool                       operator==(const OpacityMicromap&) const = default;
};

// A submesh's triangles over an opacity micromap: triangle i takes the micromap's triangle
// baseTriangle + indices[i], or baseTriangle + i when there are no indices. An index of -1 to -4
// (in its component type's bits) is a special one: the whole triangle transparent, opaque, unknown
// transparent or unknown opaque.
struct MicromapUse
{
  std::shared_ptr<const OpacityMicromap> micromap;
  uint32_t                               baseTriangle = 0;
  std::vector<unsigned char>             indices;                 // one per triangle, tightly packed
  int                                    indexComponentType = 0;  // TINYGLTF_COMPONENT_TYPE_*; 0: no indices
  bool                                   operator==(const MicromapUse&) const = default;
};

// What a run of a mesh's indices is there for. A hair's strands are too many for rays, and move every frame: beside
// what the camera sees of them (eDrawn) their mesh has a few wide ones, for what throws a shadow and what a ray meets
// (eTraced). Where stand-ins aren't used (ResidencyOptions::standIns), eDrawn is there for all and eTraced for nothing
enum class SubmeshUse : uint8_t
{
  eAll,
  eDrawn,
  eTraced
};

// One run of a mesh's indices drawn with one material: a glTF primitive over the mesh's vertices.
struct Submesh
{
  uint32_t firstIndex = 0;
  uint32_t indexCount = 0;
  // the instance's material slot this run draws with (MeshPart::materials)
  uint32_t material = 0;
  // where the run's primitive sits in its source (its glTF mesh's primitive index), the order an
  // entity draws its runs in
  int32_t order = 0;
  // who meets it: the camera, rays and shadows, or all
  SubmeshUse use = SubmeshUse::eAll;
  // EXT_mesh_opacity_micromap: the micromap its triangles take their opacity from; null for none
  std::shared_ptr<const MicromapUse> micromap;
  // The submesh that draws and traces this run with its own, which follows it in `indices`
  // (kNotMerged: itself). A figure's feed merges a mesh's contiguous groups whose materials are the
  // same into one prim, and so one BLAS: strand hair's groups overlap through the whole lock, and a
  // ray in it descended each one's BLAS (one for the bob's four: -14% moving, -11% still).
  uint32_t                           mergedInto = kNotMerged;
  // Additional camera-only ribbon instances. UV1 holds a stable seed for each strand.
  uint32_t                           hairFollowers = 0;
  static constexpr uint32_t          kNotMerged = ~0u;
  bool                               operator==(const Submesh&) const = default;
};

struct MorphTarget
{
  std::vector<glm::vec3> positions, normals, tangents;  // deltas; empty when the target has none
  bool                   operator==(const MorphTarget&) const = default;
};

// A record's stream: its own, or read where another keeps it (`borrow`: a figure mesh's UVs and
// triangles, held once for both), with `owner` keeping that alive. Read as a vector is; anything
// written to it (assigning, push_back, insert, resize, own()) makes it its own first.
template <class T>
class Stream
{
public:
  Stream() = default;
  Stream(std::vector<T> v)
      : m_own(std::move(v))
  {
  }
  Stream(std::initializer_list<T> v)
      : m_own(v)
  {
  }
  static Stream borrow(std::span<const T> data, std::shared_ptr<const void> owner)
  {
    Stream s;
    s.m_view  = data;
    s.m_owner = std::move(owner);
    return s;
  }
  Stream& operator=(std::vector<T> v)
  {
    m_own = std::move(v);
    m_view = {};
    m_owner.reset();
    return *this;
  }
  Stream& operator=(std::initializer_list<T> v) { return *this = std::vector<T>(v); }

  bool     borrowed() const { return m_owner != nullptr; }
  const T* data() const { return m_owner ? m_view.data() : m_own.data(); }
  size_t   size() const { return m_owner ? m_view.size() : m_own.size(); }
  bool     empty() const { return size() == 0; }
  const T& operator[](size_t i) const { return data()[i]; }
  const T* begin() const { return data(); }
  const T* end() const { return data() + size(); }
  operator std::span<const T>() const { return {data(), size()}; }

  // its own, copied first when borrowed
  std::vector<T>& own()
  {
    if(m_owner)
    {
      m_own.assign(m_view.begin(), m_view.end());
      m_view = {};
      m_owner.reset();
    }
    return m_own;
  }
  void push_back(const T& v) { own().push_back(v); }
  template <class It>
  void insert(const T* at, It first, It last)
  {
    const size_t i = size_t(at - data());
    own().insert(m_own.begin() + std::ptrdiff_t(i), first, last);
  }
  void resize(size_t n) { own().resize(n); }
  void clear() { *this = std::vector<T>(); }
  bool operator==(const Stream& o) const { return std::equal(begin(), end(), o.begin(), o.end()); }

private:
  std::vector<T>              m_own;
  std::span<const T>          m_view;
  std::shared_ptr<const void> m_owner;
};

// How a subdivided mesh's drawn vertices come from its cage (daz-viewer docs/gpu-figures-plan.md,
// F1): the subdivision stencils level by level, the refined vertex each drawn vertex is (UV seam
// splits share one), and the refined triangles with, per refined vertex, the ones whose area-weighted
// normals it sums, in the order fv::mesh::NormalWelder sums them. Shared by every record of the mesh.
struct RefineTables
{
  // `owner`'s: as large as the mesh, so read where they are
  struct Level
  {
    std::span<const uint32_t> start, columns;  // row r reads columns[start[r] .. start[r + 1]) of the level before
    std::span<const float>    weights;
    uint32_t                  rows() const { return start.empty() ? 0 : uint32_t(start.size() - 1); }
  };
  uint32_t                  cageCount = 0;
  std::vector<Level>        levels;     // the last one's rows are the refined vertices
  std::span<const uint32_t> drawnFrom;  // per drawn vertex, its refined vertex
  std::span<const uint32_t> triangles;  // refined vertices, three per triangle
  std::span<const uint32_t> normalStart, normalTriangles;  // per refined vertex
  // per refined vertex, added after the last level (strand ribbons' widths); empty: none
  std::span<const glm::vec3>  offsets;
  std::shared_ptr<const void> owner;    // what those read
  // the drawn triangles whose materials need tangents (none: the mesh has no tangents) and, per drawn
  // vertex, its corners in them (tinygltf::utils::TangentAdjacency): the GPU makes the tangents too
  std::vector<uint32_t> tangentIndices, tangentStart, tangentCorners;
  uint32_t              refinedCount() const { return levels.empty() ? cageCount : levels.back().rows(); }
};

// Vertex streams one or more submeshes index: a glTF mesh's primitives over one set of attribute
// accessors (DAZ material groups), which the GPU keeps in one set of vertex buffers.
struct MeshRecord
{
  std::string              name;
  std::string              file;  // the file it came in (ImportOptions::file), for whoever reads what is held; or empty
  OwnerTag                 owner;
  std::vector<glm::vec3>   positions, normals;
  std::vector<glm::vec4>   tangents;  // generated when a submesh's material needs them
  Stream<glm::vec2>        uv0;  // a figure mesh's own UVs when they go as they are (no flip)
  std::vector<glm::vec2>   uv1;
  std::vector<glm::vec4>   colors;
  // where procedural layers land, per drawn vertex (fv::mat::proceduralMasks); empty: none on this mesh
  std::vector<uint32_t>    masks;
  std::vector<glm::uvec4>  joints;
  std::vector<glm::vec4>   weights;
  // DAZ's skinning (daz-viewer docs/gpu-figures-plan.md F3): influences five to eight (empty: none),
  // and the share of the skinning that is dual quaternion rather than linear blend, per vertex when
  // `dualQuatShares` has one each
  std::vector<glm::uvec4> joints1;
  std::vector<glm::vec4>  weights1;
  float                   dualQuat = 0;
  std::vector<float>      dualQuatShares;
  // DAZ's order (gpu-figures-plan.md F4): a refined mesh whose drawers skin its cage and refine the
  // posed cage, with the cage's influences (four, and five to eight; empty: drawn vertices are
  // skinned after refining) and dual quaternion shares (empty: `dualQuat` for every cage vertex)
  std::vector<glm::uvec4> cageJoints, cageJoints1;
  std::vector<glm::vec4>  cageWeights, cageWeights1;
  std::vector<float>      cageDualQuatShares;
  // A strand hair's drawn vertices, made on the GPU from its posed cage and read by nothing else, aren't
  // held: `positions`, `normals` and the drawn skin are empty, and this says how many there are.
  uint64_t thinVertices = 0;
  bool     thinNormals  = false;
  uint64_t vertexCount() const { return thinVertices ? thinVertices : positions.size(); }
  bool     hasNormals() const { return thinVertices ? thinNormals : !normals.empty(); }
  // Whether what draws it with a skin deforms it
  bool skins() const
  {
    if(thinVertices)
      return !cage.empty() && cageJoints.size() == cage.size() && cageWeights.size() == cage.size();
    return !positions.empty() && joints.size() == positions.size() && weights.size() == positions.size();
  }
  // u32 always; a non-indexed primitive gets 0..n-1; a figure mesh's own when it hides nothing
  Stream<uint32_t>         indices;
  std::vector<Submesh>     submeshes;
  std::vector<MorphTarget> targets;
  std::vector<float>       targetWeights;  // the mesh's default morph weights
  // a subdivided mesh's cage as its morphs have moved it, and the tables that make the drawn
  // positions and normals from it: the residency then refines it on the GPU instead of uploading
  // them (the positions and normals here are what that gives)
  std::vector<glm::vec3>              cage;
  std::shared_ptr<const RefineTables> refine;
  // where a mesh has moved on from its skin, in its posed space (soft flesh and what is worn over it,
  // physics-plan steps 8 and 9). A refined mesh's is per cage vertex, added after the cage's skin and
  // before the levels, for every drawer that poses it; one drawn as it is has one per drawn vertex,
  // added after the drawn vertices' skin. Empty: none.
  std::vector<glm::vec3> displacement;
  // a refined mesh's DAZ HD detail: its morphs' .dhdm edits mixed by weight, added level by level as the
  // cage is refined, in frames of the (posed) cage (figure/subdiv/hd_edits.hpp). Null: none.
  std::shared_ptr<const fv::subdiv::HdTables> hd;
  // bumped by a vertex edit, and by one that sets tangents (a drag's steps keep them)
  uint32_t contentRev = 0;
  uint32_t tangentRev = 0;

  // the positions' axis-aligned bounds (a refined mesh's: its cage's, holding the surface made from
  // it); empty (min > max) without vertices
  std::array<glm::vec3, 2> bounds() const;

  // Submesh `s` is drawn by a prim of its own: not merged into another (Submesh::mergedInto)
  bool drawsItself(uint32_t s) const
  {
    return submeshes[s].mergedInto == Submesh::kNotMerged || submeshes[s].mergedInto == s;
  }
  // The run submesh `s`'s prim draws and traces: its own, extended over the runs merged into it
  Submesh drawnRun(uint32_t s) const;
  // The submesh triangle `primitive` of submesh `s`'s prim belongs to: `s` unless runs merged into it
  uint32_t submeshAt(uint32_t s, uint32_t primitive) const;
};

struct SamplerDesc
{
  int  magFilter = -1, minFilter = -1;  // glTF enums; -1: unset
  int  wrapS = TINYGLTF_TEXTURE_WRAP_REPEAT, wrapT = TINYGLTF_TEXTURE_WRAP_REPEAT;
  bool operator==(const SamplerDesc&) const = default;
};

// An image, shared by everything that samples it.
struct TextureRecord
{
  std::string                name;
  std::string                file;  // the model's file it came with (ImportOptions::file), as MeshRecord::file
  // a path, absolute once the import found it (ImportOptions::imageSearchPaths); empty when the
  // bytes are held
  std::string                uri;
  std::vector<unsigned char> bytes;     // the encoded image when it came inside the file (a GLB, a data URI)
  std::string                mimeType;
  int                        width = -1, height = -1;  // when known (export reads them here)
  // decoded pixels, when the loader decoded the image itself (`component` channels of `bits`)
  std::vector<unsigned char> pixels;
  int                        component = 0, bits = 8;
  // the extension that names it as a source (KHR_texture_basisu, EXT_texture_webp), "" for core
  std::string sourceExtension;
  // Shown only until its cook lands, which takes its place (a cold texture cache's source): decoded at
  // half its size where its format allows (a JPEG), at what its cook will cost, and another image than
  // the same file at its whole size
  bool standIn = false;
};

// What a material's texture indices name: entry i of its table is the glTF texture i of the file it
// came from, so the material keeps its source indices and is never rebased.
struct TextureRef
{
  TextureId   texture;
  SamplerDesc sampler;
};
using TextureTable = std::vector<TextureRef>;

struct MaterialRecord
{
  OwnerTag owner;
  // a material whose texture indices index `textures`
  fv::mat::Material                   payload;
  std::shared_ptr<const TextureTable> textures;
  uint32_t                            rev = 0;  // bumped by setMaterial
  // what the eye goes to first (a figure's face): short of GPU memory, its images stay a level above the others
  bool favoured = false;
  // marked Keep full: short of GPU memory its images come down only when nothing else can
  bool keepFull = false;
  // It is seen to glow and lights nothing: the glass of a lamp whose light is one of the scene's lights. (As one of the emitters, a
  // lamp in a hand has their table made again in every frame.)
  bool lightsNothing = false;
  // water lying on it (rain's beads and tracks, figure/physics/rain/rain.hpp), in the UVs of the meshes
  // drawn with it; null: dry. Not part of the payload: a pose moves it, which no material edit should cost
  std::shared_ptr<const fv::mat::WaterLayer> water;
};

struct SkinRecord
{
  std::string            name;
  std::vector<EntityId>  joints;
  std::vector<glm::mat4> inverseBind;  // one per joint
  EntityId               skeleton;
};

// An EXT_lights_ies photometric profile: its file as it came (an export writes it back) and its
// samples, kIesProfileSampleCount relative intensities from the nadir (all 1 when unreadable)
struct IesProfileRecord
{
  std::string          name;
  std::vector<uint8_t> bytes;
  std::vector<float>   samples;
  bool                 operator==(const IesProfileRecord&) const = default;
};

// EXT_lights_ies on a light's node. It stands alone: the light is a point light of this colour and
// multiplier that the profile reshapes, and a KHR light on the same node is not drawn.
struct IesLight
{
  uint32_t  profile                           = 0;  // into RetainedScene::iesProfiles()
  float     multiplier                        = 1.f;
  glm::vec3 color                             = glm::vec3(1.f);
  bool      operator==(const IesLight&) const = default;
};

struct LightRecord
{
  OwnerTag                owner;
  tinygltf::Light         payload;  // its real intensity even while hidden
  bool                    shown  = true;
  bool                    skySun = false;
  std::optional<IesLight> ies;  // in place of the payload's light
  // Light and shadow linking (setLightLinkBits). `litBit`: its bit among LightLink::unlit, 0 for a
  // light that lights everything. `shadowBit`: its bit among LightLink::unshadowed, one of
  // INSTANCE_MASK_SHADOW_*, 0 for a light every instance shadows.
  uint32_t litBit    = 0;
  uint8_t  shadowBit = 0;
  // Its light group among the lamps' (setLightGroup): 0 to 2, shaderio LIGHT_GROUP_LAMPS and the two
  // after it. The light tab's mix scales each group's light (shaders/light_mix.h.slang).
  uint8_t group = 0;
};

// Light and shadow linking, an entity's side: the linked lights that leave it dark
// (LightRecord::litBit of each) and those it casts no shadow from (LightRecord::shadowBit of each).
struct LightLink
{
  uint32_t unlit      = 0;
  uint8_t  unshadowed = 0;
  // it shadows no light at all, every shadow ray passing through it (Entity::shadowless): set where
  // the links are derived, from the entity and its parents, whatever link it takes
  bool shadowless = false;
  bool operator==(const LightLink&) const = default;
};

struct CameraRecord
{
  OwnerTag         owner;
  tinygltf::Camera payload;
};

// What a clip's channel drives on its entity: glTF's animation target paths, without
// KHR_animation_pointer's, which is not supported (decision D23).
enum class ClipPath
{
  eTranslation,
  eRotation,
  eScale,
  eWeights,
};

enum class ClipInterpolation
{
  eLinear,
  eStep,
  eCubicSpline,
};

// Keys: their times and values. The values are flat floats, 3 per translation or scale, 4 per
// rotation (x, y, z, w), one per morph target for weights; a cubic spline key holds its
// in-tangent, its value and its out-tangent, in that order.
struct ClipSampler
{
  ClipInterpolation  interpolation = ClipInterpolation::eLinear;
  std::vector<float> inputs;
  std::vector<float> outputs;
  bool               operator==(const ClipSampler&) const = default;
};

struct ClipChannel
{
  EntityId target;  // one that is gone is skipped, never dereferenced
  ClipPath path    = ClipPath::eTranslation;
  uint32_t sampler = 0;
  bool     operator==(const ClipChannel&) const = default;
};

// An animation (a glTF one's node channels): what a ClipPlayer plays. Its keys do not change once
// it is added.
struct ClipRecord
{
  std::string              name;
  OwnerTag                 owner;  // the prop, and the animation's index in its file
  std::vector<ClipSampler> samplers;
  std::vector<ClipChannel> channels;

  // its samplers' first and last key times; empty (start > end) without keys
  std::array<float, 2> range() const;
};

//--------------------------------------------------------------------------------------------------
// Entities

// A mesh's vertex set drawn by an instance, and the material of each of its submeshes.
struct MeshPart
{
  MeshId                  mesh;
  std::vector<MaterialId> materials;  // per submesh (Submesh::material indexes it)
};

struct MeshInstance
{
  std::vector<MeshPart>  parts;
  SkinId                 skin;
  std::vector<float>     morphWeights;  // empty: the meshes' defaults
  std::vector<glm::mat4> copies;        // EXT_mesh_gpu_instancing local matrices; empty: drawn once
  // Which of the copies are not drawn (setCopiesShown), one a copy; empty: every one is. A copy not
  // drawn keeps its place among them: it is there, as a hidden entity is.
  std::vector<uint8_t> hidden;
};

struct Entity
{
  std::string                 name;
  OwnerTag                    owner;
  EntityId                    parent;
  std::vector<EntityId>       children;
  Transform                   local;
  bool                        visible = true;  // its own; shown() cascades the parents'
  // It and what is under it are not there for now: this store keeps them, and the GPU holds nothing of theirs that nothing
  // else draws (setAway). A part of a level that nobody is near. Cascades as `visible` does, and nothing away is shown
  bool away = false;
  // The camera looks through it and what is under it (offCamera() cascades the parents'): gone from
  // the camera's own rays and the picks, there for every other ray, so it still shades, bounces light
  // and shows in mirrors (shaderio.h INSTANCE_MASK_CAMERA). A wall between the camera and a room.
  bool offCamera = false;
  // It and what is under it shadow no light: shadow rays pass through, while the camera and every
  // bounce still meet it (shaderio.h INSTANCE_MASK_SHADOWLESS). A planet's grass, whose shadow rays
  // crossing its own blades cost more than their shade shows. Cascades as offCamera does (LightLink::shadowless)
  bool shadowless = false;
  // Its light link and that of what is under it, down to the next entity with one of its own
  // (lightLink() gives the nearest); none up to the root: the scene's (setDefaultLightLink).
  std::optional<LightLink>    link;
  std::optional<MeshInstance> mesh;
  LightId                     light;
  CameraId                    camera;
};

// What the scene draws, one per (entity, mesh part, submesh, instancing copy), in the order the
// entity's runs and copies come: the residency layer's instances. A submesh with no indices draws
// nothing (a surface group a geograft hides whole) until it has some.
struct DrawItem
{
  EntityId   entity;
  MeshId     mesh;
  uint32_t   submesh = 0;
  MaterialId material;
  uint32_t   copy  = 0;
  glm::mat4  world = glm::mat4(1.f);
  bool       shown = true;       // its entity's (cascaded), and the copy's own (MeshInstance::hidden)
  bool       offCamera = false;  // the camera looks through it (Entity::offCamera, cascaded)
  LightLink  link;               // the linked lights that leave it dark or unshadowed (Entity::link, the nearest)
};

struct LightItem
{
  EntityId  entity;
  LightId   light;
  glm::mat4 world = glm::mat4(1.f);
  bool      shown = true;
};

// What changed since the last takeChanges(): what the residency layer has to bring to the GPU.
// Which of an entity's instancing copies moved, or were shown or hidden
struct CopyChanges
{
  bool                  all = false;  // every one may have (setCopies)
  std::vector<uint32_t> which;        // these (moveCopies, setCopiesShown), in no order, some perhaps twice
};

// A box carried by a matrix, grown into `b`: its eight corners. (Its centre moved and its half extents
// by the matrix's magnitudes is fewer products, but rounds otherwise: a camera fit to the scene's
// bounds moved by that, and with it every ray of a still.)
inline void growByBox(std::array<glm::vec3, 2>& b, const glm::vec3& lo, const glm::vec3& hi, const glm::mat4& m)
{
  for(int c = 0; c < 8; c++)
  {
    const glm::vec3 w = glm::vec3(m * glm::vec4(c & 1 ? hi.x : lo.x, c & 2 ? hi.y : lo.y, c & 4 ? hi.z : lo.z, 1.f));
    b[0]              = glm::min(b[0], w);
    b[1]              = glm::max(b[1], w);
  }
}

struct SceneChanges
{
  bool                 structure = false;  // entities, instances, lights or cameras came or went
  // The entities whose mesh instance was set, replaced or dropped, those that have gone with one
  // among them (so that what they drew can be let go of): what `structure` can mean for what is drawn
  std::set<EntityId>   instances;
  std::set<EntityId>   transforms;         // their world matrices moved (descendants included)
  std::set<EntityId>   visibility;         // their shown or off-camera state may have changed (descendants included)
  // Of those, the ones only some copies of which did: an entity here and moved or shown no other way
  // is as it was but for these copies
  std::map<EntityId, CopyChanges> copies;
  std::set<EntityId>   morphWeights;       // their mesh instance's morph weights changed
  std::set<MeshId>     meshes;             // vertices edited
  std::set<MeshId>     displacements;      // a refined mesh's displacement set, moved or dropped
  std::set<MeshId>     hd;                 // a refined mesh's HD detail set, moved or dropped
  std::set<MaterialId> materials;          // payload edited
  std::set<LightId>    lights;             // payload, shown or sun edited
  std::set<SkinId>     skins;              // joints or inverse binds edited
  bool                 features    = false;  // features() is not what the last takeChanges() saw
  bool                 iesProfiles = false;  // a profile was added
  bool                 water       = false;  // a material's water was set (MaterialRecord::water)
  // dynamic hair set, stepped or dropped (setHairSim), by the entity drawing the mesh
  std::set<std::pair<EntityId, MeshId>> hairs;
  bool                 empty() const;
};

class RetainedScene
{
public:
  RetainedScene();

  // ---- records (each add hands the caller one reference)
  MeshId     addMesh(MeshRecord mesh);
  MaterialId addMaterial(MaterialRecord material);
  TextureId  addTexture(TextureRecord texture);
  SkinId     addSkin(SkinRecord skin);
  LightId    addLight(LightRecord light);
  CameraId   addCamera(CameraRecord camera);
  ClipId     addClip(ClipRecord clip);

  void retain(MeshId id);
  void retain(MaterialId id);
  void retain(TextureId id);
  void retain(SkinId id);
  void retain(LightId id);
  void retain(CameraId id);
  void retain(ClipId id);
  void release(MeshId id);
  void release(MaterialId id);
  void release(TextureId id);
  void release(SkinId id);
  void release(LightId id);
  void release(CameraId id);
  void release(ClipId id);

  const MeshRecord*     mesh(MeshId id) const { return m_meshes.get(id) ? &m_meshes.get(id)->value : nullptr; }
  const MaterialRecord* material(MaterialId id) const { return m_materials.get(id) ? &m_materials.get(id)->value : nullptr; }
  const TextureRecord*  texture(TextureId id) const { return m_textures.get(id) ? &m_textures.get(id)->value : nullptr; }
  const SkinRecord*     skin(SkinId id) const { return m_skins.get(id) ? &m_skins.get(id)->value : nullptr; }
  const LightRecord*    light(LightId id) const { return m_lights.get(id) ? &m_lights.get(id)->value : nullptr; }
  const CameraRecord*   camera(CameraId id) const { return m_cameras.get(id) ? &m_cameras.get(id)->value : nullptr; }
  const ClipRecord*     clip(ClipId id) const { return m_clips.get(id) ? &m_clips.get(id)->value : nullptr; }
  uint32_t              refs(MeshId id) const { return m_meshes.get(id) ? m_meshes.get(id)->refs : 0; }
  uint32_t              refs(MaterialId id) const { return m_materials.get(id) ? m_materials.get(id)->refs : 0; }
  uint32_t              refs(TextureId id) const { return m_textures.get(id) ? m_textures.get(id)->refs : 0; }
  uint32_t              refs(SkinId id) const { return m_skins.get(id) ? m_skins.get(id)->refs : 0; }
  uint32_t              refs(LightId id) const { return m_lights.get(id) ? m_lights.get(id)->refs : 0; }
  uint32_t              refs(CameraId id) const { return m_cameras.get(id) ? m_cameras.get(id)->refs : 0; }
  uint32_t              refs(ClipId id) const { return m_clips.get(id) ? m_clips.get(id)->refs : 0; }
  size_t                meshCount() const { return m_meshes.size(); }
  size_t                materialCount() const { return m_materials.size(); }
  size_t                textureCount() const { return m_textures.size(); }
  size_t                skinCount() const { return m_skins.size(); }
  size_t                lightCount() const { return m_lights.size(); }
  size_t                cameraCount() const { return m_cameras.size(); }
  size_t                clipCount() const { return m_clips.size(); }
  std::vector<ClipId>   clips() const;  // in slot order
  std::vector<MeshId>    meshes() const;    // ... and so are these
  std::vector<TextureId> textures() const;

  // edits
  // (`normals`, `tangents` and `cage` empty: kept)
  void setMeshVertices(MeshId                 id,
                       std::vector<glm::vec3> positions,
                       std::vector<glm::vec3> normals,
                       std::vector<glm::vec4> tangents = {},
                       std::vector<glm::vec3> cage     = {});
  // A refined mesh's cage alone, moved (a dial's step): the residency refines it again; `positions`
  // and `normals` stay what they were until a setMeshVertices brings them up to it
  void setMeshCage(MeshId id, std::vector<glm::vec3> cage);
  // The same from xyz floats, copied into the cage the store has, so a dial's step (every frame, a
  // hair's millions of floats) makes and frees no buffer. Nothing changes, and false, when it is the
  // same cage or not one of its size.
  bool setMeshCage(MeshId id, std::span<const float> xyz);
  // A mesh's displacement (MeshRecord::displacement) from xyz floats per cage vertex of a refined mesh,
  // per drawn vertex of one drawn as it is; empty or all zero drops it. Nothing changes, and false,
  // when it is what the mesh has or not of that size.
  bool setMeshDisplacement(MeshId id, std::span<const float> xyz);
  // A refined mesh's HD detail (MeshRecord::hd); null drops it. Nothing changes, and false, when it is
  // what the mesh has, or the mesh isn't refined or has other levels than the tables.
  bool setMeshHd(MeshId id, std::shared_ptr<const fv::subdiv::HdTables> hd);
  // joints, inverse binds and skeleton replaced (a rebind)
  void setSkin(SkinId id, SkinRecord skin);
  void setMaterial(MaterialId id, fv::mat::Material payload);
  // the payload with the table its texture indices now index (its textures referenced, the old ones released)
  void setMaterial(MaterialId id, fv::mat::Material payload, std::shared_ptr<const TextureTable> textures);
  // the water lying on it (MaterialRecord::water); null dries it. Nothing changes when it is the same
  void setMaterialWater(MaterialId id, std::shared_ptr<const fv::mat::WaterLayer> water);
  void setLight(LightId id, const tinygltf::Light& payload);
  void setLightIes(LightId id, std::optional<IesLight> ies);
  void setLightShown(LightId id, bool shown);
  // Light and shadow linking: the light's bits among the entities' LightLink (LightRecord::litBit, shadowBit)
  void setLightLinkBits(LightId id, uint32_t litBit, uint8_t shadowBit);
  // Its light group among the lamps' (LightRecord::group), 0 to 2
  void setLightGroup(LightId id, uint8_t group);
  void setSkySun(LightId id, bool skySun);

  // ---- IES profiles: append-only (a scene replace starts a new store); returns the profile's index,
  // the one already there when the same profile comes again (a lamp model removed and added back)
  uint32_t                          addIesProfile(IesProfileRecord profile);
  std::span<const IesProfileRecord> iesProfiles() const { return m_iesProfiles; }

  // ---- entities
  // A new entity under `parent` (none: a root), at `index` among its siblings (-1: last).
  EntityId createEntity(std::string name, OwnerTag owner, EntityId parent = {}, int index = -1);
  // The entity and everything under it go; what they referenced is released.
  void destroyEntity(EntityId id);
  // The same for each of `ids` (one gone already, or under another of them, is passed by): each list
  // of siblings they leave is gone through once, where one at a time goes through it once each. Many
  // children of one entity go this way (a planet's quads giving way under the backdrop's root).
  void destroyEntities(std::span<const EntityId> ids);
  // Moves an entity under another (none: a root) at `index` among its siblings (-1: last). Refused
  // (false) when `parent` is the entity or under it. `keepWorld`: its local transform changes so
  // it stays where it is.
  bool setParent(EntityId id, EntityId parent, int index = -1, bool keepWorld = false);
  void setLocal(EntityId id, const Transform& local);
  void setVisible(EntityId id, bool visible);
  // The entity and what is under it leave the GPU, or come back to it (Entity::away): what they draw goes with its meshes and
  // textures, as far as nothing else has them. It comes back a part a sync (Residency::setPace), drawn as soon as it is there
  void setAway(EntityId id, bool away);
  // The camera looks through the entity and what is under it (Entity::offCamera)
  void setOffCamera(EntityId id, bool offCamera);
  // The entity and what is under it shadow no light (Entity::shadowless)
  void setShadowless(EntityId id, bool shadowless);
  // The linked lights that leave the entity and what is under it dark or unshadowed (Entity::link);
  // none: its parent's. And the link of every entity with none up to its root.
  void setLightLink(EntityId id, std::optional<LightLink> link);
  void setDefaultLightLink(LightLink link);
  // Short of GPU memory, comes down last. Nothing to draw again: read when memory is next fitted.
  void setMaterialKeepFull(MaterialId id, bool on);
  // Draws `instance` (references its meshes, materials and skin); nullopt draws nothing.
  void setMeshInstance(EntityId id, std::optional<MeshInstance> instance);
  // Its instancing copies moved, as many as it has: their instances move as an entity's transform
  // moves them, and nothing is made again (a backdrop's plants in the wind, every frame). Another
  // count is another instance: setMeshInstance. The bounds are not counted as changed: what this
  // moves, it moves by little.
  void setCopies(EntityId id, std::vector<glm::mat4> copies);
  // Some of its copies moved: copy `which[k]` to `to[k]`, the rest as they are. The same change as
  // setCopies, for a few thousand of a variant's tens of thousands without handing over all of them
  // each frame. An index past its copies is passed over.
  void moveCopies(EntityId id, std::span<const uint32_t> which, std::span<const glm::mat4> to);
  // Some of its copies shown or hidden: copy `which[k]` is drawn or not, the rest as they are. A
  // hidden copy is there as a hidden entity is (it keeps its instance), so this is no more than a
  // change of what shows: a wood's trees coming into sight one by one as the camera nears.
  void setCopiesShown(EntityId id, std::span<const uint32_t> which, bool shown);
  void setMorphWeights(EntityId id, std::vector<float> weights);
  void setEntityLight(EntityId id, LightId light);    // references it
  void setEntityCamera(EntityId id, CameraId camera);  // references it

  const Entity* entity(EntityId id) const { return m_entities.get(id); }
  // Whether `id` is `ancestor` or under it. False for an id already gone, as a residency instance can
  // name between a compose and the next sync.
  bool isWithin(EntityId id, EntityId ancestor) const
  {
    for(const Entity* e = entity(id); e; id = e->parent, e = entity(id))
      if(id == ancestor)
        return true;
    return false;
  }
  size_t        entityCount() const { return m_entities.size(); }
  const std::vector<EntityId>& roots() const { return m_roots; }

  // world matrix and cascaded visibility, brought up to date first
  glm::mat4 world(EntityId id);
  bool      shown(EntityId id);
  bool      away(EntityId id);  // its own or a parent's
  bool      offCamera(EntityId id);  // its own or a parent's
  LightLink lightLink(EntityId id);  // its own, the nearest parent's, or the scene's
  // The joint matrices of the skin an entity's mesh instance draws with, from the world matrices:
  // inverse(world(id)) * world(joint) * the joint's inverse bind matrix, as
  // skinning takes them (identity for a joint that is gone).
  // Empty when the entity draws no skinned mesh.
  std::vector<glm::mat4> jointMatrices(EntityId id);
  // Where the skin's joints stand relative to the mesh, from the locals below the nearest entity above
  // them all. It says whether the skin has to run: moving what carries a figure leaves this the same to
  // the bit, where jointMatrices differs by rounding at every step. Empty as jointMatrices is.
  std::vector<glm::mat4> jointPose(EntityId id);

  // ---- dynamic hair (scene_hair.hpp): an entity's drawing of a strand mesh stepped on the GPU; none
  // drops it, and the mesh is drawn as skinned again
  void           setHairSim(EntityId entity, MeshId mesh, std::optional<HairSim> sim);
  const HairSim* hairSim(EntityId entity, MeshId mesh) const;
  const std::map<std::pair<EntityId, MeshId>, HairSim>& hairSims() const { return m_hairSims; }

  // ---- views, in document order: depth first from the roots, an entity before its children
  std::vector<EntityId>  entitiesInOrder() const;
  std::vector<DrawItem>  drawItems();
  // Where what an entity draws stands, and whether it shows: the entity's own, and each of its
  // copies'. As drawItems() has them, for one entity and without making the list.
  struct Placement
  {
    glm::mat4                     world{1.f};
    bool                          shown     = false;
    bool                          offCamera = false;
    LightLink                     link;
    const std::vector<glm::mat4>* copies    = nullptr;  // none: drawn once
    const std::vector<uint8_t>*   hidden    = nullptr;  // none: every copy shows
    bool                          translate = false;    // the entity only stands somewhere: a copy is offset by it
    uint32_t                      count() const { return copies ? uint32_t(copies->size()) : 1U; }
    glm::mat4 worldOf(uint32_t c) const { return copies ? copyWorld(world, translate, (*copies)[c]) : world; }
    bool      shownOf(uint32_t c) const { return shown && !(hidden && c < hidden->size() && (*hidden)[c]); }
  };
  // None for an entity that is gone, away or has no mesh instance
  std::optional<Placement> placementOf(EntityId id);
  // What an entity draws: its runs in their order, each as drawItems() has its first copy, and where
  // they stand. No runs for one that draws nothing.
  struct EntityDraws
  {
    std::vector<DrawItem> runs;
    Placement             at;
  };
  EntityDraws drawsOf(EntityId id);
  // Where a copy stands under an entity whose world is `world`: their product, or, for an entity
  // that only stands somewhere (`translate`: a backdrop's root at the floor's height), the copy offset
  // (a product of matrices for each of a forest's 190,000 copies was most of the draw list's time)
  static bool onlyTranslates(const glm::mat4& w)
  {
    return w[0] == glm::vec4(1, 0, 0, 0) && w[1] == glm::vec4(0, 1, 0, 0) && w[2] == glm::vec4(0, 0, 1, 0) && w[3].w == 1.0F;
  }
  static glm::mat4 copyWorld(const glm::mat4& w, bool translate, const glm::mat4& copy)
  {
    if(!translate)
      return w * copy;
    glm::mat4       out = copy;
    const glm::vec3 t(w[3]);
    for(int k = 0; k < 4; k++)
      if(copy[k].w != 0.0F)
        out[k] += glm::vec4(t * copy[k].w, 0.0F);
    return out;
  }
  std::vector<LightItem> lightItems();
  // the drawn positions' world-space bounds; empty (min > max) when nothing is drawn
  // (of everything shown; with `except`, but for that entity and what is under it)
  std::array<glm::vec3, 2> bounds(EntityId except = {}) { return shownBounds({}, except); }
  // the same of `root` and what is under it (none: every root), but for `except` and what is under
  // that: walked from `root` alone, each copy placed as drawn and each mesh's box taken once a call,
  // where a list of every draw item and a mesh's vertices once an item was most of a frame's fit
  std::array<glm::vec3, 2> shownBounds(EntityId root, EntityId except = {});

  // ---- shader features
  // The KHR_materials_* and KHR_texture_transform features the scene's materials use: what
  // nvvkgltf::detectSceneFeatures finds in exportGltf(*this). The export writes the materials
  // entities draw with, so a material counts while a submesh of a mesh instance names it (by the
  // submesh's material slot), hidden or not, and empty or not (a group a geograft hides whole
  // can fill again); a material only a feed or an importer holds counts for nothing. Kept as a
  // use count per feature, moved as instances come and go (setMeshInstance, destroyEntity), as
  // payloads change (setMaterial) and at a material's last release, never by a rescan; a payload's
  // own bits (nvvkgltf::detectMaterialFeatures) are worked out once per revision. A material's water
  // counts too (setMaterialWater), though no export carries it. eDlssGuide is the renderer's (the
  // denoiser's) and never set here.
  nvvkgltf::SceneFeatureSet features() const;

  // ---- change tracking
  SceneChanges takeChanges();
  uint64_t     structureRevision() const { return m_structureRevision; }
  uint64_t     boundsRevision() const { return m_boundsRevision; }

private:
  size_t m_drawItemsWere = 0;  // how many drawItems() gave the last time, which the next reserves
  template <class T>
  struct Counted
  {
    T        value;
    uint32_t refs = 1;
  };
  struct CountedMaterial
  {
    MaterialRecord            value;
    uint32_t                  refs = 1;
    uint32_t                  uses = 0;  // submeshes drawing with it (features())
    nvvkgltf::SceneFeatureSet features;  // its payload's, per revision
  };

  void assertOwner() const;
  void updateWorld();
  void markTransformDirty(EntityId id);
  void markVisibilityDirty(EntityId id);
  void markDrawsDirty(EntityId id);
  void unlink(EntityId id);
  // destroyEntity's work on an entity already off its siblings' list
  void destroyUnlinked(EntityId id);
  void link(EntityId id, EntityId parent, int index);
  bool isUnder(EntityId id, EntityId ancestor) const;
  void retainInstance(const MeshInstance& instance);
  void releaseInstance(const MeshInstance& instance);
  void releaseMaterialTextures(const MaterialRecord& material);
  // `delta` uses of each material the instance's submeshes draw with
  void countUses(const MeshInstance& instance, int delta);
  void countFeatures(const nvvkgltf::SceneFeatureSet& features, int64_t delta);
  // the nearest entity above `id` and every one of `joints` (none: they share no root)
  EntityId skinAnchor(EntityId id, const std::vector<EntityId>& joints);
  // the entity's matrix relative to `anchor`, kept for the rest of this m_skinWalk
  const glm::mat4& fromAnchor(EntityId id, EntityId anchor);

  std::thread::id m_owner;

  SlotMap<Counted<MeshRecord>, MeshTag>         m_meshes;
  SlotMap<CountedMaterial, MaterialTag>         m_materials;
  SlotMap<Counted<TextureRecord>, TextureTag>   m_textures;
  SlotMap<Counted<SkinRecord>, SkinTag>         m_skins;
  SlotMap<Counted<LightRecord>, LightTag>       m_lights;
  SlotMap<Counted<CameraRecord>, CameraTag>     m_cameras;
  SlotMap<Counted<ClipRecord>, ClipTag>         m_clips;
  std::vector<IesProfileRecord>                 m_iesProfiles;

  SlotMap<Entity, EntityTag> m_entities;
  std::vector<EntityId>      m_roots;
  // the entities with a light, in document order (lightItems), and whether that is to be found again
  std::vector<EntityId>      m_lit;
  bool                       m_litStale = true;
  LightLink                  m_defaultLink;  // of every entity with no link up to its root (setDefaultLightLink)
  // per entity slot: world matrix, cascaded visibility, and whether they are stale
  struct Derived
  {
    glm::mat4 world = glm::mat4(1.f);
    bool      shown = true;
    bool      away  = false;
    bool      offCamera = false;
    LightLink link;
    bool      dirty = true;
    // for jointMatrices: this entity's matrix from the anchor, and the walk that last reached it
    glm::mat4 anchored  = glm::mat4(1.f);
    uint64_t  anchorWalk = 0, seenWalk = 0;
    // the change window (m_changeWindow) whose transforms and visibility sets took it and its subtree
    uint64_t transformsMarked = 0, visibilityMarked = 0;
  };
  std::vector<Derived> m_derived;
  void                 markDirty(EntityId id, std::set<EntityId>& into, uint64_t Derived::*marked);
  uint64_t             m_skinWalk = 0;
  // marked dirty since updateWorld (some perhaps under others, or gone): where its walks start
  std::vector<EntityId> m_dirtyTops;
  uint64_t              m_changeWindow = 1;  // one more at each takeChanges

  // per SceneFeatureSet feature: submesh uses of materials needing it
  std::array<uint32_t, nvvkgltf::SceneFeatureSet::kFeatureCount> m_featureUses{};
  nvvkgltf::SceneFeatureSet m_featuresTaken;  // features() at the last takeChanges()

  SceneChanges m_changes;
  std::map<std::pair<EntityId, MeshId>, HairSim> m_hairSims;
  uint64_t     m_structureRevision = 0;
  uint64_t     m_boundsRevision    = 0;
};

}  // namespace rs
