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

#include "scene_residency.hpp"

#include "memory_plan.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstring>
#include <fmt/format.h>
#include <filesystem>
#include <iterator>
#include <limits>
#include <span>
#include <string_view>
#include <unordered_set>

#include <glm/gtc/packing.hpp>

#include <figure/io/timing.hpp>
#include <nvutils/file_operations.hpp>
#include <nvutils/id_pool.hpp>
#include <nvutils/logger.hpp>

#include "ies_profile.hpp"
#include "scene_gpu_tables.hpp"
#include "scene_skin.hpp"
#include "scene_water.hpp"
#include "shaders/gltf_scene_io.h.slang"
#include "shaders/unit_vector_pack.h.slang"

namespace rs {

namespace {

// Slot pools: a TLAS row's custom index is 24 bits, so neither instance nor prim slots go past it
constexpr uint32_t kSlotPoolSize     = 1u << 24;
constexpr uint32_t kMaterialPoolSize = 1u << 16;
// the descriptor arrays' slots; 0 is the default image and the default sampler
constexpr uint32_t kTexturePoolSize = 1u << 16;
constexpr uint32_t kSamplerPoolSize = 1u << 12;

std::tuple<int, int, int, int> keyOf(const GpuSamplerDesc& s)
{
  return {s.magFilter, s.minFilter, s.wrapS, s.wrapT};
}

GpuSamplerDesc samplerOf(const SamplerDesc& s)
{
  return {.magFilter = s.magFilter, .minFilter = s.minFilter, .wrapS = s.wrapS, .wrapT = s.wrapT};
}

// A pool whose first slot is taken (the default image or sampler)
std::shared_ptr<nvutils::IDPool> poolFromOne(uint32_t size)
{
  auto     pool = std::make_shared<nvutils::IDPool>(size);
  uint32_t zero = 0;
  pool->createID(zero);
  return pool;
}

template <class T>
std::span<const std::byte> bytesOf(std::span<const T> v)
{
  return std::as_bytes(v);
}

template <class T>
std::span<const std::byte> bytesOf(const std::vector<T>& v)
{
  return std::as_bytes(std::span(v));
}

template <class T>
std::span<const std::byte> bytesOf(const Stream<T>& v)
{
  return std::as_bytes(std::span<const T>(v));
}

template <class T>
std::span<const std::byte> bytesOf(const T& value)
{
  return std::as_bytes(std::span(&value, 1));
}

uint32_t capacityFor(uint32_t count, uint32_t minimum)
{
  return std::max(minimum, std::bit_ceil(std::max(count, 1u)));
}

// [first, count) runs of consecutive slots, ascending; with `bridged`, a run takes in a gap of up to
// that many to the next slot, for a table whose rows are written again as they are. An upload a run
// was most of a table's time when the eye flying fast moved scattered copies (some 16,000 a frame
// of two or three rows, over the render nodes, their motion and the TLAS).
template <class Slots>
std::vector<std::pair<uint32_t, uint32_t>> runsOf(const Slots& slots, uint32_t bridged = 0)
{
  std::vector<std::pair<uint32_t, uint32_t>> runs;
  for(uint32_t s : slots)
    if(const uint32_t end = runs.empty() ? 0 : runs.back().first + runs.back().second; !runs.empty() && s >= end && s - end <= bridged)
      runs.back().second = s - runs.back().first + 1;
    else
      runs.push_back({s, 1});
  return runs;
}

// The gaps runsOf bridges: rows of the render nodes (an inverse each, written again) and of their
// motion (a copy)
constexpr uint32_t kNodesBridged  = 4;
constexpr uint32_t kMotionBridged = 16;

void sortUnique(std::vector<uint32_t>& slots)
{
  std::sort(slots.begin(), slots.end());
  slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
}

TlasRow tlasRowOf(const glm::mat4& world)
{
  TlasRow row;
  for(int r = 0; r < 3; r++)
    for(int c = 0; c < 4; c++)
      row.transform[r][c] = world[c][r];
  return row;
}

}  // namespace

Residency::Residency(GpuBackend& gpu, ResidencyOptions options)
    : m_gpu(gpu)
    , m_options(options)
    , m_texturePool(poolFromOne(kTexturePoolSize))
    , m_samplerPool(poolFromOne(kSamplerPoolSize))
{
  clear();
#pragma warning(suppress : 4996)  // getenv: a diagnostic, read once
  if(const char* probe = std::getenv("FV_HAIR_PROBE"); probe && *probe)
    m_hairProbeCage = uint64_t(std::strtoull(probe, nullptr, 10));
}

Residency::~Residency()
{
  clear();
  trimGrace(0);
}

std::optional<TextureKey> textureKeyOf(const TextureRecord& record, bool srgb)
{
  const auto hashOf = [](const std::vector<unsigned char>& v) {
    return uint64_t(std::hash<std::string_view>{}(std::string_view(reinterpret_cast<const char*>(v.data()), v.size())));
  };
  TextureKey key{.srgb = srgb, .standIn = record.standIn};
  if(!record.bytes.empty())
  {
    key.size = record.bytes.size();
    key.hash = hashOf(record.bytes);
  }
  else if(!record.pixels.empty())
  {
    // the same pixels at another shape are another image
    key.path = std::to_string(record.width) + "x" + std::to_string(record.height) + "x"
               + std::to_string(record.component) + "x" + std::to_string(record.bits);
    key.size = record.pixels.size();
    key.hash = hashOf(record.pixels);
  }
  else if(!record.uri.empty())
  {
    std::error_code                        ec;
    const std::filesystem::path            path = std::filesystem::absolute(nvutils::pathFromUtf8(record.uri), ec);
    const std::filesystem::directory_entry entry(path, ec);
    if(ec || !entry.is_regular_file(ec))
      return std::nullopt;
    key.path  = nvutils::utf8FromPath(path);
    key.size  = entry.file_size(ec);
    key.mtime = int64_t(entry.last_write_time(ec).time_since_epoch().count());
    if(ec)
      return std::nullopt;
  }
  else
    return std::nullopt;
  return key;
}

// Every buffer a mesh holds outside its Refine, and every one its Refine holds: what retiring a mesh,
// a scene's clear() and liveBuffers walk, so they can't list different ones
static std::array<BufferHandle, 22> meshBuffers(const Residency::MeshGpu& m)
{
  return {m.positions,   m.normals,     m.tangents,       m.uv0,          m.uv1,          m.colors,
          m.masks,       m.joints,      m.cageJoints,     m.cageWeights,  m.cageJoints1,  m.cageWeights1,
          m.cageShares,  m.joints1,     m.weights1,       m.dualQuatShares, m.weights,    m.positionDeltas,
          m.normalDeltas, m.tangentDeltas, m.prevPositions, m.displacement};
}

template <class Fn>
static void forEachRefineBuffer(const Residency::MeshGpu::Refine& r, Fn&& fn)
{
  for(BufferHandle b : {r.cage, r.drawnFrom, r.triangles, r.normalStart, r.normalTriangles, r.offsets, r.tangentTriangles,
                        r.tangentStart, r.tangentCorners, r.displacement, r.hdTopology, r.hdOffsets})
    fn(b);
  for(const Residency::MeshGpu::Refine::Level& l : r.levels)
    for(BufferHandle b : {l.start, l.columns, l.weights})
      fn(b);
}

void Residency::clear()
{
  for(auto& [id, mesh] : m_meshes)
  {
    for(BufferHandle b : meshBuffers(mesh))
      retireBuffer(b);
    retireRefine(mesh);
  }
  for(auto& [key, d] : m_drawers)
  {
    for(BufferHandle b : {d.positions, d.normals, d.tangents, d.morphedPositions, d.morphedNormals, d.morphedTangents, d.prevPositions})
      retireBuffer(b);
  }
  m_drawers.clear();
  for(BufferHandle b : {m_jointPack, m_normalPack, m_weightPack, m_dualQuatPack, m_prevPositionTable, m_prevWorldTable, m_chainScratch, m_unitAxes})
    retireBuffer(b);
  m_jointPack = m_normalPack = m_weightPack = m_dualQuatPack = m_prevPositionTable = m_prevWorldTable = m_chainScratch = m_unitAxes = {};
  m_unitAxesCount = 0;
  m_packsDirty = false;
  m_drawersWritten.clear();
  m_prevResting.clear();
  m_meshPrevSince.clear();
  // what was parked, failed or arriving, and noticed, names the old scene's meshes, whose ids the next
  // scene's take again
  m_letGoHidden.clear();
  m_parked.clear();
  m_parkedDrawn.clear();
  m_failedMeshes.clear();
  m_noticedParked.clear();
  m_arriving.clear();
  m_waiting.clear();
  m_leaving.clear();
  m_parkedChanged  = false;
  m_noticedLowered = m_noticedRefused = false;
  m_bringBack.clear();
  m_detail       = {};
  m_detailAsks.clear();
  m_detailComing = 0;
  m_heldForSettleSince.reset();
  m_hits.clear();
  m_hitsTotal = 0;
  m_hitsToFollow = false;
  m_settleBuilds.clear();
  m_wakeAsked.clear();
  m_wokeThisSync.clear();
  m_drawersWrittenLast.clear();
  m_compacting.clear();
  m_refineAcquired.clear();
  m_meshesWritten.clear();
  m_prevWorlds.clear();
  m_dirtyPrevPrims.clear();
  m_dirtyPrevNodes.clear();
  m_movedLast.clear();
  // the TLAS before the BLASes it points at
  retireAccel(m_tlas);
  m_tlasRefs->rows.clear();
  m_tlasRefs->pointed.clear();
  m_tlasRefs->dropped.clear();
  retireHeld();
  for(const std::optional<Prim>& p : m_prims)
    if(p)
    {
      retireBuffer(p->indices);
      retireBuffer(p->micromapIndices);
      retireAccel(p->blas);
    }
  for(const auto& [key, mm] : m_micromaps)  // after the BLASes that link them
    retireAccel(mm.accel);
  m_micromaps.clear();
  m_micromapPrims = 0;
  // descriptor slots are the scene descriptor set's, which a frame in flight still reads: each goes
  // back to its pool only at its retire, so the next scene is handed other slots meanwhile
  for(const auto& [key, use] : m_textureSlots)
    m_gpu.retire([&gpu = m_gpu, pool = m_texturePool, slot = use.slot] {
      gpu.writeTextureDescriptor(slot, {});
      pool->destroyID(slot);
    });
  for(const auto& [key, use] : m_samplerSlots)
    m_gpu.retire([pool = m_samplerPool, slot = use.slot] { pool->destroyID(slot); });
  for(const auto& [id, image] : m_images)
    releaseImage(image);
  // a texture's own image goes with the scene; one decoding for a key may still serve the next (m_decoded)
  for(auto it = m_decoding.begin(); it != m_decoding.end();)
    if(!it->second.key)
    {
      m_gpu.cancelDecode(it->first);
      m_decodingBytes -= std::min(m_decodingBytes, it->second.staged);
      it = m_decoding.erase(it);
    }
    else
      ++it;
  // what waits to begin reads the store going with this scene (the decodes begun hold their own copies)
  rebindQueuedDecodes(nullptr);
  retireBuffer(m_renderNodes);
  retireBuffer(m_renderPrims);
  retireBuffer(m_sceneDesc);
  retireBuffer(m_materialTable);
  retireBuffer(m_textureInfoTable);
  retireBuffer(m_lightTable);
  retireBuffer(m_emissiveTable);
  retireBuffer(m_emissiveGroupTable);
  retireBuffer(m_emissiveLeafTable);
  retireBuffer(m_glowTable);
  retireBuffer(m_iesTable);
  m_lightTable = m_emissiveTable = m_emissiveGroupTable = m_emissiveLeafTable = m_glowTable = m_iesTable = {};
  for(BufferHandle* b : {&m_waterGrids, &m_waterCells, &m_waterRefs, &m_waterItems})
    retireBuffer(std::exchange(*b, {}));
  m_waterGridCount = 0;
  m_waterSlots.clear();
  m_waterDirty = false;
  m_lightCount = m_emissiveCount = m_emissiveGroupCount = m_emissiveNodeCount = m_emissiveLeafCount = m_glowCount = m_iesProfileCount = 0;
  m_emissiveTotalWeight = m_emissiveMeanLum = 0.f;
  m_emissiveStale                           = false;
  m_emittersChanged                         = false;
  m_emitterBoxes.clear();
  m_shadeMaterials.clear();
  m_descDirty = false;
  m_meshes.clear();
  m_prims.clear();
  m_instances.clear();
  m_draws.clear();
  m_restructured.clear();
  m_primRuns.clear();
  m_materialRuns.clear();
  m_materials.clear();
  m_images.clear();
  m_textureSlots.clear();
  m_samplerSlots.clear();
  m_materialStates.clear();
  m_materialHighWater = 0;
  m_materialTable = m_textureInfoTable = {};
  m_dirtyMaterials.clear();
  m_slotsFollowed.clear();
  m_relitSlots.clear();
  m_texelMeans.clear();
  m_texelAsks.clear();  // what comes for them is let go of
  m_texelAsked.clear();
  m_heldMaterials.clear();
  m_textureInfoPool = poolFromOne(m_options.textureInfoLimit);
  m_textureInfos.assign(1, {});
  staleDrawLists();
  m_renderNodes = m_renderPrims = m_sceneDesc = {};
  m_tlas                                      = {};
  m_tlasRows.clear();  // the next build writes every row
  m_primRows.clear();
  m_tlasPlaced.clear();
  m_tlasTouched.clear();
  m_primsReblased.clear();
  m_tlasAllRows = false;
  m_instanceCapacity = m_primCapacity = m_tlasCapacity = 0;
  // fresh slot pools: their slots index the tables retired above, so they are never read again
  m_dirtyNodes.clear();
  m_allNodes = m_allPrims = false;
  m_instancePool          = std::make_shared<nvutils::IDPool>(kSlotPoolSize);
  m_primPool              = std::make_shared<nvutils::IDPool>(kSlotPoolSize);
  m_materialPool          = std::make_shared<nvutils::IDPool>(kMaterialPoolSize);
}

// ---------- Retiring ----------

void Residency::retireBuffer(BufferHandle buffer)
{
  if(!buffer)
    return;
  const uint64_t bytes = m_gpu.bufferSize(buffer);
  *m_retiring += bytes;
  m_gpu.retire([&gpu = m_gpu, buffer, retiring = m_retiring, bytes] {
    gpu.destroyBuffer(buffer);
    *retiring -= bytes;
  });
}

void Residency::retireAccel(AccelHandle accel, const char* why)
{
  if(!accel)
    return;
  const uint64_t bytes = m_gpu.accelBytes(accel);
  *m_retiring += bytes;
  m_gpu.retire([&gpu = m_gpu, accel, retiring = m_retiring, bytes, refs = m_tlasRefs, why, retired = m_gpu.frame()] {
    // the frames in flight trace the TLAS as built when they were recorded: one built after the retire may still
    // point at it, and the one last built does
    const uint32_t* row     = refs->rowOf(accel.value);
    const auto      dropped = refs->dropped.find(accel.value);
    if(row || (dropped != refs->dropped.end() && dropped->second > retired))
    {
      if(refs->holds[accel.value]++ == 0)
      {
        if(row)
          LOGE("[gpu] A BLAS (%.1f MB) let go of in frame %llu (%s) is still in the TLAS built in frame %llu, at row %u: it "
               "is kept until a TLAS is built without it\n",
               double(bytes) / double(1 << 20), (unsigned long long)retired, why, (unsigned long long)refs->frame, *row);
        else
          LOGE("[gpu] A BLAS (%.1f MB) let go of in frame %llu (%s) was in the TLAS until frame %llu: it is kept a frame "
               "cycle past that\n",
               double(bytes) / double(1 << 20), (unsigned long long)retired, why, (unsigned long long)dropped->second);
      }
      refs->held.push_back({accel, bytes, why});
      return;
    }
    if(dropped != refs->dropped.end())
      refs->dropped.erase(dropped);
    refs->holds.erase(accel.value);
    gpu.destroyAccel(accel);
    *retiring -= bytes;
  });
}

void Residency::retireHeld()
{
  for(const TlasRefs::Held& h : std::exchange(m_tlasRefs->held, {}))
  {
    *m_retiring -= h.bytes;
    retireAccel(h.accel, h.why);
  }
}

void Residency::retireImage(ImageHandle image, uint64_t bytes)
{
  if(!image)
    return;
  *m_retiring += bytes;
  m_gpu.retire([&gpu = m_gpu, image, retiring = m_retiring, bytes] {
    gpu.destroyImage(image);
    *retiring -= bytes;
  });
}

// What a mesh's shape is read from: a refined mesh's cage, as the drawn positions the CPU keeps fall
// behind its morphs.
static const std::vector<glm::vec3>& shapeOf(const MeshRecord& record)
{
  return record.cage.empty() ? record.positions : record.cage;
}

// Some of a mesh's vertices, however many it has: enough to tell how its shape has changed, and few
// enough to look at on every step of a drag.
static std::vector<glm::vec3> shapeSample(const MeshRecord& record)
{
  constexpr size_t               kSampled = 512;
  const std::vector<glm::vec3>&  shape    = shapeOf(record);
  const size_t                   stride   = std::max<size_t>(1, shape.size() / kSampled);
  std::vector<glm::vec3>         out;
  out.reserve(shape.size() / stride + 1);
  for(size_t v = 0; v < shape.size(); v += stride)
    out.push_back(shape[v]);
  return out;
}

// Whether a mesh has changed shape so far from `built` that a refit would leave its BLAS not worth
// tracing: its vertices are, on average, more than this share of its size from where they were, once
// what they all did together is taken out (going somewhere as one leaves a BVH as good as it was).
// Toyen's dForce Long Hair falling took a still from 2.4 s to 27 s refit, and 2.3 s built again. A
// build costs a frame, and starts this count over: on 7TEST at 1080p (2026-11-08), every BLAS of a
// figure wearing FE Elegant Wave (25 M drawn vertices) built again took the sync from 7.9 to 24.2 ms
// of GPU time. Built for speed instead (PREFER_FAST_BUILD), it was 0.5-0.9 ms shorter: not kept.
static bool reshapedFar(const std::vector<glm::vec3>& built, const std::vector<glm::vec3>& now)
{
  constexpr float kFarShare = 0.02f;
  if(built.empty() || built.size() != now.size())
    return false;
  glm::vec3 lo = built[0], hi = built[0], together(0.f);
  for(size_t v = 0; v < built.size(); v++)
  {
    lo = glm::min(lo, built[v]);
    hi = glm::max(hi, built[v]);
    together += now[v] - built[v];
  }
  together /= float(built.size());
  float apart = 0;
  for(size_t v = 0; v < built.size(); v++)
    apart += glm::length(now[v] - built[v] - together);
  return apart / float(built.size()) > glm::length(hi - lo) * kFarShare;
}

void Residency::build(uint32_t p)
{
  Prim&      prim     = *m_prims[p];
  const bool deformed = !prim.drawer.isNone();
  const bool compact  = deformed ? m_options.compactDeforming : m_options.compactStatic;
  // a static BLAS compacted is built again should its vertices move; a deformed one is refitted, compacted or not
  prim.refittable = deformed || !compact;
  prim.compacting = compact;
  prim.compacted  = false;
  prim.blas       = m_gpu.buildBlas(prim.input, eAccelPreferFastTrace | (prim.refittable ? eAccelAllowUpdate : 0u)
                                                    | (compact ? eAccelAllowCompaction : 0u));
  prim.refits     = 0;
  prim.outgrown   = false;
  m_primsReblased.push_back(p);
  if(compact)
    m_compacting.insert(p);
}

void Residency::refit(uint32_t p)
{
  Prim& prim = *m_prims[p];
  if(!prim.outgrown && prim.refittable && (m_options.refitsBeforeRebuild == 0 || ++prim.refits < m_options.refitsBeforeRebuild))
  {
    m_gpu.refitBlas(prim.blas, prim.input);
    return;
  }
  // refitted enough, out of its shape, or not built to be refitted: its vertices move after all, so
  // refittable from now on, and compacted too when it is deformed and blasCompactDeforming is on
  retireAccel(prim.blas, "built again: refitted enough, out of its shape, or not built to be refitted");
  const bool compact = !prim.drawer.isNone() && m_options.compactDeforming;
  prim.blas          = m_gpu.buildBlas(prim.input, eAccelPreferFastTrace | eAccelAllowUpdate | (compact ? eAccelAllowCompaction : 0u));
  prim.refits        = 0;
  prim.outgrown      = false;
  prim.refittable    = true;
  prim.compacting    = compact;
  prim.compacted     = false;
  m_primsReblased.push_back(p);
  if(compact)
    m_compacting.insert(p);
}

bool Residency::takeCompacted()
{
  bool any = false;
  for(auto it = m_compacting.begin(); it != m_compacting.end();)
  {
    const uint32_t p = *it;
    if(p >= m_prims.size() || !m_prims[p] || !m_prims[p]->compacting)
    {
      it = m_compacting.erase(it);
      continue;
    }
    Prim&             prim = *m_prims[p];
    const AccelHandle copy = m_gpu.compactBlas(prim.blas);
    if(!copy)
    {
      ++it;  // its size isn't known yet
      continue;
    }
    prim.compacting = false;
    it              = m_compacting.erase(it);
    if(copy == prim.blas)
      continue;  // kept as built
    retireAccel(prim.blas, "compacted");
    prim.blas      = copy;
    prim.compacted = true;
    any            = true;
    m_primsReblased.push_back(p);
  }
  return any;
}

// ---------- Records ----------

void Residency::makeRefine(const MeshRecord& record, MeshGpu& gpu)
{
  const RefineTables* t = record.refine.get();
  if(!t || t->levels.empty() || record.cage.size() != t->cageCount || t->drawnFrom.size() != record.vertexCount()
     || t->normalStart.size() != size_t(t->refinedCount()) + 1 || (!t->offsets.empty() && t->offsets.size() != t->refinedCount()))
    return;
  const auto table = [&](const auto& values, const char* name) {
    const BufferHandle b = m_gpu.createBuffer({.size = values.size() * sizeof(values[0]), .usage = eBufferStorage, .name = name, .mayFail = true});
    m_gpu.upload(b, 0, bytesOf(values));
    return b;
  };
  MeshGpu::Refine r;
  r.cage = m_gpu.createBuffer({.size = record.cage.size() * sizeof(glm::vec3), .usage = eBufferStorage, .name = "cage", .mayFail = true});
  m_gpu.upload(r.cage, 0, bytesOf(record.cage));
  uint32_t source = t->cageCount;
  for(size_t i = 0; i < t->levels.size(); i++)
  {
    const RefineTables::Level& l = t->levels[i];
    MeshGpu::Refine::Level     g{.rows = l.rows(), .sourceCount = source};
    g.start   = table(l.start, "stencil starts");
    g.columns = table(l.columns, "stencil columns");
    g.weights = table(l.weights, "stencil weights");
    r.levels.push_back(g);
    source = g.rows;
  }
  r.refinedCount   = t->refinedCount();
  r.triangleCount  = uint32_t(t->triangles.size() / 3);
  r.drawnFrom       = table(t->drawnFrom, "drawn from");
  r.triangles       = table(t->triangles, "refined triangles");
  r.normalStart     = table(t->normalStart, "normal starts");
  r.normalTriangles = table(t->normalTriangles, "normal triangles");
  if(!t->offsets.empty())
    r.offsets = table(t->offsets, "refined offsets");
  if(record.displacement.size() == record.cage.size())
    r.displacement = table(record.displacement, "displacement");
  // the tangents too, over its own corners, when it has them and the UVs they read
  if(!t->tangentIndices.empty() && !record.tangents.empty() && t->tangentStart.size() == record.vertexCount() + 1
     && t->tangentCorners.size() == t->tangentIndices.size() / 3 * 3)
  {
    r.tangentTriangles     = table(t->tangentIndices, "tangent triangles");
    r.tangentStart         = table(t->tangentStart, "tangent corner starts");
    r.tangentCorners       = table(t->tangentCorners, "tangent corners");
    r.tangentTriangleCount = uint32_t(t->tangentIndices.size() / 3);
  }
  uploadHd(record, r);
  gpu.refine        = std::move(r);
}

void Residency::uploadHd(const MeshRecord& record, MeshGpu::Refine& r)
{
  const fv::subdiv::HdTables* hd = record.hd.get();
  if(!hd || !hd->topology || hd->topology->levels.size() != r.levels.size())
  {
    retireBuffer(std::exchange(r.hdTopology, {}));
    retireBuffer(std::exchange(r.hdOffsets, {}));
    r.hdLevels.clear();
    r.hdOf.reset();
    return;
  }
  const fv::subdiv::HdTables::Topology& topo = *hd->topology;
  if(r.hdOf != hd->topology)
  {
    // the frames' vertices, then each level's starts and frames, one block of 32-bit words
    std::vector<uint32_t> words(topo.frameVertices.begin(), topo.frameVertices.end());
    r.hdLevels.assign(topo.levels.size(), {});
    for(size_t k = 0; k < topo.levels.size(); k++)
    {
      r.hdLevels[k].start = words.size() * sizeof(uint32_t);
      words.insert(words.end(), topo.levels[k].start.begin(), topo.levels[k].start.end());
      r.hdLevels[k].frame = words.size() * sizeof(uint32_t);
      words.insert(words.end(), topo.levels[k].frame.begin(), topo.levels[k].frame.end());
      r.hdLevels[k].edits = uint32_t(topo.levels[k].frame.size());
    }
    retireBuffer(r.hdTopology);
    r.hdTopology = m_gpu.createBuffer({.size = words.size() * sizeof(uint32_t), .usage = eBufferStorage, .name = "HD edit topology", .mayFail = true});
    m_gpu.upload(r.hdTopology, 0, bytesOf(words));
    r.hdOf = hd->topology;
  }
  std::vector<float> offsets;
  for(size_t k = 0; k < hd->offsets.size(); k++)
  {
    r.hdLevels[k].offsets = offsets.size() * sizeof(float);
    offsets.insert(offsets.end(), hd->offsets[k].begin(), hd->offsets[k].end());
  }
  if(offsets.empty())
    offsets.assign(3, 0.f);  // a buffer of no size is none
  if(!r.hdOffsets || m_gpu.bufferSize(r.hdOffsets) != offsets.size() * sizeof(float))
  {
    retireBuffer(r.hdOffsets);
    r.hdOffsets = m_gpu.createBuffer({.size = offsets.size() * sizeof(float), .usage = eBufferStorage, .name = "HD edit offsets", .mayFail = true});
  }
  m_gpu.upload(r.hdOffsets, 0, bytesOf(offsets));
}

void Residency::refineOnGpu(std::span<MeshGpu* const> meshes)
{
  if(meshes.empty())
    return;
  std::vector<RefineRun> runs;
  for(const MeshGpu* g : meshes)
    if(g->hasBase)  // what poses its cage has no base to make
      runs.push_back({.mesh = g, .positions = g->positions, .normals = g->normals, .tangents = g->tangents});
  if(runs.empty())
    return;
  m_gpu.barrier(GpuBarrier::eTransferToShader);  // the cages
  refineChains(runs);
  // the refits read the positions, the skin passes both, this frame's draws both
  m_gpu.barrier(GpuBarrier::eComputeToBuild);
}

void Residency::ensureUnitAxes(uint64_t count)
{
  if(count <= m_unitAxesCount)
    return;
  retireBuffer(m_unitAxes);
  m_unitAxesCount = std::max<uint64_t>(std::bit_ceil(count), 1024);
  // the normals' Y, then the tangents' X, packed as the skin reads them
  std::vector<uint32_t> axes(m_unitAxesCount * 2);
  std::fill_n(axes.begin(), m_unitAxesCount, shaderio::packUnitVector(glm::vec3(0.f, 1.f, 0.f)));
  std::fill(axes.begin() + ptrdiff_t(m_unitAxesCount), axes.end(), shaderio::packTangent(glm::vec4(1.f, 0.f, 0.f, 1.f)));
  m_unitAxes = m_gpu.createBuffer({.size = axes.size() * sizeof(uint32_t), .usage = eBufferStorage, .name = "unit axes", .mayFail = true});
  m_gpu.upload(m_unitAxes, 0, bytesOf(axes));
}

void Residency::ensureChainScratch(uint64_t bytes)
{
  if(m_gpu.bufferSize(m_chainScratch) < bytes)
  {
    retireBuffer(m_chainScratch);
    m_chainScratch = m_gpu.createBuffer({.size = bytes, .usage = eBufferStorage, .name = "refine chain scratch", .mayFail = true});
    m_gpu.takeAllocationFailed();  // with none the passes do nothing, and the outputs stay as they were
  }
  m_chainScratchUsed = m_gpu.frame();
}

void Residency::refineChains(std::span<const RefineRun> runs)
{
  // what a chain makes on the way to its outputs, the first part only for one that poses its cage
  const auto chainBytes = [](const RefineRun& run) {
    const MeshGpu::Refine& t = *run.mesh->refine;
    const uint64_t         c = t.levels.front().sourceCount;
    uint64_t               bytes = uint64_t(t.refinedCount) * sizeof(glm::vec3);
    for(const MeshGpu::Refine::Level& l : t.levels)
      bytes += uint64_t(l.rows) * sizeof(glm::vec3);
    if(run.posedBy)
      bytes += c * sizeof(glm::vec3) + (t.offsets ? c * 2 * sizeof(uint32_t) + 16 : 0);
    if(run.posedBy && t.displacement)
      bytes += c * sizeof(glm::vec3);
    return bytes;
  };
  uint64_t largest = 0;
  for(const RefineRun& run : runs)
    largest = std::max(largest, chainBytes(run));
  ensureChainScratch(largest);

  bool first = true;
  for(const RefineRun& run : runs)
  {
    if(!std::exchange(first, false))
      m_gpu.barrier(GpuBarrier::eComputeToCompute);  // the next chain writes the same scratch
    const MeshGpu&         mesh = *run.mesh;
    const MeshGpu::Refine& t    = *mesh.refine;
    uint64_t               at   = 0;
    const auto             take = [&](uint64_t bytes, uint64_t alignment = 4) {
      at                  = (at + alignment - 1) / alignment * alignment;
      const BufferRange r{m_chainScratch, at};
      at += bytes;
      return r;
    };
    BufferRange    cage{t.cage}, frameX, frameY;
    const uint64_t cageCount = t.levels.front().sourceCount;
    if(run.posedBy)
    {
      const DrawerGpu& d = *run.posedBy;
      cage               = run.hair ? BufferRange{run.hair->posed} : take(cageCount * sizeof(glm::vec3));
      // the axes turned with the pose: the skin's own normals and tangents of the rest's, its dual
      // quaternions included. A ribbon has one level, so its stencil's columns are cage vertices.
      const bool turns = t.offsets && t.levels.size() == 1 && m_unitAxes && m_unitAxesCount >= cageCount;
      if(turns)
      {
        frameY = take(cageCount * sizeof(uint32_t));
        frameX = take(cageCount * sizeof(uint32_t), 16);
      }
      m_gpu.dispatchDeform({.kind           = DeformKind::eSkin,
                            .vertexCount    = uint32_t(cageCount),
                            .basePositions  = {t.cage},
                            .baseNormals    = turns ? BufferRange{m_unitAxes} : BufferRange{},
                            .baseTangents   = turns ? BufferRange{m_unitAxes, m_unitAxesCount * sizeof(uint32_t)} : BufferRange{},
                            .outPositions   = cage,
                            .outNormals     = frameY,
                            .outTangents    = frameX,
                            .joints         = {mesh.cageJoints},
                            .weights        = {mesh.cageWeights},
                            .jointMatrices  = {m_jointPack, d.jointOffset},
                            .normalMatrices = {m_normalPack, d.normalOffset},
                            .jointCount     = d.jointCount,
                            .joints1        = {mesh.cageJoints1},
                            .weights1       = {mesh.cageWeights1},
                            .jointDualQuats = {d.dualQuat ? m_dualQuatPack : BufferHandle{}, d.dualQuatOffset},
                            .dualQuatShares = {mesh.cageShares},
                            .dualQuat       = d.dualQuatShare});
      m_deformCounts.skins++;
      m_gpu.barrier(GpuBarrier::eComputeToCompute);
    }
    // dynamic hair: its points prepared from the skinned cage, its strands stepped, its cage drawn from them
    if(run.posedBy && run.hair)
    {
      const HairGpu& hair = *run.hair;
      const bool     crowd = hair.layout.step.crowdSize.w != 0u;  // its strands press each other apart
      m_gpu.dispatchHair(0, hair.pointCount, hair.buffers);
      if(crowd)
      {
        m_gpu.dispatchHair(4, hair.crowdNodes, hair.buffers);
        m_gpu.barrier(GpuBarrier::eComputeToCompute);
        m_gpu.dispatchHair(5, hair.pointCount, hair.buffers);
      }
      m_gpu.barrier(GpuBarrier::eComputeToCompute);
      m_gpu.dispatchHair(1, hair.simulated, hair.buffers);
      m_gpu.barrier(GpuBarrier::eComputeToCompute);
      m_gpu.dispatchHair(3, hair.pointCount, hair.buffers);
      m_gpu.barrier(GpuBarrier::eComputeToCompute);
      m_gpu.dispatchHair(2, hair.cageCount, hair.buffers);
      m_gpu.barrier(GpuBarrier::eComputeToCompute);
      m_deformCounts.hairs++;
      cage = {hair.out};
    }
    // where the flesh has moved on from the skin, added out of place
    else if(run.posedBy && t.displacement)
    {
      const BufferRange moved = take(cageCount * sizeof(glm::vec3));
      m_gpu.dispatchDeform({.kind           = DeformKind::eStencil,
                            .vertexCount    = uint32_t(cageCount),
                            .basePositions  = cage,
                            .outPositions   = moved,
                            .stencilOffsets = {t.displacement},
                            .sourceCount    = uint32_t(cageCount)});
      m_deformCounts.displacements++;
      m_gpu.barrier(GpuBarrier::eComputeToCompute);
      cage = moved;
    }
    // the probe (m_hairProbeCage): the drawn cage's last vertex, a tip, as this frame makes it
    if(m_hairProbeCage && run.posedBy && cageCount >= m_hairProbeCage)
    {
      if(!m_hairProbe)
        m_hairProbe = std::make_shared<std::vector<std::pair<uint64_t, glm::vec3>>>();
      m_gpu.readBack(cage.buffer, cage.offset + (cageCount - 1) * sizeof(glm::vec3), sizeof(glm::vec3),
                     [probe = std::weak_ptr(m_hairProbe), frame = m_gpu.frame()](const std::byte* bytes) {
                       if(const auto p = probe.lock())
                       {
                         glm::vec3 v;
                         std::memcpy(&v, bytes, sizeof v);
                         p->emplace_back(frame, v);
                       }
                     });
      m_gpu.barrier(GpuBarrier::eComputeToCompute);
    }
    BufferRange level = cage;
    for(size_t i = 0; i < t.levels.size(); i++)
    {
      const MeshGpu::Refine::Level& l    = t.levels[i];
      const bool                    last = i + 1 == t.levels.size();
      const BufferRange             out  = take(uint64_t(l.rows) * sizeof(glm::vec3));
      // the level's HD edits, in frames of the cage it is made from (posed and displaced as it is)
      const bool hd = t.hdTopology && t.hdOffsets && i < t.hdLevels.size() && t.hdLevels[i].edits;
      m_gpu.dispatchDeform({.kind            = DeformKind::eStencil,
                            .vertexCount     = l.rows,
                            .basePositions   = level,
                            .outPositions    = out,
                            .rowStart        = {l.start},
                            .columns         = {l.columns},
                            .stencilWeights  = {l.weights},
                            .stencilOffsets  = {last ? t.offsets : BufferHandle{}},
                            .frameX          = frameX,
                            .frameY          = frameY,
                            .hdStart         = hd ? BufferRange{t.hdTopology, t.hdLevels[i].start} : BufferRange{},
                            .hdFrame         = hd ? BufferRange{t.hdTopology, t.hdLevels[i].frame} : BufferRange{},
                            .hdOffsets       = hd ? BufferRange{t.hdOffsets, t.hdLevels[i].offsets} : BufferRange{},
                            .hdCage          = hd ? cage : BufferRange{},
                            .hdFrameVertices = hd ? BufferRange{t.hdTopology} : BufferRange{},
                            .sourceCount     = l.sourceCount});
      m_gpu.barrier(GpuBarrier::eComputeToCompute);
      level = out;
    }
    const BufferRange refinedNormals = take(uint64_t(t.refinedCount) * sizeof(glm::vec3));
    m_gpu.dispatchDeform({.kind          = DeformKind::eNormals,
                          .vertexCount   = t.refinedCount,
                          .basePositions = level,
                          .outNormals    = refinedNormals,
                          .rowStart      = {t.normalStart},
                          .columns       = {t.normalTriangles},
                          .triangles     = {t.triangles},
                          .sourceCount   = t.refinedCount,
                          .triangleCount = t.triangleCount});
    m_gpu.barrier(GpuBarrier::eComputeToCompute);
    // the splits: a gather of positions and of normals, each drawn vertex its refined vertex's, the
    // normals packed as the streams hold them
    for(const auto& [from, to, unit] : {std::tuple{level, run.positions, false}, std::tuple{refinedNormals, run.normals, true}})
      if(to)
        m_gpu.dispatchDeform({.kind          = DeformKind::eStencil,
                              .vertexCount   = mesh.vertexCount,
                              .basePositions = from,
                              .outPositions  = unit ? BufferRange{} : BufferRange{to},
                              .columns       = {t.drawnFrom},
                              .outUnit       = unit ? BufferRange{to} : BufferRange{},
                              .sourceCount   = t.refinedCount});
    // the tangents, from the drawn positions, normals and UVs
    if(t.tangentTriangles && run.normals && run.tangents)
    {
      m_gpu.barrier(GpuBarrier::eComputeToCompute);
      m_gpu.dispatchDeform({.kind          = DeformKind::eTangents,
                            .vertexCount   = mesh.vertexCount,
                            .basePositions = {run.positions},
                            .baseNormals   = {run.normals},
                            .outTangents   = {run.tangents},
                            .rowStart      = {t.tangentStart},
                            .columns       = {t.tangentCorners},
                            .triangles     = {t.tangentTriangles},
                            .uvs           = {mesh.uv0},
                            .triangleCount = t.tangentTriangleCount});
    }
  }
}

// The normals and tangents as the vertex streams hold them (shaders/unit_vector_pack.h.slang)
static std::vector<uint32_t> packedNormals(std::span<const glm::vec3> normals)
{
  std::vector<uint32_t> out(normals.size());
  for(size_t i = 0; i < out.size(); i++)
    out[i] = shaderio::packUnitVector(normals[i]);
  return out;
}

static std::vector<uint32_t> packedTangents(std::span<const glm::vec4> tangents)
{
  std::vector<uint32_t> out(tangents.size());
  for(size_t i = 0; i < out.size(); i++)
    out[i] = shaderio::packTangent(tangents[i]);
  return out;
}

void Residency::uploadStreams(const MeshRecord& record, MeshGpu& gpu, bool vertices)
{
  const auto stream = [&](BufferHandle& buffer, std::span<const std::byte> bytes, BufferUsageFlags usage, const char* name) {
    if(bytes.empty())
      return;
    // a refined mesh's positions and normals (and tangents, with its tables) are made on the GPU from
    // its cage after the first upload
    if(vertices && gpu.refine
       && (&buffer == &gpu.positions || &buffer == &gpu.normals || (&buffer == &gpu.tangents && gpu.refine->tangentTriangles)))
      return;
    if(!buffer || m_gpu.bufferSize(buffer) != bytes.size())
    {
      retireBuffer(buffer);
      buffer = m_gpu.createBuffer({.size = bytes.size(), .usage = usage, .name = name, .mayFail = true});
    }
    m_gpu.upload(buffer, 0, bytes);
  };
  if(vertices && gpu.refine)
    m_gpu.upload(gpu.refine->cage, 0, bytesOf(record.cage));
  if(gpu.hasBase)
  {
    stream(gpu.positions, bytesOf(record.positions), eBufferVertex | eBufferStorage | eBufferAccelInput, "positions");
    if(!(vertices && gpu.refine))  // made on the GPU, as stream() leaves them
      stream(gpu.normals, bytesOf(packedNormals(record.normals)), eBufferStorage, "normals");
    if((!vertices || gpu.tangentRev != record.tangentRev) && !(vertices && gpu.refine && gpu.refine->tangentTriangles))
      stream(gpu.tangents, bytesOf(packedTangents(record.tangents)), eBufferStorage, "tangents");
  }
  gpu.contentRev = record.contentRev;
  gpu.tangentRev = record.tangentRev;
  if(vertices)  // a vertex edit keeps the count, so the UVs and colours are as they were
    return;
  gpu.builtShape = shapeSample(record);
  stream(gpu.uv0, bytesOf(record.uv0), eBufferStorage, "uv0");
  stream(gpu.uv1, bytesOf(record.uv1), eBufferStorage, "uv1");
  if(!record.colors.empty())
  {
    std::vector<uint32_t> packed(record.colors.size());
    for(size_t i = 0; i < packed.size(); i++)
      packed[i] = glm::packUnorm4x8(record.colors[i]);
    stream(gpu.colors, bytesOf(packed), eBufferStorage, "colors");
  }
  stream(gpu.masks, bytesOf(record.masks), eBufferStorage, "masks");
  gpu.vertexCount = uint32_t(record.vertexCount());
}

// A static prim draws the mesh's own streams, and a drawer that doesn't pose its cage deforms from them. A
// refined mesh's are made from its cage (m_refineAcquired), in this sync: what the CPU holds is the cage's
// as loaded, or nothing (a thin record), whoever asks for them (a prim, a drawer, a mesh woken).
void Residency::ensureBase(const MeshRecord& record, MeshId id, MeshGpu& gpu)
{
  if(std::exchange(gpu.hasBase, true))
    return;
  if(gpu.refine)
    m_refineAcquired.push_back(id);
  const auto stream = [&](BufferHandle& buffer, std::span<const std::byte> bytes, BufferUsageFlags usage, const char* name) {
    if(bytes.empty())
      return;
    buffer = m_gpu.createBuffer({.size = bytes.size(), .usage = usage, .name = name, .mayFail = true});
    m_gpu.upload(buffer, 0, bytes);
  };
  stream(gpu.positions, bytesOf(record.positions), eBufferVertex | eBufferStorage | eBufferAccelInput, "positions");
  stream(gpu.normals, bytesOf(packedNormals(record.normals)), eBufferStorage, "normals");
  stream(gpu.tangents, bytesOf(packedTangents(record.tangents)), eBufferStorage, "tangents");
  // none held on the CPU: the refine that follows makes them
  if(record.thinVertices)
  {
    gpu.positions = m_gpu.createBuffer({.size = record.thinVertices * sizeof(glm::vec3), .usage = eBufferVertex | eBufferStorage | eBufferAccelInput, .name = "positions", .mayFail = true});
    if(record.thinNormals)
      gpu.normals = m_gpu.createBuffer({.size = record.thinVertices * sizeof(uint32_t), .usage = eBufferStorage, .name = "normals", .mayFail = true});
  }
}

Residency::MeshGpu& Residency::acquireMesh(const RetainedScene& scene, MeshId id)
{
  auto it = m_meshes.find(id);
  if(it != m_meshes.end())
  {
    wake(scene, id);  // something new draws it
    return it->second;
  }
  MeshGpu& gpu = m_meshes[id];
  if(const MeshRecord* record = scene.mesh(id))
  {
    gpu.owner = record->owner;
    uploadStreams(*record, gpu);
    makeRefine(*record, gpu);
    // a displacement set before it came (a refined mesh's is makeRefine's)
    if(!gpu.refine && !record->displacement.empty() && record->displacement.size() == record->vertexCount())
    {
      gpu.displacement = m_gpu.createBuffer({.size = record->displacement.size() * sizeof(glm::vec3), .usage = eBufferStorage, .name = "displacement", .mayFail = true});
      m_gpu.upload(gpu.displacement, 0, bytesOf(record->displacement));
    }
    gpu.prims.assign(record->submeshes.size(), -1);
  }
  return gpu;
}

void Residency::retireMesh(MeshId id)
{
  auto it = m_meshes.find(id);
  if(it == m_meshes.end())
    return;
  MeshGpu& m = it->second;
  for(BufferHandle b : meshBuffers(m))
    retireBuffer(b);
  retireRefine(m);
  m_meshes.erase(it);
}

void Residency::retireRefine(MeshGpu& m)
{
  if(!m.refine)
    return;
  forEachRefineBuffer(*m.refine, [&](BufferHandle b) { retireBuffer(b); });
  m.refine.reset();
}

// The cage vertices a refined submesh's vertices are made from: its refined vertices, then each
// level's rows back to the columns they read
static std::vector<uint32_t> cageSupport(const RefineTables& t, std::span<const uint32_t> indices)
{
  std::vector<uint8_t> mark(t.refinedCount(), 0);
  for(uint32_t i : indices)
    if(i < t.drawnFrom.size() && t.drawnFrom[i] < mark.size())
      mark[t.drawnFrom[i]] = 1;
  for(size_t l = t.levels.size(); l-- > 0;)
  {
    const RefineTables::Level& level = t.levels[l];
    std::vector<uint8_t>       below(l ? t.levels[l - 1].rows() : t.cageCount, 0);
    for(uint32_t r = 0; r < level.rows() && r < mark.size(); r++)
      if(mark[r])
        for(uint32_t k = level.start[r]; k < level.start[r + 1]; k++)
          if(level.columns[k] < below.size())
            below[level.columns[k]] = 1;
    mark = std::move(below);
  }
  std::vector<uint32_t> out;
  for(uint32_t v = 0; v < mark.size(); v++)
    if(mark[v])
      out.push_back(v);
  return out;
}

// The box around the vertices a prim's indices name; none named: a point at the origin. A refined
// mesh's is its cage's around the vertices they are made from (a refined vertex is a convex sum of
// them), widened by its offsets: the drawn positions the CPU keeps fall behind its morphs (they
// place the selection box and the scene's bounds, not culling)
static void fitBounds(Residency::Prim& prim, const MeshRecord& record)
{
  const Submesh run = record.drawnRun(prim.submesh);
  glm::vec3      lo(std::numeric_limits<float>::max()), hi(-std::numeric_limits<float>::max());
  if(record.refine && !record.cage.empty() && run.indexCount)
  {
    if(prim.supportOf.lock() != record.refine)
    {
      prim.cageSupport = cageSupport(*record.refine, std::span(record.indices).subspan(run.firstIndex, run.indexCount));
      prim.cagePad     = 0;
      for(const glm::vec3& o : record.refine->offsets)
        prim.cagePad = std::max(prim.cagePad, glm::length(o));
      prim.supportOf = record.refine;
    }
    for(uint32_t v : prim.cageSupport)
      if(v < record.cage.size())
      {
        lo = glm::min(lo, record.cage[v]);
        hi = glm::max(hi, record.cage[v]);
      }
    // and by as far as its HD edits can move a vertex
    const float pad = prim.cagePad + (record.hd ? record.hd->reach : 0.f);
    lo -= glm::vec3(pad);
    hi += glm::vec3(pad);
  }
  else
    for(uint32_t i = run.firstIndex; i < run.firstIndex + run.indexCount; i++)
      if(record.indices[i] < record.positions.size())
      {
        lo = glm::min(lo, record.positions[record.indices[i]]);
        hi = glm::max(hi, record.positions[record.indices[i]]);
      }
  prim.boundsMin = lo.x <= hi.x ? lo : glm::vec3(0.f);
  prim.boundsMax = lo.x <= hi.x ? hi : glm::vec3(0.f);
}

uint32_t Residency::acquirePrim(const RetainedScene& scene, MeshId id, uint32_t submesh, EntityId drawer)
{
  MeshGpu&              mesh  = acquireMesh(scene, id);
  DrawerGpu*            d     = drawer.isNone() ? nullptr : &m_drawers.at({drawer, id});
  std::vector<int32_t>& slots = d ? d->prims : mesh.prims;
  if(submesh < slots.size() && slots[submesh] >= 0)
  {
    m_prims[size_t(slots[submesh])]->users++;
    return uint32_t(slots[submesh]);
  }
  uint32_t   slot = 0;
  const bool ok   = m_primPool->createID(slot);
  assert(ok && "out of prim slots");
  (void)ok;
  if(slot >= m_prims.size())
    m_prims.resize(size_t(slot) + 1);

  const MeshRecord& record = *scene.mesh(id);
  if(!d)
    ensureBase(record, id, mesh);
  const Submesh     run    = record.drawnRun(submesh);
  Prim              prim;
  prim.mesh       = id;
  prim.drawer     = drawer;
  prim.submesh    = submesh;
  prim.use        = record.submeshes[submesh].use;
  prim.hairFollowers = prim.use == SubmeshUse::eDrawn && record.uv1.size() == record.vertexCount() && record.uv0.size() == record.vertexCount()
                           ? std::min(run.hairFollowers, 5u) : 0u;
  prim.indexCount = run.indexCount;
  prim.users      = 1;
  const std::span<const uint32_t> indices(record.indices.data() + run.firstIndex, run.indexCount);
  prim.indices = m_gpu.createBuffer(
      {.size = indices.size_bytes(), .usage = eBufferIndex | eBufferStorage | eBufferAccelInput, .name = "indices", .mayFail = true});
  m_gpu.upload(prim.indices, 0, std::as_bytes(indices));
  prim.input          = {.vertexAddress = m_gpu.bufferAddress(d ? d->positions : mesh.positions),
                         .vertexStride  = sizeof(glm::vec3),
                         .vertexCount   = mesh.vertexCount,
                         .indexAddress  = m_gpu.bufferAddress(prim.indices),
                         .indexCount    = run.indexCount,
                         .opaque        = false};
  if(run.micromap && m_gpu.opacityMicromaps())
    linkMicromap(prim, *run.micromap);
  else if(run.micromap && !std::exchange(m_micromapsLeftOut, true))
    // micromaps only accelerate, so without device support they are left out
    m_notices.push_back(
        "the scene has opacity micromaps; using them needs an NVIDIA RTX GPU with a recent driver "
        "(VK_KHR_opacity_micromap). Rendering is unaffected.");
  fitBounds(prim, record);
  m_prims[slot]  = std::move(prim);
  slots[submesh] = int32_t(slot);
  m_dirtyPrevPrims.insert(slot);  // its motion row: none until its positions have a previous copy
  return slot;
}

void Residency::releasePrim(uint32_t slot)
{
  Prim& prim = *m_prims[slot];
  if(--prim.users > 0)
    return;
  retireBuffer(prim.indices);
  retireAccel(prim.blas, "its prim released");
  unlinkMicromap(prim);  // retired after the BLAS
  if(!prim.drawer.isNone())
  {
    // the drawer goes with its last instance (releaseDrawer), and the mesh with its last drawer
    if(auto d = m_drawers.find({prim.drawer, prim.mesh}); d != m_drawers.end())
      d->second.prims[prim.submesh] = -1;
  }
  else if(auto mesh = m_meshes.find(prim.mesh); mesh != m_meshes.end())
  {
    mesh->second.prims[prim.submesh] = -1;
    if(!meshInUse(prim.mesh))
      retireMesh(prim.mesh);
  }
  m_prims[slot].reset();
  // (the slot is another prim's once its retire comes round: not one to build again settled)
  m_settleBuilds.erase(slot);
  m_compacting.erase(slot);
  m_dirtyPrevPrims.insert(slot);
  m_gpu.retire([pool = m_primPool, slot] { pool->destroyID(slot); });
}

// The micromap a prim's triangles take their opacity from, built for the first prim that links it,
// and the prim's micromap indices uploaded (the BLAS builds read them behind syncRows' barrier)
void Residency::linkMicromap(Prim& prim, const MicromapUse& use)
{
  MicromapGpu& mm = m_micromaps[use.micromap.get()];
  if(!mm.accel)
  {
    std::vector<MicromapUsage> usages;
    for(const OpacityMicromap::Usage& u : use.micromap->usages)
      usages.push_back({.count = u.count, .subdivisionLevel = u.subdivisionLevel, .format = u.format});
    mm.record = use.micromap;
    mm.accel  = m_gpu.buildMicromap(
        {.data = use.micromap->data, .triangles = use.micromap->triangles, .triangleStride = use.micromap->triangleStride, .usages = usages});
    if(!mm.accel)
    {
      m_micromaps.erase(use.micromap.get());
      return;  // drawn without it
    }
  }
  mm.users++;
  m_micromapPrims++;
  prim.micromap                   = use.micromap.get();
  prim.input.micromap             = mm.accel;
  prim.input.micromapBaseTriangle = use.baseTriangle;
  if(use.indexComponentType)
  {
    prim.micromapIndices =
        m_gpu.createBuffer({.size = use.indices.size(), .usage = eBufferAccelInput, .name = "micromap indices"});
    m_gpu.upload(prim.micromapIndices, 0, std::as_bytes(std::span(use.indices)));
    prim.input.micromapIndexAddress = m_gpu.bufferAddress(prim.micromapIndices);
    prim.input.micromapIndexSize    = uint32_t(tinygltf::GetComponentSizeInBytes(uint32_t(use.indexComponentType)));
  }
}

void Residency::unlinkMicromap(Prim& prim)
{
  if(!prim.micromap)
    return;
  retireBuffer(prim.micromapIndices);
  m_micromapPrims--;
  auto it = m_micromaps.find(prim.micromap);
  if(it != m_micromaps.end() && --it->second.users == 0)
  {
    retireAccel(it->second.accel);
    m_micromaps.erase(it);
  }
  prim.micromap        = nullptr;
  prim.micromapIndices = {};
}

void Residency::setShaderFeatures(std::optional<nvvkgltf::SceneFeatureSet> features)
{
  if(features == m_shaderFeatures)
    return;
  m_shaderFeatures = features;
  m_retryHeld      = !m_heldMaterials.empty();
}

bool Residency::drawsBeyondShaderFeatures() const
{
  if(!m_shaderFeatures)
    return false;
  for(const std::optional<MaterialState>& state : m_materialStates)
    if(state && !m_shaderFeatures->isSupersetOf(state->features))
      return true;
  return false;
}

uint32_t Residency::acquireMaterial(const RetainedScene& scene, MaterialId id)
{
  auto it = m_materials.find(id);
  if(it != m_materials.end())
  {
    it->second.users++;
    return it->second.slot;
  }
  uint32_t   slot = 0;
  const bool ok   = m_materialPool->createID(slot);
  assert(ok && "out of material slots");
  (void)ok;
  MaterialSlot& m = m_materials[id];
  m.slot          = slot;
  m.users         = 1;
  m.rev           = scene.material(id) ? scene.material(id)->rev : 0;
  if(scene.material(id) && scene.material(id)->water)
    m_waterDirty = true;
  acquireMaterialTextures(scene, id, m);
  if(slot >= m_materialStates.size())
    m_materialStates.resize(size_t(slot) + 1);
  m_materialStates[slot] = MaterialState{.material = id};
  m_materialHighWater    = std::max(m_materialHighWater, slot + 1);
  m_dirtyMaterials.insert(slot);
  return slot;
}

void Residency::releaseMaterial(MaterialId id)
{
  auto it = m_materials.find(id);
  if(it == m_materials.end() || --it->second.users > 0)
    return;
  const uint32_t slot = it->second.slot;
  releaseMaterialTextures(it->second);
  m_materials.erase(it);
  m_heldMaterials.erase(id);
  if(m_waterSlots.count(slot))
    m_waterDirty = true;
  freeSpan(m_materialStates[slot]->span, m_materialStates[slot]->spanCount);
  m_materialStates[slot].reset();
  m_dirtyMaterials.insert(slot);  // a hole's row: the default material
  m_gpu.retire([pool = m_materialPool, slot] { pool->destroyID(slot); });
}

// The textures the payload samples (as MaterialCache reads it), each with its texture slot
void Residency::acquireMaterialTextures(const RetainedScene& scene, MaterialId id, MaterialSlot& slot)
{
  const MaterialRecord* record = scene.material(id);
  slot.textures.clear();
  if(!record || !record->textures)
    return;
  nvvkgltf::MaterialCache sampled;
  sampled.append(record->payload, {});
  const std::set<int> srgb = nvvkgltf::srgbTextures(record->payload);
  slot.textures.resize(record->textures->size());
  for(size_t t = 1; t < sampled.getTextureInfos().size(); t++)
  {
    const int i = sampled.getTextureInfos()[t].index;
    if(i < 0 || i >= int(record->textures->size()) || slot.textures[size_t(i)])
      continue;
    const TextureRef&    ref     = (*record->textures)[size_t(i)];
    const GpuSamplerDesc sampler = samplerOf(ref.sampler);
    acquireTexture(scene, ref.texture, sampler, srgb.count(i) > 0);
    slot.textures[size_t(i)] = std::tuple{ref.texture, sampler, srgb.count(i) > 0};
  }
}

void Residency::releaseMaterialTextures(MaterialSlot& slot)
{
  for(const auto& t : slot.textures)
    if(t)
      releaseTexture(std::get<0>(*t), std::get<1>(*t), std::get<2>(*t));
  slot.textures.clear();
}

namespace {
ImageSource imageSourceOf(const TextureRecord& record, bool srgb, uint32_t maxExtent)
{
  return {.uri       = record.uri,
          .bytes     = record.bytes,
          .mimeType  = record.mimeType,
          .pixels    = record.pixels,
          .width     = record.width,
          .height    = record.height,
          .component = record.component,
          .bits      = record.bits,
          .srgb      = srgb,
          .name      = record.name,
          .maxExtent = maxExtent,
          .downscale = record.standIn ? 2u : 1u};
}
}  // namespace

void Residency::acquireTexture(const RetainedScene& scene, TextureId id, const GpuSamplerDesc& sampler, bool srgb)
{
  const uint32_t maxExtent = m_gpu.maxImageExtent();
  ImageGpu& image  = m_images[{id, srgb}];
  bool      shared = false;  // the image another texture decoded, or is decoding this sync
  if(image.users++ == 0)
    if(const TextureRecord* record = scene.texture(id))
    {
      // decoded already, for another texture or in grace. (The other colour space's key, when that one
      // is held: the same bytes, hashed once.)
      if(const auto other = m_images.find({id, !srgb}); other != m_images.end() && other->second.key)
      {
        image.key       = other->second.key;
        image.key->srgb = srgb;
      }
      else
        image.key = textureKeyOf(*record, srgb);
      if(image.key)
      {
        image.key->maxExtent = maxExtent;
        // lowered to fit, and let go of: there may be room for it now
        if(auto it = m_decoded.find(*image.key); it != m_decoded.end() && it->second.lowered && it->second.users == 0)
        {
          m_graceBytes -= it->second.info.bytes;
          retireImage(it->second.image, it->second.info.bytes);
          m_decoded.erase(it);
        }
      }
      if(image.key)
        if(auto it = m_decoded.find(*image.key); it != m_decoded.end())
        {
          DecodedImage& decoded = it->second;
          if(decoded.users++ == 0)
            m_graceBytes -= decoded.info.bytes;
          image.image   = decoded.image;
          image.info    = decoded.info;
          image.lowered = decoded.lowered;
          shared        = true;
          m_imageCounts.reused++;
          // nothing will take what a worker decoded for this wear, and it would stay in CPU memory
          if(!record->uri.empty())
            m_gpu.dropPrefetch(record->uri, srgb);
        }
    }
  if(image.users == 1 && !shared)
    if(const TextureRecord* record = scene.texture(id))
    {
      // decoded with the sync's others (decodeQueued); its slots hold the default image until then
      m_decodeQueue.push_back({{id, srgb}, imageSourceOf(*record, srgb, maxExtent), image.key});
      if(image.key)
        m_decoded[*image.key] = {.users = 1};
    }

  SlotUse& use = m_textureSlots[{id, srgb, keyOf(sampler)}];
  if(use.users++ > 0)
    return;
  const bool ok = m_texturePool->createID(use.slot);
  assert(ok && "out of texture slots");
  (void)ok;
  m_gpu.writeTextureDescriptor(use.slot, image.image);  // none: the default image
  use.since = m_gpu.frame();
  SlotUse& samplerUse = m_samplerSlots[keyOf(sampler)];
  if(samplerUse.users++ == 0)
  {
    const bool okSampler = m_samplerPool->createID(samplerUse.slot);
    assert(okSampler && "out of sampler slots");
    (void)okSampler;
    m_gpu.writeSamplerDescriptor(samplerUse.slot, sampler);
  }
}

// A slot nothing samples any more goes back to the default image, and to its pool, at its retire
// frame: a frame in flight may still sample it.
void Residency::releaseTexture(TextureId id, const GpuSamplerDesc& sampler, bool srgb)
{
  auto slot = m_textureSlots.find({id, srgb, keyOf(sampler)});
  if(slot != m_textureSlots.end() && --slot->second.users == 0)
  {
    m_gpu.retire([&gpu = m_gpu, pool = m_texturePool, s = slot->second.slot] {
      gpu.writeTextureDescriptor(s, {});
      pool->destroyID(s);
    });
    m_textureSlots.erase(slot);
    auto samplerUse = m_samplerSlots.find(keyOf(sampler));
    if(samplerUse != m_samplerSlots.end() && --samplerUse->second.users == 0)
    {
      m_gpu.retire([pool = m_samplerPool, s = samplerUse->second.slot] { pool->destroyID(s); });
      m_samplerSlots.erase(samplerUse);
    }
  }
  auto image = m_images.find({id, srgb});
  if(image != m_images.end() && --image->second.users == 0)
  {
    releaseImage(image->second);
    m_images.erase(image);
  }
}

// A texture's image let go of: a shared decode goes to grace when nothing uses it (reusing it is
// safe at once, since its contents never change; destroying it waits for trimGrace's retire), its
// own image to the backend at retire
void Residency::releaseImage(const ImageGpu& image)
{
  if(image.key)
  {
    auto it = m_decoded.find(*image.key);
    if(it != m_decoded.end() && --it->second.users == 0)
    {
      it->second.released = ++m_releaseClock;
      m_graceBytes += it->second.info.bytes;
    }
  }
  else
    retireImage(image.image, image.info.bytes);
}

// The slots of the textures whose image changed (`written`), moved to the new image. A slot a frame in
// flight may sample is never written again in place: a descriptor write is not ordered with the GPU's
// work, so the frame still running reads the new image at once, before the driver has mapped it for
// that frame. That was the lost device with memory full of 11-03: the harness's fault lay inside the
// image a texture move had made a moment before, while the frame before it traced. Each takes a fresh
// slot instead, which no frame uses, written now; its materials' rows point at it from this sync's
// upload, which is ordered after the frames in flight (GpuBarrier::eFrameToWrite); the old slot shows
// the old image until its retire hands it back to the pool, so that image is retired after it.
void Residency::moveSlots(const std::set<ImageKey>& written)
{
  if(written.empty())
    return;
  std::set<std::tuple<TextureId, bool, SamplerKey>> moved;
  for(auto& [slotKey, use] : m_textureSlots)
  {
    const ImageKey image{std::get<0>(slotKey), std::get<1>(slotKey)};
    if(!written.count(image))
      continue;
    const ImageHandle shown = m_images.at(image).image;
    if(use.since == m_gpu.frame())
    {
      // written this frame (a texture's first decode, in the sync that acquired it): no frame has sampled it
      m_gpu.writeTextureDescriptor(use.slot, shown);
      continue;
    }
    uint32_t fresh = 0;
    if(!m_texturePool->createID(fresh))
    {
      // every slot taken: one in use is written again only with no frame in flight
      m_gpu.waitIdle();
      m_gpu.writeTextureDescriptor(use.slot, shown);
      continue;
    }
    m_gpu.writeTextureDescriptor(fresh, shown);  // none: the default image
    m_gpu.retire([&gpu = m_gpu, pool = m_texturePool, s = use.slot] {
      gpu.writeTextureDescriptor(s, {});
      pool->destroyID(s);
    });
    use.slot  = fresh;
    use.since = m_gpu.frame();
    moved.insert(slotKey);
  }
  if(moved.empty())
    return;
  for(const auto& [id, material] : m_materials)
    for(const auto& t : material.textures)
      if(t && moved.count({std::get<0>(*t), std::get<2>(*t), keyOf(std::get<1>(*t))}))
      {
        m_slotsFollowed.insert(material.slot);
        break;
      }
}

// The idle decodes, oldest first, destroyed at retire until the rest fit `budget`
void Residency::trimGrace(uint64_t budget)
{
  if(m_graceBytes <= budget)
    return;
  // the idle decodes, the one let go of longest ago first: sorted once, not looked for once each
  std::vector<decltype(m_decoded)::iterator> idle;
  for(auto it = m_decoded.begin(); it != m_decoded.end(); ++it)
    if(it->second.users == 0)
      idle.push_back(it);
  std::sort(idle.begin(), idle.end(), [](const auto& a, const auto& b) { return a->second.released < b->second.released; });
  for(const auto it : idle)
  {
    if(m_graceBytes <= budget)
      break;
    m_graceBytes -= it->second.info.bytes;
    retireImage(it->second.image, it->second.info.bytes);
    m_decoded.erase(it);
  }
  if(m_graceBytes > budget)  // only idle decodes count, so this can't be
    m_graceBytes = 0;
}

uint64_t Residency::lowerableImageBytes(uint32_t leastExtent) const
{
  uint64_t             bytes = m_graceBytes;
  std::set<TextureKey> seen;  // one image, however many textures are it
  for(const auto& [id, image] : m_images)
  {
    if(!image.image || image.info.levels <= 1 || (image.key && !seen.insert(*image.key).second))
      continue;
    const uint64_t extent = std::max(image.info.width, image.info.height);
    if(extent > leastExtent)
      bytes += image.info.bytes - image.info.bytes * leastExtent * leastExtent / (extent * extent);
  }
  return bytes;
}

Residency::LoweredImages Residency::loweredImages() const
{
  LoweredImages        out;
  std::set<TextureKey> seen;  // one image, however many textures are it
  for(const auto& [id, image] : m_images)
    if(image.image && image.lowered && (!image.key || seen.insert(*image.key).second))
    {
      out.count++;
      out.largest = std::max({out.largest, image.info.width, image.info.height});
    }
  return out;
}

std::set<Residency::ImageKey> Residency::pinnedImages(const RetainedScene& scene) const
{
  std::set<ImageKey> out;
  for(const auto& [id, slot] : m_materials)
    if(const MaterialRecord* record = scene.material(id); record && record->keepFull)
      for(const auto& t : slot.textures)
        if(t)
          out.insert({std::get<0>(*t), std::get<2>(*t)});
  std::set<TextureKey> files;
  for(const ImageKey& id : out)
    if(auto it = m_images.find(id); it != m_images.end() && it->second.key)
      files.insert(*it->second.key);
  for(const auto& [id, image] : m_images)
    if(image.key && files.count(*image.key))
      out.insert(id);
  return out;
}

std::vector<std::pair<MeshId, uint64_t>> Residency::hiddenMeshes(const MemoryLedger* given) const
{
  // (by entity and run: a run shows with its first shown copy, and most show their first)
  std::map<MeshId, bool> shown;
  for(const EntityDraw& d : m_draws)
  {
    if(d.entity.isNone())
      continue;
    for(size_t r = 0; r < d.runs.size(); r++)
    {
      bool any = false;
      for(uint32_t copy = 0; d.shown && !any && copy < d.copies; copy++)
        any = m_instances[d.slot(r, copy)]->shown;
      bool& mesh = shown[d.runs[r].mesh];
      mesh       = mesh || any;
    }
  }
  const MemoryLedger                       own    = given ? MemoryLedger{} : this->ledger();
  const MemoryLedger&                      ledger = given ? *given : own;
  std::vector<std::pair<MeshId, uint64_t>> out;
  for(const MemoryLedger::Mesh& m : ledger.meshes)
    if(const auto it = shown.find(m.mesh); it != shown.end() && !it->second && !m_parked.count(m.mesh))
      out.emplace_back(m.mesh, m.bytes.total());
  return out;
}

std::vector<std::pair<MeshId, uint64_t>> Residency::settleableMeshes(const MemoryLedger* given) const
{
  const MemoryLedger                       own    = given ? MemoryLedger{} : this->ledger();
  const MemoryLedger&                      ledger = given ? *given : own;
  std::vector<std::pair<MeshId, uint64_t>> out;
  // per mesh a drawer draws: whether every drawer of it has been quiet long enough (one pass over them)
  std::map<MeshId, bool> quietOf;
  for(const auto& [key, d] : m_drawers)
  {
    const bool quiet       = d.ran && m_gpu.frame() >= d.writtenAt + m_options.settleQuietFrames;
    const auto [it, first] = quietOf.try_emplace(key.second, quiet);
    if(!first)
      it->second = it->second && quiet;
  }
  // what building its BVHs again compacted frees: from a refittable one already compacted, what is left
  // between the two shares
  std::map<MeshId, uint64_t> bvhFreed;
  for(const std::optional<Prim>& p : m_prims)
    if(p && p->blas && p->refittable)
      bvhFreed[p->mesh] += uint64_t(double(m_gpu.accelBytes(p->blas))
                                    * (1.0 - kCompactedBlasShare / (p->compacted ? kCompactedRefittableBlasShare : 1.0)));
  for(const MemoryLedger::Mesh& m : ledger.meshes)
  {
    const auto mesh = m_meshes.find(m.mesh);
    if(mesh == m_meshes.end() || mesh->second.settled || m_parked.count(m.mesh))
      continue;
    // woken for a change this sync's deforms have still to run: its drawers' writtenAt is from before it
    // settled, so it would look quiet, and settling it again frees what those deforms read
    if(m_wokeThisSync.count(m.mesh))
      continue;
    if(std::any_of(mesh->second.prims.begin(), mesh->second.prims.end(), [](int32_t p) { return p >= 0; }))
      continue;  // a static draw reads what would go
    if(const auto quiet = quietOf.find(m.mesh); quiet != quietOf.end() && quiet->second)
      out.emplace_back(m.mesh, m.bytes.remake + m.bytes.working + m.bytes.unread + bvhFreed[m.mesh]);
  }
  // the largest first, so that few have to wake; what is being edited after everything else
  std::stable_sort(out.begin(), out.end(), [&](const auto& a, const auto& b) {
    const bool liveA = m_live.count(a.first) > 0, liveB = m_live.count(b.first) > 0;
    return liveA != liveB ? liveB : a.second > b.second;
  });
  return out;
}

bool Residency::settlingSoon() const
{
  std::set<MeshId> soon;
  for(const auto& [key, d] : m_drawers)
    if(m_gpu.frame() < d.writtenAt + m_options.settleQuietFrames || !d.ran)
      soon.insert(key.second);
  for(MeshId id : soon)
    if(const auto mesh = m_meshes.find(id); mesh != m_meshes.end() && !mesh->second.settled && !m_parked.count(id)
       && std::none_of(mesh->second.prims.begin(), mesh->second.prims.end(), [](int32_t p) { return p >= 0; }))
      return true;
  return false;
}

void Residency::settle(MeshId id)
{
  const auto it = m_meshes.find(id);
  if(it == m_meshes.end() || it->second.settled)
    return;
  // a static draw reads what would go, and a drawer that hasn't run has nothing yet to draw
  if(std::any_of(it->second.prims.begin(), it->second.prims.end(), [](int32_t p) { return p >= 0; }))
    return;
  bool drawn = false;
  for(const auto& [key, d] : m_drawers)
    if(key.second == id)
    {
      if(!d.ran)
        return;
      drawn = true;
    }
  if(!drawn)
    return;
  MeshGpu& mesh = it->second;
  mesh.settled  = true;
  mesh.hadBase  = std::exchange(mesh.hasBase, false);
  for(BufferHandle* b : {&mesh.positions, &mesh.normals, &mesh.tangents, &mesh.joints, &mesh.weights, &mesh.joints1, &mesh.weights1, &mesh.dualQuatShares,
                         &mesh.cageJoints, &mesh.cageWeights, &mesh.cageJoints1, &mesh.cageWeights1, &mesh.cageShares, &mesh.positionDeltas, &mesh.normalDeltas,
                         &mesh.tangentDeltas})
    retireBuffer(std::exchange(*b, {}));
  retireRefine(mesh);
  for(auto& [key, d] : m_drawers)
  {
    if(key.second != id)
      continue;
    for(BufferHandle* b : {&d.morphedPositions, &d.morphedNormals, &d.morphedTangents, &d.prevPositions})
      retireBuffer(std::exchange(*b, {}));
    if(std::exchange(d.prevInUse, false))
      for(int32_t p : d.prims)
        if(p >= 0)
          m_dirtyPrevPrims.insert(uint32_t(p));
    m_prevResting.erase(key);
    for(int32_t p : d.prims)
      if(p >= 0)
        m_settleBuilds.insert(uint32_t(p));
  }
}

bool Residency::isSettled(MeshId id) const
{
  const auto it = m_meshes.find(id);
  return it != m_meshes.end() && it->second.settled;
}

size_t Residency::settledCount() const
{
  size_t n = 0;
  for(const auto& [id, mesh] : m_meshes)
    n += mesh.settled ? 1 : 0;
  return n;
}

void Residency::wake(const RetainedScene& scene, MeshId id)
{
  const auto it = m_meshes.find(id);
  if(it == m_meshes.end() || !it->second.settled)
    return;
  const MeshRecord* record = scene.mesh(id);
  if(!record)
    return;
  MeshGpu& mesh = it->second;
  mesh.settled  = false;
  m_woke        = true;
  m_wokeThisSync.insert(id);
  makeRefine(*record, mesh);
  if(std::exchange(mesh.hadBase, false))
    ensureBase(*record, id, mesh);
  for(auto& [key, d] : m_drawers)
  {
    if(key.second != id)
      continue;
    makeDeformInputs(*record, mesh, d.skin, d.posed);
    // what the morph writes for the skin to read is gone: both run at the next change of either
    if(d.morph && d.skin)
    {
      const uint64_t n      = mesh.vertexCount;
      const auto     output = [&](BufferHandle& buffer, uint64_t element, const char* name) {
        buffer = m_gpu.createBuffer({.size = n * element, .usage = eBufferStorage, .name = name, .mayFail = true});
      };
      output(d.morphedPositions, sizeof(glm::vec3), "morphed positions");
      if(record->hasNormals())
        output(d.morphedNormals, sizeof(uint32_t), "morphed normals");
      if(!record->tangents.empty())
        output(d.morphedTangents, sizeof(uint32_t), "morphed tangents");
      d.lastWeights.clear();
    }
    // no need to compact what is about to move
    for(int32_t p : d.prims)
      if(p >= 0)
        m_settleBuilds.erase(uint32_t(p));
  }
  if(m_gpu.takeAllocationFailed())
    m_failedMeshes.insert(id);
}

void Residency::wakeWhatChanged(RetainedScene& scene, const std::set<MeshId>& edited)
{
  for(MeshId id : edited)
    wake(scene, id);
  for(MeshId id : std::exchange(m_wakeAsked, {}))
    wake(scene, id);
  for(const auto& [key, d] : m_drawers)
  {
    const auto mesh = m_meshes.find(key.second);
    if(mesh == m_meshes.end() || !mesh->second.settled)
      continue;
    const Entity*     e      = scene.entity(d.entity);
    const MeshRecord* record = scene.mesh(d.mesh);
    if(!e || !e->mesh || !record)
      continue;
    bool changed = d.skin && scene.jointPose(d.entity) != d.lastPose;
    if(d.morph && !changed)
    {
      const std::vector<float>& source = e->mesh->morphWeights.empty() ? record->targetWeights : e->mesh->morphWeights;
      std::vector<float>        weights(d.targetCount, 0.f);
      std::copy_n(source.begin(), std::min<size_t>(source.size(), d.targetCount), weights.begin());
      changed = weights != d.lastWeights;
    }
    if(changed)
      wake(scene, key.second);
  }
}

std::set<Residency::ImageKey> Residency::favouredImages(const RetainedScene& scene) const
{
  std::set<ImageKey> out;
  for(const auto& [id, slot] : m_materials)
    if(const MaterialRecord* record = scene.material(id); record && record->favoured)
      for(const auto& t : slot.textures)
        if(t)
          out.insert({std::get<0>(*t), std::get<2>(*t)});
  std::set<TextureKey> files;
  for(const ImageKey& id : out)
    if(auto it = m_images.find(id); it != m_images.end() && it->second.key)
      files.insert(*it->second.key);
  for(const auto& [id, image] : m_images)
    if(image.key && files.count(*image.key))
      out.insert(id);
  return out;
}

void Residency::residentFits(const RetainedScene& scene, bool onlyLowered, std::vector<ResidentImage>& residents, std::vector<ImageFit>& fits,
                             const std::set<ImageKey>* favouredGiven, const std::set<ImageKey>* pinnedGiven) const
{
  const std::set<ImageKey>  ownFavoured = favouredGiven ? std::set<ImageKey>{} : favouredImages(scene);
  const std::set<ImageKey>  ownPinned   = pinnedGiven ? std::set<ImageKey>{} : pinnedImages(scene);
  const std::set<ImageKey>& favoured    = favouredGiven ? *favouredGiven : ownFavoured;
  const std::set<ImageKey>& pinned      = pinnedGiven ? *pinnedGiven : ownPinned;
  std::set<TextureKey>     seen;  // one image, however many textures are it
  // what the last count wanted of each image, and of each file several may be
  using Bins = std::array<uint64_t, kHitBins>;
  std::map<ImageKey, Bins>   imageHits;
  std::map<TextureKey, Bins> fileHits;
  for(const auto& [material, slot] : m_materials)
    if(const auto hits = m_hits.find(material); hits != m_hits.end())
      for(const auto& t : slot.textures)
        if(t)
        {
          const ImageKey key{std::get<0>(*t), std::get<2>(*t)};
          Bins&          mine  = imageHits[key];
          const auto     image = m_images.find(key);
          Bins*          file  = image != m_images.end() && image->second.key ? &fileHits[*image->second.key] : nullptr;
          for(uint32_t bin = 0; bin < kHitBins; bin++)
          {
            mine[bin] += hits->second.bins[bin];
            if(file)
              (*file)[bin] += hits->second.bins[bin];
          }
        }
  for(const auto& [id, image] : m_images)
  {
    if(!image.image || (onlyLowered && !image.lowered) || (image.key && !seen.insert(*image.key).second))
      continue;
    const TextureRecord* record = scene.texture(id.first);
    if(!record)
      continue;
    if(!std::exchange(image.chainRead, true))
    {
      image.chain = m_gpu.imageChain(imageSourceOf(*record, id.second, 0));
      // none to read, but levels on the GPU: it can come down too. Read before anything lowered it.
      if(!image.chain && image.info.levels > 1)
      {
        image.chain.emplace(ImageChain{.width = image.info.width, .height = image.info.height});
        image.levelsMade = true;
        uint64_t top     = image.info.bytes - image.info.bytes / 4;  // of all the levels, the top three quarters
        for(uint32_t level = 0; level < image.info.levels; level++, top /= 4)
          image.chain->levelBytes.push_back(std::max<uint64_t>(top, 1));
      }
    }
    if(!image.chain)
      continue;
    uint32_t skip = 0;
    while(levelExtent(image.chain->width, skip) > image.info.width && skip + 1 < image.chain->levelBytes.size())
      skip++;
    residents.push_back({id, record, image.key, skip});
    ImageFit& fit = fits.emplace_back(ImageFit{*image.chain, skip, favoured.count(id) > 0, pinned.count(id) > 0});
    fit.wholeOnly = image.levelsMade;
    const Bins* wants = nullptr;
    if(image.key)
    {
      if(const auto it = fileHits.find(*image.key); it != fileHits.end())
        wants = &it->second;
    }
    else if(const auto it = imageHits.find(id); it != imageHits.end())
      wants = &it->second;
    if(wants && m_hitsTotal > 0)
    {
      fit.wanting.emplace();
      for(uint32_t bin = 0; bin < kHitBins; bin++)
        (*fit.wanting)[bin] = float(double((*wants)[bin]) / double(m_hitsTotal));
    }
  }
}

void Residency::setItemDetail(ItemDetail detail)
{
  if(!detail.making)
    m_detailComing = 0;
  m_detail = std::move(detail);
  std::erase_if(m_detail.down, [&](const ItemDetail::Down& d) { return std::find(m_detailAsks.begin(), m_detailAsks.end(), d.item) != m_detailAsks.end(); });
}

namespace {
constexpr double kHitSeen = 0.01;  // of the scene's first hits: less, and an item is as good as out of view
}

std::optional<ItemDetail::Up> Residency::nextDetailUp(uint64_t room, bool unseenToo)
{
  size_t best      = m_detail.up.size();
  double bestShare = -1;
  for(size_t i = 0; i < m_detail.up.size(); i++)
  {
    if(m_detail.up[i].bytes > room)
      continue;
    const std::optional<double> share = hitShare(m_detail.up[i].materials);
    if((unseenToo || !share || *share >= kHitSeen) && share.value_or(0) > bestShare)
    {
      best      = i;
      bestShare = share.value_or(0);
    }
  }
  if(best == m_detail.up.size())
    return std::nullopt;
  const ItemDetail::Up up = m_detail.up[best];
  m_detail.up.erase(m_detail.up.begin() + best);
  return up;
}

void Residency::setMaterialHits(const RetainedScene& scene, std::span<const uint32_t> table)
{
  m_hits.clear();
  m_hitsTotal = 0;
  m_hitsToFollow = true;
  for(const auto& [id, slot] : m_materials)
  {
    if((size_t(slot.slot) + 1) * kHitBins > table.size())
      continue;
    MaterialHits& hits = m_hits[id];
    if(const MaterialRecord* record = scene.material(id))
      hits.owner = record->owner;
    for(uint32_t bin = 0; bin < kHitBins; bin++)
    {
      hits.bins[bin] = table[size_t(slot.slot) * kHitBins + bin];
      m_hitsTotal += hits.bins[bin];
    }
  }
}

uint32_t Residency::materialSlotCount() const
{
  uint32_t count = 0;
  for(const auto& [id, slot] : m_materials)
    count = std::max(count, slot.slot + 1);
  return count;
}

std::optional<double> Residency::hitShare(const std::vector<MaterialId>& materials) const
{
  if(m_hitsTotal == 0 || materials.empty())
    return std::nullopt;
  uint64_t sum = 0;
  for(MaterialId id : materials)
  {
    const auto hits = m_hits.find(id);
    if(hits == m_hits.end())
      return std::nullopt;
    for(uint64_t bin : hits->second.bins)
      sum += bin;
  }
  return double(sum) / double(m_hitsTotal);
}

std::optional<ItemDetail::Up> Residency::followHits(const RetainedScene& scene, int64_t room)
{
  // what the last step did has to show in what is free
  if(!m_hitsToFollow || m_hitsTotal == 0 || !m_decodeQueue.empty() || !m_decoding.empty() || m_detailComing > 0 || *m_retiring > 0)
    return std::nullopt;
  const uint64_t free = uint64_t(std::max<int64_t>(room, 0));
  constexpr uint64_t kAtATime = uint64_t(256) << 20;  // what it decodes shows in the memory before the next
  if(raiseImages(scene, std::min(free, kAtATime), 0, true) > 0)
    return std::nullopt;
  if(std::optional<ItemDetail::Up> up = nextDetailUp(free, false))
    return up;
  m_hitsToFollow = giveWayForHits(scene, uint64_t(std::max<int64_t>(-room, 0)));
  return std::nullopt;
}

bool Residency::giveWayForHits(const RetainedScene& scene, uint64_t shortBy)
{
  std::vector<ResidentImage> residents;
  std::vector<ImageFit>      fits;
  residentFits(scene, false, residents, fits);
  std::vector<uint32_t> wanted;
  for(const ImageFit& fit : fits)
    wanted.push_back(levelsToSkip(fit.chain.width, fit.chain.height, uint32_t(fit.chain.levelBytes.size()), m_gpu.maxImageExtent()));
  if(lowerForExchange(fits, wanted, kLeastImageExtent, kFitStep, shortBy) > 0)
  {
    std::string which;
    for(size_t r = 0; r < residents.size(); r++)
      if(fits[r].skip > residents[r].skip)
      {
        m_decodeQueue.push_back({residents[r].image, imageSourceOf(*residents[r].record, residents[r].image.second, fits[r].extent()),
                                 residents[r].key, true, true, fits[r].skip - residents[r].skip});
        which += (which.empty() ? "" : ", ") + residents[r].record->name + " " + std::to_string(fits[r].extent());
      }
    m_notices.push_back("what first hits want back makes room: " + which);
    return true;
  }
  // an item likewise: the one down that rays reach most, and the one not that they reach least
  double most  = kHitSeen;
  bool   found = false;
  for(const ItemDetail::Up& up : m_detail.up)
    if(const std::optional<double> share = hitShare(up.materials); share && *share >= most)
    {
      most  = *share;
      found = true;
    }
  if(!found)
    return false;
  size_t                  first = 0, last = 0;
  const std::vector<DetailStep> steps = detailSteps(first, last);
  const DetailStep*       least = nullptr;
  double                  leastShare = most / 2;
  for(const DetailStep& step : steps)
    if(const std::optional<double> share = hitShare(step.down->materials); share && !step.down->selected && !step.down->pinned && *share < leastShare)
    {
      least      = &step;
      leastShare = *share;
    }
  if(!least)
    return false;
  const uint64_t item = least->down->item;
  m_detailAsks.push_back(item);
  m_detailComing += least->bytes;
  std::erase_if(m_detail.down, [&](const ItemDetail::Down& d) { return d.item == item; });
  return true;
}

std::vector<Residency::DetailStep> Residency::detailSteps(size_t& first, size_t& last, const MemoryLedger* given) const
{
  std::vector<DetailStep> out;
  first = last = 0;
  if(m_detail.down.empty())
    return out;
  std::map<MeshId, uint64_t> held;
  const MemoryLedger         own    = given ? MemoryLedger{} : this->ledger();
  const MemoryLedger&        ledger = given ? *given : own;
  for(const MemoryLedger::Mesh& m : ledger.meshes)
    held[m.mesh] = m.bytes.total();
  for(const ItemDetail::Down& d : m_detail.down)
  {
    double freed = 0;
    for(const auto& [mesh, share] : d.meshes)
      if(const auto it = held.find(mesh); it != held.end())
        freed += double(it->second) * (1.0 - double(share));
    if(freed >= double(m_options.leastDetailStep))
      out.push_back({&d, uint64_t(freed)});
  }
  // what is freed for what rays lose, as images come down (ImageFit::weight); and what none reach before the rest
  constexpr double kUnseen = 1.0 / 1024;
  const auto weigh = [&](const DetailStep& s) {
    const std::optional<double> share = hitShare(s.down->materials);
    return share ? double(s.bytes) / std::max(*share, kUnseen) : double(s.bytes);
  };
  const auto unseen = [&](const DetailStep& s) {
    const std::optional<double> share = hitShare(s.down->materials);
    return share && *share < kUnseen && !s.down->selected && !s.down->pinned;
  };
  std::stable_sort(out.begin(), out.end(), [&](const DetailStep& a, const DetailStep& b) {
    if(a.down->pinned != b.down->pinned)
      return b.down->pinned;
    if(a.down->selected != b.down->selected)
      return b.down->selected;
    return weigh(a) > weigh(b);
  });
  first = size_t(std::count_if(out.begin(), out.end(), unseen));
  last  = size_t(std::count_if(out.begin(), out.end(), [](const DetailStep& s) { return s.down->pinned; }));
  return out;
}

uint32_t Residency::raiseImages(const RetainedScene& scene, uint64_t room, uint32_t upToExtent, bool onlyWhatHitsWant)
{
  std::vector<ResidentImage> residents;
  std::vector<ImageFit>      fits;
  residentFits(scene, true, residents, fits);
  std::vector<uint32_t> full, wanted;
  for(const ImageFit& fit : fits)
  {
    const uint32_t levels = uint32_t(fit.chain.levelBytes.size());
    full.push_back(levelsToSkip(fit.chain.width, fit.chain.height, levels, m_gpu.maxImageExtent()));
    wanted.push_back(upToExtent ? std::max(full.back(), levelsToSkip(fit.chain.width, fit.chain.height, levels, upToExtent)) : full.back());
    if(onlyWhatHitsWant)
    {
      uint32_t missed = fit.skip;
      while(fit.wanting && missed > wanted.back() && fit.lossWithout(missed - 1) >= kLeastHitLoss)
        missed--;
      wanted.back() = missed;
    }
  }
  // one whose decode is on its way already stays: what it comes back as shows in the memory first
  for(size_t i = 0; i < residents.size(); i++)
    if(decodingNow(residents[i].image, residents[i].key))
      wanted[i] = fits[i].skip;
  raiseToFit(fits, wanted, room);
  uint32_t    raised = 0;
  std::string which;
  for(size_t i = 0; i < residents.size(); i++)
    if(fits[i].skip < residents[i].skip)
    {
      m_decodeQueue.push_back({residents[i].image, imageSourceOf(*residents[i].record, residents[i].image.second, fits[i].extent()),
                               residents[i].key, fits[i].skip > full[i], true});
      raised++;
      which += (which.empty() ? "" : ", ") + residents[i].record->name + " " + std::to_string(fits[i].extent());
    }
  if(raised > 0)
    m_notices.push_back("with room, textures raised: " + which);
  return raised;
}

uint32_t Residency::bringBack(const RetainedScene& scene, uint64_t room)
{
  uint32_t brought = 0;
  // images first: a copy is nothing
  std::set<TextureKey> seen;
  for(const auto& [id, image] : m_images)
  {
    if(!image.image || !m_gpu.imageSpilled(image.image) || image.info.bytes > room || (image.key && !seen.insert(*image.key).second))
      continue;
    const TextureRecord* record = scene.texture(id.first);
    if(!record)
      continue;
    QueuedDecode q{id, imageSourceOf(*record, id.second, 0), image.key, image.lowered, true};
    q.moveOnly = true;
    m_decodeQueue.push_back(std::move(q));
    room -= image.info.bytes;
    brought++;
  }
  if(brought)
    return brought;
  // then one mesh, the largest that fits: it is made again. The meshes with a stream or a BVH spilled,
  // found in one pass over the meshes, drawers and prims
  std::set<MeshId> spilled;
  for(const auto& [id, mesh] : m_meshes)
    for(BufferHandle b : {mesh.positions, mesh.normals, mesh.tangents, mesh.uv0, mesh.uv1, mesh.colors, mesh.masks})
      if(m_gpu.bufferSpilled(b))
      {
        spilled.insert(id);
        break;
      }
  for(const auto& [key, d] : m_drawers)
    if(!spilled.count(key.second))
      for(BufferHandle b : {d.positions, d.normals, d.tangents})
        if(m_gpu.bufferSpilled(b))
        {
          spilled.insert(key.second);
          break;
        }
  for(const std::optional<Prim>& prim : m_prims)
    if(prim && !spilled.count(prim->mesh) && m_gpu.accelSpilled(prim->blas))
      spilled.insert(prim->mesh);
  if(spilled.empty())
    return 0;
  const MemoryLedger ledger = this->ledger();
  MeshId             best;
  uint64_t           bestBytes = 0;
  for(const MemoryLedger::Mesh& m : ledger.meshes)
    if(m.bytes.total() <= room && m.bytes.total() > bestBytes && spilled.count(m.mesh) && m_meshes.count(m.mesh))
    {
      best      = m.mesh;
      bestBytes = m.bytes.total();
    }
  if(best.isNone())
    return 0;
  m_bringBack.insert(best);
  m_parkedChanged = true;
  return 1;
}

std::string Residency::nextToGo(const RetainedScene& scene) const
{
  if(m_graceBytes > 0)
    return "textures nothing is using";
  const MemoryLedger                             ledger = this->ledger();  // once, for each step below
  const std::vector<std::pair<MeshId, uint64_t>> hidden = hiddenMeshes(&ledger);
  if(!hidden.empty())
  {
    const auto largest = std::max_element(hidden.begin(), hidden.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    const MeshRecord* record = scene.mesh(largest->first);
    return "a hidden item" + (record && !record->name.empty() ? ": " + record->name : std::string());
  }
  const std::vector<std::pair<MeshId, uint64_t>> settleable = settleableMeshes(&ledger);
  if(!settleable.empty())
  {
    const MeshRecord* record = scene.mesh(settleable.front().first);
    return "what lets " + (record && !record->name.empty() ? record->name : std::string("an item")) + " be edited at once";
  }
  std::vector<ResidentImage> residents;
  std::vector<ImageFit>      fits;
  residentFits(scene, false, residents, fits);
  const std::vector<ImageFit> before = fits;
  size_t                      detailFirst = 0, detailLast = 0;
  const std::vector<DetailStep> steps     = detailSteps(detailFirst, detailLast, &ledger);
  std::vector<uint64_t>         detailBytes;
  for(const DetailStep& step : steps)
    detailBytes.push_back(step.bytes);
  const FitPlan plan = planToFit(1, {.images = fits, .leastExtent = kLeastImageExtent, .detail = detailBytes, .detailLast = detailLast, .detailAfter = kDetailAfterExtent, .detailFirst = detailFirst});
  for(size_t i = 0; i < fits.size(); i++)
    if(fits[i].skip != before[i].skip)
      return residents[i].record->name + " at " + std::to_string(before[i].extent());
  if(!plan.detail.empty())
    return "the detail of " + steps[plan.detail.front()].down->name;
  return {};
}

// The queued images made to fit the GPU memory left, read from their chains before anything is
// decoded. Where they don't fit: the idle decodes go first, then top levels, the largest first, of
// these and of what is resident (decoded again, smaller, in this batch). Geometry made resident this
// sync already counts, as it allocates first, so a scene that grew past the budget comes back under
// it this way with nothing queued at all. `slack`: as much again is left free.
void Residency::fitQueuedToMemory(const RetainedScene& scene, uint64_t slack)
{
  const std::optional<int64_t> headroom = m_gpu.imageHeadroom();
  if(!headroom)
    return;
  std::vector<ImageFit> fits;
  std::vector<size_t>   queued;  // the queue's entry of each of fits
  uint64_t              need = 0;
  for(size_t i = 0; i < m_decodeQueue.size(); i++)
    // what comes down frees room rather than taking it
    if(std::optional<ImageChain> chain = m_decodeQueue[i].dropLevels > 0 ? std::nullopt : chainOf(m_decodeQueue[i]))
    {
      const uint32_t levels = uint32_t(chain->levelBytes.size());
      const uint32_t skip   = levelsToSkip(chain->width, chain->height, levels, m_decodeQueue[i].source.maxExtent);
      fits.push_back({std::move(*chain), skip});
      need += fits.back().bytes();
      queued.push_back(i);
    }
  // what is decoding takes its memory when it is made, as it is
  for(const auto& [ticket, q] : m_decoding)
    need += q.chainBytes;
  const int64_t room = *headroom - int64_t(slack);
  if(int64_t(need) <= room)
    return;
  // with nothing new waiting, a step: the memory is read again before the next
  uint64_t wanted = uint64_t(int64_t(need) - room);
  if(queued.empty())
    wanted = std::min(wanted, kFitStep);
  // what is being made will free this before long
  wanted -= std::min(wanted, m_detailComing);

  const size_t               queuedFits = fits.size();
  const std::set<ImageKey>   favoured   = favouredImages(scene), pinned = pinnedImages(scene);
  for(size_t f = 0; f < queuedFits; f++)
  {
    fits[f].favoured = favoured.count(m_decodeQueue[queued[f]].image) > 0;
    fits[f].pinned   = pinned.count(m_decodeQueue[queued[f]].image) > 0;
  }
  std::vector<ResidentImage> residents;
  residentFits(scene, false, residents, fits, &favoured, &pinned);

  const MemoryLedger                             ledger = this->ledger();  // once, for each step below
  const std::vector<std::pair<MeshId, uint64_t>> hidden = hiddenMeshes(&ledger);
  std::vector<uint64_t>                          hiddenBytes;
  for(const auto& [mesh, bytes] : hidden)
    hiddenBytes.push_back(bytes);
  const std::vector<std::pair<MeshId, uint64_t>> settleable = settleableMeshes(&ledger);
  std::vector<uint64_t>                          settleBytes;
  for(const auto& [mesh, bytes] : settleable)
    settleBytes.push_back(bytes);
  size_t                        detailFirst = 0, detailLast = 0;
  const std::vector<DetailStep> steps       = detailSteps(detailFirst, detailLast, &ledger);
  std::vector<uint64_t>         detailBytes;
  for(const DetailStep& step : steps)
    detailBytes.push_back(step.bytes);
  // with nothing new waiting for the room, what would show waits for what is about to settle, which won't. For
  // as long as settling takes: then on, for a while, a clip that never goes quiet doesn't hold it up again.
  const uint64_t frame = m_gpu.frame();
  if(!m_heldForSettleSince || frame >= *m_heldForSettleSince + 4 * m_options.settleQuietFrames)
    m_heldForSettleSince = frame;
  const bool hold = queued.empty() && frame < *m_heldForSettleSince + m_options.settleQuietFrames && settlingSoon();
  const FitPlan plan = planToFit(wanted, {.idleBytes = m_graceBytes, .hidden = hiddenBytes, .settle = settleBytes, .images = hold ? std::span<ImageFit>{} : std::span<ImageFit>(fits),
                                          .leastExtent = kLeastImageExtent, .detail = hold ? std::span<const uint64_t>{} : std::span<const uint64_t>(detailBytes),
                                          .detailLast = hold ? 0 : detailLast, .detailAfter = kDetailAfterExtent, .detailFirst = hold ? 0 : detailFirst});
  trimGrace(m_graceBytes - plan.idle);
  {
    std::set<uint64_t> asked;
    for(size_t i : plan.detail)
    {
      asked.insert(steps[i].down->item);
      m_detailAsks.push_back(steps[i].down->item);
      m_detailComing += steps[i].bytes;
    }
    std::erase_if(m_detail.down, [&](const ItemDetail::Down& d) { return asked.count(d.item) > 0; });  // `steps` read them: not before here
  }
  for(size_t i : plan.settled)
    settle(settleable[i].first);
  for(size_t i : plan.hidden)
  {
    m_letGoHidden.insert(hidden[i].first);
    m_parked.insert(hidden[i].first);
    m_parkedChanged = true;
  }
  const uint64_t freed = plan.freed();
  uint32_t       lowered = 0, largest = 0;
  std::string    which;  // for the log: each one's name and long edge, favoured ones marked
  const auto     noteLowered = [&](const std::string& name, const ImageFit& fit) {
    lowered++;
    largest = std::max(largest, fit.extent());
    which += (which.empty() ? "" : ", ") + name + " " + std::to_string(fit.extent()) + (fit.favoured ? "*" : "");
  };
  for(size_t f = 0; f < queuedFits; f++)
  {
    QueuedDecode& q = m_decodeQueue[queued[f]];
    if(fits[f].skip > levelsToSkip(fits[f].chain.width, fits[f].chain.height, uint32_t(fits[f].chain.levelBytes.size()), q.source.maxExtent))
    {
      q.source.maxExtent = fits[f].extent();
      q.lowered          = true;
      noteLowered(std::string(q.source.name), fits[f]);
    }
  }
  for(size_t r = 0; r < residents.size(); r++)
  {
    const ImageFit& fit = fits[queuedFits + r];
    if(fit.skip <= residents[r].skip)
      continue;
    m_decodeQueue.push_back({residents[r].image, imageSourceOf(*residents[r].record, residents[r].image.second, fit.extent()),
                             residents[r].key, true, true, fit.skip - residents[r].skip});
    noteLowered(residents[r].record->name, fit);
  }
  m_imageCounts.lowered += lowered;
  if(lowered > 0)
    m_notices.push_back("to fit GPU memory, " + std::to_string(lowered) + " textures lowered to " + std::to_string(largest)
                        + " or less; " + std::to_string(freed >> 20) + " MB freed of the " + std::to_string(wanted >> 20) + " MB wanted: " + which);
  if(lowered > 0 && !std::exchange(m_noticedLowered, true))
    m_userNotices.push_back("GPU memory is nearly full, so textures are being lowered to fit. They come back by themselves when there is room.");
}

bool Residency::decodingNow(const ImageKey& image, const std::optional<TextureKey>& key) const
{
  for(const auto& [ticket, q] : m_decoding)
    if(sameImage(q, image, key))
      return true;
  return false;
}

const std::optional<ImageChain>& Residency::chainOf(QueuedDecode& q)
{
  if(!q.chain)
    q.chain = m_gpu.imageChain(q.source);
  return *q.chain;
}

void Residency::cancelDecodesOf(const QueuedDecode& q)
{
  for(auto it = m_decoding.begin(); it != m_decoding.end();)
    if(sameImage(it->second, q.image, q.key))
    {
      m_gpu.cancelDecode(it->first);
      m_decodingBytes -= std::min(m_decodingBytes, it->second.staged);
      it = m_decoding.erase(it);
    }
    else
      ++it;
}

// The queued images begun on the backend's workers, and those it has decoded made into images, handed
// to every texture that is that image and written to their slots: the render thread never waits for a
// decode (a 4096 JPEG is a few hundred milliseconds), and the image a texture shows meanwhile stays, the
// default one before its first. What only comes down, or only moves, is copied in this frame. One
// nothing took meanwhile goes to grace; an unreadable one leaves the default image and is tried again
// at its next acquisition.
// A queued decode's source is spans over the store's record, and an entry past decodeBatchBytes waits for
// later syncs while the store lets go of a record with its last reference (a prop removed, another file
// opened). So before anything of the queue is read, each entry is pointed again at a record in use: its own
// texture's, else one that is the same image (its key). One with neither goes, and with it the shared decode
// it would have made that nothing uses or decodes now, which a texture taking that key later would otherwise
// wait on for ever. Without a scene (clear) every entry goes: the next scene's handles may name other records.
void Residency::rebindQueuedDecodes(const RetainedScene* scene)
{
  const auto inUse = [&](const ImageKey& id) -> const TextureRecord* {
    return scene && m_images.count(id) ? scene->texture(id.first) : nullptr;
  };
  std::vector<QueuedDecode> kept;
  kept.reserve(m_decodeQueue.size());
  for(QueuedDecode& q : m_decodeQueue)
  {
    const TextureRecord* record = inUse(q.image);
    if(!record && q.key)
      for(const auto& [id, image] : m_images)
        if(image.key == q.key && (record = inUse(id)))
        {
          q.image = id;
          break;
        }
    if(record)
    {
      q.source.bytes  = record->bytes;
      q.source.pixels = record->pixels;
      kept.push_back(std::move(q));
    }
    else if(q.key)
      if(const auto it = m_decoded.find(*q.key);
         it != m_decoded.end() && !it->second.image && it->second.users == 0 && !decodingNow(q.image, q.key))
        m_decoded.erase(it);
  }
  m_decodeQueue = std::move(kept);
}

Residency::DecodesLanded Residency::decodeQueued(const RetainedScene& scene, bool sceneGrew)
{
  rebindQueuedDecodes(&scene);
  const std::optional<uint64_t> slack = std::exchange(m_fitSlack, std::nullopt);
  const bool                    ready = m_gpu.decodesReady();
  if(m_decodeQueue.empty() && !sceneGrew && !slack && !ready)
    return {};
  fv::timing::Accum time("textures queued, fitted and made");
  if(!m_decodeQueue.empty() || sceneGrew || slack)
    fitQueuedToMemory(scene, slack.value_or(0));
  if(m_decodeQueue.empty() && !ready)
    return {};

  DecodesLanded      landed;
  std::set<ImageKey> written;
  // the images replaced, retired once their slots are (moveSlots): a slot shows its image until its retire
  std::vector<std::pair<ImageHandle, uint64_t>> replacedImages;
  bool                                          restored = false;
  uint32_t                                      refused  = 0;
  const auto                                    noted    = [&](const QueuedDecode& q, ImageHandle made, const ImageInfo& info) {
    landed.replaced |= q.replaces;
    landed.arrived |= !q.replaces && made;
    restored |= q.replaces && !q.lowered;
    refused += !q.replaces && info.outOfMemory;
  };
  // What an image showed goes once its slots have moved: a size it was lowered to, or the same image
  // decoded twice (let go of and taken again while its first decode ran)
  // the textures' images by the key they share, made at the first decode for a key that lands: not a
  // look through every image for each one
  std::optional<std::map<TextureKey, std::vector<ImageKey>>> byKey;
  const auto install = [&](const QueuedDecode& q, ImageHandle made, const ImageInfo& info) {
    if(q.key)
    {
      auto decoded = m_decoded.find(*q.key);
      if(decoded == m_decoded.end())  // let go of meanwhile, and trimmed from grace
      {
        retireImage(made, info.bytes);
        return;
      }
      if(!made && decoded->second.image)
        return;  // it keeps the image it has
      noted(q, made, info);
      if(!byKey)
      {
        byKey.emplace();
        for(const auto& [id, image] : m_images)
          if(image.key)
            (*byKey)[*image.key].push_back(id);
      }
      if(const auto sharing = byKey->find(*q.key); sharing != byKey->end())
        for(const ImageKey& id : sharing->second)
          if(const auto it = m_images.find(id); it != m_images.end() && it->second.key == q.key)
          {
            ImageGpu& image = it->second;
            image.image     = made;
            image.info      = info;
            image.lowered   = q.lowered;
            if(!made)
              image.key.reset();
            written.insert(id);
          }
      if(!made)
      {
        m_decoded.erase(decoded);
        return;
      }
      DecodedImage& d = decoded->second;
      if(d.image)
      {
        replacedImages.emplace_back(d.image, d.info.bytes);
        if(d.users == 0)
          m_graceBytes -= std::min(m_graceBytes, d.info.bytes);
      }
      d.image   = made;
      d.info    = info;
      d.lowered = q.lowered;
      if(d.users == 0)
        m_graceBytes += info.bytes;
    }
    else if(auto image = m_images.find(q.image); image != m_images.end() && !image->second.key)
    {
      if(!made && image->second.image)
        return;  // it keeps the image it has
      noted(q, made, info);
      if(image->second.image)
        replacedImages.emplace_back(image->second.image, image->second.info.bytes);
      image->second.image   = made;
      image->second.info    = info;
      image->second.lowered = q.lowered;
      written.insert(q.image);
    }
    else
      retireImage(made, info.bytes);
  };

  // what only comes down, or only moves, is copied from what it is, with nothing read or decoded; one
  // that comes down undoes a raise still decoding, which a move doesn't
  std::vector<QueuedDecode> decoding;
  for(QueuedDecode& q : m_decodeQueue)
  {
    const auto image = q.dropLevels || q.moveOnly ? m_images.find(q.image) : m_images.end();
    ImageInfo  info;
    if(const ImageHandle copy = image != m_images.end() ? m_gpu.copyImageLevels(image->second.image, q.dropLevels, info) : ImageHandle{})
    {
      if(q.dropLevels)
        cancelDecodesOf(q);
      install(q, copy, info);
      m_imageCounts.copied++;
    }
    else if(!q.moveOnly)
      decoding.push_back(std::move(q));
  }
  // What decodes at once is bounded (ResidencyOptions::decodeBatchBytes), the rest waiting in the queue, in
  // order: by its chain's levels from the first kept where the header says, else its texels as given or as
  // sized. The first always begins when none is decoding.
  const auto stagedBytes = [&](QueuedDecode& q, uint64_t& chainBytes) -> uint64_t {
    chainBytes                = 0;
    const ImageSource& source = q.source;
    if(const std::optional<ImageChain>& chain = chainOf(q))
    {
      for(size_t l = levelsToSkip(chain->width, chain->height, uint32_t(chain->levelBytes.size()), source.maxExtent); l < chain->levelBytes.size(); l++)
        chainBytes += chain->levelBytes[l];
      return chainBytes;
    }
    if(!source.pixels.empty())
      return uint64_t(source.pixels.size()) * 4 / 3;
    if(source.width > 0 && source.height > 0)
      return uint64_t(source.width) * uint64_t(source.height) * 4 * 4 / 3;
    return uint64_t(64) << 20;  // nothing says: about a 4096 texture's
  };
  std::vector<QueuedDecode> later;
  for(QueuedDecode& q : decoding)
  {
    uint64_t       chainBytes = 0;
    const uint64_t bytes      = later.empty() ? stagedBytes(q, chainBytes) : 0;
    if(!later.empty() || (!m_decoding.empty() && m_decodingBytes + bytes > m_options.decodeBatchBytes))
    {
      later.push_back(std::move(q));
      continue;
    }
    cancelDecodesOf(q);
    q.staged     = bytes;
    q.chainBytes = chainBytes;
    m_decodingBytes += bytes;
    const uint64_t ticket = m_gpu.startDecode(q.source);
    m_decoding.emplace(ticket, std::move(q));
  }
  m_decodeQueue = std::move(later);
  // and those done made, as many as a sync stages: what of the decodes is still the render thread's
  std::optional<fv::timing::Accum> timeMade;
  if(ready)
    timeMade.emplace("textures made from their decodes");
  const std::vector<GpuBackend::MadeImage> made = m_gpu.takeDecodes(std::min(m_options.madeBytes, m_options.decodeBatchBytes));
  for(const GpuBackend::MadeImage& m : made)
  {
    auto it = m_decoding.find(m.ticket);
    if(it == m_decoding.end())  // a backend makes none it was told to cancel
    {
      retireImage(m.image, m.info.bytes);
      continue;
    }
    const QueuedDecode q = std::move(it->second);
    m_decoding.erase(it);
    m_decodingBytes -= std::min(m_decodingBytes, q.staged);
    install(q, m.image, m.info);
  }
  m_imageCounts.decoded += uint32_t(made.size());
  moveSlots(written);
  for(const auto& [image, bytes] : replacedImages)
    retireImage(image, bytes);
  m_imageCounts.refused += refused;
  if(restored && loweredImages().count == 0 && std::exchange(m_noticedLowered, false))
    m_userNotices.push_back("GPU memory has room again: the textures are back to full size.");
  if(refused > 0)
  {
    m_notices.push_back(std::to_string(refused) + " textures did not fit in GPU memory");
    if(!std::exchange(m_noticedRefused, true))
      m_userNotices.push_back("GPU memory is full: some textures could not be loaded and are drawn without their image.");
  }
  return landed;
}

void Residency::setTextureGrace(uint64_t bytes)
{
  m_options.textureGraceBytes = bytes;
  trimGrace(bytes);
}

// Materials whose payload was edited take the textures it now samples (the new ones first, so the
// ones kept are not let go of in between).
void Residency::syncMaterials(RetainedScene& scene, const std::set<MaterialId>& edited, SyncResult& result)
{
  for(MaterialId id : edited)
  {
    m_heldMaterials.erase(id);
    auto                  it     = m_materials.find(id);
    const MaterialRecord* record = scene.material(id);
    if(it == m_materials.end() || !record || it->second.rev == record->rev)
      continue;
    // (with its water, as the store counts it: a water material needs the variant that draws water)
    if(m_shaderFeatures && !m_shaderFeatures->isSupersetOf(nvvkgltf::detectMaterialFeatures(record->payload, record->water != nullptr)))
    {
      m_heldMaterials.insert(id);  // tried again each sync
      continue;
    }
    MaterialSlot before = it->second;
    acquireMaterialTextures(scene, id, it->second);
    releaseMaterialTextures(before);
    it->second.rev = record->rev;
    m_dirtyMaterials.insert(it->second.slot);
    result.changed = true;
  }
}

// The changed material slots converted, each into its own span of the texture-info table (a hole
// as the default material), and uploaded: their rows and spans, or both tables whole when one had to
// be made again (m_tablesMoved) or the spans were repacked. Notes whether a material's draw bits
// changed (m_bitsChanged), and the slots whose emitter weight changed (m_relitSlots): a texture that
// landed with another mean than the one it stood in with.
void Residency::writeMaterials(const RetainedScene& scene)
{
  m_spansRepacked = false;
  m_shadeMaterials.resize(m_materialHighWater);
  const std::set<uint32_t>                dirty = std::exchange(m_dirtyMaterials, {});
  std::vector<std::pair<uint32_t, glm::vec3>> lit;  // a repack moves no mean: the dirty slots are the ones to compare
  for(uint32_t s : dirty)
    if(s < m_materialHighWater)
    {
      lit.emplace_back(s, nvvkgltf::emitterSelectionRadiance(m_shadeMaterials[s]));
      convertMaterial(scene, s);
    }
  if(m_spansRepacked)  // every live span moved: every row names its texture infos again
    for(uint32_t s = 0; s < m_materialHighWater; s++)
      convertMaterial(scene, s);
  for(const auto& [s, before] : lit)
    if(nvvkgltf::emitterSelectionRadiance(m_shadeMaterials[s]) != before)
      m_relitSlots.insert(s);

  const auto table = [&](BufferHandle& buffer, uint64_t bytes, const char* name) {
    if(!buffer || m_gpu.bufferSize(buffer) < bytes)
    {
      retireBuffer(buffer);
      buffer = m_gpu.createBuffer({.size = std::bit_ceil(std::max<uint64_t>(bytes, 256)), .usage = eBufferStorage, .name = name});
      return true;
    }
    return false;
  };
  constexpr uint64_t kRow      = sizeof(shaderio::GltfShadeMaterial);
  constexpr uint64_t kInfo     = sizeof(shaderio::GltfTextureInfo);
  const bool         rowsMade  = table(m_materialTable, m_shadeMaterials.size() * kRow, "materials");
  const bool         infosMade = table(m_textureInfoTable, m_textureInfos.size() * kInfo, "texture infos");
  m_tablesMoved |= rowsMade || infosMade;
  if(rowsMade || m_spansRepacked)
    m_gpu.upload(m_materialTable, 0, std::as_bytes(std::span(m_shadeMaterials)));
  if(infosMade || m_spansRepacked)
    m_gpu.upload(m_textureInfoTable, 0, std::as_bytes(std::span(m_textureInfos)));
  for(uint32_t s : dirty)
  {
    if(s >= m_materialHighWater)
      continue;
    if(!rowsMade && !m_spansRepacked)
      m_gpu.upload(m_materialTable, s * kRow, std::as_bytes(std::span(&m_shadeMaterials[s], 1)));
    const std::optional<MaterialState>& state = m_materialStates[s];
    if(!infosMade && !m_spansRepacked && state && state->spanCount)
      m_gpu.upload(m_textureInfoTable, state->span * kInfo,
                   std::as_bytes(std::span(m_textureInfos).subspan(state->span, state->spanCount)));
  }
}

// One material slot's row and span from its state: the texture slot table its textures resolve
// through, the span sized to its texture infos (placed again when that changed; the old one freed
// at retire), the row naming them there
void Residency::convertMaterial(const RetainedScene& scene, uint32_t s)
{
  std::optional<MaterialState>&          state = m_materialStates[s];
  std::vector<shaderio::GltfTextureInfo> infos;
  if(!state)
  {
    m_shadeMaterials[s] = nvvkgltf::MaterialCache::convertOne(fv::mat::Material{}, {}, 0, infos);
    return;
  }
  const MaterialRecord* record = scene.material(state->material);
  const MaterialSlot&   slot   = m_materials.at(state->material);
  if(!m_heldMaterials.count(state->material))  // a held edit: the payload its row has, over the textures it holds
    state->payload = record ? record->payload : fv::mat::Material{};
  state->features                   = nvvkgltf::detectMaterialFeatures(state->payload, record && record->water != nullptr);
  nvvkgltf::TextureSlotTable& table = state->slots;
  table                             = {};
  const size_t n                    = slot.textures.size();
  table.samplerSlots.assign(n, 0);
  table.twoChannelSource.assign(n, 0);
  table.cookedMips.assign(n, 0);
  table.meanLuminance.assign(n, -1.f);
  table.slopeVariance.assign(n, -1.f);
  table.gpuIndex.assign(n, -1);
  for(size_t i = 0; i < n; i++)
  {
    if(!slot.textures[i])
      continue;
    const auto& [texture, sampler, srgb] = *slot.textures[i];
    const ImageGpu& image                = m_images.at({texture, srgb});
    table.gpuIndex[i]                    = int(m_textureSlots.at({texture, srgb, keyOf(sampler)}).slot);
    table.samplerSlots[i]          = int(m_samplerSlots.at(keyOf(sampler)).slot);
    table.twoChannelSource[i]      = image.info.twoChannel ? 1 : 0;
    table.cookedMips[i]            = image.info.storedLevels ? 1 : 0;
    table.meanLuminance[i]         = image.info.meanLuminance;
    table.slopeVariance[i]         = image.info.slopeVariance;
  }
  const nvvkgltf::MaterialBits before = state->bits;
  state->bits                         = nvvkgltf::materialBits(state->payload);
  m_bitsChanged |= state->bits != before;

  const auto convertOne = [&](const nvvkgltf::TextureSlotTable& with, uint32_t span) {
    shaderio::GltfShadeMaterial made = nvvkgltf::MaterialCache::convertOne(state->payload, with, span, infos);
    if(record && record->lightsNothing)
      made.emissiveLightScale = 0.f;
    return made;
  };
  // converted where its span is; again only when it needs another number of texture infos, at its new span
  shaderio::GltfShadeMaterial row = convertOne(table, state->span);
  const uint32_t              count = uint32_t(infos.size());
  state->texturesDropped            = false;
  if(count != state->spanCount)
  {
    freeSpan(state->span, state->spanCount);
    state->span = state->spanCount = 0;
    if(count && !placeSpan(count, state->span))
    {
      // no room below the limit even repacked: drawn without its textures, never a wrapped index
      // once, though a repack converts it a second time in the same sync
      std::string notice = "the texture-info table is full (" + std::to_string(m_options.textureInfoLimit - 1)
                           + " entries): material '" + state->payload.name + "' is drawn without its textures";
      if(std::find(m_notices.begin(), m_notices.end(), notice) == m_notices.end())
        m_notices.push_back(std::move(notice));
      state->texturesDropped             = true;
      nvvkgltf::TextureSlotTable dropped = table;
      dropped.gpuIndex.assign(std::max<size_t>(n, 1), -1);
      infos.clear();
      m_shadeMaterials[s] = convertOne(dropped, 0);
      return;
    }
    state->spanCount = count;
    infos.clear();
    row = convertOne(table, state->span);
  }
  m_shadeMaterials[s] = row;
  if(m_textureInfos.size() < size_t(state->span) + count)
    m_textureInfos.resize(size_t(state->span) + count);
  std::copy(infos.begin(), infos.end(), m_textureInfos.begin() + state->span);
}

// A span of `count` entries; when the pool has no room, every live span is placed again from entry
// 1 once (a repack: both tables uploaded whole) and it is tried again
bool Residency::placeSpan(uint32_t count, uint32_t& start)
{
  if(m_textureInfoPool->createRangeID(start, count))
    return true;
  if(m_spansRepacked)
    return false;
  repackSpans();
  return m_textureInfoPool->createRangeID(start, count);
}

void Residency::repackSpans()
{
  m_spansRepacked   = true;
  m_textureInfoPool = poolFromOne(m_options.textureInfoLimit);
  m_textureInfos.assign(1, {});
  uint32_t entries = 0;
  for(std::optional<MaterialState>& state : m_materialStates)
    if(state && state->spanCount)
    {
      const bool ok = m_textureInfoPool->createRangeID(state->span, state->spanCount);
      assert(ok && "the live spans fit the limit they were placed under");
      (void)ok;
      entries += state->spanCount;
    }
  m_notices.push_back("texture-info spans repacked (" + std::to_string(entries) + " entries)");
}

// A span given back once no frame in flight reads it (the pool it came from: a repack's or a
// clear's new pool never takes it)
void Residency::freeSpan(uint32_t start, uint32_t count)
{
  if(count)
    m_gpu.retire([pool = m_textureInfoPool, start, count] { pool->destroyRangeID(start, count); });
}

void Residency::staleDrawLists()
{
  m_drawListsStale = true;
  m_drawListsRevision++;
}

// The raster lists from the live instances' materials, in slot order
void Residency::buildDrawLists() const
{
  if(!std::exchange(m_drawListsStale, false))
    return;
  for(auto& list : m_drawLists)
    list.clear();
  m_hasTransmission = false;
  for(uint32_t s = 0; s < m_instances.size(); s++)
  {
    const std::optional<Instance>& inst = m_instances[s];
    if(!inst)
      continue;
    const nvvkgltf::MaterialBits& bits = m_materialStates[inst->materialSlot]->bits;
    if(bits.solid())
      m_drawLists[size_t(DrawList::eSolid)].push_back(s);
    if(bits.solidDoubleSided())
      m_drawLists[size_t(DrawList::eSolidDoubleSided)].push_back(s);
    if(bits.blend())
      m_drawLists[size_t(DrawList::eBlend)].push_back(s);
    m_drawLists[size_t(DrawList::eAll)].push_back(s);
    m_hasTransmission |= bits.transmission;
  }
}

// ---------- An entity's draws ----------

void Residency::countRun(EntityId entity, uint32_t prim, uint32_t materialSlot, int delta)
{
  const auto count = [&](std::map<std::pair<uint32_t, EntityId>, uint32_t>& runs, uint32_t key) {
    if(delta > 0)
      runs[{key, entity}]++;
    else if(const auto it = runs.find({key, entity}); it != runs.end() && --it->second == 0)
      runs.erase(it);
  };
  count(m_primRuns, prim);
  count(m_materialRuns, materialSlot);
}

template <class Each>
void Residency::eachWithMaterial(uint32_t materialSlot, Each&& each) const
{
  for(auto it = m_materialRuns.lower_bound({materialSlot, EntityId{0, 0}}); it != m_materialRuns.end() && it->first.first == materialSlot; ++it)
    if(const EntityDraw* d = drawOf(it->first.second))
      for(size_t r = 0; r < d->runs.size(); r++)
        if(m_instances[d->slot(r, 0)]->materialSlot == materialSlot)
          for(uint32_t copy = 0; copy < d->copies; copy++)
            each(d->slot(r, copy), *m_instances[d->slot(r, copy)]);
}

template <class Each>
void Residency::eachEmitter(Each&& each) const
{
  for(uint32_t m = 0; m < m_shadeMaterials.size(); m++)
    if(slotEmits(m))
      eachWithMaterial(m, each);
}

void Residency::grow(EntityDraw& draw, const Instance& inst) const
{
  const Prim& prim = *m_prims[inst.prim];
  if(!inst.shown || !prim.indexCount)
    return;
  std::array<glm::vec3, 2> b{draw.boundsMin, draw.boundsMax};
  growByBox(b, prim.boundsMin, prim.boundsMax, inst.world);
  draw.boundsMin = b[0];
  draw.boundsMax = b[1];
}

void Residency::measure(EntityDraw& draw) const
{
  draw.boundsMin = glm::vec3(std::numeric_limits<float>::max());
  draw.boundsMax = glm::vec3(std::numeric_limits<float>::lowest());
  for(const uint32_t slot : draw.slots)
    grow(draw, *m_instances[slot]);
}

std::array<glm::vec3, 2> Residency::shownBounds() const
{
  std::array<glm::vec3, 2> b{glm::vec3(std::numeric_limits<float>::max()), glm::vec3(std::numeric_limits<float>::lowest())};
  for(const EntityDraw& d : m_draws)
    if(!d.entity.isNone() && d.boundsMin.x <= d.boundsMax.x)
    {
      b[0] = glm::min(b[0], d.boundsMin);
      b[1] = glm::max(b[1], d.boundsMax);
    }
  return b;
}

// ---------- The sync ----------

// ---------- Deformation ----------

bool Residency::meshInUse(MeshId id) const
{
  if(auto it = m_meshes.find(id); it != m_meshes.end())
    if(std::any_of(it->second.prims.begin(), it->second.prims.end(), [](int32_t p) { return p >= 0; }))
      return true;
  return std::any_of(m_drawers.begin(), m_drawers.end(), [&](const auto& d) { return d.first.second == id; });
}

// Whether `entity` draws `mesh` deformed: the mesh has morph targets, or the entity skins it (a skin
// record, and joints and weights for every vertex)
bool Residency::deforms(const RetainedScene& scene, EntityId entity, MeshId mesh) const
{
  const MeshRecord* r = scene.mesh(mesh);
  const Entity*     e = scene.entity(entity);
  if(!r || !e || !e->mesh)
    return false;
  if(!r->targets.empty())
    return true;
  return scene.skin(e->mesh->skin) && r->skins();
}

// What a mesh's drawers deform from, beside its streams: joints and weights for a skin, the targets'
// deltas for a morph (a target without normals or tangents adds none of them)
void Residency::makeDeformInputs(const MeshRecord& record, MeshGpu& mesh, bool skin, bool posed)
{
  const auto make = [&](BufferHandle& buffer, std::span<const std::byte> bytes, const char* name) {
    if(buffer || bytes.empty())
      return;
    buffer = m_gpu.createBuffer({.size = bytes.size(), .usage = eBufferStorage, .name = name, .mayFail = true});
    m_gpu.upload(buffer, 0, bytes);
  };
  if(skin && !posed)
  {
    make(mesh.joints, bytesOf(record.joints), "skin joints");  // uint4 here, int4 in the shader: the same bits
    make(mesh.weights, bytesOf(record.weights), "skin weights");
    if(record.joints1.size() == record.positions.size() && record.weights1.size() == record.positions.size())
    {
      make(mesh.joints1, bytesOf(record.joints1), "skin joints 5-8");
      make(mesh.weights1, bytesOf(record.weights1), "skin weights 5-8");
    }
    if(record.dualQuatShares.size() == record.positions.size())
      make(mesh.dualQuatShares, bytesOf(record.dualQuatShares), "dual quaternion shares");
  }
  if(skin && posed)
  {
    // DAZ's order: the cage's
    {
      make(mesh.cageJoints, bytesOf(record.cageJoints), "cage skin joints");
      make(mesh.cageWeights, bytesOf(record.cageWeights), "cage skin weights");
      if(record.cageJoints1.size() == record.cage.size() && record.cageWeights1.size() == record.cage.size())
      {
        make(mesh.cageJoints1, bytesOf(record.cageJoints1), "cage skin joints 5-8");
        make(mesh.cageWeights1, bytesOf(record.cageWeights1), "cage skin weights 5-8");
      }
      if(record.cageDualQuatShares.size() == record.cage.size())
        make(mesh.cageShares, bytesOf(record.cageDualQuatShares), "cage dual quaternion shares");
    }
  }
  if(record.targets.empty() || mesh.positionDeltas)
    return;
  const size_t n = record.positions.size();
  // target-major, n deltas each; zeros for a target that has none of a stream
  const auto pack = [&](std::vector<glm::vec3> MorphTarget::*stream) {
    std::vector<glm::vec3> out;
    if(std::none_of(record.targets.begin(), record.targets.end(), [&](const MorphTarget& t) { return !(t.*stream).empty(); }))
      return out;
    out.assign(n * record.targets.size(), glm::vec3(0.f));
    for(size_t t = 0; t < record.targets.size(); t++)
      if((record.targets[t].*stream).size() == n)
        std::copy((record.targets[t].*stream).begin(), (record.targets[t].*stream).end(), out.begin() + std::ptrdiff_t(t * n));
    return out;
  };
  make(mesh.positionDeltas, bytesOf(pack(&MorphTarget::positions)), "morph position deltas");
  make(mesh.normalDeltas, bytesOf(pack(&MorphTarget::normals)), "morph normal deltas");
  make(mesh.tangentDeltas, bytesOf(pack(&MorphTarget::tangents)), "morph tangent deltas");
  mesh.targetCount = uint32_t(record.targets.size());
}

Residency::DrawerGpu& Residency::acquireDrawer(const RetainedScene& scene, EntityId entity, MeshId id)
{
  const DrawerKey key{entity, id};
  if(auto it = m_drawers.find(key); it != m_drawers.end())
    return it->second;
  MeshGpu&          mesh   = acquireMesh(scene, id);
  const MeshRecord& record = *scene.mesh(id);
  const Entity&     e      = *scene.entity(entity);
  DrawerGpu&        d      = m_drawers[key];
  d.entity               = entity;
  d.mesh                 = id;
  d.morph                = !record.targets.empty();
  d.skin = scene.skin(e.mesh->skin) && record.skins();
  // DAZ's order: a refined mesh's cage posed, then refined, when the cage has its influences
  // (tangents too, when it has them: the chain makes them, nothing skins the base's)
  const bool cageInfluences = !record.cage.empty() && record.cageJoints.size() == record.cage.size() && record.cageWeights.size() == record.cage.size();
  d.posed = d.skin && !d.morph && mesh.refine && cageInfluences && (record.tangents.empty() || mesh.refine->tangentTriangles);
  makeDeformInputs(record, mesh, d.skin, d.posed);
  if(!d.posed)
    ensureBase(record, id, mesh);
  d.dualQuat      = d.skin && (record.dualQuat > 0.f || (d.posed ? bool(mesh.cageShares) : bool(mesh.dualQuatShares)));
  d.dualQuatShare = record.dualQuat;
  d.targetCount = d.morph ? mesh.targetCount : 0;
  d.jointCount  = d.skin ? uint32_t(scene.skin(e.mesh->skin)->joints.size()) : 0;
  const uint64_t n      = mesh.vertexCount;
  const auto     output = [&](BufferHandle& buffer, uint64_t element, BufferUsageFlags usage, const char* name) {
    buffer = m_gpu.createBuffer({.size = n * element, .usage = usage, .name = name, .mayFail = true});
  };
  output(d.positions, sizeof(glm::vec3), eBufferVertex | eBufferStorage | eBufferAccelInput, "deformed positions");
  // the normals and tangents packed (shaders/unit_vector_pack.h.slang), 4 bytes each
  if(record.hasNormals())
    output(d.normals, sizeof(uint32_t), eBufferStorage, "deformed normals");
  if(!record.tangents.empty())
    output(d.tangents, sizeof(uint32_t), eBufferStorage, "deformed tangents");
  if(d.morph && d.skin)
  {
    output(d.morphedPositions, sizeof(glm::vec3), eBufferStorage, "morphed positions");
    if(record.hasNormals())
      output(d.morphedNormals, sizeof(uint32_t), eBufferStorage, "morphed normals");
    if(!record.tangents.empty())
      output(d.morphedTangents, sizeof(uint32_t), eBufferStorage, "morphed tangents");
  }
  d.prims.assign(record.submeshes.size(), -1);
  m_packsDirty = true;
  return d;
}

void Residency::releaseDrawer(const DrawerKey& key)
{
  auto it = m_drawers.find(key);
  if(it == m_drawers.end() || --it->second.users > 0)
    return;
  const DrawerGpu& d = it->second;
  for(BufferHandle b : {d.positions, d.normals, d.tangents, d.morphedPositions, d.morphedNormals, d.morphedTangents, d.prevPositions})
    retireBuffer(b);
  m_drawers.erase(it);
  m_drawersWritten.erase(key);
  m_drawersWrittenLast.erase(key);
  m_packsDirty = true;
  if(!meshInUse(key.second))
    retireMesh(key.second);
}

// The packs laid out again over the drawers there are now: each drawer's joint matrices, normal
// matrices and morph weights at offsets of their own. Every drawer then runs at the next sync,
// writing its inputs at their new offsets.
void Residency::layOutPacks(SyncResult& result)
{
  static_assert(sizeof(glm::mat3) == kNormalMatrixStride, "the packed normal matrices are float3x3 in the shader");
  uint64_t joints = 0, normals = 0, weights = 0, dualQuats = 0;
  for(auto& [key, d] : m_drawers)
  {
    d.jointOffset    = joints;
    d.normalOffset   = normals;
    d.weightOffset   = weights;
    d.dualQuatOffset = dualQuats;
    joints += uint64_t(d.jointCount) * sizeof(glm::mat4);
    normals += uint64_t(d.jointCount) * kNormalMatrixStride;
    weights += uint64_t(d.targetCount) * sizeof(float);
    if(d.dualQuat)
      dualQuats += uint64_t(d.jointCount) * sizeof(JointDualQuat);
    // (its matrices are written before each run, wherever they go: a wear needn't skin every figure again)
  }
  // a pack grows by doubling, so a wear's new drawers seldom make it again
  const auto fit = [&](BufferHandle& buffer, uint64_t bytes, const char* name) {
    if(!bytes || (buffer && m_gpu.bufferSize(buffer) >= bytes))
      return;
    retireBuffer(buffer);
    buffer         = m_gpu.createBuffer({.size = std::bit_ceil(std::max<uint64_t>(bytes, 256)), .usage = eBufferStorage, .name = name});
    result.changed = true;
  };
  fit(m_jointPack, joints, "joint matrices");
  fit(m_normalPack, normals, "normal matrices");
  fit(m_weightPack, weights, "morph weights");
  fit(m_dualQuatPack, dualQuats, "joint dual quaternions");
  m_packsDirty = false;
}

// What the last sync wrote, copied to its previous positions before anything writes it again: the
// frame about to be drawn then reprojects from where the last one drew it
void Residency::snapshotPrevPositions()
{
  bool copied = false;
  m_drawersWrittenLast.swap(m_drawersWritten);
  m_drawersWritten.clear();
  for(MeshId id : m_meshesWritten)
    if(auto it = m_meshes.find(id); it != m_meshes.end() && it->second.prevPositions)
    {
      MeshGpu& mesh = it->second;
      m_gpu.copyBuffer(mesh.positions, 0, mesh.prevPositions, 0, m_gpu.bufferSize(mesh.positions));
      copied              = true;
      m_meshPrevSince[id] = m_gpu.frame();
      if(!std::exchange(mesh.prevValid, true))
        for(int32_t p : mesh.prims)
          if(p >= 0)
            m_dirtyPrevPrims.insert(uint32_t(p));
    }
  m_meshesWritten.clear();
  if(copied)
    m_gpu.barrier(GpuBarrier::eTransferToShader);  // the copies, then the uploads and passes that overwrite what they read
}

void Residency::copyPrevPositions(DrawerGpu& d)
{
  if(!d.ran)
    return;  // no motion the frame it appears
  if(!d.prevPositions)
  {
    d.prevPositions = m_gpu.createBuffer({.size = m_gpu.bufferSize(d.positions), .usage = eBufferStorage, .name = "previous positions", .mayFail = true});
    if(m_gpu.takeAllocationFailed())  // only its motion goes without
    {
      retireBuffer(std::exchange(d.prevPositions, {}));
      return;
    }
  }
  m_gpu.copyBuffer(d.positions, 0, d.prevPositions, 0, m_gpu.bufferSize(d.positions));
  d.prevValid = true;
  m_prevResting.erase({d.entity, d.mesh});
  if(!std::exchange(d.prevInUse, true))
    for(int32_t p : d.prims)
      if(p >= 0)
        m_dirtyPrevPrims.insert(uint32_t(p));
}

void Residency::settlePrevPositions()
{
  for(const DrawerKey& key : m_drawersWrittenLast)
    if(auto it = m_drawers.find(key); it != m_drawers.end() && !m_drawersWritten.count(key))
    {
      DrawerGpu& d = it->second;
      if(d.prevPositions)
        m_prevResting[key] = m_gpu.frame();
      d.prevInUse = false;
      d.prevValid = true;
      for(int32_t p : d.prims)
        if(p >= 0)
          m_dirtyPrevPrims.insert(uint32_t(p));
    }
  m_drawersWrittenLast.clear();
}

// The deform passes whose inputs changed: the morph weights, the joint matrices, or the mesh's
// vertices (`written`); their prims' BLASes refit. The meshes it deformed join `written`, for the
// emissive table's debounce.
void Residency::syncDeforms(RetainedScene& scene, std::set<MeshId>& written, SyncResult& result)
{
  m_deformCounts = {};
  if(m_drawers.empty())
    return;
  struct Run
  {
    DrawerGpu*             d = nullptr;
    std::vector<float>     weights;
    std::vector<glm::mat4> pose, joints;
    bool                   morph = false, skin = false;
  };
  std::vector<Run> runs;
  for(auto& [key, d] : m_drawers)
  {
    const Entity*     e      = scene.entity(d.entity);
    const MeshRecord* record = scene.mesh(d.mesh);
    if(!e || !e->mesh || !record)
      continue;
    // a settled mesh's inputs (cage, skin, deltas, refine tables) are gone: a change wakes it first
    // (wakeWhatChanged), so one still settled here has nothing to run
    if(const auto mesh = m_meshes.find(d.mesh); mesh == m_meshes.end() || mesh->second.settled)
      continue;
    Run run{.d = &d};
    if(d.morph)
    {
      // a target without a weight weighs 0; the instance's weights, else the mesh's
      const std::vector<float>& source = e->mesh->morphWeights.empty() ? record->targetWeights : e->mesh->morphWeights;
      run.weights.assign(d.targetCount, 0.f);
      std::copy_n(source.begin(), std::min<size_t>(source.size(), d.targetCount), run.weights.begin());
    }
    if(d.skin)
    {
      run.pose = scene.jointPose(d.entity);
      // (the pose has the mesh's own matrix after the joints')
      if(const uint32_t joints = run.pose.empty() ? 0 : uint32_t(run.pose.size() - 1); joints != d.jointCount)  // the skin was set again with other joints
      {
        d.jointCount = joints;
        m_packsDirty = true;
      }
    }
    runs.push_back(std::move(run));
  }
  if(m_packsDirty)
    layOutPacks(result);

  std::vector<Run*> morphs, skins;
  for(Run& run : runs)
  {
    DrawerGpu& d        = *run.d;
    const bool baseMoved = written.count(d.mesh) > 0;
    run.morph            = d.morph && (!d.ran || baseMoved || run.weights != d.lastWeights);
    // a skin over a morph reads the morph's own output, so it runs again only for what it reads
    const auto hair      = m_hairs.find({d.entity, d.mesh});
    const bool hairDue   = hair != m_hairs.end() && hair->second.due;
    run.skin = d.skin && d.jointCount && (!d.ran || baseMoved || run.morph || run.pose != d.lastPose || hairDue);
    if(run.morph)
      morphs.push_back(&run);
    if(run.skin)
    {
      run.joints = scene.jointMatrices(d.entity);
      skins.push_back(&run);
    }
  }
  if(morphs.empty() && skins.empty())
    return;

  // what the last frame drew, before the passes write over it
  for(Run& run : runs)
    if(run.morph || run.skin)
      copyPrevPositions(*run.d);
  uint64_t turningCage = 0;
  for(const Run* run : skins)
    if(const MeshGpu& mesh = m_meshes.at(run->d->mesh); run->d->posed && mesh.refine->offsets)
      turningCage = std::max<uint64_t>(turningCage, mesh.refine->levels.front().sourceCount);
  ensureUnitAxes(turningCage);

  // this frame's weights and matrices, dynamic hair's frame, then the passes
  for(Run* run : skins)
    if(const auto hair = m_hairs.find({run->d->entity, run->d->mesh}); hair != m_hairs.end() && hair->second.buffers)
      m_gpu.upload(hair->second.buffers, 0, std::as_bytes(std::span(&hair->second.layout, 1)));
  for(Run* run : morphs)
    m_gpu.upload(m_weightPack, run->d->weightOffset, bytesOf(run->weights));
  for(Run* run : skins)
  {
    std::vector<glm::mat3> normalMats(run->joints.size());
    for(size_t j = 0; j < run->joints.size(); j++)
      normalMats[j] = skinNormalMatrix(glm::mat3(run->joints[j]));
    m_gpu.upload(m_jointPack, run->d->jointOffset, bytesOf(run->joints));
    m_gpu.upload(m_normalPack, run->d->normalOffset, bytesOf(normalMats));
    if(run->d->dualQuat)
    {
      std::vector<JointDualQuat> dualQuats(run->joints.size());
      for(size_t j = 0; j < run->joints.size(); j++)
        dualQuats[j] = jointDualQuat(run->joints[j]);
      m_gpu.upload(m_dualQuatPack, run->d->dualQuatOffset, bytesOf(dualQuats));
    }
  }
  m_gpu.barrier(GpuBarrier::eTransferToShader);  // the uploads, and the base streams syncVertices wrote

  for(Run* run : morphs)
  {
    const DrawerGpu& d    = *run->d;
    const MeshGpu&   mesh = m_meshes.at(d.mesh);
    const bool       into = d.skin;  // into the intermediates the skin reads
    m_gpu.dispatchDeform({.kind           = DeformKind::eMorph,
                          .vertexCount    = mesh.vertexCount,
                          .basePositions  = {mesh.positions},
                          .baseNormals    = {mesh.normals},
                          .baseTangents   = {mesh.tangents},
                          .outPositions   = {into ? d.morphedPositions : d.positions},
                          .outNormals     = {into ? d.morphedNormals : d.normals},
                          .outTangents    = {into ? d.morphedTangents : d.tangents},
                          .positionDeltas = {mesh.positionDeltas},
                          .normalDeltas   = {mesh.normalDeltas},
                          .tangentDeltas  = {mesh.tangentDeltas},
                          .morphWeights   = {m_weightPack, d.weightOffset},
                          .targetCount    = d.targetCount});
    m_deformCounts.morphs++;
  }
  if(std::any_of(skins.begin(), skins.end(), [](const Run* r) { return r->d->morph; }) && !morphs.empty())
    m_gpu.barrier(GpuBarrier::eComputeToCompute);
  std::vector<RefineRun> posedRuns;
  // the drawn vertices' skin, its positions into `positions`
  const auto skinDrawn = [&](const DrawerGpu& d, const MeshGpu& mesh, BufferRange positions) {
    m_gpu.dispatchDeform({.kind           = DeformKind::eSkin,
                          .vertexCount    = mesh.vertexCount,
                          .basePositions  = {d.morph ? d.morphedPositions : mesh.positions},
                          .baseNormals    = {d.morph ? d.morphedNormals : mesh.normals},
                          .baseTangents   = {d.morph ? d.morphedTangents : mesh.tangents},
                          .outPositions   = positions,
                          .outNormals     = {d.normals},
                          .outTangents    = {d.tangents},
                          .joints         = {mesh.joints},
                          .weights        = {mesh.weights},
                          .jointMatrices  = {m_jointPack, d.jointOffset},
                          .normalMatrices = {m_normalPack, d.normalOffset},
                          .jointCount     = d.jointCount,
                          .joints1        = {mesh.joints1},
                          .weights1       = {mesh.weights1},
                          .jointDualQuats = {d.dualQuat ? m_dualQuatPack : BufferHandle{}, d.dualQuatOffset},
                          .dualQuatShares = {mesh.dualQuatShares},
                          .dualQuat       = d.dualQuatShare});
    m_deformCounts.skins++;
  };
  std::vector<const Run*> displaced;  // drawn as they are, with a displacement after their skin
  for(Run* run : skins)
  {
    const DrawerGpu& d    = *run->d;
    const MeshGpu&   mesh = m_meshes.at(d.mesh);
    if(d.posed)
    {
      const auto hair = m_hairs.find({d.entity, d.mesh});
      posedRuns.push_back({.mesh      = &mesh,
                           .posedBy   = &d,
                           .positions = d.positions,
                           .normals   = d.normals,
                           .tangents  = d.tangents,
                           .hair      = hair != m_hairs.end() && hair->second.buffers && !mesh.refine->displacement ? &hair->second : nullptr});
      continue;
    }
    if(mesh.displacement)
    {
      displaced.push_back(run);
      continue;
    }
    skinDrawn(d, mesh, {d.positions});
  }
  // Where the flesh has moved on from the skin, on meshes drawn as they are: skinned into the scratch,
  // then that and the displacement added into the drawer's positions; a mesh at a time, as they share
  // the scratch. The normals stay the skin's: an offset is at most a few cm, and smooth.
  if(!displaced.empty())
  {
    uint64_t largest = 0;
    for(const Run* run : displaced)
      largest = std::max<uint64_t>(largest, uint64_t(m_meshes.at(run->d->mesh).vertexCount) * sizeof(glm::vec3));
    ensureChainScratch(largest);
    bool first = true;
    for(const Run* run : displaced)
    {
      const DrawerGpu& d    = *run->d;
      const MeshGpu&   mesh = m_meshes.at(d.mesh);
      if(!std::exchange(first, false))
        m_gpu.barrier(GpuBarrier::eComputeToCompute);  // the last one's add read the scratch
      skinDrawn(d, mesh, {m_chainScratch});
      m_gpu.barrier(GpuBarrier::eComputeToCompute);
      m_gpu.dispatchDeform({.kind           = DeformKind::eStencil,
                            .vertexCount    = mesh.vertexCount,
                            .basePositions  = {m_chainScratch},
                            .outPositions   = {d.positions},
                            .stencilOffsets = {mesh.displacement},
                            .sourceCount    = mesh.vertexCount});
      m_deformCounts.displacements++;
    }
  }
  // DAZ's order: the posed cages refined into the drawers' outputs
  if(!posedRuns.empty())
  {
    m_gpu.barrier(GpuBarrier::eComputeToCompute);
    refineChains(posedRuns);
  }
  m_gpu.barrier(GpuBarrier::eComputeToBuild);

  // a hair stepped: what it was asked is done; one whose passes ran starts no more
  for(const RefineRun& run : posedRuns)
    if(run.hair)
      if(const auto hair = m_hairs.find({run.posedBy->entity, run.posedBy->mesh}); hair != m_hairs.end())
      {
        fv::timing::accumulate("hair on the GPU: small steps a frame", double(hair->second.steps));
        hair->second.start = false;
      }
  for(auto& [key, hair] : m_hairs)
  {
    hair.due   = false;
    hair.steps = 0;
  }
  // what ran is current; its prims' BLASes follow (the ones not built yet build in syncRows)
  bool refits = false;
  for(Run& run : runs)
  {
    if(!run.morph && !run.skin)
      continue;
    DrawerGpu& d = *run.d;
    d.ran        = true;
    d.writtenAt  = m_gpu.frame();
    if(run.morph)
      d.lastWeights = run.weights;
    if(run.skin)
    {
      d.lastPose   = std::move(run.pose);
      d.lastJoints = std::move(run.joints);  // (uploaded above: nothing reads them after)
    }
    m_drawersWritten.insert({d.entity, d.mesh});
    written.insert(d.mesh);
    for(int32_t p : d.prims)
      if(p >= 0 && m_prims[size_t(p)]->blas)
      {
        refit(uint32_t(p));
        refits = true;
      }
  }
  if(refits)
    m_gpu.barrier(GpuBarrier::eBuildToBuild);  // the TLAS build reads them
  result.verticesWritten = result.changed = true;
}

// The motion tables at capacity: per prim slot the address of its previous positions (0 for none),
// per instance slot the world it was last drawn with
void Residency::writeMotionTables(SyncResult& result)
{
  const auto fit = [&](BufferHandle& buffer, uint64_t bytes, const char* name) {
    if(buffer && m_gpu.bufferSize(buffer) == bytes)
      return false;
    retireBuffer(buffer);
    buffer                = m_gpu.createBuffer({.size = bytes, .usage = eBufferStorage, .name = name});
    result.buffersChanged = result.changed = true;
    return true;
  };
  std::set<uint32_t>    prims;
  std::vector<uint32_t> nodes;
  prims.swap(m_dirtyPrevPrims);
  nodes.swap(m_dirtyPrevNodes);
  if(fit(m_prevPositionTable, uint64_t(m_primCapacity) * sizeof(uint64_t), "previous positions table"))
    for(uint32_t p = 0; p < m_prims.size(); p++)
      prims.insert(p);
  if(fit(m_prevWorldTable, uint64_t(m_instanceCapacity) * sizeof(glm::mat4), "previous worlds"))
    for(uint32_t s = 0; s < m_instances.size(); s++)
      nodes.push_back(s);
  sortUnique(nodes);
  for(const auto& [first, count] : runsOf(prims))
  {
    std::vector<uint64_t> rows(count, 0);
    for(uint32_t i = 0; i < count; i++)
    {
      // (a ternary with std::nullopt would copy the prim, its cage support included, into a temporary)
      if(first + i >= m_prims.size() || !m_prims[first + i])
        continue;
      const Prim* prim = &*m_prims[first + i];
      if(!prim->drawer.isNone())
      {
        // at rest what the last frame drew is what its positions hold
        const DrawerGpu& d = m_drawers.at({prim->drawer, prim->mesh});
        rows[i]            = d.prevValid ? m_gpu.bufferAddress(d.prevInUse ? d.prevPositions : d.positions) : 0;
      }
      else if(const MeshGpu& mesh = m_meshes.at(prim->mesh); mesh.prevValid)
        rows[i] = m_gpu.bufferAddress(mesh.prevPositions);
    }
    m_gpu.upload(m_prevPositionTable, uint64_t(first) * sizeof(uint64_t), bytesOf(rows));
  }
  // (a row between two written is written again as it is: m_prevWorlds holds each as uploaded)
  for(const auto& [first, count] : runsOf(nodes, kMotionBridged))
  {
    std::vector<glm::mat4> rows(count, glm::mat4(0.f));
    for(uint32_t i = 0; i < count; i++)
      if(first + i < m_prevWorlds.size() && m_instances[first + i])
        rows[i] = m_prevWorlds[first + i];
    m_gpu.upload(m_prevWorldTable, uint64_t(first) * sizeof(glm::mat4), bytesOf(rows));
  }
  // (a prim's row says what its motion is: the picture isn't changed by one coming to rest)
  if(!nodes.empty())
    result.changed = true;
  else if(!prims.empty())
    m_gpu.barrier(GpuBarrier::eTransferToShader);
}

const Residency::DrawerGpu* Residency::drawer(EntityId entity, MeshId mesh) const
{
  auto it = m_drawers.find({entity, mesh});
  return it == m_drawers.end() ? nullptr : &it->second;
}

const glm::mat4* Residency::prevWorld(uint32_t slot) const
{
  return slot < m_prevWorlds.size() && slot < m_instances.size() && m_instances[slot] ? &m_prevWorlds[slot] : nullptr;
}

void Residency::takeTurns(RetainedScene& scene, std::vector<EntityId>& entities)
{
  const std::vector<EntityId> changed = std::exchange(entities, {});
  std::set<EntityId>          taken;
  std::set<MeshId>            coming;
  uint64_t                    triangles = 0;
  uint32_t                    turns     = 0;
  bool                        full      = false;  // no mesh more in this sync
  m_arriving.clear();
  const auto take = [&](EntityId id) {
    const Entity* e = scene.entity(id);
    if(!e || !taken.insert(id).second)
      return;  // gone while it waited, or it changed as well
    const EntityDraw* d     = drawOf(id);
    const bool        drawn = d && !d->runs.empty(), away = scene.away(id);
    if(drawn == away && e->mesh)
    {
      if(turns >= m_options.arrivalEntities)
      {
        (away ? m_leaving : m_waiting).push_back(id);
        return;
      }
      turns++;
    }
    entities.push_back(id);
    // (one whose meshes are all resident or parked brings none: most of a sync's, as a planet's
    // plants given other copies of what they draw are)
    if(!e->mesh || std::all_of(e->mesh->parts.begin(), e->mesh->parts.end(), [&](const MeshPart& part) { return m_meshes.count(part.mesh) || m_parked.count(part.mesh); }))
      return;
    bool held = false;
    for(const DrawItem& run : scene.drawsOf(id).runs)
    {
      if(m_arriving.count(run.mesh))
        held = true;
      if(m_parked.count(run.mesh) || m_meshes.count(run.mesh) || coming.count(run.mesh) || m_arriving.count(run.mesh))
        continue;
      const MeshRecord* record = scene.mesh(run.mesh);
      const uint64_t    more   = record ? record->indices.size() / 3 : 0;
      if(triangles > 0 && triangles + more > m_options.arrivalTriangles)
      {
        m_arriving.insert(run.mesh);
        held = full = true;
      }
      else
      {
        coming.insert(run.mesh);
        triangles += more;
      }
    }
    if(held)
      m_waiting.push_back(id);
  };
  // What changed since the last sync goes before what waits, in case somebody is looking at it. Of those that wait only as many
  // are looked at as have their turn: a part of a level is thousands
  for(const EntityId id : changed)
    take(id);
  for(std::deque<EntityId>* line : {&m_waiting, &m_leaving})
    for(size_t left = line->size(); left > 0 && turns < m_options.arrivalEntities && !(full && line == &m_waiting); left--)
    {
      const EntityId id = line->front();
      line->pop_front();
      take(id);
    }
}

void Residency::setParked(MeshId mesh, bool parked)
{
  if(parked ? m_parked.insert(mesh).second : m_parked.erase(mesh) > 0)
    m_parkedChanged = true;
}

void Residency::retryParked()
{
  if(m_parked.size() == m_letGoHidden.size())
    return;
  m_parked        = m_letGoHidden;
  m_parkedChanged = true;
}

std::set<MeshId> Residency::parkFailed(const RetainedScene& scene)
{
  if(m_failedMeshes.empty())
    return {};
  std::string names;
  for(MeshId mesh : m_failedMeshes)
  {
    m_parked.insert(mesh);
    if(const MeshRecord* record = scene.mesh(mesh); record && m_noticedParked.insert(mesh).second)
      names += (names.empty() ? "" : ", ") + record->name;
  }
  if(!names.empty())
    m_userNotices.push_back("GPU and system memory are both full, so these aren't drawn for now: " + names + ".");
  return std::exchange(m_failedMeshes, {});
}

std::vector<EntityId> Residency::entitiesDrawing(const RetainedScene& scene, const std::set<MeshId>& meshes)
{
  std::vector<EntityId> out;
  if(meshes.empty())
    return out;
  for(const EntityId id : scene.entitiesInOrder())
    if(const Entity* e = scene.entity(id); e && e->mesh
       && std::any_of(e->mesh->parts.begin(), e->mesh->parts.end(), [&](const MeshPart& part) { return meshes.count(part.mesh) > 0; }))
      out.push_back(id);
  return out;
}

SyncResult Residency::replace(RetainedScene& scene)
{
  clear();
  m_imageCounts     = {};
  SyncResult result = sync(scene);
  result.replaced   = true;
  result.changed    = true;
  return result;
}

SyncResult Residency::sync(RetainedScene& scene)
{
  SyncResult         result;
  const SceneChanges changes = scene.takeChanges();
  m_work                     = {};
  m_wokeThisSync.clear();
  const bool         fresh   = !m_renderNodes;
  // an emitter's vertex writes have stopped long enough: the table takes the areas they left
  const bool emissiveSettled = m_emissiveStale && m_gpu.frame() >= m_emitterWriteFrame + m_options.emissiveSettleFrames;
  const bool retryHeld       = std::exchange(m_retryHeld, false);
  // what the last sync wrote or moved still has motion rows to bring back to rest
  const bool motionToSettle = !m_drawersWritten.empty() || !m_meshesWritten.empty() || !m_movedLast.empty();
  // static BLASes wait for their compacted copies (a few frames after their builds)
  const bool compacting = !m_compacting.empty();
  // images asked of it between syncs (raiseImages, lowerImages), or decoded since and waiting to be made
  const bool imagesAsked = !m_decodeQueue.empty() || m_fitSlack || m_gpu.decodesReady();
  // a settled mesh's BVH, looked at now and then: it waits for room
  const bool settleBuild = !m_settleBuilds.empty() && m_gpu.frame() % 30 == 0;
  const bool liveAsleep  = !m_wakeAsked.empty();
  // a textured emitter's texels being averaged: the table takes them when they come
  const bool texelsAsked = !m_texelAsks.empty();
  const bool parkedChanged = std::exchange(m_parkedChanged, false);
  // who meets what of a mesh with a stand-in is another matter now: as if its materials' bits had changed
  const bool standInsChanged = m_standInsAsked.value_or(m_options.standIns) != m_options.standIns;
  // what a large chain worked in goes once nothing has posed for a while
  constexpr uint64_t kChainScratchIdleFrames = 600;
  if(m_chainScratch && m_gpu.frame() > m_chainScratchUsed + kChainScratchIdleFrames)
  {
    retireBuffer(std::exchange(m_chainScratch, {}));
    retireBuffer(std::exchange(m_unitAxes, {}));
    m_unitAxesCount = 0;
  }
  // and last frame's positions a little sooner, as a drag that only pauses keeps them
  constexpr uint64_t kPrevPositionsIdleFrames = 120;
  for(auto it = m_prevResting.begin(); it != m_prevResting.end();)
  {
    if(m_gpu.frame() <= it->second + kPrevPositionsIdleFrames)
    {
      ++it;
      continue;
    }
    if(auto d = m_drawers.find(it->first); d != m_drawers.end() && !d->second.prevInUse)
      retireBuffer(std::exchange(d->second.prevPositions, {}));
    it = m_prevResting.erase(it);
  }
  // a static mesh's the same, its prims' rows pointed at nothing in this sync's motion tables (so the
  // sync goes on to write them) before the buffer goes at its retire; a write since makes them again
  bool staticRested = false;
  for(auto it = m_meshPrevSince.begin(); it != m_meshPrevSince.end();)
  {
    if(m_gpu.frame() <= it->second + kPrevPositionsIdleFrames)
    {
      ++it;
      continue;
    }
    if(auto mesh = m_meshes.find(it->first); mesh != m_meshes.end() && mesh->second.prevPositions && !m_meshesWritten.count(it->first))
    {
      retireBuffer(std::exchange(mesh->second.prevPositions, {}));
      mesh->second.prevValid = false;
      for(int32_t p : mesh->second.prims)
        if(p >= 0)
          m_dirtyPrevPrims.insert(uint32_t(p));
      staticRested = true;
    }
    it = m_meshPrevSince.erase(it);
  }
  // a shape that came far within its gap, its gap gone by: built again now (rebuildReshaped), written or not
  const bool reshapeDue = std::any_of(m_reshapeLater.begin(), m_reshapeLater.end(), [&](MeshId id) {
    const auto it = m_meshes.find(id);
    return it == m_meshes.end() || !it->second.reshapedAt || m_gpu.frame() >= *it->second.reshapedAt + m_options.reshapeGapFrames;
  });
  if(!fresh && changes.empty() && !emissiveSettled && !retryHeld && !motionToSettle && !staticRested && !compacting && !imagesAsked && !parkedChanged && !settleBuild && !liveAsleep && !texelsAsked
     && !standInsChanged && m_waiting.empty() && m_leaving.empty() && !reshapeDue)
    return result;
  // what follows overwrites rows, streams, BLASes and the TLAS the frames in flight may still read
  m_gpu.barrier(GpuBarrier::eFrameToWrite);
  if(standInsChanged)
  {
    m_options.standIns       = *m_standInsAsked;
    m_bitsChanged            = true;
    result.visibilityChanged = true;
    for(std::optional<Prim>& prim : m_prims)
      if(prim && prim->blas && !traced(*prim))
      {
        retireAccel(prim->blas, "no ray meets it any more");
        prim->blas       = {};
        prim->compacting = false;
      }
  }
  result.appearanceEdited = !changes.materials.empty() || !changes.lights.empty();
  // motion: what moved last sync was drawn where it is now, and positions written last sync are
  // copied before anything writes them again
  for(uint32_t slot : m_movedLast)
    if(slot < m_instances.size() && m_instances[slot])
    {
      m_prevWorlds[slot] = m_instances[slot]->world;
      m_dirtyPrevNodes.push_back(slot);
    }
  m_movedLast.clear();
  snapshotPrevPositions();

  // What is drawn. An entity's instances are others than they were when its mesh instance was set or
  // dropped, or it went; and for every entity when it is a mesh's own state that says what is drawn
  // (parked, let go of while hidden, arriving a few a sync, brought back). Each entity's draws are
  // diffed against what it draws now, so that costs the entities looked at, never their copies.
  bool cameBack = false;
  if(!m_letGoHidden.empty())
  {
    // what was let go of while hidden comes back with its first shown draw: only what was shown, or
    // made, since the last sync can have one
    const auto shows = [&](EntityId id) {
      const Entity* e = scene.entity(id);
      if(!e || !e->mesh || !scene.shown(id))
        return;
      if(const std::vector<uint8_t>& hidden = e->mesh->hidden; !hidden.empty() && std::find(hidden.begin(), hidden.end(), uint8_t(0)) == hidden.end())
        return;  // none of its copies
      for(const MeshPart& part : e->mesh->parts)
        if(m_letGoHidden.erase(part.mesh))
        {
          m_parked.erase(part.mesh);
          cameBack = true;
        }
    };
    for(const EntityId id : changes.visibility)
      shows(id);
    for(const EntityId id : changes.instances)
      shows(id);
  }
  // The meshes whose own state, not an entity's, changed what is drawn since the instances were last
  // brought to it: parked or not (come back from being let go of while hidden among them) or brought
  // back. Only the entities that draw them are looked at again, and those whose turn has come: a
  // planet's thousands of plants, re-placed copy by copy, were most of a sync while its quads arrived.
  std::set<MeshId> restated;
  if(!fresh && (parkedChanged || cameBack || !m_bringBack.empty()))
  {
    std::set_symmetric_difference(m_parked.begin(), m_parked.end(), m_parkedDrawn.begin(), m_parkedDrawn.end(),
                                  std::inserter(restated, restated.end()));
    restated.insert(m_bringBack.begin(), m_bringBack.end());
  }
  if(fresh || !restated.empty() || !changes.instances.empty() || !m_waiting.empty() || !m_leaving.empty())
  {
    std::vector<EntityId> entities, gone;
    for(const EntityId id : changes.instances)
      if(!scene.entity(id))
        gone.push_back(id);
    if(fresh)
      entities = scene.entitiesInOrder();
    else if(restated.empty() && changes.instances.size() == gone.size() + 1)
    {
      for(const EntityId id : changes.instances)
        if(scene.entity(id))
          entities.push_back(id);
    }
    else if(!restated.empty() || changes.instances.size() > gone.size())
    {
      // in document order: what is new takes its slots, and its turn to arrive, in that order
      for(const EntityId id : scene.entitiesInOrder())
        if(changes.instances.count(id))
          entities.push_back(id);
        else if(const Entity* e = scene.entity(id); e && e->mesh && !restated.empty()
                && std::any_of(e->mesh->parts.begin(), e->mesh->parts.end(), [&](const MeshPart& part) { return restated.count(part.mesh) > 0; }))
          entities.push_back(id);
    }
    takeTurns(scene, entities);
    // what is brought back goes and comes in one sync: its old memory is still held when the new is asked for
    if(!m_bringBack.empty())
    {
      syncStructure(scene, entities, gone, &m_bringBack, result);
      m_bringBack.clear();
      gone.clear();
    }
    syncStructure(scene, entities, gone, nullptr, result);
    if(const std::set<MeshId> failed = parkFailed(scene); !failed.empty())
      syncStructure(scene, entitiesDrawing(scene, failed), {}, nullptr, result);
    m_parkedDrawn = m_parked;
  }
  std::set<MaterialId> edited = changes.materials;
  if(retryHeld)
    edited.insert(m_heldMaterials.begin(), m_heldMaterials.end());
  if(!edited.empty())
    syncMaterials(scene, edited, result);
  // what is about to change, ready first
  std::set<MeshId> reshaped = changes.meshes;
  reshaped.insert(changes.displacements.begin(), changes.displacements.end());
  reshaped.insert(changes.hd.begin(), changes.hd.end());
  // dynamic hair: its tables and grid uploaded, this frame's step asked of it, a settled mesh woken for it
  syncHairs(scene, result);
  reportHairProbe();
  wakeWhatChanged(scene, reshaped);
  const DecodesLanded landed = decodeQueued(scene, fresh || changes.structure);
  result.imagesMoved         = landed.replaced;
  // a texture's first image, decoded since the sync that took it: drawn with the default one until now
  result.changed = result.changed || landed.arrived;
  // refined meshes made resident now: their positions and normals from their cages, as every edit after
  if(!m_refineAcquired.empty())
  {
    std::vector<MeshGpu*> made;
    for(MeshId id : std::exchange(m_refineAcquired, {}))
      if(auto it = m_meshes.find(id); it != m_meshes.end() && it->second.refine)
        made.push_back(&it->second);
    refineOnGpu(made);
  }
  std::set<MeshId> written;
  if(!changes.meshes.empty())
    written = syncVertices(scene, changes.meshes, result);
  if(!changes.displacements.empty())
    for(MeshId id : syncDisplacements(scene, changes.displacements))
      written.insert(id);
  if(!changes.hd.empty())
    for(MeshId id : syncHd(scene, changes.hd))
      written.insert(id);
  if(m_gpu.takeAllocationFailed())
    m_failedMeshes.insert(written.begin(), written.end());
  syncDeforms(scene, written, result);
  // the shapes that came far within their gap, built again once it has gone by
  rebuildReshaped(scene, result, written);
  settlePrevPositions();
  ensureCapacity(result);
  // textures before materials before geometry (see "The sync"): the textures are written as their
  // materials take them, and every material is converted here, before an instance draws with it
  // the tables exist from the first sync, even with no material in them. A material whose rows only
  // follow its textures to their new slots (moveSlots) draws the same picture: a still goes on
  const bool materialsChanged = fresh || !m_dirtyMaterials.empty();
  const bool slotsFollowed    = !m_slotsFollowed.empty();  // uploaded all the same: the barrier below
  m_dirtyMaterials.insert(m_slotsFollowed.begin(), m_slotsFollowed.end());
  m_slotsFollowed.clear();
  if(!m_dirtyMaterials.empty() || fresh)
  {
    writeMaterials(scene);
    result.changed = result.changed || materialsChanged;
  }
  if(m_tablesMoved)
    result.buffersChanged = true;
  if(result.drawListChanged || m_bitsChanged)
  {
    staleDrawLists();
    result.drawListChanged = true;
    m_tlasAllRows |= m_bitsChanged;  // its bits are in every row drawn with it
  }
  // (an edit held until now and written on its retry counts: it may emit, or stop)
  const bool materialsWritten = m_tablesMoved || !edited.empty();
  syncRows(scene, changes, result);
  // what couldn't be built goes, and the rest is drawn
  if(const std::set<MeshId> failed = parkFailed(scene); !failed.empty())
  {
    syncStructure(scene, entitiesDrawing(scene, failed), {}, nullptr, result);
    m_parkedDrawn          = m_parked;
    staleDrawLists();
    result.drawListChanged = true;
    syncRows(scene, changes, result);
  }
  writeMotionTables(result);
  if(fresh || changes.iesProfiles)
  {
    syncIesProfiles(scene);
    result.changed = true;
  }
  if(fresh || changes.water || m_waterDirty)
  {
    syncWater(scene);
    result.changed = true;
  }
  if(fresh || changes.structure || !changes.lights.empty() || !changes.transforms.empty() || !changes.visibility.empty())
  {
    // (of what moved or was shown, only an entity with a light moves one or shows it)
    const auto lit = [&](const std::set<EntityId>& ids) {
      return std::any_of(ids.begin(), ids.end(), [&](EntityId id) {
        const Entity* e = scene.entity(id);
        return e && !e->light.isNone();
      });
    };
    if(fresh || changes.structure || !changes.lights.empty() || lit(changes.transforms) || lit(changes.visibility))
      syncLights(scene);
    result.changed = true;
  }
  // the emissive table: its emitters came, went, moved, were shown or hidden, or their materials
  // changed (any slot change counts, so an entry never names a renumbered slot), this frame. Their
  // vertex writes only mark it stale: one O(emissive triangles) build once they stop, not one a
  // dial or drape frame, with the weights lagging meanwhile (the shader reads live geometry). A shown
  // instance whose material's weight moved (a texture landed with its mean; it may start or stop
  // emitting) counts too: the table holds the weights both sides of the MIS read.
  bool emitterMoved = false, emitterWritten = false, emitterRelit = false;
  for(const uint32_t relit : m_relitSlots)
    eachWithMaterial(relit, [&](uint32_t, const Instance& inst) { emitterRelit |= inst.shown; });
  if(!changes.transforms.empty() || !written.empty())
    eachEmitter([&](uint32_t, const Instance& inst) {
      if(!inst.shown)
        return;
      emitterMoved |= changes.transforms.count(inst.entity) > 0;
      emitterWritten |= written.count(inst.mesh) > 0;
    });
  m_relitSlots.clear();
  // a textured emitter's own triangles weighed, now that their texels are averaged
  const bool texelsLanded = takeTexelAverages();
  if(emitterWritten)
  {
    m_emissiveStale     = true;
    m_emitterWriteFrame = m_gpu.frame();
  }
  // (instances that come, go or are shown count only when they emit: m_emittersChanged)
  if(fresh || materialsWritten || std::exchange(m_emittersChanged, false) || emitterMoved || emitterRelit || texelsLanded
     || (emissiveSettled && !emitterWritten))
  {
    fv::timing::Accum time("emissive rebuild");
    if(emitterWritten || emissiveSettled)
      m_emitterBoxes.clear();  // their vertices are elsewhere
    m_work.emissiveBuilds++;
    syncEmissive(scene);
    m_emissiveStale = false;
    result.changed  = true;
  }
  if(m_descDirty || result.buffersChanged || !m_sceneDesc)
  {
    writeSceneDesc();
    result.changed = true;
  }
  // nothing else moved than what leaves the picture as it was: a still goes on
  result.samePicture = !result.changed && (result.imagesMoved || m_compactedOnly);
  result.changed     = result.changed || result.samePicture;
  m_compactedOnly    = false;
  // everything uploaded above, before the frame's shading reads it
  if(result.changed || slotsFollowed || std::exchange(m_woke, false))
    m_gpu.barrier(GpuBarrier::eTransferToShader);
  // what this sync let go of and didn't take again
  trimGrace(m_options.textureGraceBytes);
  m_tablesMoved = m_bitsChanged = m_descDirty = false;
  result.featuresChanged                      = changes.features;
  return result;
}

// Instances for what the entities draw that is new, holes for what they no longer do, and the prims,
// meshes and material slots that follow them. An entity's runs are matched with the ones it had by
// their mesh and submesh, and of a run that stays the copies it had stay: those keep their slots.
void Residency::syncStructure(RetainedScene& scene, std::span<const EntityId> entities, std::span<const EntityId> gone, const std::set<MeshId>* without, SyncResult& result)
{
  struct Wanted
  {
    RetainedScene::EntityDraws draws;     // what it draws now, less the runs of the meshes left out
    std::vector<uint8_t>       deformed;  // per run: whether its entity draws its mesh deformed
    std::vector<int32_t>       from;      // per run: the run it had that this is, -1 for a new one
  };
  std::vector<Wanted> wanted(entities.size());
  for(size_t i = 0; i < entities.size(); i++)
  {
    Wanted& w = wanted[i];
    w.draws   = scene.drawsOf(entities[i]);
    std::vector<DrawItem>& runs = w.draws.runs;
    std::erase_if(runs, [&](const DrawItem& run) {
      return m_parked.count(run.mesh) > 0 || m_arriving.count(run.mesh) > 0 || (without && without->count(run.mesh) > 0);
    });
    // (a submesh an entity names twice is drawn once)
    for(size_t r = 1; r < runs.size();)
      if(std::any_of(runs.begin(), runs.begin() + ptrdiff_t(r), [&](const DrawItem& o) { return o.mesh == runs[r].mesh && o.submesh == runs[r].submesh; }))
        runs.erase(runs.begin() + ptrdiff_t(r));
      else
        r++;
    for(const DrawItem& run : runs)
      w.deformed.push_back(deforms(scene, run.entity, run.mesh));
    w.from.assign(runs.size(), -1);
    m_work.entities++;
  }

  // A run's copies from `first` on: they share its prim, its drawer and its material, each holding a
  // user of them, so those are given back once for all (one at a time, the lookups were most of what
  // a planet's thousands of plants' slots a frame cost). Their slots go back to the pool together, at
  // their retire frame.
  std::vector<uint32_t> retired;
  const auto            letGo = [&](const EntityDraw& d, size_t run, uint32_t first) {
    if(first >= d.copies)
      return;
    const Instance& any    = *m_instances[d.slot(run, first)];
    const uint32_t  others = d.copies - first - 1;
    m_emittersChanged |= slotEmits(any.materialSlot);
    m_prims[any.prim]->users -= others;
    releasePrim(any.prim);
    if(any.deformed)
    {
      m_drawers.at({any.entity, any.mesh}).users -= others;
      releaseDrawer({any.entity, any.mesh});
    }
    if(const auto m = m_materials.find(any.material); m != m_materials.end())
      m->second.users -= others;
    releaseMaterial(any.material);
    for(uint32_t copy = first; copy < d.copies; copy++)
    {
      const uint32_t slot = d.slot(run, copy);
      m_prevWorlds[slot]  = glm::mat4(0.f);  // a hole's motion row is zeroed with its render node
      m_dirtyPrevNodes.push_back(slot);
      // (left in m_movedLast: the next sync passes over a hole, and a slot taken again meanwhile starts at rest)
      m_instances[slot].reset();
      retired.push_back(slot);
      m_dirtyNodes.push_back(slot);  // a hole: its row zeroed
    }
    result.drawListChanged = true;
  };
  const auto uncount = [&](const EntityDraw& d, size_t run) {
    const Instance& first = *m_instances[d.slot(run, 0)];
    countRun(d.entity, first.prim, first.materialSlot, -1);
  };

  // gone first, so a prim or a material an instance moves to is not retired under it; an instance
  // that now draws deformed, or no longer does, goes and comes back on the other prim
  for(const EntityId id : gone)
    if(EntityDraw* d = drawOf(id))
    {
      for(size_t r = 0; r < d->runs.size(); r++)
      {
        uncount(*d, r);
        letGo(*d, r, 0);
      }
      *d = {};
    }
  for(size_t i = 0; i < entities.size(); i++)
  {
    EntityDraw* d = drawOf(entities[i]);
    if(!d)
      continue;
    Wanted&        w      = wanted[i];
    const uint32_t copies = w.draws.runs.empty() ? 0 : w.draws.at.count();
    for(size_t was = 0; was < d->runs.size(); was++)
    {
      const EntityDraw::Run& run  = d->runs[was];
      const Instance&        kept = *m_instances[d->slot(was, 0)];
      int32_t                now  = -1;
      for(size_t k = 0; k < w.draws.runs.size() && now < 0; k++)
        if(w.from[k] < 0 && w.draws.runs[k].mesh == run.mesh && w.draws.runs[k].submesh == run.submesh)
          now = int32_t(k);
      // a drawer runs the passes it was made for: one that should run others is made again
      const auto sameDrawer = [&] {
        const DrawerGpu* drawer = kept.deformed ? &m_drawers.at({kept.entity, kept.mesh}) : nullptr;
        if(!drawer)
          return true;
        const MeshRecord* r    = scene.mesh(kept.mesh);
        const Entity*     e    = scene.entity(kept.entity);
        const bool        skin = r && e && e->mesh && scene.skin(e->mesh->skin) && r->skins();
        return r && drawer->morph == !r->targets.empty() && drawer->skin == skin;
      };
      const bool stays = now >= 0 && bool(w.deformed[size_t(now)]) == kept.deformed && sameDrawer();
      if(stays)
        w.from[size_t(now)] = int32_t(was);
      else
        uncount(*d, was);
      letGo(*d, was, stays ? copies : 0);
    }
  }
  if(!retired.empty())
    m_gpu.retire([pool = m_instancePool, slots = std::move(retired)] {
      for(const uint32_t slot : slots)
        pool->destroyID(slot);
    });

  for(size_t i = 0; i < entities.size(); i++)
  {
    const EntityId entity = entities[i];
    Wanted&        w      = wanted[i];
    EntityDraw*    d      = drawOf(entity);
    if(w.draws.runs.empty())
    {
      if(d)
        *d = {};  // (all it had were let go of above)
      continue;
    }
    const RetainedScene::Placement& at     = w.draws.at;
    const uint32_t                  copies = at.count();
    // drawing what it drew: its runs and copies kept, and their materials (syncRows places it then
    // only as its transform and visibility changes say)
    bool                            same   = d && d->copies == copies && d->runs.size() == w.draws.runs.size();
    EntityDraw                      draw;
    draw.entity = entity;
    draw.copies = copies;
    draw.slots.resize(w.draws.runs.size() * copies);
    for(size_t r = 0; r < w.draws.runs.size(); r++)
    {
      const DrawItem& run = w.draws.runs[r];
      draw.runs.push_back({run.mesh, run.submesh, bool(w.deformed[r])});
      const int32_t was = w.from[r];
      same              = same && was >= 0;
      // (its new copies' prim, drawer and material: found for the first, a user more for the rest)
      std::optional<uint32_t> prim, materialSlot;
      DrawerGpu*              drawer   = nullptr;
      MaterialSlot*           material = nullptr;
      for(uint32_t copy = 0; copy < copies; copy++)
      {
        uint32_t& slot = draw.slots[r * copies + copy];
        m_work.instances++;
        if(was >= 0 && copy < d->copies)
        {
          // its material slot follows a new material binding
          slot           = d->slot(size_t(was), copy);
          Instance& inst = *m_instances[slot];
          if(inst.material != run.material)
          {
            same = false;
            if(copy == 0)
              countRun(entity, inst.prim, inst.materialSlot, -1);
            const uint32_t materialSlot = acquireMaterial(scene, run.material);
            m_emittersChanged |= slotEmits(inst.materialSlot) || slotEmits(materialSlot);
            releaseMaterial(inst.material);
            inst.material     = run.material;
            inst.materialSlot = materialSlot;
            m_dirtyNodes.push_back(slot);
            if(copy == 0)
              countRun(entity, inst.prim, inst.materialSlot, 1);
            // its raster list and its emitters follow the material, which may be drawn already (so
            // nothing is converted that would say so)
            result.drawListChanged = true;
          }
          continue;
        }
        const bool ok = m_instancePool->createID(slot);
        assert(ok && "out of instance slots");
        (void)ok;
        if(slot >= m_instances.size())
          m_instances.resize(size_t(slot) + 1);
        Instance inst;
        inst.entity   = entity;
        inst.mesh     = run.mesh;
        inst.submesh  = run.submesh;
        inst.copy     = copy;
        inst.deformed = bool(w.deformed[r]);
        if(!prim)
        {
          if(inst.deformed)
            (drawer = &acquireDrawer(scene, entity, run.mesh))->users++;
          prim = acquirePrim(scene, run.mesh, run.submesh, inst.deformed ? entity : EntityId{});
          if(m_gpu.takeAllocationFailed())
            m_failedMeshes.insert(run.mesh);
          materialSlot = acquireMaterial(scene, run.material);
          m_emittersChanged |= slotEmits(*materialSlot);
          if(const auto m = m_materials.find(run.material); m != m_materials.end())
            material = &m->second;
        }
        else
        {
          if(drawer)
            drawer->users++;
          m_prims[*prim]->users++;
          if(material)
            material->users++;
        }
        inst.prim         = *prim;
        inst.material     = run.material;
        inst.materialSlot = *materialSlot;
        inst.world        = at.worldOf(copy);
        inst.shown        = at.shownOf(copy);
        inst.offCamera    = at.offCamera;
        inst.link         = at.link;
        m_instances[slot] = inst;
        m_dirtyNodes.push_back(slot);
        // a new slot starts where it is: no motion, never the motion of what had the slot before
        if(slot >= m_prevWorlds.size())
          m_prevWorlds.resize(size_t(slot) + 1, glm::mat4(0.f));
        m_prevWorlds[slot] = inst.world;
        m_dirtyPrevNodes.push_back(slot);
        result.drawListChanged = true;
        if(copy == 0)
          countRun(entity, inst.prim, inst.materialSlot, 1);  // (a run that stays has its first copy)
      }
    }
    // placed as it was, for what it had (syncRows places them again); as it is, when new
    if(d)
    {
      if(!same)
        m_restructured.push_back(entity);
      draw.world     = d->world;
      draw.shown     = d->shown;
      draw.offCamera = d->offCamera;
      draw.link      = d->link;
    }
    else
    {
      draw.world     = at.world;
      draw.shown     = at.shown;
      draw.offCamera = at.offCamera;
      draw.link      = at.link;
    }
    measure(draw);
    if(entity.index >= m_draws.size())
      m_draws.resize(size_t(entity.index) + 1);
    m_draws[entity.index] = std::move(draw);
  }
  if(result.drawListChanged)
    result.changed = true;
}

std::set<MeshId> Residency::syncDisplacements(const RetainedScene& scene, const std::set<MeshId>& meshes)
{
  std::set<MeshId> moved;
  for(MeshId id : meshes)
  {
    auto              it     = m_meshes.find(id);
    const MeshRecord* record = scene.mesh(id);
    if(it == m_meshes.end() || !record)
      continue;
    // a refined mesh's per cage vertex, before its levels; one drawn as it is, per drawn vertex
    MeshGpu&                      mesh   = it->second;
    BufferHandle&                 buffer = mesh.refine ? mesh.refine->displacement : mesh.displacement;
    const std::vector<glm::vec3>& d      = record->displacement;
    if(d.size() != (mesh.refine ? record->cage.size() : size_t(record->vertexCount())) || d.empty())
    {
      if(!buffer)
        continue;
      retireBuffer(std::exchange(buffer, {}));
    }
    else
    {
      if(!buffer || m_gpu.bufferSize(buffer) != d.size() * sizeof(glm::vec3))
      {
        retireBuffer(buffer);
        buffer = m_gpu.createBuffer({.size = d.size() * sizeof(glm::vec3), .usage = eBufferStorage, .name = "displacement", .mayFail = true});
      }
      m_gpu.upload(buffer, 0, bytesOf(d));
    }
    moved.insert(id);
  }
  return moved;
}

std::set<MeshId> Residency::syncHd(const RetainedScene& scene, const std::set<MeshId>& meshes)
{
  std::set<MeshId>      moved;
  std::vector<MeshGpu*> bases;
  for(MeshId id : meshes)
  {
    auto              it     = m_meshes.find(id);
    const MeshRecord* record = scene.mesh(id);
    if(it == m_meshes.end() || !record || !it->second.refine)
      continue;
    MeshGpu::Refine& r = *it->second.refine;
    if(!record->hd && !r.hdOffsets)
      continue;
    uploadHd(*record, r);
    moved.insert(id);
    bases.push_back(&it->second);
    // its prims' and its drawers' prims' bounds widen or narrow with the edits' reach
    for(int32_t p : it->second.prims)
      if(p >= 0)
        fitBounds(*m_prims[size_t(p)], *record);
    for(auto& [key, d] : m_drawers)
      if(key.second == id)
        for(int32_t p : d.prims)
          if(p >= 0)
            fitBounds(*m_prims[size_t(p)], *record);
  }
  // an unposed base is made from its cage here and nowhere else; a posed one's drawers run again
  refineOnGpu(bases);
  return moved;
}

// Every mesh whose vertices were edited, uploaded again; its BLASes refit, or rebuilt when a
// stream's buffer had to be replaced (the build data holds its address). Returns the meshes written.
std::set<MeshId> Residency::syncVertices(RetainedScene& scene, const std::set<MeshId>& meshes, SyncResult& result)
{
  std::set<MeshId>      written;
  std::vector<uint32_t> refits;  // after every upload, behind one barrier
  std::vector<MeshGpu*> refined;  // their positions and normals made from their cages
  std::optional<fv::timing::Accum> timeSync;  // a frame's, when it has edits
  if(!meshes.empty())
    timeSync.emplace("vertex sync");
  for(MeshId id : meshes)
  {
    auto              it     = m_meshes.find(id);
    const MeshRecord* record = scene.mesh(id);
    if(it == m_meshes.end() || !record || it->second.contentRev == record->contentRev)
      continue;
    MeshGpu& gpu = it->second;
    // each edited mesh's upload and bounds: a refined one sends its cage, an unrefined one its whole
    // positions and normals and rescans its index lists (the host logs both once a second)
    fv::timing::Accum  timeMesh(gpu.refine ? "vertex sync: refined mesh" : "vertex sync: unrefined mesh");
    const BufferHandle before = gpu.positions;
    uploadStreams(*record, gpu, true);
    if(gpu.refine)
      refined.push_back(&gpu);
    const bool moved = gpu.positions != before;
    // come a long way from what its BLASes were built for: they are built again, static and drawn
    // deformed alike, when their refits would come (or once the gap since the last has gone by)
    if(std::vector<glm::vec3> shape = shapeSample(*record); reshapedFar(gpu.builtShape, shape))
      reshaped(id, gpu, std::move(shape));
    // its static prims get motion from here on: their positions are copied at the next sync
    if(std::any_of(gpu.prims.begin(), gpu.prims.end(), [](int32_t p) { return p >= 0; }))
    {
      if(moved || !gpu.prevPositions)
      {
        retireBuffer(gpu.prevPositions);
        gpu.prevPositions = m_gpu.createBuffer(
            {.size = m_gpu.bufferSize(gpu.positions), .usage = eBufferStorage, .name = "previous positions"});
        if(std::exchange(gpu.prevValid, false))
          for(int32_t p : gpu.prims)
            if(p >= 0)
              m_dirtyPrevPrims.insert(uint32_t(p));
      }
      m_meshesWritten.insert(id);
    }
    for(int32_t p : gpu.prims)
    {
      if(p < 0)
        continue;
      Prim& prim               = *m_prims[size_t(p)];
      prim.input.vertexAddress = m_gpu.bufferAddress(gpu.positions);
      prim.input.vertexCount   = gpu.vertexCount;
      fitBounds(prim, *record);
      if(moved || !prim.blas)
      {
        retireAccel(prim.blas, "its mesh's buffers moved");
        prim.blas = {};  // built with the others in syncRows
        m_primsReblased.push_back(uint32_t(p));
      }
      else
        refits.push_back(uint32_t(p));
    }
    // its drawers' prims: bounds of the new base (the passes and their refits follow in syncDeforms)
    for(auto& [key, d] : m_drawers)
      if(key.second == id)
        for(int32_t p : d.prims)
          if(p >= 0)
            fitBounds(*m_prims[size_t(p)], *record);
    if(moved)
      result.buffersChanged = true;
    result.verticesWritten = true;
    result.changed         = true;
    written.insert(id);
  }
  refineOnGpu(refined);
  if(refits.empty())
    return written;
  m_gpu.barrier(GpuBarrier::eTransferToBuild);
  for(uint32_t p : refits)
    refit(p);
  m_gpu.barrier(GpuBarrier::eBuildToBuild);  // the TLAS build reads them
  return written;
}

bool Residency::reshaped(MeshId id, MeshGpu& gpu, std::vector<glm::vec3> shape)
{
  const uint64_t frame = m_gpu.frame();
  if(gpu.reshapedAt && frame < *gpu.reshapedAt + m_options.reshapeGapFrames)
  {
    m_reshapeLater.insert(id);
    return false;
  }
  m_reshapeLater.erase(id);
  gpu.reshapedAt = frame;
  gpu.builtShape = std::move(shape);
  for(int32_t p : gpu.prims)
    if(p >= 0)
      m_prims[size_t(p)]->outgrown = true;
  for(auto& [key, d] : m_drawers)
    if(key.second == id)
      for(int32_t p : d.prims)
        if(p >= 0)
          m_prims[size_t(p)]->outgrown = true;
  return true;
}

void Residency::rebuildReshaped(RetainedScene& scene, SyncResult& result, const std::set<MeshId>& written)
{
  if(m_reshapeLater.empty())
    return;
  std::vector<uint32_t> builds;
  const uint64_t        frame = m_gpu.frame();
  for(auto it = m_reshapeLater.begin(); it != m_reshapeLater.end();)
  {
    const MeshId      id     = *it;
    auto              found  = m_meshes.find(id);
    const MeshRecord* record = scene.mesh(id);
    if(found == m_meshes.end() || !record)
    {
      it = m_reshapeLater.erase(it);
      continue;
    }
    MeshGpu& gpu = found->second;
    if(gpu.reshapedAt && frame < *gpu.reshapedAt + m_options.reshapeGapFrames)
    {
      ++it;
      continue;
    }
    it = m_reshapeLater.erase(it);
    // a mesh written this sync was looked at there; one that has since come back near its BLASes' shape waits no more
    if(written.count(id) || !reshapedFar(gpu.builtShape, shapeSample(*record)) || !reshaped(id, gpu, shapeSample(*record)))
      continue;
    // built now: what wasn't written this sync has no refit coming to do it
    for(int32_t p : gpu.prims)
      if(p >= 0 && m_prims[size_t(p)]->blas)
        builds.push_back(uint32_t(p));
    for(auto& [key, d] : m_drawers)
      if(key.second == id)
        for(int32_t p : d.prims)
          if(p >= 0 && m_prims[size_t(p)]->blas)
            builds.push_back(uint32_t(p));
  }
  if(builds.empty())
    return;
  m_gpu.barrier(GpuBarrier::eTransferToBuild);
  for(uint32_t p : builds)
    refit(p);  // outgrown: built again
  m_gpu.barrier(GpuBarrier::eBuildToBuild);
  // the TLAS is built again over the new BLASes, as after a vertex edit's
  result.verticesWritten = true;
  result.changed         = true;
}

namespace {

}  // namespace

void Residency::reportHairProbe()
{
  if(!m_hairProbe || m_hairProbe->size() < 241)
    return;
  std::vector<std::pair<uint64_t, glm::vec3>> s;
  s.swap(*m_hairProbe);
  std::sort(s.begin(), s.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  // frame to frame: how far the tip went, and its acceleration a frame (|p - 2 p' + p''|: what a step that
  // came late, twice or not at all shows as), in cm
  std::vector<double> moves, accels;
  uint32_t            still = 0, gaps = 0;
  for(size_t i = 1; i < s.size(); i++)
  {
    if(s[i].first != s[i - 1].first + 1)
      gaps++;
    const double d = glm::length(s[i].second - s[i - 1].second);
    if(d < 1e-5)
      still++;
    moves.push_back(d);
    if(i >= 2)
      accels.push_back(glm::length(s[i].second - 2.f * s[i - 1].second + s[i - 2].second));
  }
  const auto stats = [](std::vector<double> v) {
    double sum = 0, sq = 0;
    for(double x : v)
    {
      sum += x;
      sq += x * x;
    }
    const double mean = v.empty() ? 0 : sum / double(v.size());
    std::sort(v.begin(), v.end());
    return std::array<double, 4>{mean, v.empty() ? 0 : std::sqrt(std::max(0.0, sq / double(v.size()) - mean * mean)), v.empty() ? 0 : v[v.size() * 99 / 100],
                                 v.empty() ? 0 : v.back()};
  };
  const auto m = stats(moves), a = stats(accels);
  fv::timing::line(fmt::format("hair probe: {} frames ({} not drawn between), tip still on {}; tip move a frame {:.3f} cm mean, {:.3f} sd, "
                               "{:.3f} p99, {:.3f} most; its acceleration a frame {:.3f} mean, {:.3f} sd, {:.3f} p99, {:.3f} most",
                               s.size(), gaps, still, m[0], m[1], m[2], m[3], a[0], a[1], a[2], a[3]));
}

void Residency::retireHair(HairGpu& hair)
{
  for(BufferHandle* b : {&hair.strands, &hair.points, &hair.x, &hair.prev, &hair.last, &hair.target, &hair.was, &hair.drawn, &hair.cageMap,
                         &hair.cageAlong, &hair.cageLead, &hair.cageShare, &hair.posed, &hair.out, &hair.field1, &hair.turn, &hair.crowded, &hair.buffers})
    retireBuffer(*b);
  hair = {};
}

void Residency::syncHairs(RetainedScene& scene, SyncResult& result)
{
  // let go of what the scene has dropped, or whose drawer has gone: the drawer draws its skin again
  for(auto it = m_hairs.begin(); it != m_hairs.end();)
  {
    const HairSim* sim    = scene.hairSim(it->first.first, it->first.second);
    const auto     drawer = m_drawers.find(it->first);
    if(sim && sim->tables && drawer != m_drawers.end() && drawer->second.posed)
    {
      ++it;
      continue;
    }
    retireHair(it->second);
    if(drawer != m_drawers.end())
    {
      drawer->second.ran = false;
      m_wakeAsked.insert(it->first.second);
    }
    it = m_hairs.erase(it);
  }
  for(const auto& [key, sim] : scene.hairSims())
  {
    const auto drawer = m_drawers.find(key);
    const auto mesh   = m_meshes.find(key.second);
    if(!sim.tables || drawer == m_drawers.end() || !drawer->second.posed || mesh == m_meshes.end() || !mesh->second.refine)
      continue;
    HairGpu&       hair      = m_hairs[key];
    const uint32_t cageCount = uint32_t(mesh->second.refine->levels.front().sourceCount);
    bool           layout    = false;
    // its tables: buffers made for them, their state to start from the targets
    if(hair.tables != sim.tables || hair.cageCount != cageCount)
    {
      const HairTables& t = *sim.tables;
      if(t.cageMap.size() != cageCount || t.cageAlong.size() != cageCount || t.cageLead.size() != cageCount || t.cageShare.size() != cageCount)
        continue;  // made for another cage: wait for the tables of this one
      const std::shared_ptr<const HairField> keepField = hair.field;
      retireHair(hair);
      hair.tables      = sim.tables;
      hair.strandCount = uint32_t(t.strands.size());
      hair.pointCount  = uint32_t(t.points.size());
      hair.cageCount   = cageCount;
      const auto make  = [&](BufferHandle& b, uint64_t bytes, const char* name) {
        b = m_gpu.createBuffer({.size = std::max<uint64_t>(bytes, 16), .usage = eBufferStorage, .name = name});
      };
      make(hair.strands, t.strands.size() * sizeof(shaderio::HairStrand), "hair strands");
      make(hair.points, t.points.size() * sizeof(shaderio::HairPoint), "hair points");
      for(BufferHandle* b : {&hair.x, &hair.prev, &hair.last, &hair.target, &hair.was, &hair.drawn, &hair.turn})
        make(*b, t.points.size() * sizeof(glm::vec4), "hair state");
      make(hair.cageMap, t.cageMap.size() * sizeof(glm::uvec2), "hair cage map");
      make(hair.cageAlong, t.cageAlong.size() * sizeof(float), "hair cage along");
      make(hair.cageLead, t.cageLead.size() * sizeof(glm::uvec4), "hair cage leads");
      make(hair.cageShare, t.cageShare.size() * sizeof(glm::vec4), "hair cage shares");
      make(hair.posed, uint64_t(cageCount) * sizeof(glm::vec3), "hair targets");
      make(hair.out, uint64_t(cageCount) * sizeof(glm::vec3), "hair drawn");
      make(hair.buffers, sizeof(shaderio::HairBuffers), "hair buffers");
      hair.crowdNodes = t.crowdSize.x * t.crowdSize.y * t.crowdSize.z;
      if(hair.crowdNodes > 0u)
        make(hair.crowded, uint64_t(hair.crowdNodes) * sizeof(uint32_t), "hair crowd");
      // the first of them have the numbers of those that are simulated: pass 1 has a thread for each
      std::vector<shaderio::HairStrand> strands = t.strands;
      hair.simulated                            = 0;
      for(uint32_t s = 0; s < hair.strandCount; s++)
        if(t.strands[s].span.y >= 2u)
          strands[hair.simulated++].leads.w = int32_t(s);
      m_gpu.upload(hair.strands, 0, bytesOf(strands));
      m_gpu.upload(hair.points, 0, bytesOf(t.points));
      m_gpu.upload(hair.cageMap, 0, bytesOf(t.cageMap));
      m_gpu.upload(hair.cageAlong, 0, bytesOf(t.cageAlong));
      m_gpu.upload(hair.cageLead, 0, bytesOf(t.cageLead));
      m_gpu.upload(hair.cageShare, 0, bytesOf(t.cageShare));
      hair.start  = true;
      hair.due    = true;
      hair.behind = 0;
      hair.field  = nullptr;
      (void)keepField;
      layout = true;
    }
    // the colliders' grid, when it is another
    if(hair.field != sim.field)
    {
      retireBuffer(hair.field1);
      hair.field = sim.field;
      if(hair.field && !hair.field->distance.empty())
      {
        hair.field1 = m_gpu.createBuffer({.size = hair.field->distance.size() * sizeof(float), .usage = eBufferStorage, .name = "hair colliders"});
        m_gpu.upload(hair.field1, 0, bytesOf(hair.field->distance));
      }
      layout = true;
    }
    bool asked = false;
    // a step asked for the first time: the clock goes on by it, the figure's move carries the state
    const HairStep& step  = sim.step;
    const bool      fresh = step.serial != hair.serial;
    // what wasn't asked this frame isn't stepped (a step asked and not yet run waits for its run)
    if(!hair.due)
      hair.steps = 0;
    if(fresh)
    {
      hair.serial = step.serial;
      if(step.awake)
      {
        hair.behind += std::clamp(step.seconds, 0.0, kHairSmallStep * kHairMostSteps);
        hair.steps = uint32_t(std::min<double>(std::floor(hair.behind / kHairSmallStep), kHairMostSteps));
        hair.behind -= hair.steps * kHairSmallStep;
        hair.behind = std::clamp(hair.behind, 0.0, kHairSmallStep);
        asked       = true;
        hair.due    = true;
        // its BLASes, refitted every frame, built again once a while as it moves (what reshapeGapFrames
        // gives a mesh whose vertices are uploaded: nothing of the GPU's shape is read here to say how far)
        const bool whole   = m_gpu.frame() >= hair.rebuiltAt + m_options.reshapeGapFrames;
        const bool standIn = m_gpu.frame() >= hair.standInAt + m_options.standInGapFrames;
        if(whole)
          hair.rebuiltAt = m_gpu.frame();
        if(standIn)
          hair.standInAt = m_gpu.frame();
        for(int32_t p : m_drawers.find(key)->second.prims)
          if(p >= 0 && (m_prims[size_t(p)]->use == SubmeshUse::eTraced ? standIn : whole))
            m_prims[size_t(p)]->outgrown = true;
      }
      else if(hair.awake)
      {
        // come to rest: drawn once more where it stands, its BLASes built again for that shape
        hair.due = true;
        const auto d = m_drawers.find(key);
        for(int32_t p : d->second.prims)
          if(p >= 0)
            m_prims[size_t(p)]->outgrown = true;
      }
      hair.awake = step.awake;
    }
    hair.share = float(hair.behind / kHairSmallStep);
    (void)layout;
    // what its passes read this frame, uploaded by syncDeforms if its drawer runs: a step asked, or (a pose,
    // a dial ran it) none, the state drawn as it stands
    const shaderio::HairFrame frame = hairFrame(step, hair.steps, hair.share, hair.start, asked, hair.field && hair.field1 ? hair.field.get() : nullptr, *hair.tables);
    const auto at = [&](BufferHandle b) { return b ? m_gpu.bufferAddress(b) : 0; };
    shaderio::HairBuffers& l = hair.layout;
    l.strands   = reinterpret_cast<shaderio::HairStrand*>(at(hair.strands));
    l.points    = reinterpret_cast<shaderio::HairPoint*>(at(hair.points));
    l.x         = reinterpret_cast<glm::vec4*>(at(hair.x));
    l.prev      = reinterpret_cast<glm::vec4*>(at(hair.prev));
    l.last      = reinterpret_cast<glm::vec4*>(at(hair.last));
    l.target    = reinterpret_cast<glm::vec4*>(at(hair.target));
    l.was       = reinterpret_cast<glm::vec4*>(at(hair.was));
    l.drawn     = reinterpret_cast<glm::vec4*>(at(hair.drawn));
    l.cageMap   = reinterpret_cast<glm::uvec2*>(at(hair.cageMap));
    l.cageAlong = reinterpret_cast<float*>(at(hair.cageAlong));
    l.cageLead  = reinterpret_cast<glm::uvec4*>(at(hair.cageLead));
    l.cageShare = reinterpret_cast<glm::vec4*>(at(hair.cageShare));
    l.turn      = reinterpret_cast<glm::vec4*>(at(hair.turn));
    l.crowded   = reinterpret_cast<uint32_t*>(at(hair.crowded));
    l.posed     = reinterpret_cast<glm::vec3*>(at(hair.posed));
    l.out       = reinterpret_cast<glm::vec3*>(at(hair.out));
    l.field     = reinterpret_cast<float*>(at(hair.field1));
    l.counts    = {hair.strandCount, hair.pointCount, hair.cageCount, 0u};
    l.step      = frame;
    // its mesh drawn again this frame, woken first if memory settled it
    if(hair.due)
    {
      m_wakeAsked.insert(key.second);
      result.changed = true;
    }
  }
}

void Residency::ensureCapacity(SyncResult& result)
{
  const uint32_t instances = capacityFor(uint32_t(m_instances.size()), m_options.minInstances);
  if(instances != m_instanceCapacity)
  {
    retireBuffer(m_renderNodes);
    m_renderNodes = m_gpu.createBuffer(
        {.size = uint64_t(instances) * sizeof(shaderio::GltfRenderNode), .usage = eBufferStorage, .name = "render nodes"});
    m_instanceCapacity    = instances;
    m_allNodes            = true;  // a new buffer holds nothing, holes included
    result.buffersChanged = result.changed = true;
  }
  if(instances != m_tlasCapacity)
  {
    retireAccel(m_tlas);
    m_tlas                   = m_gpu.createTlas(instances);
    m_tlasCapacity           = instances;
    result.tlasHandleChanged = result.changed = true;
  }
  const uint32_t prims = capacityFor(uint32_t(m_prims.size()), m_options.minPrims);
  if(prims != m_primCapacity)
  {
    retireBuffer(m_renderPrims);
    m_renderPrims = m_gpu.createBuffer(
        {.size = uint64_t(prims) * sizeof(shaderio::GltfRenderPrimitive), .usage = eBufferStorage, .name = "render prims"});
    m_primCapacity        = prims;
    m_allPrims            = true;
    result.buffersChanged = result.changed = true;
  }
}

// The rows that differ from what is drawn, then the BLASes still to build, then the TLAS. Of the
// entities the store says moved or were shown, hidden or linked: each instance of one, or, of one
// only some copies of which did, those copies'.
void Residency::syncRows(RetainedScene& scene, const SceneChanges& changes, SyncResult& result)
{
  std::vector<uint32_t> nodes = std::exchange(m_dirtyNodes, {});  // (sorted below, once)
  if(m_allNodes)
    for(uint32_t s = 0; s < m_instances.size(); s++)
      nodes.push_back(s);
  m_allNodes       = false;
  const auto place = [&](EntityId id, bool all) {
    EntityDraw* d = drawOf(id);
    if(!d)
      return;
    const std::optional<RetainedScene::Placement> found = scene.placementOf(id);
    if(!found || found->count() != d->copies)
      return;  // (not as it is drawn)
    const RetainedScene::Placement& at = *found;
    m_work.entities++;
    const auto moved = changes.copies.find(id);
    const bool whole = all || moved == changes.copies.end() || moved->second.all || at.world != d->world || at.shown != d->shown
                       || at.offCamera != d->offCamera || at.link != d->link;
    const auto copy = [&](uint32_t c) {
      const glm::mat4 world = at.worldOf(c);
      const bool      shown = at.shownOf(c);
      for(size_t r = 0; r < d->runs.size(); r++)
      {
        const uint32_t slot = d->slot(r, c);
        Instance&      inst = *m_instances[slot];
        bool           row  = false;
        m_work.instances++;
        if(inst.shown != shown)
        {
          inst.shown               = shown;
          result.visibilityChanged = row = true;  // the TLAS row, not the render node
          m_emittersChanged |= slotEmits(inst.materialSlot);
        }
        if(inst.offCamera != at.offCamera)
        {
          inst.offCamera = at.offCamera;
          row            = true;  // its row's mask alone: it lights and is lit as before
        }
        if(inst.link != at.link)
        {
          if(inst.link.unlit != at.link.unlit)
            nodes.push_back(slot);  // its render node
          inst.link = at.link;
          row       = true;  // its row's mask, and the picture starts again as for any row
        }
        if(inst.world != world)
        {
          // drawn last where it was: its motion row, until the next sync brings it to rest
          m_prevWorlds[slot] = inst.world;
          m_dirtyPrevNodes.push_back(slot);
          m_movedLast.push_back(slot);
          inst.world = world;
          nodes.push_back(slot);
        }
        if(row)
          m_tlasTouched.push_back(slot);
        if(!whole)
          grow(*d, inst);
      }
    };
    if(whole)
    {
      for(uint32_t c = 0; c < d->copies; c++)
        copy(c);
      d->world     = at.world;
      d->shown     = at.shown;
      d->offCamera = at.offCamera;
      d->link      = at.link;
      measure(*d);
    }
    else
    {
      std::vector<uint32_t> which = moved->second.which;  // (some perhaps twice)
      sortUnique(which);
      for(const uint32_t c : which)
        if(c < d->copies)
          copy(c);
    }
  };
  for(const EntityId id : std::exchange(m_restructured, {}))
    place(id, true);
  for(const EntityId id : changes.transforms)
    place(id, false);
  for(const EntityId id : changes.visibility)
    if(!changes.transforms.count(id))
      place(id, false);
  // (a BLAS held for the TLAS that pointed at it: one built without it, so that it can go)
  bool tlasRows = !nodes.empty() || !m_tlasTouched.empty() || !m_tlasRefs->held.empty();

  sortUnique(nodes);  // the rows written in runs

  // prims: new ones and the ones to build again, or every row into a new table
  std::set<uint32_t>    prims;
  std::vector<uint32_t> builds;
  for(uint32_t p = 0; p < m_prims.size(); p++)
    if(m_prims[p] && !m_prims[p]->blas && traced(*m_prims[p]))
    {
      builds.push_back(p);
      prims.insert(p);
    }
  if(m_allPrims)
    for(uint32_t p = 0; p < m_prims.size(); p++)
      prims.insert(p);
  m_allPrims = false;

  if(!nodes.empty() || !prims.empty())
    m_gpu.barrier(GpuBarrier::eTransferToBuild);
  writeRenderNodes(nodes);
  m_tlasPlaced.insert(m_tlasPlaced.end(), nodes.begin(), nodes.end());
  writeRenderPrims(prims);
  // the copies first: built in an earlier frame, they don't wait for this frame's builds
  const bool otherRows = tlasRows;
  const bool compacted = !m_compacting.empty() && takeCompacted();
  tlasRows             = tlasRows || compacted;
  // a settled mesh's BVH built again to be compacted, one a sync, once there is room for it beside the old
  bool rebuilt = false;
  for(auto it = m_settleBuilds.begin(); it != m_settleBuilds.end() && !rebuilt;)
  {
    const uint32_t p = *it;
    if(p >= m_prims.size() || !m_prims[p] || !m_prims[p]->blas)
    {
      it = m_settleBuilds.erase(it);
      continue;
    }
    Prim&          prim  = *m_prims[p];
    const uint64_t bytes = m_gpu.accelBytes(prim.blas);
    if(const std::optional<int64_t> room = m_gpu.imageHeadroom(); room && *room < int64_t(bytes * 2))
      break;  // (and its scratch)
    m_gpu.barrier(GpuBarrier::eTransferToBuild);
    const AccelHandle built = m_gpu.buildBlas(prim.input, eAccelPreferFastTrace | eAccelAllowCompaction);
    if(m_gpu.takeAllocationFailed())
    {
      // no memory for it beside the one it has, which draws on: tried again in a later sync
      retireAccel(built, "found no memory to be built again compacted");
      break;
    }
    retireAccel(prim.blas, "settled: built again to be compacted");
    prim.blas       = built;
    m_primsReblased.push_back(p);
    prim.refittable = false;
    prim.compacting = true;
    prim.compacted  = false;
    prim.refits     = 0;
    prim.outgrown   = false;
    m_compacting.insert(p);
    it      = m_settleBuilds.erase(it);
    rebuilt = true;
  }
  tlasRows = tlasRows || rebuilt;
  for(uint32_t p : builds)
    build(p);
  if(!builds.empty() || tlasRows)
    m_gpu.barrier(GpuBarrier::eBuildToBuild);
  // (their scratch is found at that barrier, so any of them): the sync comes back here without them
  if(m_gpu.takeAllocationFailed() && !builds.empty())
  {
    for(uint32_t p : builds)
      m_failedMeshes.insert(m_prims[p]->mesh);
    return;
  }

  if(tlasRows || !builds.empty() || result.drawListChanged || result.tlasHandleChanged || result.verticesWritten || m_bitsChanged)
  {
    // the same surfaces, in a smaller BVH: nothing to start again for
    const bool onlyCompacted = (compacted || rebuilt) && !otherRows && builds.empty() && !result.drawListChanged && !result.tlasHandleChanged && !result.verticesWritten && !m_bitsChanged;
    buildTlas();
    m_gpu.barrier(GpuBarrier::eBuildToTrace);
    m_compactedOnly = onlyCompacted;
    result.changed  = result.changed || !onlyCompacted;
  }
  if(!nodes.empty() || !prims.empty())
    result.changed = true;
}

void Residency::writeRenderNodes(std::span<const uint32_t> slots)
{
  // (a row between two written is written again from its instance, as it was). One list for every run,
  // and a mesh's owner looked up once for the copies of it that follow one another.
  std::vector<shaderio::GltfRenderNode> rows;
  MeshId                                ownerOf;
  decltype(shaderio::GltfRenderNode::ownerID) owner{};
  for(const auto& [first, count] : runsOf(slots, kNodesBridged))
  {
    rows.assign(count, {});
    for(uint32_t i = 0; i < count; i++)
    {
      if(first + i >= m_instances.size() || !m_instances[first + i])
        continue;  // a hole: zeroed
      const Instance&           inst = *m_instances[first + i];
      shaderio::GltfRenderNode& row  = rows[i];
      row.objectToWorld = inst.world;
      row.worldToObject = glm::inverse(inst.world);
      row.materialID    = int(inst.materialSlot);
      row.renderPrimID  = int(inst.prim);
      if(inst.mesh != ownerOf)
      {
        const auto mesh = m_meshes.find(inst.mesh);
        owner           = mesh != m_meshes.end() ? renderNodeOwner(mesh->second.owner) : decltype(owner){};
        ownerOf         = inst.mesh;
      }
      row.ownerID = owner;
      row.unlit   = inst.link.unlit;
    }
    m_gpu.upload(m_renderNodes, uint64_t(first) * sizeof(shaderio::GltfRenderNode), bytesOf(rows));
  }
}

void Residency::writeRenderPrims(const std::set<uint32_t>& slots)
{
  for(const auto& [first, count] : runsOf(slots))
  {
    std::vector<shaderio::GltfRenderPrimitive> rows(count);
    for(uint32_t i = 0; i < count; i++)
    {
      shaderio::GltfRenderPrimitive& row = rows[i];
      row                                = {};
      const std::optional<Prim>& prim    = m_prims[first + i];
      if(!prim)
        continue;
      const MeshGpu&   mesh      = m_meshes.at(prim->mesh);
      const DrawerGpu* d         = prim->drawer.isNone() ? nullptr : &m_drawers.at({prim->drawer, prim->mesh});
      row.indices                = (glm::uvec3*)m_gpu.bufferAddress(prim->indices);
      row.vertexBuffer.positions = (glm::vec3*)m_gpu.bufferAddress(d ? d->positions : mesh.positions);
      row.vertexBuffer.normals   = (uint32_t*)m_gpu.bufferAddress(d ? d->normals : mesh.normals);
      row.vertexBuffer.tangents  = (uint32_t*)m_gpu.bufferAddress(d ? d->tangents : mesh.tangents);
      row.vertexBuffer.texCoord0 = (glm::vec2*)m_gpu.bufferAddress(mesh.uv0);
      row.vertexBuffer.texCoord1 = (glm::vec2*)m_gpu.bufferAddress(mesh.uv1);
      row.vertexBuffer.colors    = (glm::uint*)m_gpu.bufferAddress(mesh.colors);
      row.vertexBuffer.masks     = (glm::uint*)m_gpu.bufferAddress(mesh.masks);
    }
    m_gpu.upload(m_renderPrims, uint64_t(first) * sizeof(shaderio::GltfRenderPrimitive), bytesOf(rows));
  }
}

Residency::TraceCounts Residency::traceCounts() const
{
  TraceCounts out;
  for(size_t p = 0; p < m_primRows.size() && p < m_prims.size(); p++)
    if(m_primRows[p] && m_prims[p])
    {
      const uint64_t triangles = m_prims[p]->indexCount / 3;
      out.instances += m_primRows[p];
      out.triangles += triangles * m_primRows[p];
      out.unique += triangles;
    }
  return out;
}

// Rows up to the high-water mark: a live instance's, a hidden one's without its BLAS, a hole's null.
// Kept from build to build (m_tlasRows), and only what may be another is worked out again: a slot
// placed since (its transform), one shown, hidden or linked since, the instances of a prim whose BLAS
// is another, a row no build has had; every one only for a new TLAS or when a material's bits
// changed. Of those, only the rows that differ go to the device.
void Residency::buildTlas()
{
  std::vector<uint32_t> placed, touched;
  placed.swap(m_tlasPlaced);
  touched.swap(m_tlasTouched);
  sortUnique(placed);
  for(const uint32_t p : std::exchange(m_primsReblased, {}))
    for(auto it = m_primRuns.lower_bound({p, EntityId{0, 0}}); it != m_primRuns.end() && it->first.first == p; ++it)
      if(const EntityDraw* d = drawOf(it->first.second))
        for(size_t r = 0; r < d->runs.size(); r++)
          if(m_instances[d->slot(r, 0)]->prim == p)
            touched.insert(touched.end(), d->slots.begin() + ptrdiff_t(r * d->copies), d->slots.begin() + ptrdiff_t((r + 1) * d->copies));
  const size_t n     = m_instances.size();
  const bool   every = m_tlasRowsOf != m_tlas;  // a new TLAS: it holds nothing
  const bool   bits  = std::exchange(m_tlasAllRows, false);
  const bool   all   = every || bits;
  for(size_t s = m_tlasRows.size(); s < n; s++)
    touched.push_back(uint32_t(s));
  m_tlasRows.resize(n);
  m_tlasRowsOf = m_tlas;
  std::vector<uint32_t> changed;
  const uint64_t        frame  = m_gpu.frame();
  const auto            traced = [&](const TlasRow& r, uint32_t by) {  // by 1 or ~0 (one less)
    if(!r.blas)
      return;
    if(r.customIndex >= m_primRows.size())
      m_primRows.resize(size_t(r.customIndex) + 1, 0);
    m_primRows[r.customIndex] += by;
  };
  const auto            derive = [&](size_t s, bool moved) {
    const std::optional<Instance>& inst = m_instances[s];
    TlasRow&                       was  = m_tlasRows[s];
    TlasRow                        row;  // a hole's: null
    m_work.tlasRows++;
    if(inst)
    {
      if(moved)
        row = tlasRowOf(inst->world);
      else
        std::memcpy(row.transform, was.transform, sizeof(row.transform));
      row.customIndex                    = inst->prim;
      const nvvkgltf::MaterialBits& bits = m_materialStates[inst->materialSlot]->bits;
      row.mask = nvvkgltf::instanceMaskOf(bits, inst->offCamera, inst->link.unshadowed, inst->link.shadowless);
      row.flags                          = bits.instanceFlags;
      if(m_prims[inst->prim]->use == SubmeshUse::eTraced)
        row.mask &= uint8_t(~INSTANCE_MASK_CAMERA);
      if(inst->shown && this->traced(*m_prims[inst->prim]))
        row.blas = m_prims[inst->prim]->blas;
    }
    if(every || moved || row.customIndex != was.customIndex || row.mask != was.mask || row.flags != was.flags || row.blas != was.blas)
    {
      // (what it traces: the prim it named no longer by this row, the one it names now)
      traced(was, ~0U);
      traced(row, 1U);
      // what it points at now, and since when what it pointed at before no longer is pointed at by any
      m_tlasRefs->point(s, row.blas.value, frame);
      was = row;
      if(!every)
        changed.push_back(uint32_t(s));
    }
  };
  if(all)
  {
    size_t next = 0;
    for(size_t s = 0; s < n; s++)
    {
      while(next < placed.size() && placed[next] < s)
        next++;
      derive(s, every || (next < placed.size() && placed[next] == s));
    }
  }
  else
  {
    touched.insert(touched.end(), placed.begin(), placed.end());
    sortUnique(touched);
    size_t next = 0;
    for(const uint32_t s : touched)
    {
      if(s >= n)
        break;
      while(next < placed.size() && placed[next] < s)
        next++;
      derive(s, next < placed.size() && placed[next] == s);
    }
  }
  m_gpu.buildTlasRows(m_tlas, m_tlasRows, changed, every);
  m_tlasRefs->frame = frame;
  retireHeld();
}

void Residency::writeSceneDesc()
{
  if(!m_sceneDesc)
    m_sceneDesc = m_gpu.createBuffer({.size = sizeof(shaderio::GltfScene), .usage = eBufferStorage, .name = "scene"});
  shaderio::GltfScene desc{};
  desc.renderNodes           = (shaderio::GltfRenderNode*)m_gpu.bufferAddress(m_renderNodes);
  desc.renderPrimitives      = (shaderio::GltfRenderPrimitive*)m_gpu.bufferAddress(m_renderPrims);
  desc.materials             = (shaderio::GltfShadeMaterial*)m_gpu.bufferAddress(m_materialTable);
  desc.textureInfos          = (shaderio::GltfTextureInfo*)m_gpu.bufferAddress(m_textureInfoTable);
  desc.lights                = (shaderio::GltfLight*)m_gpu.bufferAddress(m_lightTable);
  desc.numLights             = int(m_lightCount);
  desc.iesProfiles           = (float*)m_gpu.bufferAddress(m_iesTable);
  desc.iesProfileSampleCount = nvvkgltf::kIesProfileSampleCount;
  desc.emissiveTriangles     = (shaderio::EmissiveTriangle*)m_gpu.bufferAddress(m_emissiveTable);
  desc.numEmissiveTriangles  = int(m_emissiveCount);
  desc.emissiveTotalWeight   = m_emissiveTotalWeight;
  desc.emissiveMeanLum       = m_emissiveMeanLum;
  desc.emissiveGroups        = (shaderio::EmissiveGroup*)m_gpu.bufferAddress(m_emissiveGroupTable);
  desc.numEmissiveGroups     = int(m_emissiveGroupCount);
  desc.emissiveLeafOfNode    = (int*)m_gpu.bufferAddress(m_emissiveLeafTable);
  desc.numEmissiveLeafOfNode = int(m_emissiveLeafCount);
  desc.waterGrids            = (shaderio::WaterGrid*)m_gpu.bufferAddress(m_waterGrids);
  desc.waterCells            = (glm::uvec2*)m_gpu.bufferAddress(m_waterCells);
  desc.waterRefs             = (uint32_t*)m_gpu.bufferAddress(m_waterRefs);
  desc.waterItems            = (shaderio::WaterItem*)m_gpu.bufferAddress(m_waterItems);
  desc.numWaterGrids         = int(m_waterGridCount);
  desc.glowLights            = (shaderio::GlowLight*)m_gpu.bufferAddress(m_glowTable);
  desc.numGlowLights         = int(m_glowCount);
  m_gpu.upload(m_sceneDesc, 0, bytesOf(desc));
}

// ---------- Lights and emitters ----------

// A buffer holding `bytes`, made again only when it is too small (none for nothing)
static bool fitBuffer(GpuBackend& gpu, BufferHandle& buffer, uint64_t bytes, const char* name, const std::function<void(BufferHandle)>& retire)
{
  if(buffer && gpu.bufferSize(buffer) >= bytes && bytes)
    return false;
  if(buffer)
    retire(buffer);
  buffer = bytes ? gpu.createBuffer({.size = std::bit_ceil(bytes), .usage = eBufferStorage, .name = name}) : BufferHandle{};
  return true;
}

// Every light that is shown, in document order. A hidden one (its entity or the light itself) is left out: each ray that
// bounces goes through all there are, and a large level has most of its lamps in parts that are hidden. A hidden sun stays,
// shining with nothing, or the sky would bring one of its own. RetainedSceneVk::lights() has the same ones in the same order
void Residency::syncLights(RetainedScene& scene)
{
  std::vector<shaderio::GltfLight> lights;
  for(const LightItem& item : scene.lightItems())
  {
    const LightRecord* record = scene.light(item.light);
    if(!item.shown && !(record && record->skySun))
      continue;
    shaderio::GltfLight light =
        record && record->ies ?
            nvvkgltf::packIesLight(item.world, int(record->ies->profile), record->ies->multiplier, record->ies->color) :
            nvvkgltf::packLight(record ? &record->payload : nullptr, item.world);
    if(!item.shown)
      light.intensity = 0.f;
    if(record)
    {
      light.litBit     = record->litBit;
      light.shadowMask = record->shadowBit ? uint32_t(record->shadowBit) : 0xFFu;
      // the lighting's sun is the sun's group under any environment; a lamp, one of the lamps' three
      light.group = record->skySun ? uint32_t(LIGHT_GROUP_SUN) :
                                     uint32_t(LIGHT_GROUP_LAMPS) + std::min<uint32_t>(record->group, LIGHT_GROUP_COUNT - LIGHT_GROUP_LAMPS - 1);
    }
    lights.push_back(light);
  }
  m_lightGroupMask = 0;
  for(const shaderio::GltfLight& light : lights)
    if(light.intensity > 0.f)
      m_lightGroupMask |= 1u << light.group;
  const uint64_t bytes = std::span(lights).size_bytes();
  m_descDirty |= fitBuffer(m_gpu, m_lightTable, bytes, "lights", [this](BufferHandle b) { retireBuffer(b); });
  if(bytes)
    m_gpu.upload(m_lightTable, 0, std::as_bytes(std::span(lights)));
  m_descDirty |= m_lightCount != lights.size();
  m_lightCount = uint32_t(lights.size());
}

std::optional<Residency::TexelKey> Residency::texelKey(const Instance& inst, shaderio::GltfTextureInfo* info) const
{
  if(inst.materialSlot >= m_materialStates.size() || !m_materialStates[inst.materialSlot] || inst.materialSlot >= m_shadeMaterials.size())
    return std::nullopt;
  const MaterialState& state = *m_materialStates[inst.materialSlot];
  const int            entry = state.payload.emissiveMap.index;
  const uint32_t       row   = m_shadeMaterials[inst.materialSlot].emissiveTexture;  // 0: none (textureInfos[0] is reserved)
  const auto           slot  = m_materials.find(state.material);
  if(entry < 0 || row == 0 || row >= m_textureInfos.size() || state.texturesDropped || slot == m_materials.end()
     || size_t(entry) >= slot->second.textures.size() || !slot->second.textures[entry])
    return std::nullopt;
  const auto& [texture, sampler, srgb] = *slot->second.textures[entry];
  const auto image                     = m_images.find({texture, srgb});
  if(image == m_images.end() || !image->second.image)
    return std::nullopt;  // drawn with the default image until it lands: nothing of its own to average
  const shaderio::GltfTextureInfo& ti = m_textureInfos[row];
  TexelKey key{.mesh = inst.mesh, .submesh = inst.submesh, .texture = texture, .srgb = srgb, .texCoord = ti.texCoord,
               .transform = {1.f, 0.f, 0.f, 1.f, 0.f, 0.f}};
#if MAT_EXT_TEXTURE_TRANSFORM
  for(int r = 0; r < 3; r++)
  {
    key.transform[2 * r]     = ti.uvTransform[r].x;
    key.transform[2 * r + 1] = ti.uvTransform[r].y;
  }
#endif
  if(info)
    *info = ti;
  return key;
}

std::vector<float> Residency::emitterTriangleLuminance(const RetainedScene& scene, uint32_t slot) const
{
  const Instance* inst = instance(slot);
  if(!inst || !inst->shown || inst->materialSlot >= m_shadeMaterials.size())
    return {};
  const std::optional<TexelKey> key = texelKey(*inst, nullptr);
  const auto                    it  = key ? m_texelMeans.find(*key) : m_texelMeans.end();
  const MeshRecord*             record = scene.mesh(inst->mesh);
  if(it == m_texelMeans.end() || it->second.empty() || !record || it->second.size() != record->drawnRun(inst->submesh).indexCount / 3)
    return {};
  const glm::vec3    factor = glm::max(m_shadeMaterials[inst->materialSlot].emissiveFactor, glm::vec3(0.f));
  std::vector<float> lum(it->second.size());
  for(size_t t = 0; t < lum.size(); t++)
    lum[t] = nvvkgltf::emissiveLuminance(factor * it->second[t]);
  return lum;
}

bool Residency::takeTexelAverages()
{
  bool landed = false;
  for(GpuBackend::TexelAverages& a : m_gpu.takeTexelAverages())
  {
    const auto ask = m_texelAsks.find(a.ticket);
    if(ask == m_texelAsks.end())
      continue;  // asked for a scene since replaced
    size_t at = 0, black = 0;
    for(const auto& [key, count] : ask->second)
    {
      if(at + count <= a.means.size())
        m_texelMeans[key].assign(a.means.begin() + at, a.means.begin() + at + count);
      m_texelAsked.erase(key);
      at += count;
    }
    for(const glm::vec3& m : a.means)
      black += nvvkgltf::emissiveLuminance(m) <= 0.f ? 1 : 0;
    LOGI("[Lights] %zu emissive triangles of %zu textured emitters weighed by their own texels; %zu of them black\n",
         a.means.size(), ask->second.size(), black);
    m_texelAsks.erase(ask);
    landed = true;
  }
  return landed;
}

// A shown instance whose material emits
bool Residency::emits(const Instance& inst) const
{
  return inst.shown && slotEmits(inst.materialSlot);
}

bool Residency::slotEmits(uint32_t materialSlot) const
{
  return materialSlot < m_shadeMaterials.size()
         && nvvkgltf::emissiveLuminance(nvvkgltf::emitterSelectionRadiance(m_shadeMaterials[materialSlot])) > 0.f;
}

// The profiles' samples end to end, which a light's iesProfile indexes by kIesProfileSampleCount
void Residency::syncIesProfiles(const RetainedScene& scene)
{
  std::vector<float> table;
  for(const IesProfileRecord& profile : scene.iesProfiles())
  {
    table.insert(table.end(), profile.samples.begin(), profile.samples.end());
    table.resize(table.size() + size_t(nvvkgltf::kIesProfileSampleCount) - profile.samples.size(), 1.f);
  }
  const uint64_t bytes = std::span(table).size_bytes();
  m_descDirty |= fitBuffer(m_gpu, m_iesTable, bytes, "IES profiles", [this](BufferHandle b) { retireBuffer(b); });
  if(bytes)
    m_gpu.upload(m_iesTable, 0, std::as_bytes(std::span(table)));
  m_descDirty |= m_iesProfileCount != scene.iesProfiles().size();
  m_iesProfileCount = uint32_t(scene.iesProfiles().size());
}

// Every material slot's water, packed again whole (scene_water.hpp). A slot the shader compiled without
// the procedural layer's code doesn't read is uploaded all the same: it shows once the code comes.
void Residency::syncWater(const RetainedScene& scene)
{
  std::vector<std::pair<uint32_t, const fv::mat::WaterLayer*>> layers;
  m_waterSlots.clear();
  for(const auto& [id, slot] : m_materials)
    if(const MaterialRecord* record = scene.material(id); record && record->water)
    {
      layers.emplace_back(slot.slot, record->water.get());
      m_waterSlots.insert(slot.slot);
    }
  const WaterTables tables = layers.empty() ? WaterTables{} : packWater(m_materialHighWater, layers);
  const auto        put    = [&](BufferHandle& buffer, const auto& rows, const char* name) {
    const uint64_t bytes = std::span(rows).size_bytes();
    if(!bytes && !buffer)
      return;
    m_descDirty |= fitBuffer(m_gpu, buffer, bytes, name, [this](BufferHandle b) { retireBuffer(b); });
    if(bytes)
      m_gpu.upload(buffer, 0, std::as_bytes(std::span(rows)));
  };
  put(m_waterGrids, tables.grids, "water grids");
  put(m_waterCells, tables.cells, "water cells");
  put(m_waterRefs, tables.refs, "water refs");
  put(m_waterItems, tables.items, "water items");
  m_descDirty |= m_waterGridCount != tables.grids.size();
  m_waterGridCount = uint32_t(tables.grids.size());
  m_waterDirty     = false;
}

// The shown instances whose material emits, their triangles from their mesh records, a textured
// one's each weighed by its own texels once they are averaged: those not asked for yet are, in one
// pass recorded here (the table is built again when they come, takeTexelAverages)
void Residency::syncEmissive(const RetainedScene& scene)
{
  std::vector<nvvkgltf::Emitter>              emitters;
  std::vector<std::vector<float>>             lums;  // what each emitter's triangleLuminance views
  std::vector<shaderio::TexelTriangle>        ask;
  std::vector<std::pair<TexelKey, uint32_t>>  asked;
  // (found by their materials, then in slot order, as the table has them)
  std::vector<uint32_t> emitting;
  eachEmitter([&](uint32_t slot, const Instance& inst) {
    if(inst.shown)
      emitting.push_back(slot);
  });
  sortUnique(emitting);
  lums.reserve(emitting.size());
  std::unordered_map<uint32_t, EmitterBoxes> had = std::exchange(m_emitterBoxes, {});
  for(const uint32_t s : emitting)
  {
    const std::optional<Instance>& inst = m_instances[s];
    if(!inst || !inst->shown || inst->materialSlot >= m_shadeMaterials.size())
      continue;
    const glm::vec3   radiance = nvvkgltf::emitterSelectionRadiance(m_shadeMaterials[inst->materialSlot]);
    const MeshRecord* record   = scene.mesh(inst->mesh);
    if(nvvkgltf::emissiveLuminance(radiance) <= 0.f || !record)
      continue;
    const Submesh                   run     = record->drawnRun(inst->submesh);
    const std::span<const uint32_t> indices = std::span(record->indices).subspan(run.firstIndex, run.indexCount);
    lums.push_back(emitterTriangleLuminance(scene, s));
    shaderio::GltfTextureInfo info{};
    if(const std::optional<TexelKey> key = lums.back().empty() ? texelKey(*inst, &info) : std::nullopt;
       key && !m_texelMeans.count(*key) && !m_texelAsked.count(*key))
    {
      // its triangles in the texture's UV space, as the shader reads it (texCoord, then the transform)
      const std::span<const glm::vec2> uv = info.texCoord == 1 ? std::span<const glm::vec2>(record->uv1) : std::span<const glm::vec2>(record->uv0);
      const size_t                     first = ask.size();
      bool                             whole = !uv.empty();
      for(size_t i = 0; whole && i + 2 < indices.size(); i += 3)
      {
        shaderio::TexelTriangle t{.texture = uint32_t(info.index), .sampler = uint32_t(info.samplerIndex)};
        glm::vec2*              corners[3] = {&t.uv0, &t.uv1, &t.uv2};
        for(int c = 0; c < 3; c++)
        {
          if(indices[i + c] >= uv.size())
          {
            whole = false;
            break;
          }
          const glm::vec2 p = uv[indices[i + c]];
          *corners[c] = glm::vec2(p.x * key->transform[0] + p.y * key->transform[2] + key->transform[4],
                                  p.x * key->transform[1] + p.y * key->transform[3] + key->transform[5]);
        }
        ask.push_back(t);
      }
      if(whole)
      {
        asked.emplace_back(*key, uint32_t(ask.size() - first));
        m_texelAsked.insert(*key);
      }
      else
      {
        ask.resize(first);
        m_texelMeans[*key] = {};  // no UVs to average over: weighed whole
      }
    }
    emitters.push_back({.renderNodeID      = s,
                        .renderPrimID      = inst->prim,
                        .radiance          = radiance,
                        .doubleSided       = m_materialStates[inst->materialSlot]->payload.doubleSided,
                        .world             = inst->world,
                        .positions         = record->positions,
                        .indices           = indices,
                        .triangleLuminance = lums.back()});
    nvvkgltf::Emitter& e = emitters.back();
    auto               was = had.extract(s);
    if(was.empty() || was.mapped().mesh != inst->mesh || was.mapped().submesh != inst->submesh || was.mapped().world != e.world || was.mapped().radiance != radiance
       || was.mapped().doubleSided != e.doubleSided || was.mapped().luminance != lums.back())
      m_emitterBoxes[s] = {inst->mesh, inst->submesh, e.world, radiance, e.doubleSided, lums.back(), nvvkgltf::glowBoxes(e)};
    else
      m_emitterBoxes.insert(std::move(was));
    e.boxes = &m_emitterBoxes.at(s).boxes;
  }
  if(!ask.empty())
  {
    if(const uint64_t ticket = m_gpu.averageTexels(ask))
      m_texelAsks[ticket] = std::move(asked);
    else
      for(const auto& [key, count] : asked)  // a backend with no such pass: weighed whole
      {
        m_texelMeans[key] = {};
        m_texelAsked.erase(key);
      }
  }
  const nvvkgltf::EmissiveTable table = nvvkgltf::buildEmissiveTable(emitters, shaderio::EMISSIVE_GROUP_MAX);
  const uint64_t                bytes = std::span(table.triangles).size_bytes();
  m_descDirty |=
      fitBuffer(m_gpu, m_emissiveTable, bytes, "emissive triangles", [this](BufferHandle b) { retireBuffer(b); });
  if(bytes)
    m_gpu.upload(m_emissiveTable, 0, std::as_bytes(std::span(table.triangles)));
  const uint64_t groupBytes = std::span(table.groups).size_bytes();
  m_descDirty |= fitBuffer(m_gpu, m_emissiveGroupTable, groupBytes, "emissive groups", [this](BufferHandle b) { retireBuffer(b); });
  if(groupBytes)
    m_gpu.upload(m_emissiveGroupTable, 0, std::as_bytes(std::span(table.groups)));
  const uint64_t glowBytes = std::span(table.glows).size_bytes();
  m_descDirty |= fitBuffer(m_gpu, m_glowTable, glowBytes, "glow lights", [this](BufferHandle b) { retireBuffer(b); });
  if(glowBytes)
    m_gpu.upload(m_glowTable, 0, std::as_bytes(std::span(table.glows)));
  const uint64_t leafBytes = std::span(table.leafOfNode).size_bytes();
  m_descDirty |= fitBuffer(m_gpu, m_emissiveLeafTable, leafBytes, "emissive leaves", [this](BufferHandle b) { retireBuffer(b); });
  if(leafBytes)
    m_gpu.upload(m_emissiveLeafTable, 0, std::as_bytes(std::span(table.leafOfNode)));
  m_descDirty |= m_emissiveCount != table.triangles.size() || m_emissiveTotalWeight != table.totalWeight
                 || m_emissiveMeanLum != table.meanLum || m_emissiveGroupCount != table.cutCount
                 || m_emissiveLeafCount != table.leafOfNode.size() || m_glowCount != table.glows.size();
  // what the light pick has to choose among, said when it changes (a scene's first upload, a lamp added)
  if(m_emissiveCount != table.triangles.size() || m_emissiveNodeCount != table.groups.size() || m_loggedLightCount != m_lightCount)
    LOGI("[Lights] %u punctual lights; %zu emitters, %zu emissive triangles; light tree of %zu nodes, cut %u; %zu boxes for the rasterizer\n", m_lightCount,
         emitters.size(), table.triangles.size(), table.groups.size(), table.cutCount, table.glows.size());
  m_loggedLightCount    = m_lightCount;
  m_emissiveGroupCount  = table.cutCount;
  m_emissiveNodeCount   = uint32_t(table.groups.size());
  m_emissiveLeafCount   = uint32_t(table.leafOfNode.size());
  m_glowCount           = uint32_t(table.glows.size());
  m_emissiveCount       = uint32_t(table.triangles.size());
  m_emissiveTotalWeight = table.totalWeight;
  m_emissiveMeanLum     = table.meanLum;
}

// ---------- Reading ----------

uint64_t Residency::sceneDesc() const
{
  return m_gpu.bufferAddress(m_sceneDesc);
}

const Residency::Instance* Residency::instance(uint32_t slot) const
{
  return slot < m_instances.size() && m_instances[slot] ? &*m_instances[slot] : nullptr;
}

const Residency::Prim* Residency::prim(uint32_t slot) const
{
  return slot < m_prims.size() && m_prims[slot] ? &*m_prims[slot] : nullptr;
}

const Residency::MeshGpu* Residency::meshGpu(MeshId mesh) const
{
  auto it = m_meshes.find(mesh);
  return it == m_meshes.end() ? nullptr : &it->second;
}

int32_t Residency::textureSlot(TextureId texture, const GpuSamplerDesc& sampler, bool srgb) const
{
  auto it = m_textureSlots.find({texture, srgb, keyOf(sampler)});
  return it == m_textureSlots.end() ? -1 : int32_t(it->second.slot);
}

ImageHandle Residency::image(TextureId texture, bool srgb) const
{
  auto it = m_images.find({texture, srgb});
  return it == m_images.end() ? ImageHandle{} : it->second.image;
}

void Residency::refreshSamplers()
{
  m_gpu.writeSamplerDescriptor(0, {});
  for(const auto& [key, use] : m_samplerSlots)
  {
    const auto& [mag, min, s, t] = key;
    m_gpu.writeSamplerDescriptor(use.slot, {mag, min, s, t});
  }
}

int32_t Residency::samplerSlot(const GpuSamplerDesc& sampler) const
{
  auto it = m_samplerSlots.find(keyOf(sampler));
  return it == m_samplerSlots.end() ? -1 : int32_t(it->second.slot);
}

const shaderio::GltfShadeMaterial* Residency::shadeMaterial(uint32_t slot) const
{
  return slot < m_shadeMaterials.size() ? &m_shadeMaterials[slot] : nullptr;
}

const Residency::MaterialState* Residency::materialState(uint32_t slot) const
{
  return slot < m_materialStates.size() && m_materialStates[slot] ? &*m_materialStates[slot] : nullptr;
}

int32_t Residency::materialSlot(MaterialId material) const
{
  auto it = m_materials.find(material);
  return it == m_materials.end() ? -1 : int32_t(it->second.slot);
}

size_t Residency::liveBuffers() const
{
  size_t n = 0;
  for(const auto& [id, mesh] : m_meshes)
  {
    for(BufferHandle b : meshBuffers(mesh))
      n += b ? 1 : 0;
    if(mesh.refine)
      forEachRefineBuffer(*mesh.refine, [&](BufferHandle b) { n += b ? 1 : 0; });
  }
  for(const auto& [key, d] : m_drawers)
  {
    for(BufferHandle b : {d.positions, d.normals, d.tangents, d.morphedPositions, d.morphedNormals, d.morphedTangents, d.prevPositions})
      n += b ? 1 : 0;
  }
  for(const std::optional<Prim>& p : m_prims)
    n += p ? (p->indices ? 1 : 0) + (p->micromapIndices ? 1 : 0) : 0;
  for(BufferHandle b : {m_renderNodes, m_renderPrims, m_sceneDesc, m_materialTable, m_textureInfoTable, m_lightTable,
                        m_emissiveTable, m_emissiveGroupTable, m_emissiveLeafTable, m_glowTable, m_iesTable, m_jointPack, m_normalPack, m_weightPack, m_dualQuatPack, m_prevPositionTable,
                        m_prevWorldTable, m_chainScratch, m_unitAxes, m_waterGrids, m_waterCells, m_waterRefs, m_waterItems})
    n += b ? 1 : 0;
  return n;
}

MemoryLedger Residency::ledger() const
{
  MemoryLedger out;
  const auto   bytes = [&](BufferHandle b) { return b ? m_gpu.bufferSize(b) : 0; };
  std::map<MeshId, size_t> entryOf;
  std::set<MeshId>         posedDrawers, otherDrawers;
  for(const auto& [key, d] : m_drawers)
    (d.posed ? posedDrawers : otherDrawers).insert(key.second);
  for(const auto& [id, mesh] : m_meshes)
  {
    entryOf[id] = out.meshes.size();
    MemoryLedger::Mesh& entry = out.meshes.emplace_back();
    entry.mesh                = id;
    entry.prop                = mesh.owner.prop;
    entry.local               = mesh.owner.local;
    GpuBytes& b               = entry.bytes;
    // the mesh's own streams: drawn where a prim draws them, what a drawer deforms from where one reads
    // them, and read by nothing where every drawer makes its streams from the posed cage
    bool drawnItself = false;
    for(int32_t p : mesh.prims)
      drawnItself |= p >= 0;
    const bool readByADrawer = otherDrawers.count(id) || !posedDrawers.count(id);
    uint64_t&  ownStreams    = drawnItself ? b.drawn : readByADrawer ? b.remake : b.unread;
    for(BufferHandle s : {mesh.positions, mesh.normals, mesh.tangents})
      ownStreams += bytes(s);
    for(BufferHandle s : {mesh.uv0, mesh.uv1, mesh.colors, mesh.masks})
      b.drawn += bytes(s);
    // what deforms it: the drawn vertices' skin is the posed cage's to do when every drawer poses
    uint64_t& drawnSkin = readByADrawer ? b.remake : b.unread;
    for(BufferHandle s : {mesh.joints, mesh.weights, mesh.joints1, mesh.weights1, mesh.dualQuatShares})
      drawnSkin += bytes(s);
    for(BufferHandle s : {mesh.cageJoints, mesh.cageWeights, mesh.cageJoints1, mesh.cageWeights1, mesh.cageShares, mesh.positionDeltas, mesh.normalDeltas, mesh.tangentDeltas})
      b.remake += bytes(s);
    b.working += bytes(mesh.prevPositions) + bytes(mesh.displacement);
    if(mesh.refine)
    {
      for(BufferHandle s : {mesh.refine->cage, mesh.refine->drawnFrom, mesh.refine->triangles, mesh.refine->normalStart, mesh.refine->normalTriangles,
                            mesh.refine->offsets, mesh.refine->tangentTriangles, mesh.refine->tangentStart, mesh.refine->tangentCorners})
        b.remake += bytes(s);
      b.working += bytes(mesh.refine->displacement) + bytes(mesh.refine->hdTopology) + bytes(mesh.refine->hdOffsets);
      for(const MeshGpu::Refine::Level& l : mesh.refine->levels)
        b.remake += bytes(l.start) + bytes(l.columns) + bytes(l.weights);
    }
  }
  for(const auto& [key, d] : m_drawers)
    if(auto entry = entryOf.find(key.second); entry != entryOf.end())
    {
      GpuBytes& b = out.meshes[entry->second].bytes;
      for(BufferHandle s : {d.positions, d.normals, d.tangents})
        b.drawn += bytes(s);
      for(BufferHandle s : {d.morphedPositions, d.morphedNormals, d.morphedTangents, d.prevPositions})
        b.working += bytes(s);
    }
  for(const std::optional<Prim>& p : m_prims)
    if(p)
      if(auto entry = entryOf.find(p->mesh); entry != entryOf.end())
      {
        MemoryLedger::Mesh& m = out.meshes[entry->second];
        m.triangles += p->indexCount / 3;
        m.bytes.drawn += bytes(p->indices);
        m.bytes.bvh += bytes(p->micromapIndices) + (p->blas ? m_gpu.accelBytes(p->blas) : 0);
      }
  for(const MemoryLedger::Mesh& m : out.meshes)
    out.total += m.bytes;
  out.total.working += bytes(m_chainScratch) + bytes(m_unitAxes);
  // dynamic hair: its tables, state and cages, with the mesh it draws
  for(const auto& [key, hair] : m_hairs)
  {
    uint64_t held = 0;
    for(BufferHandle b : {hair.strands, hair.points, hair.x, hair.prev, hair.last, hair.target, hair.was, hair.drawn, hair.cageMap, hair.cageAlong,
                          hair.cageLead, hair.cageShare, hair.posed, hair.out, hair.field1, hair.turn, hair.crowded, hair.buffers})
      held += bytes(b);
    if(const auto entry = entryOf.find(key.second); entry != entryOf.end())
      out.meshes[entry->second].bytes.working += held;
    out.total.working += held;
  }
  for(const auto& [key, mm] : m_micromaps)
    out.total.bvh += m_gpu.accelBytes(mm.accel);
  for(const auto& [key, decoded] : m_decoded)
    out.total.images += decoded.image ? decoded.info.bytes : 0;
  for(const auto& [id, image] : m_images)
    out.total.images += !image.key && image.image ? image.info.bytes : 0;
  out.idleImages = m_graceBytes;
  for(const auto& [id, hits] : m_hits)
    if(std::any_of(hits.bins.begin(), hits.bins.end(), [](uint64_t b) { return b > 0; }))
      out.hits.push_back({hits.owner.prop, hits.owner.local, hits.bins});
  for(BufferHandle s : {m_renderNodes, m_renderPrims, m_sceneDesc, m_materialTable, m_textureInfoTable, m_lightTable, m_emissiveTable, m_emissiveGroupTable,
                        m_emissiveLeafTable, m_glowTable, m_iesTable, m_jointPack, m_normalPack, m_weightPack, m_dualQuatPack, m_prevPositionTable, m_prevWorldTable,
                        m_waterGrids, m_waterCells, m_waterRefs, m_waterItems})
    out.total.scene += bytes(s);
  out.total.scene += (m_tlas ? m_gpu.accelBytes(m_tlas) : 0) + m_gpu.buildScratchBytes();
  out.retiring = *m_retiring;
  out.spilled  = m_gpu.spilledBytes();
  return out;
}

std::vector<HeldImage> Residency::heldImages() const
{
  std::vector<HeldImage>     out;
  std::map<TextureKey, TextureId> textureOf;
  for(const auto& [id, image] : m_images)
    if(image.key)
      textureOf.emplace(*image.key, id.first);
    else if(image.image)
      out.push_back({.texture = id.first, .width = image.info.width, .height = image.info.height, .bytes = image.info.bytes});
  for(const auto& [key, decoded] : m_decoded)
    if(decoded.image)
    {
      const auto one = textureOf.find(key);
      out.push_back({.texture = one != textureOf.end() ? one->second : TextureId{},
                     .path    = key.hash == 0 ? key.path : std::string(),  // (of pixels held it is their shape)
                     .width   = decoded.info.width,
                     .height  = decoded.info.height,
                     .bytes   = decoded.info.bytes});
    }
  return out;
}

size_t Residency::liveImages() const
{
  size_t n = m_decoded.size();
  for(const auto& [id, image] : m_images)
    n += !image.key && image.image ? 1 : 0;
  return n;
}

size_t Residency::liveAccels() const
{
  size_t n = (m_tlas ? 1 : 0) + m_micromaps.size();
  for(const std::optional<Prim>& p : m_prims)
    n += p && p->blas ? 1 : 0;
  return n;
}

}  // namespace rs
