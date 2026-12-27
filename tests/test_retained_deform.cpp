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

// Deformation on the retained scene (daz-viewer docs/retained-scene-plan.md, P3b): skinned and
// morphed meshes drawn through their drawers on the fake GPU, which runs each pass as the shader
// does. Every sync is checked by ResidencyOracle, which deforms the mesh on the CPU from the scene
// as it is now (I22) and walks the DLSS motion tables (I10). The CPU arithmetic is the one
// test_retained_animation holds to its recorded output.

#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include "common/fake_gpu_backend.hpp"
#include "common/residency_oracle.hpp"
#include "scene_clip_player.hpp"
#include "scene_import_gltf.hpp"
#include "scene_residency.hpp"
#include "scene_retained.hpp"

using namespace rs;

namespace {

// A 2 x 2 grid of quads in the XY plane, two submeshes; the left column of vertices on joint 0, the
// middle half and half, the right on joint 1
MeshRecord skinnedGrid(bool withTargets, bool withTangents = false)
{
  MeshRecord m;
  m.name = "skinned grid";
  for(int y = 0; y <= 2; y++)
    for(int x = 0; x <= 2; x++)
    {
      m.positions.push_back({float(x), float(y), 0.f});
      m.normals.push_back({0, 0, 1});
      m.uv0.push_back({x * 0.5f, y * 0.5f});
      if(withTangents)
        m.tangents.push_back({1, 0, 0, 1});
      m.joints.push_back({0, 1, 0, 0});
      m.weights.push_back(x == 0 ? glm::vec4(1, 0, 0, 0) : x == 1 ? glm::vec4(0.5f, 0.5f, 0, 0) : glm::vec4(0, 1, 0, 0));
    }
  for(int g = 0; g < 2; g++)
  {
    std::vector<uint32_t> run;
    for(int x = 0; x < 2; x++)
    {
      const uint32_t a = uint32_t(g * 3 + x), b = a + 1, c = a + 3, d = c + 1;
      run.insert(run.end(), {a, b, d, a, d, c});
    }
    m.submeshes.push_back({.firstIndex = uint32_t(m.indices.size()), .indexCount = uint32_t(run.size()), .material = uint32_t(g), .order = g});
    m.indices.insert(m.indices.end(), run.begin(), run.end());
  }
  if(withTargets)
  {
    // target 0 lifts every vertex, target 1 pushes the right column along x and tips its normals
    MorphTarget lift, push;
    lift.positions.assign(m.positions.size(), glm::vec3(0, 0, 1));
    push.positions.assign(m.positions.size(), glm::vec3(0.f));
    push.normals.assign(m.positions.size(), glm::vec3(0.f));
    for(size_t v = 2; v < m.positions.size(); v += 3)
    {
      push.positions[v] = {0.5f, 0, 0};
      push.normals[v]   = {1, 0, 0};
    }
    m.targets       = {lift, push};
    m.targetWeights = {0.f, 0.f};
  }
  return m;
}

// A root, two bones (the second at x = 1 under the first) and an entity skinning the grid with them
struct Rig
{
  RetainedScene scene;
  EntityId      root, bone0, bone1, body;
  MeshId        mesh;
  SkinId        skin;
  MaterialId    material;

  explicit Rig(bool withTargets, bool withTangents = false)
  {
    root  = scene.createEntity("root", {});
    bone0 = scene.createEntity("bone0", {}, root);
    bone1 = scene.createEntity("bone1", {}, bone0);
    Transform t;
    t.translation = {1, 0, 0};
    scene.setLocal(bone1, t);
    mesh     = scene.addMesh(skinnedGrid(withTargets, withTangents));
    material = scene.addMaterial({});
    skin = scene.addSkin({.name = "skin", .joints = {bone0, bone1}, .inverseBind = {glm::mat4(1.f), glm::translate(glm::mat4(1.f), {-1, 0, 0})}});
    body = drawSkinned(scene, mesh, skin, material, root);
  }

  static EntityId drawSkinned(RetainedScene& scene, MeshId mesh, SkinId skin, MaterialId material, EntityId parent)
  {
    const EntityId e = scene.createEntity("body", {}, parent);
    MeshInstance   instance;
    instance.parts.push_back({mesh, {material, material}});
    instance.skin = skin;
    scene.setMeshInstance(e, instance);
    return e;
  }

  void bend(float degrees)
  {
    Transform t;
    t.translation = {1, 0, 0};
    t.rotation    = glm::angleAxis(glm::radians(degrees), glm::vec3(0, 1, 0));
    scene.setLocal(bone1, t);
  }
};

void expectClean(RetainedScene& scene, const Residency& residency, const FakeGpuBackend& gpu, const std::string& when = "")
{
  for(const std::string& p : checkResidency(scene, residency, gpu))
    ADD_FAILURE() << when << p;
}

void drain(FakeGpuBackend& gpu)
{
  for(uint32_t i = 0; i < gpu.framesInFlight(); i++)
    gpu.beginFrame();
}

template <class T>
std::vector<T> readBack(const FakeGpuBackend& gpu, BufferHandle b)
{
  const FakeGpuBackend::Buffer* buffer = gpu.buffer(b);
  std::vector<T>                out(buffer ? buffer->bytes.size() / sizeof(T) : 0);
  if(buffer)
    std::memcpy(out.data(), buffer->bytes.data(), out.size() * sizeof(T));
  return out;
}

// A strand ribbon's piece as the feed makes one: three cage points on bone 0, each drawn once, widened
// along x by the refine's offsets
const glm::vec3 kRibbonWidth(0.1f, 0.f, 0.f);
MeshRecord ribbonPiece()
{
  MeshRecord m;
  m.name = "ribbon";
  m.cage = {{0, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for(const glm::vec3& p : m.cage)
  {
    m.positions.push_back(p + kRibbonWidth);
    m.normals.push_back({1, 0, 0});
    m.joints.push_back({0, 0, 0, 0});
    m.weights.push_back({1, 0, 0, 0});
    m.cageJoints.push_back({0, 0, 0, 0});
    m.cageWeights.push_back({1, 0, 0, 0});
  }
  m.indices = {0, 1, 2};
  m.submeshes.push_back({.firstIndex = 0, .indexCount = 3, .material = 0, .order = 0});
  static const uint32_t kStart[]    = {0, 1, 2, 3};
  static const uint32_t kColumns[]  = {0, 1, 2};
  static const float    kWeights[]  = {1, 1, 1};
  auto                  t           = std::make_shared<RefineTables>();
  t->cageCount = 3;
  t->levels.push_back({.start = kStart, .columns = kColumns, .weights = kWeights});
  t->drawnFrom       = kColumns;
  t->triangles       = kColumns;
  static const uint32_t kNormalStart[]     = {0, 1, 2, 3};
  static const uint32_t kNormalTriangles[] = {0, 0, 0};
  t->normalStart     = kNormalStart;
  t->normalTriangles = kNormalTriangles;
  static const std::vector<glm::vec3> kOffsets(3, kRibbonWidth);
  t->offsets = kOffsets;
  m.refine = t;
  return m;
}

// That ribbon drawn by an entity skinned with one bone, which it can pose
struct RibbonRig
{
  RetainedScene scene;
  EntityId      root, bone, body;
  MeshId        mesh;
  SkinId        skin;
  MaterialId    material;

  explicit RibbonRig(MeshRecord record = ribbonPiece())
  {
    root     = scene.createEntity("root", {});
    bone     = scene.createEntity("bone", {}, root);
    mesh     = scene.addMesh(std::move(record));
    material = scene.addMaterial({});
    skin     = scene.addSkin({.name = "skin", .joints = {bone}, .inverseBind = {glm::mat4(1.f)}});
    MeshInstance instance;
    instance.parts.push_back({mesh, {material}});
    instance.skin = skin;
    body          = scene.createEntity("body", {}, root);
    scene.setMeshInstance(body, instance);
  }
};

uint32_t refitsOf(const Residency& residency, const FakeGpuBackend& gpu, const Residency::DrawerGpu& d)
{
  uint32_t n = 0;
  for(int32_t p : d.prims)
    if(p >= 0)
      n += gpu.blas(residency.prim(uint32_t(p))->blas)->refits;
  return n;
}

}  // namespace

// A skinned mesh is deformed for the entity that draws it: its prims are the drawer's, their BLASes
// built over the skin's output, which holds the mesh at the pose
TEST(RetainedDeform, ASkinnedMeshIsDrawnFromItsSkinsOutput)
{
  Rig rig(false, true);
  rig.bend(30);
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  expectClean(rig.scene, residency, gpu);
  EXPECT_EQ(residency.deformCounts().skins, 1u);
  EXPECT_EQ(residency.deformCounts().morphs, 0u);
  const Residency::DrawerGpu* d = residency.drawer(rig.body, rig.mesh);
  ASSERT_NE(d, nullptr);
  ASSERT_EQ(d->prims.size(), 2u);
  for(int32_t p : d->prims)
  {
    ASSERT_GE(p, 0);
    EXPECT_EQ(residency.prim(uint32_t(p))->drawer, rig.body);
  }
  // the bent bone moved the right column out of the plane
  const std::vector<glm::vec3> skinned = readBack<glm::vec3>(gpu, d->positions);
  EXPECT_NE(skinned[2].z, 0.f);
  EXPECT_EQ(readBack<glm::vec3>(gpu, residency.meshGpu(rig.mesh)->positions), rig.scene.mesh(rig.mesh)->positions);
}

// DAZ's order on a strand ribbon: what widens it turns with the bone, and a bone's move doesn't stretch it
TEST(RetainedDeform, ARibbonsWidthTurnsWithItsBone)
{
  RibbonRig      rig;
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  expectClean(rig.scene, residency, gpu, "at rest: ");
  const Residency::DrawerGpu* d = residency.drawer(rig.body, rig.mesh);
  ASSERT_NE(d, nullptr);
  ASSERT_TRUE(d->posed);
  EXPECT_FALSE(residency.meshGpu(rig.mesh)->hasBase);

  Transform t;
  t.translation = {2, 0, 0};
  t.rotation    = glm::angleAxis(glm::radians(90.f), glm::vec3(0, 0, 1));
  rig.scene.setLocal(rig.bone, t);
  gpu.beginFrame();
  residency.sync(rig.scene);
  expectClean(rig.scene, residency, gpu, "turned: ");
  const std::vector<glm::vec3> drawn = readBack<glm::vec3>(gpu, d->positions);
  const std::vector<glm::vec3> cage  = rig.scene.mesh(rig.mesh)->cage;
  ASSERT_EQ(drawn.size(), cage.size());
  for(size_t v = 0; v < cage.size(); v++)
  {
    const glm::vec3 expected = t.translation + t.rotation * (cage[v] + kRibbonWidth);
    EXPECT_LT(glm::distance(drawn[v], expected), 1e-5f) << v;
  }
}

// A hair of many strands: the camera sees them all, and rays and shadows meet the few that stand in for them. One
// mesh, posed once; and with no stand-ins (the path tracer) every ray meets all of it and the few are not there
TEST(RetainedDeform, RaysMeetWhatStandsInForWhatTheCameraSees)
{
  MeshRecord record = ribbonPiece();
  record.indices    = {0, 1, 2, 0, 1, 2};
  record.submeshes  = {{.firstIndex = 0, .indexCount = 3, .use = SubmeshUse::eDrawn}, {.firstIndex = 3, .indexCount = 3, .use = SubmeshUse::eTraced}};
  RibbonRig      rig(std::move(record));
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  const auto     of = [&](SubmeshUse use) {
    for(int32_t p : residency.drawer(rig.body, rig.mesh)->prims)
      if(p >= 0 && residency.prim(uint32_t(p))->use == use)
        return uint32_t(p);
    return ~0u;
  };
  const auto rowOf = [&](uint32_t prim) {
    for(const TlasRow& row : gpu.tlas(residency.tlas())->rows)
      if(row.customIndex == prim)
        return row;
    return TlasRow{};
  };
  const auto sync = [&](std::optional<bool> standIns = {}) {
    if(standIns)
      residency.setStandIns(*standIns);
    gpu.beginFrame();
    residency.sync(rig.scene);
  };

  residency.setStandIns(true);
  residency.replace(rig.scene);
  sync();
  expectClean(rig.scene, residency, gpu, "with stand-ins: ");
  const uint32_t drawn = of(SubmeshUse::eDrawn), standIn = of(SubmeshUse::eTraced);
  ASSERT_NE(drawn, ~0u);
  ASSERT_NE(standIn, ~0u);
  EXPECT_FALSE(residency.prim(drawn)->blas);
  EXPECT_TRUE(rowOf(standIn).blas);
  EXPECT_EQ(rowOf(standIn).mask & INSTANCE_MASK_CAMERA, 0);
  EXPECT_NE(rowOf(standIn).mask & INSTANCE_MASK_OTHER, 0);

  // it goes where the pose goes
  Transform t;
  t.translation = {2, 0, 0};
  rig.scene.setLocal(rig.bone, t);
  sync();
  expectClean(rig.scene, residency, gpu, "moved: ");
  EXPECT_EQ(gpu.blas(residency.prim(standIn)->blas)->refits, 1u);

  sync(false);
  expectClean(rig.scene, residency, gpu, "without: ");
  EXPECT_TRUE(rowOf(drawn).blas);
  EXPECT_FALSE(residency.prim(standIn)->blas);

  sync(true);
  expectClean(rig.scene, residency, gpu, "with them again: ");
  EXPECT_FALSE(residency.prim(drawn)->blas);
  EXPECT_TRUE(rowOf(standIn).blas);
}

// What only a pose reads goes once nothing has posed for a while, and the next pose makes it again
TEST(RetainedDeform, WhatOnlyAPoseReadsGoesAtRestAndComesBackWithThePose)
{
  RibbonRig      rig;
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  const auto turn = [&](float degrees) {
    Transform t;
    t.rotation = glm::angleAxis(glm::radians(degrees), glm::vec3(0, 0, 1));
    rig.scene.setLocal(rig.bone, t);
    gpu.beginFrame();
    residency.sync(rig.scene);
    expectClean(rig.scene, residency, gpu);
  };
  turn(30);
  EXPECT_GT(residency.ledger().total.working, 0u);
  for(int i = 0; i < 700; i++)
  {
    gpu.beginFrame();
    residency.sync(rig.scene);
  }
  drain(gpu);
  expectClean(rig.scene, residency, gpu, "at rest: ");
  EXPECT_EQ(residency.ledger().total.working, 0u);

  turn(90);
  EXPECT_GT(residency.ledger().total.working, 0u);
  const std::vector<glm::vec3> drawn = readBack<glm::vec3>(gpu, residency.drawer(rig.body, rig.mesh)->positions);
  const glm::quat              turned = glm::angleAxis(glm::radians(90.f), glm::vec3(0, 0, 1));
  EXPECT_LT(glm::distance(drawn[1], turned * (rig.scene.mesh(rig.mesh)->cage[1] + kRibbonWidth)), 1e-5f);
}

// A mesh not being edited settles: it holds only what rays read, in a compacted BVH, and draws what it drew.
// Nothing runs while nothing changes, and the still goes on.
TEST(RetainedDeform, ASettledMeshHoldsOnlyWhatIsDrawn)
{
  RibbonRig      rig;
  FakeGpuBackend gpu;
  Residency      residency(gpu, {.settleQuietFrames = 0});
  residency.replace(rig.scene);
  const Residency::DrawerGpu& d = *residency.drawer(rig.body, rig.mesh);
  Transform t;
  t.rotation = glm::angleAxis(glm::radians(30.f), glm::vec3(0, 0, 1));
  rig.scene.setLocal(rig.bone, t);
  gpu.beginFrame();
  residency.sync(rig.scene);
  const std::vector<glm::vec3> drew = readBack<glm::vec3>(gpu, d.positions);
  const GpuBytes               live = residency.ledger().total;
  EXPECT_GT(live.remake, 0u);

  residency.settle(rig.mesh);
  EXPECT_TRUE(residency.isSettled(rig.mesh));
  gpu.beginFrame();
  const SyncResult building = residency.sync(rig.scene);  // its BVH built again, to be compacted
  EXPECT_TRUE(building.samePicture);
  drain(gpu);
  gpu.beginFrame();
  const SyncResult compacted = residency.sync(rig.scene);
  EXPECT_TRUE(compacted.samePicture);
  drain(gpu);
  expectClean(rig.scene, residency, gpu, "settled: ");

  const GpuBytes settled = residency.ledger().total;
  EXPECT_EQ(settled.remake, 0u);
  EXPECT_EQ(settled.unread, 0u);
  EXPECT_EQ(readBack<glm::vec3>(gpu, d.positions), drew);
  EXPECT_TRUE(gpu.blas(residency.prim(uint32_t(d.prims[0]))->blas)->compacted);
  EXPECT_FALSE(residency.meshGpu(rig.mesh)->refine);
  EXPECT_FALSE(residency.meshGpu(rig.mesh)->cageJoints);

  // and stays so while nothing changes
  gpu.beginFrame();
  const SyncResult quiet = residency.sync(rig.scene);
  EXPECT_FALSE(quiet.changed);
  EXPECT_EQ(residency.deformCounts().skins, 0u);
  EXPECT_TRUE(residency.isSettled(rig.mesh));
}

// What a mesh is said to give back by settling is what it gives back: the fit to memory plans with that
// number. A deformed BLAS already compacted (blasCompactDeforming) has less left to lose than one as built.
TEST(RetainedDeform, WhatSettlingIsSaidToFreeIsWhatItFrees)
{
  uint64_t bvhFreed[2] = {};
  for(const bool compactDeforming : {false, true})
  {
    SCOPED_TRACE(compactDeforming ? "deformed BLASes compacted" : "deformed BLASes as built");
    RibbonRig      rig;
    FakeGpuBackend gpu;
    Residency      residency(gpu, {.compactDeforming = compactDeforming, .settleQuietFrames = 0});
    residency.replace(rig.scene);
    const Residency::DrawerGpu& d = *residency.drawer(rig.body, rig.mesh);
    Transform t;
    t.rotation = glm::angleAxis(glm::radians(30.f), glm::vec3(0, 0, 1));
    rig.scene.setLocal(rig.bone, t);
    for(int frame = 0; frame < 3; frame++)  // posed, its copy made, and quiet
    {
      gpu.beginFrame();
      residency.sync(rig.scene);
      drain(gpu);
    }
    EXPECT_EQ(gpu.blas(residency.prim(uint32_t(d.prims[0]))->blas)->compacted, compactDeforming);

    const std::vector<std::pair<MeshId, uint64_t>> settleable = residency.settleableMeshes();
    ASSERT_EQ(settleable.size(), 1u);
    EXPECT_EQ(settleable[0].first, rig.mesh);
    const GpuBytes live = residency.ledger().total;

    residency.settle(rig.mesh);
    // built again, compacted, the old one retired: a quiet scene looks at what waits to settle every 30th frame
    for(int frame = 0; frame < 36; frame++)
    {
      gpu.beginFrame();
      residency.sync(rig.scene);
    }
    drain(gpu);
    const GpuBytes settled = residency.ledger().total;
    ASSERT_GT(live.bvh, settled.bvh);
    const uint64_t freed = (live.bvh + live.remake + live.working + live.unread) - (settled.bvh + settled.remake + settled.working + settled.unread);
    // the fake's BVH sizes stand for a driver's, and the shares are measured ones: within 2% of the BVH
    EXPECT_NEAR(double(settleable[0].second), double(freed), 0.02 * double(live.bvh));
    bvhFreed[compactDeforming] = live.bvh - settled.bvh;
    EXPECT_TRUE(residency.settleableMeshes().empty());
    EXPECT_TRUE(gpu.errors().empty());
  }
  EXPECT_LT(bvhFreed[1], bvhFreed[0]);
}

// A pose wakes it, in the sync the pose changes, and from there it is as if it had never settled
TEST(RetainedDeform, APoseWakesASettledMeshAsIfItHadNeverSettled)
{
  RibbonRig      settled, control;
  FakeGpuBackend gpuA, gpuB;
  Residency      a(gpuA, {.settleQuietFrames = 0}), b(gpuB);
  a.replace(settled.scene);
  b.replace(control.scene);
  const auto turn = [&](RibbonRig& rig, float degrees) {
    Transform t;
    t.rotation = glm::angleAxis(glm::radians(degrees), glm::vec3(0, 0, 1));
    rig.scene.setLocal(rig.bone, t);
  };
  const auto step = [&] {
    gpuA.beginFrame();
    gpuB.beginFrame();
    a.sync(settled.scene);
    b.sync(control.scene);
  };
  turn(settled, 20);
  turn(control, 20);
  step();
  a.settle(settled.mesh);
  step();
  drain(gpuA);
  drain(gpuB);
  ASSERT_TRUE(a.isSettled(settled.mesh));

  turn(settled, 70);
  turn(control, 70);
  step();
  EXPECT_FALSE(a.isSettled(settled.mesh));
  expectClean(settled.scene, a, gpuA, "woken: ");
  EXPECT_TRUE(a.meshGpu(settled.mesh)->refine);
  const Residency::DrawerGpu& da = *a.drawer(settled.body, settled.mesh);
  const Residency::DrawerGpu& db = *b.drawer(control.body, control.mesh);
  EXPECT_EQ(readBack<glm::vec3>(gpuA, da.positions), readBack<glm::vec3>(gpuB, db.positions));
  // what the last frame drew, for DLSS, as if it had never gone
  EXPECT_EQ(readBack<glm::vec3>(gpuA, da.prevPositions), readBack<glm::vec3>(gpuB, db.prevPositions));
  // it refits from then on
  EXPECT_FALSE(gpuA.blas(a.prim(uint32_t(da.prims[0]))->blas)->compacted);
  drain(gpuA);
  expectClean(settled.scene, a, gpuA, "after its retires: ");
}

// Short of memory as a pose wakes a settled mesh: the fit later in that sync doesn't settle it again before its
// deforms run, which would read what settling frees (its refine tables, cage and skin; audit 11-16)
TEST(RetainedDeform, AMeshWokenThisSyncDoesntSettleAgainBeforeItsDeformsRun)
{
  RibbonRig      rig;
  FakeGpuBackend gpu;
  Residency      residency(gpu, {.settleQuietFrames = 0});
  residency.replace(rig.scene);
  residency.settle(rig.mesh);
  gpu.beginFrame();
  residency.sync(rig.scene);
  drain(gpu);
  ASSERT_TRUE(residency.isSettled(rig.mesh));

  Transform t;
  t.rotation = glm::angleAxis(glm::radians(40.f), glm::vec3(0, 0, 1));
  rig.scene.setLocal(rig.bone, t);
  gpu.setImageHeadroom(-1);
  residency.lowerImages(0);
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_FALSE(residency.isSettled(rig.mesh));
  EXPECT_EQ(residency.deformCounts().skins, 1u);
  expectClean(rig.scene, residency, gpu, "posed, short of memory: ");

  // and the next sync, quiet and still short, settles it as it would any other
  residency.lowerImages(0);
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_TRUE(residency.isSettled(rig.mesh));
  drain(gpu);
  expectClean(rig.scene, residency, gpu, "settled again: ");
}

// Waking with nothing changed writes nothing: no pass, no refit, and the still goes on. A second drawer on
// a settled mesh wakes it too, and is what it should be.
TEST(RetainedDeform, WakingWithNothingChangedWritesNothing)
{
  RibbonRig      rig;
  FakeGpuBackend gpu;
  Residency      residency(gpu, {.settleQuietFrames = 0});
  residency.replace(rig.scene);
  residency.settle(rig.mesh);
  gpu.beginFrame();
  residency.sync(rig.scene);
  drain(gpu);
  gpu.beginFrame();
  residency.sync(rig.scene);
  ASSERT_TRUE(residency.isSettled(rig.mesh));

  residency.setLive({rig.mesh});
  gpu.beginFrame();
  const SyncResult woke = residency.sync(rig.scene);
  EXPECT_FALSE(residency.isSettled(rig.mesh));
  EXPECT_EQ(residency.deformCounts().skins, 0u);
  EXPECT_FALSE(woke.changed && !woke.samePicture);
  expectClean(rig.scene, residency, gpu, "woken: ");

  // it wakes as it becomes live, not for being so: short of memory it can settle after everything else
  residency.settle(rig.mesh);
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_TRUE(residency.isSettled(rig.mesh));
  residency.setLive({});
  residency.setLive({rig.mesh});
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_FALSE(residency.isSettled(rig.mesh));
  residency.setLive({});

  residency.settle(rig.mesh);
  gpu.beginFrame();
  residency.sync(rig.scene);
  const EntityId second = rig.scene.createEntity("second", {}, rig.root);
  MeshInstance   instance;
  instance.parts.push_back({rig.mesh, {rig.material}});
  instance.skin = rig.skin;
  rig.scene.setMeshInstance(second, instance);
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_FALSE(residency.isSettled(rig.mesh));
  ASSERT_TRUE(residency.drawer(second, rig.mesh));
  EXPECT_TRUE(residency.drawer(second, rig.mesh)->posed);
  EXPECT_EQ(residency.deformCounts().skins, 1u) << "only the new one runs";
  drain(gpu);
  expectClean(rig.scene, residency, gpu, "a second drawer: ");
}

// What shows waits for what is about to settle, which doesn't show: what just came settles first, with nothing
// given up for it. And what never goes quiet doesn't hold it up for long.
TEST(RetainedDeform, WhatShowsWaitsForWhatIsAboutToSettle)
{
  RibbonRig      rig;
  FakeGpuBackend gpu;
  Residency      residency(gpu, {.leastDetailStep = 1, .settleQuietFrames = 8});
  residency.replace(rig.scene);
  const auto offer = [&] { residency.setItemDetail({.down = {{.item = 1, .name = "hair", .meshes = {{rig.mesh, 0.5f}}}}}); };
  const auto ask   = [&] {
    residency.lowerImages(0);
    gpu.beginFrame();
    residency.sync(rig.scene);
    return residency.takeDetailAsks();
  };
  offer();
  gpu.setImageHeadroom(-1);
  EXPECT_TRUE(ask().empty()) << "it just came";
  EXPECT_FALSE(residency.isSettled(rig.mesh));
  for(int i = 0; i < 8; i++)
  {
    gpu.beginFrame();
    residency.sync(rig.scene);
  }
  EXPECT_TRUE(ask().empty()) << "settling gives what was wanted";
  EXPECT_TRUE(residency.isSettled(rig.mesh));
  drain(gpu);
  expectClean(rig.scene, residency, gpu, "settled: ");

  // settled and still short: now it goes
  offer();
  EXPECT_EQ(ask(), std::vector<uint64_t>{1});
  residency.setItemDetail({});

  // written every frame: it holds what shows up for as long as settling would take, once
  RibbonRig      clip;
  FakeGpuBackend clipGpu;
  Residency      playing(clipGpu, {.leastDetailStep = 1, .settleQuietFrames = 8});
  playing.replace(clip.scene);
  playing.setItemDetail({.down = {{.item = 2, .name = "hair", .meshes = {{clip.mesh, 0.5f}}}}});
  clipGpu.setImageHeadroom(-1);
  std::vector<uint64_t> asked;
  int                   frames = 0;
  for(; frames < 12 && asked.empty(); frames++)
  {
    Transform t;
    t.translation = {float(frames + 1) * 0.1f, 0, 0};
    clip.scene.setLocal(clip.bone, t);
    playing.lowerImages(0);
    clipGpu.beginFrame();
    playing.sync(clip.scene);
    asked = playing.takeDetailAsks();
  }
  EXPECT_EQ(asked, std::vector<uint64_t>{2});
  EXPECT_GE(frames, 8);
  EXPECT_FALSE(playing.isSettled(clip.mesh));
}

// What is being edited settles after everything else
TEST(RetainedDeform, WhatIsBeingEditedSettlesLast)
{
  RibbonRig    rig;
  const MeshId other = rig.scene.addMesh(ribbonPiece());
  const EntityId second = rig.scene.createEntity("second", {}, rig.root);
  MeshInstance instance;
  instance.parts.push_back({other, {rig.material}});
  instance.skin = rig.skin;
  rig.scene.setMeshInstance(second, instance);
  FakeGpuBackend gpu;
  Residency      residency(gpu, {.settleQuietFrames = 0});
  residency.replace(rig.scene);
  residency.setLive({rig.mesh});
  gpu.setImageHeadroom(-1);
  residency.lowerImages(0);
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_FALSE(residency.isSettled(rig.mesh));
  EXPECT_TRUE(residency.isSettled(other));
  drain(gpu);
  expectClean(rig.scene, residency, gpu);

  // still short: it goes too, rather than anything showing a loss
  residency.lowerImages(0);
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_TRUE(residency.isSettled(rig.mesh));
  drain(gpu);
  expectClean(rig.scene, residency, gpu);
}

// A drawer that has been written of late doesn't settle: a clip or a drag rules it out
TEST(RetainedDeform, OnlyWhatHasBeenQuietSettles)
{
  RibbonRig      rig;
  FakeGpuBackend gpu;
  Residency      residency(gpu, {.settleQuietFrames = 100});
  residency.replace(rig.scene);
  EXPECT_TRUE(residency.nextToGo(rig.scene).empty());
  for(int i = 0; i < 101; i++)
  {
    gpu.beginFrame();
    residency.sync(rig.scene);
  }
  EXPECT_FALSE(residency.nextToGo(rig.scene).empty());
  Transform t;
  t.rotation = glm::angleAxis(glm::radians(5.f), glm::vec3(0, 0, 1));
  rig.scene.setLocal(rig.bone, t);
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_TRUE(residency.nextToGo(rig.scene).empty());
}

// Short of memory, what isn't being edited settles before any texture comes down
TEST(RetainedDeform, ShortOfMemoryItSettlesBeforeATextureComesDown)
{
  RibbonRig      rig;
  FakeGpuBackend gpu;
  Residency      residency(gpu, {.settleQuietFrames = 0});
  residency.replace(rig.scene);
  gpu.setImageHeadroom(-1);
  residency.lowerImages(0);
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_TRUE(residency.isSettled(rig.mesh));
  EXPECT_EQ(residency.settledCount(), 1u);
  drain(gpu);
  expectClean(rig.scene, residency, gpu);
}

// A settled mesh's BVH built again to be compacted, as another mesh comes in, at every memory limit from none to
// room for both: whatever finds no memory, no TLAS is left pointing at a BLAS once that is destroyed (the lost
// device of 11-03: the path tracer read a BLAS 148 frames after it went)
TEST(RetainedDeform, NoTlasPointsAtABlasLetGoOfWhateverFindsNoMemory)
{
  const auto addStatic = [](RibbonRig& rig) {
    MeshInstance instance;
    instance.parts.push_back({rig.scene.addMesh(skinnedGrid(false)), {rig.material, rig.material}});  // its two submeshes
    rig.scene.setMeshInstance(rig.scene.createEntity("plate", {}, rig.root), instance);
  };
  uint64_t room = 0;
  {
    RibbonRig      rig;
    FakeGpuBackend gpu;
    Residency      residency(gpu, {.settleQuietFrames = 0});
    residency.replace(rig.scene);
    addStatic(rig);
    gpu.beginFrame();
    residency.sync(rig.scene);
    drain(gpu);
    expectClean(rig.scene, residency, gpu, "with room: ");
    room = gpu.liveBytes();
  }
  for(uint64_t limit = 0; limit <= room * 2; limit += std::max<uint64_t>(room / 41, 1))
  {
    RibbonRig      rig;
    FakeGpuBackend gpu;
    Residency      residency(gpu, {.settleQuietFrames = 0});
    residency.replace(rig.scene);
    gpu.beginFrame();
    residency.sync(rig.scene);
    residency.settle(rig.mesh);  // its BVH is built again in the next sync, and the one it had let go of
    addStatic(rig);              // with another mesh coming in that sync
    gpu.setMemoryLimit(limit);
    for(int f = 0; f < 8; f++)
    {
      gpu.beginFrame();
      residency.retryParked();
      residency.sync(rig.scene);
    }
    gpu.setMemoryLimit(std::nullopt);
    for(int f = 0; f < 4; f++)
    {
      gpu.beginFrame();
      residency.retryParked();
      residency.sync(rig.scene);
    }
    drain(gpu);
    expectClean(rig.scene, residency, gpu, "at a limit of " + std::to_string(limit) + " of " + std::to_string(room) + ": ");
  }
}

// A wear doesn't skin every other figure again: where a drawer's matrices go says nothing of what it holds
TEST(RetainedDeform, ANewDrawerRunsAloneOfTheOthers)
{
  Rig            rig(false);
  rig.bend(30);
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  EXPECT_EQ(residency.deformCounts().skins, 1u);
  const EntityId second = Rig::drawSkinned(rig.scene, rig.mesh, rig.skin, rig.material, rig.root);
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_EQ(residency.deformCounts().skins, 1u) << "the new one's";
  ASSERT_TRUE(residency.drawer(second, rig.mesh));
  expectClean(rig.scene, residency, gpu);
}

// What doesn't pose (here a second entity, unskinned) brings back the mesh's own streams that only it
// reads, refined from the cage then and not before
TEST(RetainedDeform, AnUnposedDrawOfAPosedMeshBringsBackItsOwnStreams)
{
  RibbonRig      rig;
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  EXPECT_FALSE(residency.meshGpu(rig.mesh)->hasBase);

  const EntityId still = rig.scene.createEntity("still", {}, rig.root);
  MeshInstance   instance;
  instance.parts.push_back({rig.mesh, {rig.material}});
  rig.scene.setMeshInstance(still, instance);
  gpu.beginFrame();
  residency.sync(rig.scene);
  expectClean(rig.scene, residency, gpu);
  const Residency::MeshGpu* mesh = residency.meshGpu(rig.mesh);
  ASSERT_TRUE(mesh->hasBase);
  const std::vector<glm::vec3> base = readBack<glm::vec3>(gpu, mesh->positions);
  const std::vector<glm::vec3> fed  = rig.scene.mesh(rig.mesh)->positions;
  ASSERT_EQ(base.size(), fed.size());
  for(size_t v = 0; v < fed.size(); v++)
    EXPECT_LT(glm::distance(base[v], fed[v]), 1e-5f) << v;
}

// Tangents the GPU can't make (no tables: a mesh with no UVs has none) have to be skinned, so the mesh
// is refined first and its drawn vertices skinned after, and it holds what that reads
TEST(RetainedDeform, TangentsWithNoTablesAreSkinnedFromTheRefinedMesh)
{
  MeshRecord record = ribbonPiece();
  record.tangents.assign(record.positions.size(), glm::vec4(0, 1, 0, 1));
  RibbonRig      rig(std::move(record));
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  const Residency::DrawerGpu* d = residency.drawer(rig.body, rig.mesh);
  ASSERT_NE(d, nullptr);
  EXPECT_FALSE(d->posed);
  EXPECT_TRUE(residency.meshGpu(rig.mesh)->hasBase);
  Transform t;
  t.rotation = glm::angleAxis(glm::radians(90.f), glm::vec3(0, 0, 1));
  rig.scene.setLocal(rig.bone, t);
  gpu.beginFrame();
  residency.sync(rig.scene);
  expectClean(rig.scene, residency, gpu);
  EXPECT_LT(glm::distance(glm::vec3(streamTangents(readBack<std::byte>(gpu, d->tangents))[0]), glm::vec3(-1, 0, 0)), 1e-5f);
}

// The skin turns the normals by the packed normal matrices, read at their stride as the shader does
// (P3b's readback): bone 1 turned a quarter about y takes the right column's normals from +z to +x,
// the left column's stay, and the middle's are the normalised half and half
TEST(RetainedDeform, ASkinTurnsTheNormalsByItsBones)
{
  Rig rig(false);
  rig.bend(90);
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  const std::vector<glm::vec3> normals = streamNormals(readBack<std::byte>(gpu, residency.drawer(rig.body, rig.mesh)->normals));
  ASSERT_EQ(normals.size(), 9u);
  const float half = std::sqrt(0.5f);
  for(int y = 0; y <= 2; y++)
  {
    const glm::vec3 left = normals[size_t(y * 3)], middle = normals[size_t(y * 3 + 1)], right = normals[size_t(y * 3 + 2)];
    // packed in the stream: an axis exact, the half and half within its 16 bits
    EXPECT_NEAR(glm::distance(left, glm::vec3(0, 0, 1)), 0.f, 1e-5f) << y;
    EXPECT_NEAR(glm::distance(middle, glm::vec3(half, 0, half)), 0.f, 1e-4f) << y;
    EXPECT_NEAR(glm::distance(right, glm::vec3(1, 0, 0)), 0.f, 1e-5f) << y;
  }
}

// DAZ's skinning (gpu-figures-plan.md F3): bone 1 turned half a turn about the bone's own axis (x),
// the middle column, half on each bone, collapses onto the axis with the linear blend, keeps its
// distance with dual quaternions, and lies half way with a share of 0.5 (Genesis 9's); the oracle,
// which skins as the shader does, holds the drawer's streams to it
TEST(RetainedDeform, DualQuaternionsKeepATwistedJointsVolume)
{
  for(const float share : {0.f, 0.5f, 1.f})
  {
    RetainedScene scene;
    const EntityId root = scene.createEntity("root", {}), bone0 = scene.createEntity("bone0", {}, root);
    const EntityId bone1 = scene.createEntity("bone1", {}, bone0);
    Transform      t;
    t.translation = {1, 0, 0};
    t.rotation    = glm::angleAxis(glm::radians(180.f), glm::vec3(1, 0, 0));
    scene.setLocal(bone1, t);
    MeshRecord grid = skinnedGrid(false, true);
    grid.dualQuat   = share;
    const MeshId     mesh     = scene.addMesh(std::move(grid));
    const MaterialId material = scene.addMaterial({});
    const SkinId skin = scene.addSkin({.name = "skin", .joints = {bone0, bone1}, .inverseBind = {glm::mat4(1.f), glm::translate(glm::mat4(1.f), {-1, 0, 0})}});
    const EntityId body = Rig::drawSkinned(scene, mesh, skin, material, root);
    FakeGpuBackend gpu;
    Residency      residency(gpu);
    residency.replace(scene);
    expectClean(scene, residency, gpu, "share " + std::to_string(share) + ": ");
    const std::vector<glm::vec3> skinned = readBack<glm::vec3>(gpu, residency.drawer(body, mesh)->positions);
    const glm::vec3              middle  = skinned[7];  // (1, 2, 0): two from the axis
    EXPECT_NEAR(glm::length(glm::vec2(middle.y, middle.z)), 2.f * share, 1e-5f) << share;
    EXPECT_NEAR(middle.x, 1.f, 1e-5f) << share;
    // the right column is on bone 1 alone: turned half a turn whichever way it is skinned
    EXPECT_NEAR(glm::distance(skinned[8], glm::vec3(2, -2, 0)), 0.f, 1e-5f) << share;
  }
}

// Eight influences: the second set of four counts as the first does, so weights split across the
// two sets skin as they do in one
TEST(RetainedDeform, TheSecondSetOfFourInfluencesCounts)
{
  std::vector<glm::vec3> skinned[2];
  for(int split = 0; split < 2; split++)
  {
    Rig rig(false);
    rig.bend(60);
    MeshRecord grid = skinnedGrid(false);
    for(size_t v = 0; v < grid.positions.size(); v++)
    {
      grid.joints[v]  = {0, 1, 0, 0};
      grid.weights[v] = split ? glm::vec4(0.5f, 0, 0, 0) : glm::vec4(0.5f, 0.5f, 0, 0);
      if(split)
      {
        grid.joints1.push_back({1, 0, 0, 0});
        grid.weights1.push_back({0.5f, 0, 0, 0});
      }
    }
    const MeshId   mesh = rig.scene.addMesh(std::move(grid));
    const EntityId body = Rig::drawSkinned(rig.scene, mesh, rig.skin, rig.material, rig.root);
    FakeGpuBackend gpu;
    Residency      residency(gpu);
    residency.replace(rig.scene);
    expectClean(rig.scene, residency, gpu, split ? "split: " : "one set: ");
    skinned[split] = readBack<glm::vec3>(gpu, residency.drawer(body, mesh)->positions);
  }
  EXPECT_EQ(skinned[0], skinned[1]);
}

// A pose runs the skin again and refits its prims; a frame that moves nothing it reads runs nothing
TEST(RetainedDeform, APoseRunsTheSkinAndOnlyAPoseDoes)
{
  Rig            rig(false);
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  const Residency::DrawerGpu& d = *residency.drawer(rig.body, rig.mesh);

  rig.bend(45);
  gpu.beginFrame();
  SyncResult r = residency.sync(rig.scene);
  EXPECT_TRUE(r.changed && r.verticesWritten);
  EXPECT_EQ(residency.deformCounts().skins, 1u);
  EXPECT_EQ(refitsOf(residency, gpu, d), 2u);
  expectClean(rig.scene, residency, gpu, "posed: ");

  // an entity the skin does not read moves: its rows change, the skin does not run
  const EntityId other = rig.scene.createEntity("other", {}, rig.root);
  gpu.beginFrame();
  residency.sync(rig.scene);
  Transform t;
  t.translation = {0, 5, 0};
  rig.scene.setLocal(other, t);
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_EQ(residency.deformCounts().skins, 0u);
  EXPECT_EQ(refitsOf(residency, gpu, d), 2u);
  expectClean(rig.scene, residency, gpu, "unrelated move: ");

  // and with nothing changed, after the motion has come to rest, a sync records nothing
  gpu.beginFrame();
  residency.sync(rig.scene);
  gpu.beginFrame();
  const size_t barriers = gpu.barriers().size();
  r                     = residency.sync(rig.scene);
  EXPECT_FALSE(r.changed);
  EXPECT_EQ(gpu.barriers().size(), barriers);
  expectClean(rig.scene, residency, gpu, "at rest: ");
}

// blasCompactDeforming: a deformed prim's BLAS is built to be refitted and for compaction; once its size
// is known its compacted copy, smaller, takes its place, and a pose refits that copy where the original
// stood. A build again (here after enough refits) is compacted in its turn.
TEST(RetainedDeform, ADeformedBlasIsCompactedAndRefittedAsItsCopy)
{
  Rig            rig(false);
  FakeGpuBackend gpu;
  Residency      residency(gpu, {.refitsBeforeRebuild = 3, .compactDeforming = true});
  residency.replace(rig.scene);
  const Residency::DrawerGpu& d      = *residency.drawer(rig.body, rig.mesh);
  const auto                  blases = [&] {
    std::vector<AccelHandle> out;
    for(int32_t p : d.prims)
      if(p >= 0)
        out.push_back(residency.prim(uint32_t(p))->blas);
    return out;
  };
  const std::vector<AccelHandle> built = blases();
  ASSERT_EQ(built.size(), 2u);
  uint64_t builtBytes = 0;
  for(AccelHandle b : built)
  {
    EXPECT_TRUE(gpu.blas(b)->flags & eAccelAllowUpdate);
    EXPECT_TRUE(gpu.blas(b)->flags & eAccelAllowCompaction);
    builtBytes += gpu.accelBytes(b);
  }

  gpu.beginFrame();
  residency.sync(rig.scene);
  const std::vector<AccelHandle> copies = blases();
  uint64_t                       copyBytes = 0;
  for(size_t i = 0; i < copies.size(); i++)
  {
    EXPECT_NE(copies[i], built[i]);
    EXPECT_TRUE(gpu.blas(copies[i])->compacted);
    copyBytes += gpu.accelBytes(copies[i]);
  }
  EXPECT_LT(copyBytes, builtBytes);
  expectClean(rig.scene, residency, gpu, "compacted: ");

  rig.bend(45);
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_EQ(blases(), copies);
  EXPECT_EQ(refitsOf(residency, gpu, d), 2u);
  expectClean(rig.scene, residency, gpu, "posed: ");

  // the third refit is a build again, built for compaction in its turn
  rig.bend(30);
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_EQ(blases(), copies);
  rig.bend(60);
  gpu.beginFrame();
  residency.sync(rig.scene);
  const std::vector<AccelHandle> rebuilt = blases();
  for(size_t i = 0; i < rebuilt.size(); i++)
  {
    EXPECT_NE(rebuilt[i], copies[i]);
    EXPECT_FALSE(gpu.blas(rebuilt[i])->compacted);
    EXPECT_TRUE(gpu.blas(rebuilt[i])->flags & eAccelAllowCompaction);
  }
  expectClean(rig.scene, residency, gpu, "built again: ");
  gpu.beginFrame();
  residency.sync(rig.scene);
  for(AccelHandle b : blases())
    EXPECT_TRUE(gpu.blas(b)->compacted);
  expectClean(rig.scene, residency, gpu, "compacted again: ");
  drain(gpu);
  for(AccelHandle b : built)
    EXPECT_EQ(gpu.blas(b), nullptr);  // retired
  EXPECT_TRUE(gpu.errors().empty());
}

// Moving, turning or sizing what carries a figure moves its instances and leaves its bones where they are
// relative to its meshes: the skin doesn't run again and no BLAS is refit, or a drag of a transform slider
// would cost as much as a pose, however far off the origin the figure goes
TEST(RetainedDeform, MovingWhatCarriesAFigureDoesNotRunItsSkin)
{
  Rig            rig(false);
  rig.bend(33.3f);
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  const Residency::DrawerGpu& d = *residency.drawer(rig.body, rig.mesh);
  const uint32_t              refits = refitsOf(residency, gpu, d);

  uint32_t skins = 0;
  for(int i = 1; i <= 40; i++)
  {
    Transform t;
    t.translation = glm::vec3(0.137f, -0.291f, 0.073f) * float(i * i);
    t.rotation    = glm::angleAxis(glm::radians(float(i) * 7.3f), glm::normalize(glm::vec3(1, 2, 3)));
    t.scale       = glm::vec3(1.f + float(i) * 0.037f);
    rig.scene.setLocal(rig.root, t);
    gpu.beginFrame();
    SyncResult r = residency.sync(rig.scene);
    EXPECT_TRUE(r.changed);
    skins += residency.deformCounts().skins;
  }
  EXPECT_EQ(skins, 0u);
  EXPECT_EQ(refitsOf(residency, gpu, d), refits);
  expectClean(rig.scene, residency, gpu, "moved: ");

  // and a pose still does, wherever it stands
  rig.bend(40);
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_EQ(residency.deformCounts().skins, 1u);
  expectClean(rig.scene, residency, gpu, "posed: ");
}

// Morph, then skin: the skin reads the morph's output, never its own, so a pose alone runs the skin
// alone and the result is the morph skinned once
TEST(RetainedDeform, AMorphedSkinRunsOnlyThePassWhoseInputsChanged)
{
  Rig            rig(true, true);
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  EXPECT_EQ(residency.deformCounts().morphs, 1u);
  EXPECT_EQ(residency.deformCounts().skins, 1u);
  expectClean(rig.scene, residency, gpu, "rest: ");

  rig.scene.setMorphWeights(rig.body, {1.f, 0.5f});
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_EQ(residency.deformCounts().morphs, 1u);
  EXPECT_EQ(residency.deformCounts().skins, 1u);
  expectClean(rig.scene, residency, gpu, "weights: ");

  for(float angle : {20.f, -35.f, 60.f})
  {
    rig.bend(angle);
    gpu.beginFrame();
    residency.sync(rig.scene);
    EXPECT_EQ(residency.deformCounts().morphs, 0u);
    EXPECT_EQ(residency.deformCounts().skins, 1u);
    expectClean(rig.scene, residency, gpu, "pose " + std::to_string(angle) + ": ");
  }
  // the barrier between the passes, and the outputs fenced before the refits read them
  const std::vector<GpuBarrier>& barriers = gpu.barriers();
  EXPECT_NE(std::find(barriers.begin(), barriers.end(), GpuBarrier::eComputeToCompute), barriers.end());
}

// A morph alone: the instance's weights, else the mesh's defaults
TEST(RetainedDeform, AMorphTakesTheInstancesWeightsElseTheMeshs)
{
  RetainedScene scene;
  MeshRecord    record = skinnedGrid(true);
  record.joints.clear();
  record.weights.clear();
  record.targetWeights = {0.25f, 1.f};
  const MeshId     mesh = scene.addMesh(record);
  const MaterialId m    = scene.addMaterial({});
  const EntityId   e    = scene.createEntity("morphed", {});
  MeshInstance     instance;
  instance.parts.push_back({mesh, {m, m}});
  scene.setMeshInstance(e, instance);
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(scene);
  expectClean(scene, residency, gpu, "defaults: ");
  EXPECT_EQ(readBack<glm::vec3>(gpu, residency.drawer(e, mesh)->positions)[0], glm::vec3(0, 0, 0.25f));
  scene.setMorphWeights(e, {0.5f});  // the second target's weight is then 0
  gpu.beginFrame();
  residency.sync(scene);
  EXPECT_EQ(residency.deformCounts().morphs, 1u);
  expectClean(scene, residency, gpu, "instance: ");
  EXPECT_EQ(readBack<glm::vec3>(gpu, residency.drawer(e, mesh)->positions)[2], glm::vec3(2, 0, 0.5f));
}

// A host edit (a dial) to a skinned mesh's vertices: its base streams take it and the skin runs again
TEST(RetainedDeform, AVertexEditToASkinnedMeshSkinsTheNewVertices)
{
  Rig rig(false);
  rig.bend(30);
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  std::vector<glm::vec3> dialled = rig.scene.mesh(rig.mesh)->positions;
  for(glm::vec3& p : dialled)
    p.y *= 1.5f;
  rig.scene.setMeshVertices(rig.mesh, dialled, {});
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_EQ(residency.deformCounts().skins, 1u);
  expectClean(rig.scene, residency, gpu);
}

// Two entities drawing one skinned mesh: one set of the mesh's streams, a drawer and prims each
TEST(RetainedDeform, EachEntityDrawingASkinnedMeshHasItsOwnDrawer)
{
  Rig            rig(false);
  const EntityId second = Rig::drawSkinned(rig.scene, rig.mesh, rig.skin, rig.material, rig.root);
  Transform      t;
  t.translation = {0, 0, 3};
  rig.scene.setLocal(second, t);
  rig.bend(25);
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  expectClean(rig.scene, residency, gpu);
  EXPECT_EQ(residency.drawers().size(), 2u);
  EXPECT_EQ(residency.deformCounts().skins, 2u);
  const Residency::DrawerGpu *a = residency.drawer(rig.body, rig.mesh), *b = residency.drawer(second, rig.mesh);
  ASSERT_TRUE(a && b);
  EXPECT_NE(a->positions, b->positions);
  EXPECT_NE(a->prims[0], b->prims[0]);
  // the second sits elsewhere: the joints seen from it differ, and so do its outputs
  EXPECT_NE(readBack<glm::vec3>(gpu, a->positions), readBack<glm::vec3>(gpu, b->positions));
}

// DLSS motion: a new drawer has no previous positions; positions a sync writes are copied before it
// does; once nothing writes them the row names the positions, and after a while the copy goes
TEST(RetainedDeform, PreviousPositionsAreWhatTheLastFrameDrew)
{
  Rig            rig(false);
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  const Residency::DrawerGpu& d    = *residency.drawer(rig.body, rig.mesh);
  const uint32_t              prim = uint32_t(d.prims[0]);
  const auto                  row  = [&] {
    uint64_t v = 0;
    std::memcpy(&v, gpu.buffer(residency.prevPositionTable())->bytes.data() + prim * sizeof(uint64_t), sizeof(v));
    return v;
  };
  EXPECT_EQ(row(), 0u);  // no motion the frame it appears
  const std::vector<glm::vec3> rest = readBack<glm::vec3>(gpu, d.positions);

  rig.bend(40);
  gpu.beginFrame();
  residency.sync(rig.scene);
  expectClean(rig.scene, residency, gpu, "posed: ");
  EXPECT_EQ(row(), gpu.bufferAddress(d.prevPositions));
  EXPECT_EQ(readBack<glm::vec3>(gpu, d.prevPositions), rest);  // where the last frame drew it
  const std::vector<glm::vec3> posed = readBack<glm::vec3>(gpu, d.positions);
  EXPECT_NE(posed, rest);

  gpu.beginFrame();  // nothing moves: its row names what it holds, so the frame shows no motion
  residency.sync(rig.scene);
  EXPECT_EQ(row(), gpu.bufferAddress(d.positions));
  expectClean(rig.scene, residency, gpu, "rest: ");

  // a drag that only pauses keeps the copy, which then holds where it paused
  const BufferHandle copy = d.prevPositions;
  ASSERT_TRUE(copy);
  rig.bend(10);
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_EQ(d.prevPositions, copy);
  EXPECT_EQ(row(), gpu.bufferAddress(copy));
  EXPECT_EQ(readBack<glm::vec3>(gpu, copy), posed);
  expectClean(rig.scene, residency, gpu, "moved again: ");
  const std::vector<glm::vec3> paused = readBack<glm::vec3>(gpu, d.positions);

  // left at rest, the copy goes; moved after that, there is a new one of where it rested
  for(int i = 0; i < 200; i++)
  {
    gpu.beginFrame();
    residency.sync(rig.scene);
  }
  EXPECT_FALSE(d.prevPositions);
  EXPECT_EQ(row(), gpu.bufferAddress(d.positions));
  expectClean(rig.scene, residency, gpu, "at rest: ");
  rig.bend(20);
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_EQ(row(), gpu.bufferAddress(d.prevPositions));
  EXPECT_EQ(readBack<glm::vec3>(gpu, d.prevPositions), paused);
  expectClean(rig.scene, residency, gpu, "after resting: ");
}

// An instance that moves keeps, for one sync, the world it was drawn with; a static mesh a host edit
// writes gets previous positions from the next sync
TEST(RetainedDeform, MovedInstancesAndEditedMeshesHaveMotionForOneFrame)
{
  RetainedScene scene;
  MeshRecord    record = skinnedGrid(false);
  record.joints.clear();
  record.weights.clear();
  const MeshId     mesh = scene.addMesh(record);
  const MaterialId m    = scene.addMaterial({});
  const EntityId   e    = scene.createEntity("static", {});
  MeshInstance     instance;
  instance.parts.push_back({mesh, {m, m}});
  scene.setMeshInstance(e, instance);
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(scene);
  EXPECT_TRUE(residency.drawers().empty());
  const glm::mat4 before = scene.world(e);

  Transform t;
  t.translation = {3, 0, 0};
  scene.setLocal(e, t);
  gpu.beginFrame();
  residency.sync(scene);
  expectClean(scene, residency, gpu, "moved: ");
  EXPECT_EQ(*residency.prevWorld(0), before);
  gpu.beginFrame();
  residency.sync(scene);
  expectClean(scene, residency, gpu, "rest: ");
  EXPECT_EQ(*residency.prevWorld(0), scene.world(e));

  std::vector<glm::vec3> edited = scene.mesh(mesh)->positions;
  edited[0].z                   = 2.f;
  scene.setMeshVertices(mesh, edited, {});
  gpu.beginFrame();
  residency.sync(scene);
  EXPECT_FALSE(residency.meshGpu(mesh)->prevValid);
  gpu.beginFrame();
  residency.sync(scene);
  EXPECT_TRUE(residency.meshGpu(mesh)->prevValid);
  EXPECT_EQ(readBack<glm::vec3>(gpu, residency.meshGpu(mesh)->prevPositions), edited);
  expectClean(scene, residency, gpu, "edited: ");
}

// Taking the skin away puts the instance back on the mesh's own prims; removing the entity frees
// its drawer; nothing leaks once the retires have run
TEST(RetainedDeform, ADrawerGoesWithTheSkinOrTheEntity)
{
  Rig            rig(true);
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  ASSERT_EQ(residency.drawers().size(), 1u);

  // still morphed without the skin: the drawer comes back without the skin pass
  MeshInstance unskinned = *rig.scene.entity(rig.body)->mesh;
  unskinned.skin         = {};
  rig.scene.setMeshInstance(rig.body, unskinned);
  gpu.beginFrame();
  residency.sync(rig.scene);
  expectClean(rig.scene, residency, gpu, "unskinned: ");
  ASSERT_EQ(residency.drawers().size(), 1u);
  EXPECT_FALSE(residency.drawer(rig.body, rig.mesh)->skin);

  rig.scene.destroyEntity(rig.body);
  gpu.beginFrame();
  residency.sync(rig.scene);
  expectClean(rig.scene, residency, gpu, "removed: ");
  EXPECT_TRUE(residency.drawers().empty());
  EXPECT_EQ(residency.meshGpu(rig.mesh), nullptr);
  drain(gpu);
  for(const std::string& leak : residencyLeaks(residency, gpu))
    ADD_FAILURE() << leak;
}

// The Khronos samples with skins and morphs, their clips played frame by frame through the residency
TEST(RetainedDeform, SampleAssetsPlayThroughTheirDrawers)
{
  namespace fs = std::filesystem;
  const fs::path models = fs::path(GLTF_SAMPLE_ASSETS_PATH) / "Models";
  int            tested = 0;
  uint32_t       morphs = 0, skins = 0;
  for(const char* file : {"RiggedSimple/glTF/RiggedSimple.gltf", "RiggedFigure/glTF/RiggedFigure.gltf", "CesiumMan/glTF/CesiumMan.gltf",
                          "Fox/glTF/Fox.gltf", "SimpleSkin/glTF/SimpleSkin.gltf", "SimpleMorph/glTF/SimpleMorph.gltf",
                          "AnimatedMorphCube/glTF/AnimatedMorphCube.gltf", "RecursiveSkeletons/glTF/RecursiveSkeletons.gltf"})
  {
    std::error_code ec;
    if(!fs::exists(models / file, ec))
      continue;
    tinygltf::TinyGLTF loader;
    tinygltf::Model    model;
    std::string        err, warn;
    ASSERT_TRUE(loader.LoadASCIIFromFile(&model, &err, &warn, (models / file).string())) << file << ": " << err;
    RetainedScene      scene;
    const ImportResult imported = importGltf(scene, model);
    FakeGpuBackend     gpu;
    Residency          residency(gpu);
    residency.replace(scene);
    expectClean(scene, residency, gpu, std::string(file) + " loaded: ");
    for(ClipId clip : imported.clips)
    {
      ClipPlayer player(scene, clip);
      for(int frame = 0; frame < 6; frame++)
      {
        player.advance(std::max(player.end() - player.start(), 0.1f) / 5.f);
        player.apply(scene);
        gpu.beginFrame();
        residency.sync(scene);
        morphs += residency.deformCounts().morphs;
        skins += residency.deformCounts().skins;
        expectClean(scene, residency, gpu, std::string(file) + " frame " + std::to_string(frame) + ": ");
        if(::testing::Test::HasFailure())
          return;
      }
    }
    residency.clear();
    drain(gpu);
    for(const std::string& leak : residencyLeaks(residency, gpu))
      ADD_FAILURE() << file << ": " << leak;
    tested++;
  }
  if(tested == 0)
    GTEST_SKIP() << "no sample assets";
  EXPECT_GT(skins, 0u);
  EXPECT_GT(morphs, 0u);
  std::printf("played %d files through their drawers: %u morph and %u skin passes\n", tested, morphs, skins);
}

// A dial's step hands a refined mesh's cage over as floats, which the store copies into the cage it
// has: a change of it is a change of the mesh, the same cage or one of another size nothing
TEST(RetainedDeform, ACageGivenAsFloatsIsCopiedIntoTheStores)
{
  RibbonRig          rig;
  RetainedScene&     scene = rig.scene;
  scene.takeChanges();
  const glm::vec3*   kept  = scene.mesh(rig.mesh)->cage.data();
  const uint64_t     rev   = scene.mesh(rig.mesh)->contentRev;
  std::vector<float> same  = {0, 0, 0, 0, 1, 0, 0, 0, 1};
  EXPECT_FALSE(scene.setMeshCage(rig.mesh, std::span<const float>(same)));
  EXPECT_EQ(scene.mesh(rig.mesh)->contentRev, rev);
  EXPECT_TRUE(scene.takeChanges().meshes.empty());

  std::vector<float> moved = {0, 0, 0, 0, 2, 0, 0, 0, 1};
  EXPECT_TRUE(scene.setMeshCage(rig.mesh, std::span<const float>(moved)));
  EXPECT_EQ(scene.mesh(rig.mesh)->cage[1], glm::vec3(0, 2, 0));
  EXPECT_EQ(scene.mesh(rig.mesh)->cage.data(), kept);
  EXPECT_GT(scene.mesh(rig.mesh)->contentRev, rev);
  EXPECT_EQ(scene.takeChanges().meshes.count(rig.mesh), 1u);

  std::vector<float> fewer = {0, 0, 0, 0, 3, 0};
  EXPECT_FALSE(scene.setMeshCage(rig.mesh, std::span<const float>(fewer)));
  EXPECT_EQ(scene.mesh(rig.mesh)->cage[1], glm::vec3(0, 2, 0));
}

// Soft flesh's displacement (physics-plan step 8): where the posed cage has moved on from its skin,
// added after the cage's skin and before the levels, in the posed space (so not turned by the bones)
TEST(RetainedDeform, ADisplacementAddsAfterTheCageSkin)
{
  RibbonRig      rig;
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  Transform t;
  t.translation = {2, 0, 0};
  t.rotation    = glm::angleAxis(glm::radians(90.f), glm::vec3(0, 0, 1));
  rig.scene.setLocal(rig.bone, t);
  const std::vector<float> d = {0, 0, 0.5f, 0, 0, 0, -0.25f, 0, 0};
  ASSERT_TRUE(rig.scene.setMeshDisplacement(rig.mesh, d));
  gpu.beginFrame();
  residency.sync(rig.scene);
  expectClean(rig.scene, residency, gpu, "displaced: ");
  EXPECT_EQ(residency.deformCounts().displacements, 1u);
  const std::vector<glm::vec3> drawn = readBack<glm::vec3>(gpu, residency.drawer(rig.body, rig.mesh)->positions);
  const std::vector<glm::vec3> cage  = rig.scene.mesh(rig.mesh)->cage;
  for(size_t v = 0; v < cage.size(); v++)
  {
    const glm::vec3 expected = t.translation + t.rotation * (cage[v] + kRibbonWidth) + glm::vec3(d[v * 3], d[v * 3 + 1], d[v * 3 + 2]);
    EXPECT_LT(glm::distance(drawn[v], expected), 1e-5f) << v;
  }
}

// The same displacement again is no change: nothing runs
TEST(RetainedDeform, AnUnchangedDisplacementRunsNoSkin)
{
  RibbonRig      rig;
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  const std::vector<float> d = {0, 0, 0.5f, 0, 0, 0, 0, 0, 0};
  ASSERT_TRUE(rig.scene.setMeshDisplacement(rig.mesh, d));
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_EQ(residency.deformCounts().skins, 1u);

  EXPECT_FALSE(rig.scene.setMeshDisplacement(rig.mesh, d));
  gpu.beginFrame();
  const SyncResult again = residency.sync(rig.scene);
  EXPECT_FALSE(again.changed);
  EXPECT_EQ(residency.deformCounts().skins, 0u);
  EXPECT_EQ(residency.deformCounts().displacements, 0u);
  expectClean(rig.scene, residency, gpu);
}

// A displacement of zeros is none: the stage and its buffer go, and the drawer draws its skin alone
TEST(RetainedDeform, AZeroDisplacementDropsTheStage)
{
  RibbonRig      rig;
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  const std::vector<glm::vec3> before = readBack<glm::vec3>(gpu, residency.drawer(rig.body, rig.mesh)->positions);
  ASSERT_TRUE(rig.scene.setMeshDisplacement(rig.mesh, std::vector<float>{0, 0.5f, 0, 0, 0, 0, 0, 0, 0}));
  gpu.beginFrame();
  residency.sync(rig.scene);
  ASSERT_TRUE(residency.meshGpu(rig.mesh)->refine->displacement);
  EXPECT_NE(readBack<glm::vec3>(gpu, residency.drawer(rig.body, rig.mesh)->positions), before);

  EXPECT_TRUE(rig.scene.setMeshDisplacement(rig.mesh, std::vector<float>(9, 0.f)));
  EXPECT_TRUE(rig.scene.mesh(rig.mesh)->displacement.empty());
  EXPECT_FALSE(rig.scene.setMeshDisplacement(rig.mesh, std::vector<float>(9, 0.f))) << "none again is no change";
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_EQ(residency.deformCounts().skins, 1u);
  EXPECT_EQ(residency.deformCounts().displacements, 0u);
  EXPECT_FALSE(residency.meshGpu(rig.mesh)->refine->displacement);
  EXPECT_EQ(readBack<glm::vec3>(gpu, residency.drawer(rig.body, rig.mesh)->positions), before);
  drain(gpu);
  expectClean(rig.scene, residency, gpu, "dropped: ");

  // nor is one of another size
  EXPECT_FALSE(rig.scene.setMeshDisplacement(rig.mesh, std::vector<float>{0, 1, 0}));
}

// A mesh drawn as it is (a garment that isn't subdivided, physics-plan step 9) takes its displacement
// per drawn vertex, after the drawn vertices' skin: there in the posed space, not turned by the bones;
// one of its cage's size or another is none; zeros take the stage off again
TEST(RetainedDeform, AnUnrefinedGarmentTakesItsDisplacementAfterThePlainSkin)
{
  Rig            rig(false);
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  rig.bend(90);
  gpu.beginFrame();
  residency.sync(rig.scene);
  const std::vector<glm::vec3> skinned = readBack<glm::vec3>(gpu, residency.drawer(rig.body, rig.mesh)->positions);
  const size_t                 n       = rig.scene.mesh(rig.mesh)->vertexCount();
  ASSERT_EQ(skinned.size(), n);

  EXPECT_FALSE(rig.scene.setMeshDisplacement(rig.mesh, std::vector<float>{0, 1, 0})) << "not one per drawn vertex";
  std::vector<float> d(n * 3, 0.f);
  d[0]         = 0.5f;
  d[n * 3 - 1] = -0.25f;
  ASSERT_TRUE(rig.scene.setMeshDisplacement(rig.mesh, d));
  gpu.beginFrame();
  residency.sync(rig.scene);
  expectClean(rig.scene, residency, gpu, "displaced: ");
  EXPECT_EQ(residency.deformCounts().skins, 1u);
  EXPECT_EQ(residency.deformCounts().displacements, 1u);
  ASSERT_TRUE(residency.meshGpu(rig.mesh)->displacement);
  const std::vector<glm::vec3> drawn = readBack<glm::vec3>(gpu, residency.drawer(rig.body, rig.mesh)->positions);
  for(size_t v = 0; v < n; v++)
    EXPECT_LT(glm::distance(drawn[v], skinned[v] + glm::vec3(d[v * 3], d[v * 3 + 1], d[v * 3 + 2])), 1e-5f) << v;

  // a pose after it: the skin again, the displacement on it
  rig.bend(45);
  gpu.beginFrame();
  residency.sync(rig.scene);
  expectClean(rig.scene, residency, gpu, "bent again: ");
  EXPECT_EQ(residency.deformCounts().displacements, 1u);

  ASSERT_TRUE(rig.scene.setMeshDisplacement(rig.mesh, std::vector<float>(n * 3, 0.f)));
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_EQ(residency.deformCounts().displacements, 0u);
  EXPECT_FALSE(residency.meshGpu(rig.mesh)->displacement);
  drain(gpu);
  expectClean(rig.scene, residency, gpu, "dropped: ");
}

// A displacement wakes a settled mesh in the sync it changes
TEST(RetainedDeform, ADisplacementWakesASettledMesh)
{
  RibbonRig      rig;
  FakeGpuBackend gpu;
  Residency      residency(gpu, {.settleQuietFrames = 0});
  residency.replace(rig.scene);
  residency.settle(rig.mesh);
  gpu.beginFrame();
  residency.sync(rig.scene);
  drain(gpu);
  gpu.beginFrame();
  residency.sync(rig.scene);
  ASSERT_TRUE(residency.isSettled(rig.mesh));

  ASSERT_TRUE(rig.scene.setMeshDisplacement(rig.mesh, std::vector<float>{0, 0, 0, 0, 0, 0, 0, 0, 0.75f}));
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_FALSE(residency.isSettled(rig.mesh));
  EXPECT_EQ(residency.deformCounts().displacements, 1u);
  const std::vector<glm::vec3> drawn = readBack<glm::vec3>(gpu, residency.drawer(rig.body, rig.mesh)->positions);
  EXPECT_LT(glm::distance(drawn[2], rig.scene.mesh(rig.mesh)->cage[2] + kRibbonWidth + glm::vec3(0, 0, 0.75f)), 1e-5f);
  drain(gpu);
  expectClean(rig.scene, residency, gpu, "woken: ");
}

// A scene let go of retires the displacement of a mesh drawn as it is, with every other buffer
TEST(RetainedDeform, ClearingTheSceneRetiresAnUnrefinedMeshsDisplacement)
{
  Rig            rig(false);
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  rig.bend(90);
  gpu.beginFrame();
  residency.sync(rig.scene);
  std::vector<float> d(rig.scene.mesh(rig.mesh)->vertexCount() * 3, 0.f);
  d[0] = 0.5f;
  ASSERT_TRUE(rig.scene.setMeshDisplacement(rig.mesh, d));
  gpu.beginFrame();
  residency.sync(rig.scene);
  ASSERT_TRUE(residency.meshGpu(rig.mesh)->displacement);

  residency.clear();
  drain(gpu);
  EXPECT_EQ(gpu.liveBuffers(), 0u);
}

// A refined mesh whose drawer deforms from its base (a cage without its own influences) makes that base
// from its cage again when it wakes, as when it was first drawn: not from what the CPU holds, the
// positions as loaded (audit 11-16)
TEST(RetainedDeform, AWokenRefinedMeshMakesItsBaseFromItsCage)
{
  MeshRecord record = ribbonPiece();
  record.cageJoints.clear();
  record.cageWeights.clear();
  for(glm::vec3& p : record.positions)
    p += glm::vec3(5, 0, 0);  // not what the cage refines to
  RibbonRig      rig(std::move(record));
  FakeGpuBackend gpu;
  Residency      residency(gpu, {.settleQuietFrames = 0});
  residency.replace(rig.scene);
  ASSERT_FALSE(residency.drawer(rig.body, rig.mesh)->posed);
  const auto turn = [&](float degrees) {
    Transform t;
    t.rotation = glm::angleAxis(glm::radians(degrees), glm::vec3(0, 0, 1));
    rig.scene.setLocal(rig.bone, t);
    gpu.beginFrame();
    residency.sync(rig.scene);
  };
  turn(30);
  const std::vector<glm::vec3> base = readBack<glm::vec3>(gpu, residency.meshGpu(rig.mesh)->positions);
  ASSERT_EQ(base.size(), 3u);
  for(size_t v = 0; v < base.size(); v++)
    EXPECT_LT(glm::distance(base[v], rig.scene.mesh(rig.mesh)->cage[v] + kRibbonWidth), 1e-5f) << v;

  residency.settle(rig.mesh);
  gpu.beginFrame();
  residency.sync(rig.scene);
  drain(gpu);
  ASSERT_TRUE(residency.isSettled(rig.mesh));
  EXPECT_FALSE(residency.meshGpu(rig.mesh)->positions);

  turn(70);
  EXPECT_FALSE(residency.isSettled(rig.mesh));
  EXPECT_EQ(readBack<glm::vec3>(gpu, residency.meshGpu(rig.mesh)->positions), base);
}

namespace {

// The ribbon's three cage points as one strand of dynamic hair, every point simulated (scene_hair.hpp)
std::shared_ptr<const HairTables> ribbonHair()
{
  auto                 t = std::make_shared<HairTables>();
  shaderio::HairStrand s{};
  s.span    = {0u, 3u, 0u, 0u};
  s.leads   = {-1, -1, -1, 0};
  s.weights = {0.f, 0.f, 0.f, 1.f};
  t->strands.push_back(s);
  const float along[]  = {0.f, 0.5f, 1.f};
  const float length[] = {0.f, 1.f, std::sqrt(2.f)};
  for(uint32_t v = 0; v < 3; v++)
  {
    t->points.push_back({glm::uvec4(v, v, 0u, 0u), glm::vec4(along[v], length[v], 0.f, 0.f)});
    t->cageMap.push_back({0u, v});
    t->cageAlong.push_back(along[v]);
    t->cageLead.push_back({HAIR_NONE, HAIR_NONE, HAIR_NONE, std::min(v, 1u)});
    t->cageShare.push_back(glm::vec4(0.f));
  }
  return t;
}

}  // namespace

// Dynamic hair on the GPU: stepped between the cage's skin and its refinement while it moves, drawn from the
// cage it makes; at rest nothing runs, and dropped, the skin draws the ribbon again
TEST(RetainedDeform, DynamicHairIsSteppedInTheDeformChainAndDrawnFromItsCage)
{
  RibbonRig      rig;
  FakeGpuBackend gpu;
  Residency      residency(gpu);
  residency.replace(rig.scene);
  const Residency::DrawerGpu* d = residency.drawer(rig.body, rig.mesh);
  ASSERT_NE(d, nullptr);
  const std::vector<glm::vec3> cage = rig.scene.mesh(rig.mesh)->cage;
  HairSim                      sim;
  sim.tables = ribbonHair();
  sim.step   = {.seconds = 1.0 / 60.0, .gravity = {0.f, 0.f, 0.f}, .awake = true, .serial = 1};
  const auto step = [&](uint64_t serial, bool awake) {
    sim.step.serial = serial;
    sim.step.awake  = awake;
    rig.scene.setHairSim(rig.body, rig.mesh, sim);
    gpu.beginFrame();
    residency.sync(rig.scene);
  };
  step(1, true);
  // its four passes, in order, over its points, its strand, its points and its cage
  ASSERT_EQ(gpu.hairPasses().size(), 4u);
  EXPECT_EQ(gpu.hairPasses()[0].pass, 0u);
  EXPECT_EQ(gpu.hairPasses()[0].count, 3u);
  EXPECT_EQ(gpu.hairPasses()[1].pass, 1u);
  EXPECT_EQ(gpu.hairPasses()[1].count, 1u);
  EXPECT_EQ(gpu.hairPasses()[2].pass, 3u);
  EXPECT_EQ(gpu.hairPasses()[2].count, 3u);
  EXPECT_EQ(gpu.hairPasses()[3].pass, 2u);
  EXPECT_EQ(gpu.hairPasses()[3].count, 3u);
  // starting on its shape, drawn as the skin would
  std::vector<glm::vec3> drawn = readBack<glm::vec3>(gpu, d->positions);
  for(size_t v = 0; v < cage.size(); v++)
    EXPECT_LT(glm::distance(drawn[v], cage[v] + kRibbonWidth), 1e-5f) << v;
  expectClean(rig.scene, residency, gpu, "started: ");

  // the bone moves a centimetre along x in a frame: the root goes with it, the tip trails
  Transform t;
  t.translation = {1, 0, 0};
  rig.scene.setLocal(rig.bone, t);
  step(2, true);
  drawn = readBack<glm::vec3>(gpu, d->positions);
  EXPECT_LT(glm::distance(drawn[0], cage[0] + kRibbonWidth + t.translation), 1e-4f);
  EXPECT_LT(drawn[2].x, cage[2].x + kRibbonWidth.x + t.translation.x - 0.05f);
  expectClean(rig.scene, residency, gpu, "moved: ");

  // come to rest: drawn once more, then nothing runs
  const size_t passes = gpu.hairPasses().size();
  step(3, false);
  EXPECT_EQ(gpu.hairPasses().size(), passes + 4);
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_EQ(gpu.hairPasses().size(), passes + 4);

  // dropped: the skin draws it again, rigidly with the bone
  rig.scene.setHairSim(rig.body, rig.mesh, std::nullopt);
  gpu.beginFrame();
  residency.sync(rig.scene);
  EXPECT_EQ(gpu.hairPasses().size(), passes + 4);
  drawn = readBack<glm::vec3>(gpu, d->positions);
  for(size_t v = 0; v < cage.size(); v++)
    EXPECT_LT(glm::distance(drawn[v], cage[v] + kRibbonWidth + t.translation), 1e-5f) << v;
  expectClean(rig.scene, residency, gpu, "dropped: ");
}
