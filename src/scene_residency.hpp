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
// The retained scene on the GPU (docs: daz-viewer docs/retained-scene-plan.md, "GPU residency",
// "The sync and the frame contract"): what a RetainedScene draws, kept resident through
// rs::GpuBackend and brought up to date once per frame from the store's changes. Vulkan-free, so
// the fake backend and ResidencyOracle (tests/common) drive it in the test build; the Vulkan
// backend binds it to the renderer.
//
// - A mesh record's vertex streams are one buffer each; a submesh drawn somewhere is a prim: its own
//   uint32 index buffer and BLAS over the mesh's streams.
// - On a device that builds them, a submesh's opacity micromap (EXT_mesh_opacity_micromap) is built
//   once for the prims that link it and retired after the last of their BLASes; a prim that links
//   one holds its micromap indices. hasOpacityMicromaps() (the path tracer's USE_OMM) is whether
//   any prim does.
// - A draw item (entity, mesh, submesh, instancing copy) is an instance: a render-node row and a TLAS
//   row, the TLAS row's custom index its prim slot. An entity's instances are kept by entity (its
//   runs, each as many times as it has copies), so a sync looks only at the entities the store says
//   changed, and of one only some copies of which moved or were shown, only at those: what a sync
//   costs follows what changed, not how much is drawn (lastSyncWork).
// - A mesh an entity draws with a skin, or a mesh with morph targets, is deformed for that entity (a
//   drawer): the drawer owns output positions, normals and tangents, which a morph pass and then a
//   skin pass write from the mesh's streams, and its own prims, whose BLASes are built over the
//   outputs and refit after each pass. A pass runs only when what it computes from changed: the
//   joint matrices, the morph weights, or the mesh's vertices (a dial). The joint matrices, their
//   normal matrices and the morph weights of every drawer are packed into three buffers.
// - Nothing is held that nothing reads. A mesh's own positions, normals and tangents exist once a static
//   prim draws them or a drawer deforms from them; a drawer that poses the cage reads neither them nor
//   the drawn vertices' skin. What a refine chain makes on the way to its outputs (a posed cage, the levels,
//   the refined normals) lies in one scratch buffer, a chain at a time, the size of the largest.
// - Motion for DLSS: per prim slot, the address of what its positions held when the last frame was
//   drawn (0 for none: no deformation motion). A drawer holds a copy only while it is being written: the
//   passes copy its positions first, and once a sync writes none, its row names the positions themselves
//   and the copy goes. Per instance slot, the world matrix the last frame drew it with. A new slot starts
//   with its current values, so it shows no motion, never another object's.
// - Instance, prim and material slots come lowest-first from pools, so a fresh scene numbers them
//   in document order; a freed slot is a hole (a zeroed row, a null TLAS row) until its retire
//   frame, when it goes back to its pool. The tables are sized by capacity, a power of two at or
//   above the high-water mark, and the TLAS keeps its handle until capacity grows.
// - A material slot is a GltfShadeMaterial row; the textures its payload samples hold texture
//   slots, one per (texture, colour space, sampler), over one image per texture and colour space (a
//   map one material samples as colour and another as data is decoded both ways; slot 0 is the
//   default image);
//   samplers hold sampler slots (slot 0 the default sampler). Each material slot owns one span of
//   the texture-info table (entry 0 is "no texture"), placed below the uint16 limit; a sync converts
//   and uploads only the material slots that changed, their rows and their spans. An edit whose
//   payload needs a feature the live shader variant lacks (setShaderFeatures) is held: its slot keeps
//   the row it had until a sync whose variant has them (D15).
// - The lights that are shown are dense, in document order, packed again when one changes; the emissive table is
//   derived from the shown instances whose materials emit, built again in the frame its emitters
//   or their slots change. An emitter's vertex writes (a dial, a drape) are the exception: the
//   table's areas lag until the writes stop for emissiveSettleFrames, then it is built once.
// - Everything freed goes through GpuBackend::retire, a frame cycle later; nothing waits for idle.
//
// Application thread only.
//

#include <cstdint>
#include <array>
#include <deque>
#include <limits>
#include <map>
#include <optional>
#include <memory>
#include <unordered_map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <glm/glm.hpp>

#include "gltf_material_cache.hpp"
#include "scene_gpu_backend.hpp"
#include "scene_material_bits.hpp"
#include "scene_price.hpp"
#include "scene_retained.hpp"

namespace nvutils {
class IDPool;
}

namespace rs {

// a texture this small is what is left of a scene that can't fit: nothing lower is worth having
inline constexpr uint32_t kLeastImageExtent = 256;

struct ResidencyOptions
{
  uint32_t minInstances      = 256;           // residencyMinInstances: the least instance capacity
  uint32_t minPrims          = 256;           // and prim capacity
  uint64_t blasScratchBudget = 512ull << 20;  // blasScratchBudgetMB (the Vulkan backend's batches)
  // frames with no vertex write to an emitter before the emissive table takes its new areas
  uint64_t emissiveSettleFrames = 8;
  // textureGraceMB: the images nothing samples that stay decoded, for the next scene or edit to take
  uint64_t textureGraceBytes = 256ull << 20;
  // the texture-info table's entries, which GltfShadeMaterial names by uint16 (D17)
  uint32_t textureInfoLimit = 65536;
  // The triangles of what is new made resident in one sync; the first always comes, however large. Every BVH a sync
  // asks for is built in the frame's one submission, and a few large hairs at once come near what a driver allows one.
  uint64_t arrivalTriangles = 16'000'000;
  // The entities that begin or stop to be drawn in one sync; the rest wait their turn, and aren't looked at meanwhile
  uint32_t arrivalEntities = UINT32_MAX;
  // The bytes of textures decoding at once on the backend's workers, and made and staged in one sync; the first always
  // comes, however large, and the rest wait. Decoded texels wait in system memory to be made, and what a sync stages
  // stays there until the GPU has copied it: a scene's textures all at once (an environment's 267 at 8192, some 9 GB
  // of each) ran system memory out.
  uint64_t decodeBatchBytes = 512ull << 20;
  // Of those, the bytes made into images in one sync (Residency::setPace)
  uint64_t madeBytes = 512ull << 20;
  // A worn item's step down in detail isn't worth a new record for less than this: a tear, an eyelash
  uint64_t leastDetailStep = uint64_t(32) << 20;
  // blasRefitsBeforeRebuild: a BLAS refitted this many times since its build is built again in place
  // of the next refit, as a refit keeps the build's tree however far the vertices move (0: never)
  uint32_t refitsBeforeRebuild = 0;
  // blasCompactStatic: the BLAS of a prim drawn from its mesh's own streams is built for compaction
  // and replaced by its compacted copy once the size is known; a vertex edit builds it again
  // refittable
  bool compactStatic = false;
  // blasCompactDeforming: the BLAS of a prim deformed for an entity (a posed figure, hair) is built to be
  // refitted and compacted, and its compacted copy is refitted from then on: about a seventh smaller
  // (1TEST's 80 such BLASes 1,083 to 933 MB, falcor-ideas.md)
  bool compactDeforming = false;
  // A mesh settles only when nothing has written it for this many frames: a clip or a drag rules it out, and a
  // pause in one wakes it again at little cost. As long as this, what would show waits for what is about to settle.
  uint64_t settleQuietFrames = 60;
  // A mesh whose shape came far from its BLASes' (reshapedFar) has them built again, but no sooner than this many
  // frames after the last time that did: a swinging hair (dynamic hair) or live cloth comes far every few frames, and
  // its BLASes built and compacted again each time cost more GPU than tracing them refitted. What waits is built
  // once its frames have gone by, written meanwhile or not, so a shape that comes to rest far traces well.
  uint64_t reshapeGapFrames = 90;
  // ... and of a swinging hair's stand-in (SubmeshUse::eTraced), which is small: this many
  uint64_t standInGapFrames = 8;
  // Rays and shadows meet the stand-ins of what has them, and the camera what they stand in for
  // (SubmeshUse): the rasterizer's. Else, as for the path tracer, all meet the whole thing
  bool standIns = false;
};

// What makes two decodes the same image: the file (its path, size and write time) or the bytes or
// pixels a record holds (their hash and size), and the colour space. None for a file that isn't
// there or a record with nothing to decode.
struct TextureKey
{
  std::string path;
  int64_t     mtime                                = 0;
  uint64_t    size                                 = 0;
  uint64_t    hash                                 = 0;
  bool        srgb                                 = false;
  uint32_t    maxExtent                            = 0;  // decoded under Max texture size at this value
  bool        standIn                              = false;  // TextureRecord::standIn: decoded smaller
  auto        operator<=>(const TextureKey&) const = default;
};
std::optional<TextureKey> textureKeyOf(const TextureRecord& record, bool srgb);

// What a sync did, for the renderer (see "The contract")
struct SyncResult
{
  bool changed           = false;  // any GPU op: the frame resets, unless it is the same picture
  bool samePicture       = false;  // all it did leaves the picture as it was: a still goes on
  bool imagesMoved       = false;  // a texture came down or back up to fit memory (samePicture, near enough)
  bool drawListChanged   = false;  // instances came or went
  bool buffersChanged    = false;  // a table or stream buffer was replaced
  bool visibilityChanged = false;  // an instance was shown or hidden
  bool tlasHandleChanged = false;  // the TLAS was recreated (capacity grew)
  bool verticesWritten   = false;  // a mesh's vertices were uploaded again, or a deform pass ran
  bool featuresChanged   = false;
  bool replaced          = false;  // another scene in this one's place
  bool appearanceEdited  = false;  // a material or a light edited: what motion vectors can't describe

  // Whether DLSS starts its history again: always for another scene; for an edit when `onEdit`, the
  // dlssResetOnEdit setting. Without it the network follows the change over a few frames, as it does a
  // light that moves, and the rest of the picture keeps what it had gathered.
  bool dropsDlssHistory(bool onEdit) const { return replaced || (onEdit && appearanceEdited); }
};

// A joint's normal matrix: its cofactors, on the determinant's side. The inverse transpose over the same
// direction, but finite for a joint scaled to zero (a common way to hide a limb), where an inverse gives
// NaN to every vertex weighted to it.
inline glm::mat3 skinNormalMatrix(const glm::mat3& m)
{
  const glm::mat3 cofactors(glm::cross(m[1], m[2]), glm::cross(m[2], m[0]), glm::cross(m[0], m[1]));
  return glm::determinant(m) < 0.f ? -cofactors : cofactors;
}

class Residency
{
public:
  // A mesh record's streams on the GPU
  struct MeshGpu
  {
    BufferHandle         positions, normals, tangents, uv0, uv1, colors, masks;
    bool                 hasBase = false;  // positions, normals and tangents are wanted (ensureBase)
    bool                 settled = false;  // Residency::settle: only what is drawn is held
    bool                 hadBase = false;  // settled: it wants those again when it wakes
    OwnerTag             owner;
    uint32_t             vertexCount = 0;
    uint32_t             contentRev  = 0;
    uint32_t             tangentRev  = 0;
    std::vector<int32_t> prims;  // per submesh: its static prim slot, -1 while nothing draws it so
    // some of its vertices in the shape its BLASes were last built for all at once (reshapedFar)
    std::vector<glm::vec3> builtShape;
    // the frame its BLASes were last built again for its shape (reshapeGapFrames); none yet: the first goes at once
    std::optional<uint64_t> reshapedAt;
    // what its drawers deform with: joints (int4) and weights per vertex, and its targets' deltas
    // packed target-major; made when the first drawer needs them
    BufferHandle joints, weights, positionDeltas, normalDeltas, tangentDeltas;
    BufferHandle joints1, weights1, dualQuatShares;  // DAZ's skinning (MeshRecord::joints1)
    // DAZ's order (MeshRecord::cageJoints): the cage's influences and shares
    BufferHandle cageJoints, cageWeights, cageJoints1, cageWeights1, cageShares;
    uint32_t     targetCount = 0;
    // its positions as the last frame drew them, kept once a host edit writes them (static prims)
    BufferHandle prevPositions;
    bool         prevValid = false;
    // MeshRecord::displacement of a mesh drawn as it is, one per drawn vertex, added after the drawn
    // vertices' skin; a refined mesh's is its Refine's. None: none
    BufferHandle displacement;
    // a refined mesh (MeshRecord::refine): its cage, and the tables and working streams that make
    // its positions and normals from it on the GPU (gpu-figures-plan.md F1); empty otherwise
    struct Refine
    {
      struct Level
      {
        BufferHandle start, columns, weights;
        uint32_t     rows = 0, sourceCount = 0;
      };
      BufferHandle       cage, drawnFrom, triangles, normalStart, normalTriangles, offsets;
      BufferHandle       tangentTriangles, tangentStart, tangentCorners;  // none: the CPU's tangents
      BufferHandle       displacement;  // MeshRecord::displacement; none: none
      // MeshRecord::hd: its topology (the frames' five cage vertices, then each level's row starts and
      // edit frames) and its offsets (each level's in turn), where each level's are in them, and the
      // topology they hold (made again only when another comes). None: none
      struct HdLevel
      {
        uint64_t start = 0, frame = 0, offsets = 0;  // bytes into hdTopology, hdTopology, hdOffsets
        uint32_t edits = 0;
      };
      BufferHandle                                              hdTopology, hdOffsets;
      std::vector<HdLevel>                                      hdLevels;
      std::shared_ptr<const fv::subdiv::HdTables::Topology>    hdOf;
      std::vector<Level> levels;
      uint32_t           refinedCount = 0, triangleCount = 0, tangentTriangleCount = 0;
    };
    std::optional<Refine> refine;
  };
  // A mesh one entity draws deformed: what the passes write, its prims, and what they last ran with
  struct DrawerGpu
  {
    EntityId             entity;
    MeshId               mesh;
    BufferHandle         positions, normals, tangents;  // the outputs: its prims' vertex streams
    // with both passes, what the morph writes and the skin reads (the skin never reads its own output)
    BufferHandle         morphedPositions, morphedNormals, morphedTangents;
    BufferHandle         prevPositions;      // while it is being written, and a moment after (motion for DLSS)
    bool                 prevInUse = false;  // its motion row names them; otherwise its positions, which at rest are the same numbers
    bool                 prevValid = false;  // it has been drawn: its motion row names something
    std::vector<int32_t> prims;  // per submesh
    uint32_t             users       = 0;  // instances drawing it
    bool                 morph       = false, skin = false;
    uint32_t             targetCount = 0, jointCount = 0;
    uint64_t             weightOffset = 0, jointOffset = 0, normalOffset = 0;  // in the packs
    // a skin with dual quaternions (MeshRecord::dualQuat): its joints' in the dual quaternion pack
    bool                 dualQuat = false;
    float                dualQuatShare = 0;
    uint64_t             dualQuatOffset = 0;
    // DAZ's order (MeshRecord::cageJoints): the skin poses the mesh's cage, and the refine chain
    // makes the outputs from it
    bool posed = false;
    // the inputs it last ran with; empty: it runs at the next sync
    std::vector<float>     lastWeights;
    std::vector<glm::mat4> lastPose;
    std::vector<glm::mat4> lastJoints;  // what the skin ran with (the residency oracle reads it)
    bool                   ran = false;
    uint64_t               writtenAt = 0;  // the frame its passes last ran
  };
  using DrawerKey = std::pair<EntityId, MeshId>;
  // Dynamic hair stepped on the GPU for a drawer (RetainedScene::setHairSim, shaders/hair_sim.h.slang): its
  // tables and state, the cage its skin poses (the targets) and the cage drawn, and the frame's clock
  struct HairGpu
  {
    std::shared_ptr<const HairTables> tables;  // as uploaded
    std::shared_ptr<const HairField>  field;
    BufferHandle strands, points, x, prev, last, target, was, drawn, cageMap, cageAlong, cageLead, cageShare, posed, out, field1, turn, crowded, buffers;
    shaderio::HairBuffers layout{};  // what `buffers` holds, its addresses included
    uint32_t              strandCount = 0, simulated = 0, pointCount = 0, cageCount = 0, crowdNodes = 0;
    bool                  start = true;  // its state starts from the targets at the next step
    // the fixed small steps' clock: what a frame has gone on past the last small step, s
    double   behind = 0;
    uint64_t serial = 0;      // the last HairStep stepped
    bool     awake  = false;  // it moved at its last step
    uint64_t rebuiltAt = 0;   // the frame its BLASes were last built again as it moved
    uint64_t standInAt = 0;   // ... and its stand-in's
    // this frame: small steps to take, the share past the last, whether it is stepped at all
    uint32_t steps = 0;
    float    share = 0;
    bool     due   = false;
  };
  // A submesh drawn: its index buffer, BLAS and bounds
  struct Prim
  {
    MeshId       mesh;
    EntityId     drawer;  // the entity it is deformed for; none: drawn from the mesh's own streams
    uint32_t     submesh = 0;
    SubmeshUse   use = SubmeshUse::eAll;
    uint32_t     hairFollowers = 0;
    BufferHandle indices;
    uint32_t     indexCount = 0;
    AccelHandle  blas;
    BlasInput    input;
    uint32_t     refits = 0;  // since its BLAS was built
    // its mesh has changed shape too far for a refit to leave a BLAS worth tracing: its next is a build
    bool         outgrown = false;
    uint32_t     users  = 0;  // instances drawing it
    // its BLAS was built to be refitted (a static one built for compaction isn't); its compacted copy is
    // still to come; it is that copy
    bool refittable = false, compacting = false, compacted = false;
    // the opacity micromap its BLAS links (input.micromap) and its micromap index buffer; none for none
    const OpacityMicromap* micromap = nullptr;
    BufferHandle           micromapIndices;
    glm::vec3    boundsMin{0.f}, boundsMax{0.f};  // of the vertices its indices name, in mesh space
    // a refined mesh's: the cage vertices its vertices are made from, and how far a vertex lies off
    // them (strand ribbons' half widths), for the tables they were made from
    std::vector<uint32_t>             cageSupport;
    float                             cagePad = 0;
    std::weak_ptr<const RefineTables> supportOf;
  };
  // An opacity micromap built, and the prims that link it
  struct MicromapGpu
  {
    std::shared_ptr<const OpacityMicromap> record;  // held while built: its address is the key
    AccelHandle                            accel;
    uint32_t                               users = 0;
  };
  // A draw item
  // The Object view's id for a mesh's owner (GltfRenderNode::ownerID): its prop and its part of it, ids
  // one apart for a figure's meshes one apart
  static int32_t renderNodeOwner(const OwnerTag& owner) { return int32_t((owner.prop * 1024u + uint32_t(owner.local + 1)) & 0x7FFFFFFFu); }

  // The raster lists (SceneGpuView::DrawList)
  enum class DrawList
  {
    eSolid,
    eSolidDoubleSided,
    eBlend,
    eAll,
  };
  struct Instance
  {
    EntityId   entity;
    MeshId     mesh;
    uint32_t   submesh = 0;
    uint32_t   copy    = 0;
    uint32_t   prim    = 0;
    MaterialId material;
    uint32_t   materialSlot = 0;
    glm::mat4  world        = glm::mat4(1.f);
    bool       shown        = true;
    bool       offCamera    = false;  // the camera looks through it: its TLAS mask (instanceMaskOf)
    LightLink  link;                  // the linked lights that leave it dark (its render node) or unshadowed (its TLAS mask)
    bool       deformed     = false;  // its prim is its drawer's
  };

  explicit Residency(GpuBackend& gpu, ResidencyOptions options = {});
  ~Residency();
  Residency(const Residency&)            = delete;
  Residency& operator=(const Residency&) = delete;

  // A scene replace: what was resident is retired, and `scene` made resident whole (its pending
  // changes are taken).
  SyncResult replace(RetainedScene& scene);
  // This frame's sync: the store's changes since the last one, brought to the GPU.
  SyncResult sync(RetainedScene& scene);
  // Everything retired (the backend frees it a frame cycle later); the pools start over. Decoded
  // images go to the grace list, where the next scene takes what it shares with this one.
  void clear();
  // textureGraceMB: a smaller budget trims the grace list now
  void setTextureGrace(uint64_t bytes);
  // How much of what is new one sync takes, from the next on (ResidencyOptions::arrivalTriangles and so on): all there is while
  // somebody waits for it, a little at a time for what comes back out of sight while somebody plays (RetainedScene::setAway)
  struct Pace
  {
    uint64_t triangles = ResidencyOptions{}.arrivalTriangles, textureBytes = ResidencyOptions{}.madeBytes;
    uint32_t entities  = ResidencyOptions{}.arrivalEntities;
  };
  void setPace(const Pace& pace)
  {
    m_options.arrivalTriangles = pace.triangles;
    m_options.madeBytes        = pace.textureBytes;
    m_options.arrivalEntities  = pace.entities;
  }
  // ResidencyOptions::standIns, from the next sync on
  void setStandIns(bool on) { m_standInsAsked = on; }
  // blasRefitsBeforeRebuild (ResidencyOptions::refitsBeforeRebuild), from the next refit on
  void setRefitsBeforeRebuild(uint32_t refits) { m_options.refitsBeforeRebuild = refits; }
  // blasCompactStatic (ResidencyOptions::compactStatic), for the BLASes built from now on
  void setCompactStatic(bool compact) { m_options.compactStatic = compact; }
  // blasCompactDeforming (ResidencyOptions::compactDeforming), likewise
  void setCompactDeforming(bool compact) { m_options.compactDeforming = compact; }
  // the images the last replace or sync decoded and the ones it took already decoded
  struct ImageCounts
  {
    uint32_t decoded = 0;
    uint32_t reused  = 0;
    uint32_t copied  = 0;  // those that came down or moved by copying the levels they kept, nothing read
    uint32_t lowered = 0;  // those lowered to fit GPU memory, resident ones included
    uint32_t refused = 0;  // those GPU memory could not hold, left on the default image
  };
  ImageCounts imageCounts() const { return m_imageCounts; }
  // the images waiting to be decoded or decoding, a sync's batch at most at a time (ResidencyOptions::decodeBatchBytes)
  size_t queuedDecodes() const { return m_decodeQueue.size() + m_decoding.size(); }
  // The scene features the live shader variant has compiled in (the path tracer's optimal build);
  // none: every feature. A replace writes every material whatever these are.
  void                                            setShaderFeatures(std::optional<nvvkgltf::SceneFeatureSet> features);
  const std::optional<nvvkgltf::SceneFeatureSet>& shaderFeatures() const { return m_shaderFeatures; }
  // whether a material slot is drawn with a feature the shader features lack (what a replace wrote):
  // the variant then has to be compiled before the frame is traced
  bool drawsBeyondShaderFeatures() const;
  // the materials whose last edit is held
  const std::set<MaterialId>& heldMaterials() const { return m_heldMaterials; }
  // what the last syncs could not do as asked (a material drawn without its textures), once each
  std::vector<std::string> takeNotices() { return std::exchange(m_notices, {}); }
  // The GPU memory that idle images and lowering every resident one to a long edge of `leastExtent`
  // would free: what a new mesh can count on beyond what is free now
  uint64_t lowerableImageBytes(uint32_t leastExtent = kLeastImageExtent) const;
  // What the user should hear of them: images lowered or refused for want of GPU memory, once a scene
  std::vector<std::string> takeUserNotices() { return std::exchange(m_userNotices, {}); }
  // The images below what Max texture size allows, to fit GPU memory, and the long edge of the largest of them
  struct LoweredImages
  {
    uint32_t count = 0, largest = 0;
    bool     operator==(const LoweredImages&) const = default;
  };
  LoweredImages loweredImages() const;
  // A parked mesh isn't drawn and nothing of it is resident, though the scene goes on holding it. A mesh
  // that finds no memory when it comes parks itself, and says so. Asked of it between syncs.
  void                    setParked(MeshId mesh, bool parked);
  const std::set<MeshId>& parked() const { return m_parked; }
  // In the scene and not resident yet: their turn comes in a later sync (ResidencyOptions::arrivalTriangles)
  const std::set<MeshId>& arriving() const { return m_arriving; }
  // Whether anything is still to come, a mesh or an entity (ResidencyOptions::arrivalEntities)
  bool arrivalsLeft() const { return !m_arriving.empty() || !m_waiting.empty(); }
  // Everything parked comes back at the next sync, as far as it finds memory
  void                    retryParked();
  // The meshes parked for want of memory, not those only let go of while hidden
  size_t                  parkedForMemory() const { return m_parked.size() - m_letGoHidden.size(); }
  // Those let go of while nothing showed them (the Fit): they come back when something does
  const std::set<MeshId>& letGoHidden() const { return m_letGoHidden; }
  // The next sync gives up what it has to for `slack` bytes free after it, at most a step's worth when no
  // new image is waiting: the memory is read again before the next (rs::planToFit)
  void lowerImages(uint64_t slack) { m_fitSlack = slack; }
  static constexpr uint64_t kFitStep = uint64_t(512) << 20;
  // What lies in system memory for want of room comes back, as far as `room` bytes go. How many things
  // will: an image is copied in the next sync, a mesh made again there, and nothing is lost meanwhile.
  uint32_t bringBack(const RetainedScene& scene, uint64_t room);
  // A mesh not being edited settles: everything that only remakes it goes (its tables, cage, skin inputs and
  // morph deltas, its own streams, last frame's positions), and its BVH is built again compacted when there
  // is room beside the old one. What is drawn stays, and the picture with it. Anything that changes it wakes
  // it, in the sync it changes. Only a mesh with no static draws.
  void settle(MeshId mesh);
  bool isSettled(MeshId mesh) const;
  // The meshes that could settle, in the order they would, and what each would give back: what only
  // remakes it, and what its BVHs lose built again static and compacted (from a compacted refittable
  // copy, only what is left between the two)
  // (`ledger`, here and below: one this caller made already, or none and one is made)
  std::vector<std::pair<MeshId, uint64_t>> settleableMeshes(const MemoryLedger* ledger = nullptr) const;
  // How many are settled now
  size_t settledCount() const;
  // What is being edited (the selected figure): woken as it becomes so, ready for the edit, and the last to
  // settle. Between syncs.
  void setLive(std::set<MeshId> meshes)
  {
    for(MeshId id : meshes)
      if(!m_live.count(id))
        m_wakeAsked.insert(id);
    m_live = std::move(meshes);
  }
  // What the next step of the Fit would give up, in a few words; empty: nothing can
  std::string nextToGo(const RetainedScene& scene) const;
  // The next sync decodes images lowered earlier a level or more larger, as far as `room` bytes go
  // (raiseToFit). How many it will.
  // Not past `upToExtent`, when given: details come back before the textures above that (kDetailAfterExtent).
  // `onlyWhatHitsWant`: no further than first hits would miss, and nothing they wouldn't
  uint32_t raiseImages(const RetainedScene& scene, uint64_t room, uint32_t upToExtent = 0, bool onlyWhatHitsWant = false);
  // What can move of the host's worn items. Between syncs.
  void setItemDetail(ItemDetail detail);
  // The items the Fit has asked to come down a step since the last call
  std::vector<uint64_t> takeDetailAsks() { return std::exchange(m_detailAsks, {}); }
  // The first whose step up fits `room`, asked only once
  // what rays reach most; `unseenToo` false: not what they don't, which can wait for the textures they do
  std::optional<ItemDetail::Up> nextDetailUp(uint64_t room, bool unseenToo = true);
  // Whether an item is below all it could be
  bool detailBelowFull() const { return !m_detail.up.empty(); }
  // What the path tracer's first hits wanted, a count per material slot and bin (hit_signal.h.slang), which orders
  // what gives way from now on: what they don't want goes first, and a material nothing counted yet isn't
  // taken for one they don't. Only ever at rest, so that what comes down doesn't follow a moving view.
  void     setMaterialHits(const RetainedScene& scene, std::span<const uint32_t> table);
  uint32_t materialSlotCount() const;
  // What a new count of first hits wants back comes as the view asks, not when the watch next finds room for
  // anything: a step at each reading of the memory, once what the last did shows in it, until none is left.
  // `room`: what is free past what is kept free. With it, what they want comes, and only that; without, what they
  // want less makes way, when they want it less at least twice over (lowerForExchange). An item to ask for,
  // if that is the step. Between syncs.
  std::optional<ItemDetail::Up> followHits(const RetainedScene& scene, int64_t room);
  uint64_t    graceBytes() const { return m_graceBytes; }
  // What is resident now, in the bytes the backend holds, and what is let go of and not freed yet
  MemoryLedger ledger() const;
  // Each image resident, once however many textures are it
  std::vector<HeldImage> heldImages() const;

  // ---- what the renderers read
  uint64_t    sceneDesc() const;  // GltfScene's address
  AccelHandle tlas() const { return m_tlas; }
  uint32_t    instanceCapacity() const { return m_instanceCapacity; }
  uint32_t    instanceHighWater() const { return uint32_t(m_instances.size()); }
  // Live instances by how their material draws, in slot order; hidden ones included (a draw skips
  // them). Made when asked for: nothing of a sync reads them, so the path tracer never pays for them.
  const std::vector<uint32_t>& drawList(DrawList list) const
  {
    buildDrawLists();
    return m_drawLists[size_t(list)];
  }
  uint64_t drawListsRevision() const { return m_drawListsRevision; }
  bool     hasTransmission() const
  {
    buildDrawLists();
    return m_hasTransmission;
  }
  uint32_t    primCapacity() const { return m_primCapacity; }
  // What the last sync looked at: the entities whose draws it went through, the instances it made or
  // compared with what they should be, and the TLAS rows it worked out again. A sync that moves a few
  // copies of an entity among a hundred thousand counts those few.
  struct SyncWork
  {
    uint32_t entities  = 0;
    uint32_t instances = 0;
    uint32_t tlasRows  = 0;
    uint32_t emissiveBuilds = 0;  // the emissive table built again
  };
  const SyncWork& lastSyncWork() const { return m_work; }
  // What the TLAS traces, as of its last build: the shown instances, their triangles (a copy's each
  // time) and the triangles of the submeshes they draw, each once (the BLASes'). The performance stats'.
  struct TraceCounts
  {
    uint64_t instances = 0, triangles = 0, unique = 0;
  };
  TraceCounts traceCounts() const;
  // The world-space bounds of what is shown; min over max for nothing. Kept an entity at a time: one
  // only some copies of which moved keeps its box and grows it by those (it never shrinks for them:
  // what such a move moves, it moves by little), until it is placed whole again.
  std::array<glm::vec3, 2> shownBounds() const;
  // Each entity that draws, and its instances' slots: each(entity, slots). What asks something of
  // an entity's instances (which are in a selection) asks it once an entity, not once a copy.
  template <class Each>
  void eachDrawn(Each&& each) const
  {
    for(const EntityDraw& d : m_draws)
      if(!d.entity.isNone())
        each(d.entity, std::span<const uint32_t>(d.slots));
  }
  bool                         hasOpacityMicromaps() const { return m_micromapPrims > 0; }

  // ---- what the oracle reads
  const Instance* instance(uint32_t slot) const;  // nullptr for a hole
  // What the emissive table weighs each triangle of instance `slot`'s drawn run by: its emissive
  // texture's mean there (GpuBackend::averageTexels) times its emissive factor, as
  // nvvkgltf::Emitter::triangleLuminance takes it. Empty while that isn't in, or for an emitter with no
  // texture: the emitter is weighed whole.
  std::vector<float> emitterTriangleLuminance(const RetainedScene& scene, uint32_t slot) const;
  size_t             texelMeansHeld() const { return m_texelMeans.size(); }
  const Prim*     prim(uint32_t slot) const;
  // Whether rays and shadows meet it, and so it has a BLAS (SubmeshUse)
  bool traced(const Prim& p) const { return p.use != (m_options.standIns ? SubmeshUse::eDrawn : SubmeshUse::eTraced); }
  uint32_t        primHighWater() const { return uint32_t(m_prims.size()); }
  const MeshGpu*  meshGpu(MeshId mesh) const;
  const DrawerGpu* drawer(EntityId entity, MeshId mesh) const;
  const HairGpu* hairGpu(EntityId entity, MeshId mesh) const
  {
    auto it = m_hairs.find({entity, mesh});
    return it == m_hairs.end() ? nullptr : &it->second;
  }
  const std::map<DrawerKey, DrawerGpu>& drawers() const { return m_drawers; }
  // the deform passes the last sync ran
  struct DeformCounts
  {
    uint32_t morphs = 0, skins = 0, displacements = 0, hairs = 0;
  };
  DeformCounts deformCounts() const { return m_deformCounts; }
  BufferHandle jointPack() const { return m_jointPack; }
  BufferHandle normalPack() const { return m_normalPack; }
  BufferHandle weightPack() const { return m_weightPack; }
  // DLSS motion: a device address per prim slot (0: none), and a world matrix per instance slot
  BufferHandle prevPositionTable() const { return m_prevPositionTable; }
  BufferHandle prevWorldTable() const { return m_prevWorldTable; }
  // the world matrix an instance slot was last drawn with (what its prevWorldTable row holds)
  const glm::mat4* prevWorld(uint32_t slot) const;
  const std::map<const OpacityMicromap*, MicromapGpu>& micromaps() const { return m_micromaps; }
  BufferHandle    renderNodeTable() const { return m_renderNodes; }
  BufferHandle    renderPrimTable() const { return m_renderPrims; }
  BufferHandle    sceneDescBuffer() const { return m_sceneDesc; }
  // the material slot a material has, -1 while nothing draws it
  int32_t      materialSlot(MaterialId material) const;
  uint32_t     materialHighWater() const { return m_materialHighWater; }
  BufferHandle materialTable() const { return m_materialTable; }
  BufferHandle lightTable() const { return m_lightTable; }
  uint32_t     lightCount() const { return m_lightCount; }
  // The light groups the scene's lights are in, a bit a group (shaderio LIGHT_GROUP_*): those of the
  // lights that shine (syncLights)
  uint32_t     lightGroupMask() const { return m_lightGroupMask; }
  BufferHandle emissiveTable() const { return m_emissiveTable; }
  BufferHandle emissiveGroupTable() const { return m_emissiveGroupTable; }
  uint32_t     emissiveGroupCount() const { return m_emissiveGroupCount; }  // the light tree's cut
  uint32_t     emissiveNodeCount() const { return m_emissiveNodeCount; }    // the light tree's nodes
  BufferHandle emissiveLeafTable() const { return m_emissiveLeafTable; }
  uint32_t     emissiveLeafCount() const { return m_emissiveLeafCount; }
  uint32_t     emissiveCount() const { return m_emissiveCount; }
  float        emissiveTotalWeight() const { return m_emissiveTotalWeight; }
  float        emissiveMeanLum() const { return m_emissiveMeanLum; }
  // EXT_lights_ies: every profile's samples, end to end, in the store's order
  BufferHandle iesTable() const { return m_iesTable; }
  uint32_t     iesProfileCount() const { return m_iesProfileCount; }
  // an emitter's vertices were written and the table still has the areas from before
  bool emissiveSettling() const { return m_emissiveStale; }
  // a material slot's converted row, the emissive table's radiance source
  const shaderio::GltfShadeMaterial* shadeMaterial(uint32_t slot) const;
  BufferHandle                       textureInfoTable() const { return m_textureInfoTable; }
  uint32_t                           textureInfoLimit() const { return m_options.textureInfoLimit; }
  // the texture slot of a texture sampled so, as colour (sRGB) or as data, -1 for none; the image a
  // texture is when decoded so, none while unread. A texture one material samples as colour and
  // another as data (a map used as both) is two images.
  int32_t     textureSlot(TextureId texture, const GpuSamplerDesc& sampler, bool srgb) const;
  ImageHandle image(TextureId texture, bool srgb) const;
  int32_t     samplerSlot(const GpuSamplerDesc& sampler) const;
  void        refreshSamplers();
  // what a material slot's row was converted from: its payload, and the slot table its texture
  // indices resolve through
  struct MaterialState
  {
    MaterialId                 material;
    fv::mat::Material          payload;
    nvvkgltf::TextureSlotTable slots;
    nvvkgltf::MaterialBits     bits;
    nvvkgltf::SceneFeatureSet  features;             // its payload's (detectMaterialFeatures)
    uint32_t                   span            = 0;  // its texture infos' first entry
    uint32_t                   spanCount       = 0;
    bool                       texturesDropped = false;  // no room for its span: drawn without them
  };
  const MaterialState* materialState(uint32_t slot) const;
  // what live resources this layer holds (meshes' streams, prims' index buffers and BLASes, the
  // micromaps and their prims' indices, the tables, the TLAS), to tell a leak from what the backend
  // still has to free
  size_t liveBuffers() const;
  size_t liveAccels() const;
  size_t liveImages() const;  // the grace list's included

private:
  // What an entity draws: a run a drawn submesh, each as many times as the entity has copies
  struct EntityDraw
  {
    struct Run
    {
      MeshId   mesh;
      uint32_t submesh  = 0;
      bool     deformed = false;
    };
    EntityId              entity;  // none: nothing here
    std::vector<Run>      runs;
    uint32_t              copies = 1;
    std::vector<uint32_t> slots;  // a run after another, in each a copy after another
    // What its instances were last placed as (syncRows): an entity moved or shown no other way than by
    // some of its copies is looked at for those alone
    glm::mat4 world{0.f};
    bool      shown = false, offCamera = false;
    LightLink link;
    // of its shown instances, in the world (shownBounds)
    glm::vec3 boundsMin{std::numeric_limits<float>::max()}, boundsMax{std::numeric_limits<float>::lowest()};
    uint32_t  slot(size_t run, uint32_t copy) const { return slots[run * copies + copy]; }
  };
  std::vector<EntityDraw> m_draws;  // by the entity's index
  // The entities syncStructure left instances to: those are as they were, and where they stand now is
  // not said by the store's moves (an instance set again with its copies elsewhere), so syncRows
  // places each of them whole
  std::vector<EntityId> m_restructured;
  EntityDraw*             drawOf(EntityId id) { return id.index < m_draws.size() && m_draws[id.index].entity == id ? &m_draws[id.index] : nullptr; }
  const EntityDraw*       drawOf(EntityId id) const { return id.index < m_draws.size() && m_draws[id.index].entity == id ? &m_draws[id.index] : nullptr; }
  // an entity's box made again from its shown instances, and grown by one of them
  void measure(EntityDraw& draw) const;
  void grow(EntityDraw& draw, const Instance& inst) const;
  // Which entities draw with a prim, and with a material slot, each counted a run: what a BLAS built
  // again or a material that starts to emit reaches, without a look at every instance
  std::map<std::pair<uint32_t, EntityId>, uint32_t> m_primRuns, m_materialRuns;
  void                                              countRun(EntityId entity, uint32_t prim, uint32_t materialSlot, int delta);
  // each instance drawn with a material slot, and each whose material emits (shown or not): each(slot, instance)
  template <class Each>
  void eachWithMaterial(uint32_t materialSlot, Each&& each) const;
  template <class Each>
  void     eachEmitter(Each&& each) const;
  SyncWork m_work;

  struct MaterialSlot
  {
    uint32_t slot  = 0;
    uint32_t users = 0;
    uint32_t rev   = 0;
    // per entry of its texture table: what it holds (none for an entry the payload doesn't sample):
    // the texture, its sampler, and whether it is sampled as colour
    std::vector<std::optional<std::tuple<TextureId, GpuSamplerDesc, bool>>> textures;
  };
  using SamplerKey = std::tuple<int, int, int, int>;
  using ImageKey   = std::pair<TextureId, bool>;  // a texture, and whether it is decoded as sRGB
  struct ImageGpu
  {
    ImageHandle               image;
    ImageInfo                 info;
    uint32_t                  users = 0;
    std::optional<TextureKey> key;  // shared through m_decoded; none: its own image
    bool                      lowered = false;  // below what Max texture size allows, to fit GPU memory
    // its source's stored levels, read once: a fit looks at every image whenever it runs
    mutable std::optional<ImageChain> chain;
    mutable bool                      chainRead  = false;
    mutable bool                      levelsMade = false;  // none stored: those it has on the GPU, so it comes back whole
  };
  // one decode per key, shared by the textures that are that image; one nothing uses is in grace
  struct DecodedImage
  {
    ImageHandle image;
    ImageInfo   info;
    uint32_t    users    = 0;
    uint64_t    released = 0;  // when it went idle, by m_releaseClock (the oldest is trimmed first)
    bool        lowered  = false;  // to fit GPU memory: decoded again, when next wanted after going idle
  };
  struct SlotUse
  {
    uint32_t slot  = 0;
    uint32_t users = 0;
    uint64_t since = 0;  // the frame it was written in: from the next on, a frame in flight may sample it (moveSlots)
  };

  // The instances of `entities`, in document order, brought to what each draws now, less the meshes
  // parked, arriving and in `without`; those of `gone` let go of
  void syncStructure(RetainedScene& scene, std::span<const EntityId> entities, std::span<const EntityId> gone, const std::set<MeshId>* without, SyncResult& result);
  // what found no memory this sync parked, returned (its instances go at the next syncStructure)
  std::set<MeshId> parkFailed(const RetainedScene& scene);
  // the entities, in document order, whose mesh instance names one of `meshes`
  static std::vector<EntityId> entitiesDrawing(const RetainedScene& scene, const std::set<MeshId>& meshes);
  void syncRows(RetainedScene& scene, const SceneChanges& changes, SyncResult& result);
  std::set<MeshId> syncVertices(RetainedScene& scene, const std::set<MeshId>& meshes, SyncResult& result);
  // A mesh whose shape came far from its BLASes': its prims (and its drawers') marked to be built again in
  // place of their next refit, now or, within reshapeGapFrames of the last, later. True when marked now.
  bool reshaped(MeshId id, MeshGpu& gpu, std::vector<glm::vec3> shape);
  // The meshes that waited out their gap: their BLASes built again now, written this sync or not
  void rebuildReshaped(RetainedScene& scene, SyncResult& result, const std::set<MeshId>& written);
  // the refined meshes' displacements brought up to their records; returns the meshes whose
  // displacement moved, came or went (their drawers run again)
  std::set<MeshId> syncDisplacements(const RetainedScene& scene, const std::set<MeshId>& meshes);
  // the refined meshes' HD detail brought up to their records; returns the meshes whose detail moved,
  // came or went (their drawers run again, and an unposed base is refined again)
  std::set<MeshId> syncHd(const RetainedScene& scene, const std::set<MeshId>& meshes);
  void             snapshotPrevPositions();
  void             syncDeforms(RetainedScene& scene, std::set<MeshId>& written, SyncResult& result);
  bool             meshInUse(MeshId id) const;
  void             layOutPacks(SyncResult& result);
  void             writeMotionTables(SyncResult& result);
  bool             deforms(const RetainedScene& scene, EntityId entity, MeshId mesh) const;
  DrawerGpu&       acquireDrawer(const RetainedScene& scene, EntityId entity, MeshId mesh);
  void             releaseDrawer(const DrawerKey& key);
  void             makeDeformInputs(const MeshRecord& record, MeshGpu& mesh, bool skin, bool posed);
  // the drawers' copies of what the last frame drew, before this sync's passes write over it
  void             copyPrevPositions(DrawerGpu& d);
  // the drawers written last sync and not this one: their rows name their positions, and the copies go
  void             settlePrevPositions();
  void             ensureBase(const MeshRecord& record, MeshId id, MeshGpu& gpu);

  MeshGpu& acquireMesh(const RetainedScene& scene, MeshId id);
  // a submesh's prim: the mesh's own, or `drawer`'s when the entity draws it deformed
  uint32_t acquirePrim(const RetainedScene& scene, MeshId id, uint32_t submesh, EntityId drawer = {});
  void     releasePrim(uint32_t slot);
  void     linkMicromap(Prim& prim, const MicromapUse& use);
  void     unlinkMicromap(Prim& prim);
  uint32_t acquireMaterial(const RetainedScene& scene, MaterialId id);
  void     releaseMaterial(MaterialId id);
  void     acquireMaterialTextures(const RetainedScene& scene, MaterialId id, MaterialSlot& slot);
  void     releaseMaterialTextures(MaterialSlot& slot);
  void     acquireTexture(const RetainedScene& scene, TextureId id, const GpuSamplerDesc& sampler, bool srgb);
  void     releaseTexture(TextureId id, const GpuSamplerDesc& sampler, bool srgb);
  void     releaseImage(const ImageGpu& image);
  struct DecodesLanded
  {
    bool replaced = false;  // an image already drawn: the same picture, near enough
    bool arrived  = false;  // a texture's first: another picture
  };
  DecodesLanded decodeQueued(const RetainedScene& scene, bool sceneGrew);
  // each queued decode pointed again at a record in use before any is read, or dropped (rebindQueuedDecodes)
  void          rebindQueuedDecodes(const RetainedScene* scene);
  // the slots of the textures whose image changed, each moved to a fresh one (a slot in use is never written again)
  void     moveSlots(const std::set<ImageKey>& written);
  void     fitQueuedToMemory(const RetainedScene& scene, uint64_t slack);
  // A resident image as fitting sees it: what it is, and how many levels it leaves out
  struct ResidentImage
  {
    ImageKey                  image;
    const TextureRecord*      record = nullptr;
    std::optional<TextureKey> key;
    uint32_t                  skip = 0;
  };
  void residentFits(const RetainedScene& scene, bool onlyLowered, std::vector<ResidentImage>& residents, std::vector<ImageFit>& fits,
                    const std::set<ImageKey>* favoured = nullptr, const std::set<ImageKey>* pinned = nullptr) const;
  // of the images, those whose materials are all marked Keep full
  std::set<ImageKey> pinnedImages(const RetainedScene& scene) const;
  // the meshes nothing shows, what each holds
  std::vector<std::pair<MeshId, uint64_t>> hiddenMeshes(const MemoryLedger* ledger = nullptr) const;
  // A settled mesh made ready again; nothing is written, so nothing moves
  void wake(const RetainedScene& scene, MeshId id);
  // what changed since the last sync, on what is settled, or what became live
  void wakeWhatChanged(RetainedScene& scene, const std::set<MeshId>& edited);
  // the images of the materials that say they are favoured, and of what shares their files
  std::set<ImageKey> favouredImages(const RetainedScene& scene) const;
  void     trimGrace(uint64_t budget);
  void     syncMaterials(RetainedScene& scene, const std::set<MaterialId>& edited, SyncResult& result);
  void     writeMaterials(const RetainedScene& scene);
  void     convertMaterial(const RetainedScene& scene, uint32_t slot);
  bool     placeSpan(uint32_t count, uint32_t& start);
  void     repackSpans();
  void     freeSpan(uint32_t start, uint32_t count);
  void     buildDrawLists() const;
  void     staleDrawLists();
  void     syncLights(RetainedScene& scene);
  void     syncIesProfiles(const RetainedScene& scene);
  // the water table (scene_water.hpp) from every material slot's water
  void     syncWater(const RetainedScene& scene);
  void     syncEmissive(const RetainedScene& scene);
  bool     emits(const Instance& inst) const;
  bool     slotEmits(uint32_t materialSlot) const;  // whatever the instance's shown state
  void     retireMesh(MeshId id);
  void     retireBuffer(BufferHandle buffer);
  // `why`: what let go of it, for the log should the last TLAS built still point at it once it is destroyed
  void     retireAccel(AccelHandle accel, const char* why = "");
  void     retireImage(ImageHandle image, uint64_t bytes);
  // prim slot p's BLAS built: for compaction when it is static and blasCompactStatic is on; refittable
  // when it is deformed, and compacted too when blasCompactDeforming is on
  void build(uint32_t p);
  // prim slot p's BLAS refitted to its input, or built again once it has been refitted enough (or when
  // it wasn't built to be refitted), refittable
  void refit(uint32_t p);
  // the compacted copies of the BLASes built for compaction whose sizes are known; whether any came
  bool takeCompacted();
  // the record's streams; `vertices`: only what setMeshVertices writes (positions, normals, and the
  // tangents when it set them)
  void uploadStreams(const MeshRecord& record, MeshGpu& gpu, bool vertices = false);
  // a refined record's tables and working streams (MeshGpu::Refine), when its cage and drawn
  // vertices are the sizes its tables name
  void makeRefine(const MeshRecord& record, MeshGpu& gpu);
  // A refined mesh's HD tables up to `record`'s: the topology made again when another came, the
  // offsets each time; dropped when the record has none
  void uploadHd(const MeshRecord& record, MeshGpu::Refine& r);
  // retires a refined mesh's tables and working streams
  void retireRefine(MeshGpu& gpu);
  // the refined meshes' positions and normals made from their uploaded cages: each level's stencils,
  // the welded normals, then each refined vertex copied to its drawn splits, then the tangents of
  // those with tangent tables; ends compute-to-build
  void refineOnGpu(std::span<MeshGpu* const> meshes);
  // One refine chain: a cage through its mesh's tables into drawn positions, normals and tangents. With
  // `posedBy`, that drawer's skin poses the mesh's cage first (its ribbons' offsets turning with it)
  struct RefineRun
  {
    const MeshGpu*   mesh    = nullptr;
    const DrawerGpu* posedBy = nullptr;
    BufferHandle     positions, normals, tangents;
    // dynamic hair: its skin poses the cage into the hair's own targets, and the refinement reads the
    // hair's cage drawn (none: as it is)
    const HairGpu* hair = nullptr;
  };
  // Dynamic hair: each drawer's made, uploaded and asked of this frame (before the deform passes' barrier);
  // a hair let go of or gone retired
  void syncHairs(RetainedScene& scene, SyncResult& result);
  void retireHair(HairGpu& hair);
  // a chain at a time over one scratch buffer, a barrier between stages; what wrote what they read and what
  // reads the outputs are the caller's barriers
  void refineChains(std::span<const RefineRun> runs);
  // that scratch, at least `bytes` (one made larger retires the last, which frames in flight may still read)
  void ensureChainScratch(uint64_t bytes);
  // the axes a posed ribbon's offsets turn by, for up to `count` cage vertices: a skin pass's normals and
  // tangents of the rest's Y and X, ahead of the barrier that fences them
  void ensureUnitAxes(uint64_t count);

  void ensureCapacity(SyncResult& result);
  void writeRenderNodes(std::span<const uint32_t> slots);  // ascending
  void writeRenderPrims(const std::set<uint32_t>& slots);
  // m_tlasPlaced: the slots whose world may have changed (moved, rebound, new) since the last build;
  // every other row keeps its transform from that build, and only the rows that differ are written
  void buildTlas();
  void writeSceneDesc();

  GpuBackend&      m_gpu;
  ResidencyOptions m_options;
  std::set<MeshId> m_parked, m_failedMeshes, m_noticedParked, m_arriving;
  std::set<MeshId> m_parkedDrawn;  // m_parked as the instances were last brought to it (syncStructure)
  // a static mesh's previous positions, by the frame its last write was copied into them: let go of,
  // and its prims' motion rows pointed at nothing again, once it has been quiet a while (as a drawer's)
  std::map<MeshId, uint64_t> m_meshPrevSince;
  // What begins to be drawn or stops, past a sync's worth: `entities` (in document order) without those whose turn hasn't
  // come and with those whose turn it is now; and of the meshes they draw that are not resident yet, those past it
  void                  takeTurns(RetainedScene& scene, std::vector<EntityId>& entities);
  std::deque<EntityId>  m_waiting, m_leaving;
  // setItemDetail's, what has been asked and not reached the host, and what those asked will free
  ItemDetail            m_detail;
  std::vector<uint64_t> m_detailAsks;
  uint64_t              m_detailComing = 0;
  struct DetailStep
  {
    const ItemDetail::Down* down  = nullptr;
    uint64_t                bytes = 0;
  };
  // In the order they go; how many at the start no ray reaches, and at the end are Keep full
  std::vector<DetailStep> detailSteps(size_t& first, size_t& last, const MemoryLedger* ledger = nullptr) const;
  // The share of the scene's first hits on these; none when one of them hasn't been counted
  std::optional<double> hitShare(const std::vector<MaterialId>& materials) const;
  bool                  giveWayForHits(const RetainedScene& scene, uint64_t shortBy);
  struct MaterialHits
  {
    OwnerTag                       owner;
    std::array<uint64_t, kHitBins> bins{};
  };
  std::map<MaterialId, MaterialHits> m_hits;
  uint64_t                           m_hitsTotal = 0;
  bool                               m_hitsToFollow = false;  // a count that followHits has not seen through
  // Whether something would settle had it been quiet for longer (what just came, a pause in a drag)
  bool settlingSoon() const;
  // Since when what would show has waited for that; a clip, which never goes quiet, holds it up only once
  std::optional<uint64_t> m_heldForSettleSince;
  bool             m_parkedChanged = false;  // since the last sync
  // the bytes retired and not freed yet; shared with the closures, which may outlive a clear()
  std::shared_ptr<uint64_t> m_retiring = std::make_shared<uint64_t>(0);
  // What the TLAS points at, so that a BLAS goes only once no frame can trace a TLAS that points at it: one
  // retired while the TLAS last built still does, or built without it only after the retire, is held instead,
  // and retired again after the next TLAS build. Shared with the retire closures likewise.
  struct TlasRefs
  {
    struct Held
    {
      AccelHandle accel;
      uint64_t    bytes = 0;
      const char* why   = "";
    };
    std::vector<uint64_t>                  rows;       // the BLAS each row of the last TLAS built points at (0: none)
    std::unordered_map<uint64_t, uint32_t> pointed;    // how many of them point at each
    uint64_t                               frame = 0;  // that build's
    std::unordered_map<uint64_t, uint64_t> dropped;    // the frame of the first build without each, until it goes
    std::vector<Held>                      held;
    std::unordered_map<uint64_t, uint32_t> holds;      // how often each was held, to say so once
    // Row `row` of the TLAS being built, in frame `built`, points at `blas` (0: at none)
    void point(size_t row, uint64_t blas, uint64_t built)
    {
      if(row >= rows.size())
        rows.resize(row + 1, 0);
      const uint64_t was = rows[row];
      if(was == blas)
        return;
      if(was)
        if(const auto it = pointed.find(was); it != pointed.end() && --it->second == 0)
        {
          pointed.erase(it);
          dropped[was] = built;
        }
      if(blas)
        pointed[blas]++;
      rows[row] = blas;
    }
    // a row of the last TLAS built that points at `blas`, if any (looked for only to say which)
    const uint32_t* rowOf(uint64_t blas)
    {
      if(!pointed.count(blas))
        return nullptr;
      for(size_t r = 0; r < rows.size(); r++)
        if(rows[r] == blas)
        {
          found = uint32_t(r);
          return &found;
        }
      return nullptr;
    }
    uint32_t found = 0;
  };
  std::shared_ptr<TlasRefs> m_tlasRefs = std::make_shared<TlasRefs>();
  // the held BLASes retired again, the TLAS built since
  void retireHeld();

  // shared with the retire closures that give slots back, which may outlive a clear()
  std::shared_ptr<nvutils::IDPool> m_instancePool, m_primPool, m_materialPool;

  std::map<MeshId, MeshGpu>            m_meshes;
  std::map<DrawerKey, DrawerGpu>       m_drawers;
  bool                                 m_packsDirty = false;  // drawers came or went: the packs are laid out again
  BufferHandle                         m_jointPack, m_normalPack, m_weightPack, m_dualQuatPack;
  DeformCounts                         m_deformCounts;
  // positions written by the last sync, copied to their previous positions at the top of the next
  std::set<DrawerKey>                  m_drawersWritten;
  std::set<DrawerKey>                  m_drawersWrittenLast;  // this sync: what the last wrote
  std::map<DrawerKey, uint64_t>        m_prevResting;         // previous positions nothing reads now, by the frame they stopped
  BufferHandle                         m_chainScratch;        // what refineChains works in
  uint64_t                             m_chainScratchUsed = 0;
  BufferHandle                         m_unitAxes;            // ensureUnitAxes: Y's, then X's
  uint64_t                             m_unitAxesCount = 0;
  std::set<MeshId>                     m_meshesWritten;
  std::set<MeshId>                     m_reshapeLater;  // come far, waiting out reshapeGapFrames (rebuildReshaped)
  std::map<DrawerKey, HairGpu>         m_hairs;         // dynamic hair, by the drawer it steps
  // FV_HAIR_PROBE=<cage vertices>: the drawn cage's last vertex (a strand's tip) of a posed chain that large or
  // larger read back every frame it is made, and how it moved from frame to frame logged once in a while
  // (smoothness: frames it didn't move, its moves' spread, the jumps). 0: off
  uint64_t                                          m_hairProbeCage = 0;
  std::shared_ptr<std::vector<std::pair<uint64_t, glm::vec3>>> m_hairProbe;
  void                                              reportHairProbe();
  BufferHandle                         m_prevPositionTable, m_prevWorldTable;
  std::vector<glm::mat4>               m_prevWorlds;          // by instance slot: what the table row holds
  std::set<uint32_t>                   m_dirtyPrevPrims;      // prim slots whose table row changes
  // Instance slots whose row changes, and whose world the last sync moved: as many as a forest's swaying
  // copies a frame (40,000), so lists, sorted where they are read, not sets (three set inserts each
  // were milliseconds)
  std::vector<uint32_t>                m_dirtyPrevNodes;
  std::vector<uint32_t>                m_movedLast;
  std::vector<std::optional<Prim>>     m_prims;      // by prim slot, up to the high-water mark
  std::map<const OpacityMicromap*, MicromapGpu> m_micromaps;
  std::optional<nvvkgltf::SceneFeatureSet>      m_shaderFeatures;
  std::set<MaterialId>                          m_heldMaterials;
  bool m_retryHeld = false;  // the shader features changed since the held edits were last tried
  uint32_t                                      m_micromapPrims = 0;  // prims that link one
  std::vector<std::optional<Instance>> m_instances;  // by instance slot, up to the high-water mark
  std::map<MaterialId, MaterialSlot>   m_materials;

  std::map<ImageKey, ImageGpu>                               m_images;
  std::map<std::tuple<TextureId, bool, SamplerKey>, SlotUse> m_textureSlots;
  std::map<SamplerKey, SlotUse>                        m_samplerSlots;
  std::shared_ptr<nvutils::IDPool>                     m_texturePool, m_samplerPool;
  std::map<TextureKey, DecodedImage>                   m_decoded;  // across clear()
  // the images a sync's acquisitions need, decoded in one batch before the materials are converted
  struct QueuedDecode
  {
    ImageKey                  image;
    // its bytes and pixels are spans over the store's record, which may go while it waits: pointed again
    // at a record in use at each decodeQueued (rebindQueuedDecodes), and copied once begun (HeldImageSource)
    ImageSource               source;
    std::optional<TextureKey> key;
    bool                      lowered  = false;  // below what Max texture size allows, to fit GPU memory
    bool                      replaces = false;  // a resident image taken down: it stays if this fails
    uint32_t                  dropLevels = 0;    // that many of its top levels go: copied from what it is, where it can be
    bool                      moveOnly   = false;  // the same image, to be somewhere better: if not copied, left as it is
    // once begun: what its decode stages, and what its stored levels take of GPU memory (0: none stored,
    // so not known until decoded)
    uint64_t staged = 0, chainBytes = 0;
    // its source's stored levels, read once: every sync looks at all that wait, and a file is opened to say
    std::optional<std::optional<ImageChain>> chain;
  };
  const std::optional<ImageChain>& chainOf(QueuedDecode& q);
  // whether a decode is of this image: of its key, or of it when it has none
  static bool sameImage(const QueuedDecode& q, const ImageKey& image, const std::optional<TextureKey>& key)
  {
    return key ? q.key == key : !q.key && q.image == image;
  }
  bool                                                 decodingNow(const ImageKey& image, const std::optional<TextureKey>& key) const;
  // a decode of the same image begun earlier: what it gives would only be replaced
  void                                                 cancelDecodesOf(const QueuedDecode& q);
  std::vector<QueuedDecode>                            m_decodeQueue;
  // begun on the backend's workers (startDecode), by ticket: one an image at most, made at a later sync
  std::map<uint64_t, QueuedDecode>                     m_decoding;
  uint64_t                                             m_decodingBytes = 0;  // what they stage
  std::optional<uint64_t>                              m_fitSlack;  // lowerImages' for the next sync
  bool                                                 m_compactedOnly = false;  // this sync's BLASes were only compacted
  std::set<MeshId>                                     m_letGoHidden;  // of m_parked: while hidden, for the Fit
  std::set<MeshId>                                     m_bringBack;    // the next sync makes these again
  std::set<uint32_t>                                   m_settleBuilds;  // prims of settled meshes, to build again compacted
  std::set<MeshId>                                     m_live, m_wakeAsked;  // setLive
  bool                                                 m_woke = false;  // this sync uploaded what a settled mesh let go of
  // woken this sync, for a change its deforms run later in it: none of these settles again before they do
  std::set<MeshId>                                     m_wokeThisSync;
  uint64_t                                             m_graceBytes   = 0;
  uint64_t                                             m_releaseClock = 0;
  ImageCounts                                          m_imageCounts;
  std::vector<std::optional<MaterialState>>            m_materialStates;  // by material slot
  uint32_t                                             m_materialHighWater = 0;
  BufferHandle                                         m_materialTable, m_textureInfoTable;
  std::set<uint32_t>                                   m_dirtyMaterials;         // material slots to convert
  std::set<uint32_t>                                   m_slotsFollowed;          // material slots whose textures moved slot: the same picture
  std::set<uint32_t>                                   m_relitSlots;             // material slots whose emitter weight changed in writeMaterials
  // A textured emitter's texels averaged over each triangle of its drawn run, by what that depends on:
  // its mesh and run, and the texture as its material reads it. Kept across table builds, let go of
  // with the scene; an empty one: none to be had (a backend with no such pass, no UVs).
  struct TexelKey
  {
    MeshId               mesh;
    uint32_t             submesh = 0;
    TextureId            texture;
    bool                 srgb     = false;
    int                  texCoord = 0;
    std::array<float, 6> transform{};  // KHR_texture_transform's rows
    auto                 operator<=>(const TexelKey&) const = default;
  };
  // An instance's key, when its material emits through a texture whose image is in (not the default
  // image a texture is drawn with until it lands); `info`: its texture info, to ask with
  std::optional<TexelKey>                                        texelKey(const Instance& inst, shaderio::GltfTextureInfo* info) const;
  bool                                                           takeTexelAverages();  // into m_texelMeans: whether any came
  std::map<TexelKey, std::vector<glm::vec3>>                     m_texelMeans;
  std::map<uint64_t, std::vector<std::pair<TexelKey, uint32_t>>> m_texelAsks;  // per ticket: each key and its triangles, in order
  std::set<TexelKey>                                             m_texelAsked;  // in flight
  std::shared_ptr<nvutils::IDPool>                     m_textureInfoPool;        // spans; entry 0 held
  std::vector<shaderio::GltfTextureInfo>               m_textureInfos;           // the table's contents
  bool                                                 m_spansRepacked = false;  // this write
  std::vector<std::string>                             m_notices;
  std::vector<std::string>                             m_userNotices;
  bool                                                 m_noticedLowered = false, m_noticedRefused = false;  // since the last clear()
  // an instance drawn with an emitting material made, let go of, given another material, shown or
  // hidden since the emissive table was last built: what other instances do leaves it as it is
  bool                                                 m_emittersChanged = false;
  // The boxes of each emitter by its slot (nvvkgltf::glowBoxes), found again only where it is another one or has moved: most of what
  // the table costs, for one lamp that moves among a level's
  struct EmitterBoxes
  {
    MeshId                           mesh;
    uint32_t                         submesh = 0;
    glm::mat4                        world{1.f};
    glm::vec3                        radiance{0.f};
    bool                             doubleSided = false;
    std::vector<float>               luminance;
    std::vector<shaderio::GlowLight> boxes;
  };
  std::unordered_map<uint32_t, EmitterBoxes>           m_emitterBoxes;
  bool                                                 m_bitsChanged = false;  // a material's TLAS bits or raster lists
  bool                                                 m_tablesMoved = false;  // the material tables were made again
  std::vector<shaderio::GltfShadeMaterial>             m_shadeMaterials;       // the material table's rows

  BufferHandle                         m_lightTable, m_emissiveTable, m_emissiveGroupTable, m_emissiveLeafTable, m_glowTable, m_iesTable;
  uint32_t                             m_emissiveGroupCount = 0;  // the light tree's cut
  uint32_t                             m_emissiveNodeCount  = 0;  // its nodes, the cut included
  uint32_t                             m_emissiveLeafCount  = 0;  // render nodes the leaf lookup covers
  uint32_t                             m_glowCount          = 0;  // boxes in m_glowTable
  uint32_t                             m_loggedLightCount   = 0;  // the light count the last [Lights] line said
  uint32_t                             m_lightCount          = 0;
  uint32_t                             m_iesProfileCount     = 0;
  // the water table (GltfScene::waterGrids...), its grid count, and the slots it has water in; dirty when
  // a material with water comes or goes
  BufferHandle                         m_waterGrids, m_waterCells, m_waterRefs, m_waterItems;
  uint32_t                             m_waterGridCount = 0;
  std::set<uint32_t>                   m_waterSlots;
  bool                                 m_waterDirty = false;
  uint32_t                             m_emissiveCount       = 0;
  float                                m_emissiveTotalWeight = 0.f;
  uint32_t                             m_lightGroupMask      = 0;
  float                                m_emissiveMeanLum     = 0.f;
  // The raster lists, made when read (buildDrawLists): stale from the sync that changed what they hold
  mutable std::array<std::vector<uint32_t>, 4> m_drawLists;
  mutable bool                                 m_drawListsStale    = false;
  mutable bool                                 m_hasTransmission   = false;
  uint64_t                                     m_drawListsRevision = 0;
  bool                                 m_descDirty           = false;  // a table moved or a count changed
  bool                                 m_emissiveStale       = false;  // see emissiveSettling()
  uint64_t                             m_emitterWriteFrame   = 0;      // the last frame that wrote one

  uint32_t     m_instanceCapacity = 0;
  uint32_t     m_primCapacity     = 0;
  BufferHandle m_renderNodes, m_renderPrims, m_sceneDesc;
  AccelHandle  m_tlas;
  uint32_t     m_tlasCapacity = 0;
  // The rows of m_tlasRowsOf's last build (buildTlas): what the device holds, so only what differs is written
  std::vector<TlasRow> m_tlasRows;
  AccelHandle          m_tlasRowsOf;
  // By prim slot, how many of those rows trace it (a row with its BLAS): kept as the rows are (traceCounts)
  std::vector<uint32_t> m_primRows;
  // slots placed since the last TLAS build (a sync that stops before its build keeps them for the next)
  std::vector<uint32_t> m_tlasPlaced;
  // Slots whose row may be another without their having moved: shown or hidden, seen by the camera
  // or not, linked to other lights. And the prims whose BLAS is another since that build (built again,
  // compacted, let go of): their instances' rows are found through m_primRuns.
  std::vector<uint32_t> m_tlasTouched;
  std::vector<uint32_t> m_primsReblased;
  bool                  m_tlasAllRows = false;  // a material's bits changed: every row is looked at
  std::optional<bool>   m_standInsAsked;        // setStandIns

  std::vector<uint32_t> m_dirtyNodes;     // render-node rows to write: rebound or now holes (some perhaps twice)
  bool               m_allNodes = false;  // every row, into a new table
  bool               m_allPrims = false;
  std::set<uint32_t> m_compacting;  // prim slots whose BLASes wait for their compacted copies
  std::vector<MeshId> m_refineAcquired;            // refined meshes made resident: refined from their cages next
  bool               m_micromapsLeftOut = false;  // the device builds none: said once
};

}  // namespace rs
