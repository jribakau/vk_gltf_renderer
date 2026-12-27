#pragma once

// Dynamic strand hair on the GPU, as the retained scene holds it (RetainedScene::setHairSim): what a
// hair's compute passes (shaders/hair_sim.h.slang) need beyond its mesh, per drawn entity and mesh. The
// tables are made once a hair (fv::physics::hair::Dynamic's strands, leads and points), the colliders'
// distance grid when the bones they're skinned by move, and a step every frame while the hair moves: the
// residency uploads the first two when they change and steps the hair in the frame's deform chain,
// between the cage's skin and its refinement (docs/developer.md, Dynamic strand hair).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "shaders/hair_sim.h.slang"

namespace rs {

struct HairTables
{
  std::vector<shaderio::HairStrand> strands;
  std::vector<shaderio::HairPoint>  points;
  // per cage vertex: its strand (HAIR_NONE: none) and its place among that strand's points, and its
  // place along it
  std::vector<glm::uvec2> cageMap;
  std::vector<float>      cageAlong;
  // per cage vertex: the simulated point that begins its span on each lead and its own strand, and how
  // far along each lead's span (hair::GpuTables::cageLead, cageShare)
  std::vector<glm::uvec4> cageLead;
  std::vector<glm::vec4>  cageShare;
  // the grid that tells how crowded the strands are, in the mesh's space (hairCrowdOf): its first node and spacing, and
  // its nodes along each axis. None: they don't press each other apart
  glm::vec4  crowdOrigin{0.f, 0.f, 0.f, 1.f};
  glm::uvec3 crowdSize{0u};
};

// A distance to the colliders on a grid, in the mesh's space (physics::DistanceField's), x fastest
struct HairField
{
  std::vector<float> distance;
  glm::vec3          origin{0.f};
  float              cell = 1.f;
  glm::uvec3         size{0u};
};

// What a frame asks: the seconds it has gone on, the figure's move in the world as a carry of the state
// (the mesh's space then to now), gravity (cm/s^2, the mesh's space), the spring's stiffness, the
// damping and the cling (hair::DynamicOptions), and whether it moves at all (resting: nothing is stepped, the hair
// drawn as it stands). `serial` counts the steps asked: the residency steps each once.
struct HairStep
{
  double    seconds = 0;
  glm::mat4 carry{1.f};
  glm::vec3 gravity{0.f, -980.f, 0.f};
  float     stiffness = 1.f, damping = 0.03f, cling = 0.5f;
  bool      awake     = true;
  uint64_t  serial    = 0;
  // the mesh's space now to the grid's: the colliders as baked, carried by the bone the hair follows
  // (HairFrame::fieldFrom0..2)
  glm::mat4 fieldFrom{1.f};
  // The other motion, free from the roots on (hairStepWhole), in place of the stiffness and the cling: how
  // much of its pull to the pose, of its bend and of the firmness of its roots; how fast the air goes, cm/s
  // in the mesh's space, its drag on a strand across it (1/cm), how much it comes and goes and where the
  // three waves of that are, radians
  bool      whole = false;
  float     hold = 1.f, bend = 1.f, root = 1.f;
  glm::vec3 air{0.f};
  float     drag = 0.004f, gusts = 0.f;
  glm::vec3 waves{0.f};
  // ... and how much its strands press each other apart where they are closer together than on the pose (0: not at all)
  float crowd = 0.f;
  // ... and the weight that the pose hangs under already, cm/s^2 down its y: `gravity` is what there is besides
  float weight = 0.f;
};

// A frame's small steps of dynamic hair: as long as this, s, at most this many (a slower frame steps less far)
inline constexpr double   kHairSmallStep = 1.0 / 120.0;
inline constexpr uint32_t kHairMostSteps = 8;

// The part of a rigid move that is the whole of it, done `times` times over
inline glm::mat4 hairMoveEach(const glm::mat4& whole, uint32_t times)
{
  if(times < 2)
    return whole;
  glm::quat turn = glm::normalize(glm::quat_cast(glm::mat3(whole)));
  if(turn.w < 0.f)
    turn = -turn;
  const glm::mat3 each = glm::mat3_cast(glm::slerp(glm::quat(1.f, 0.f, 0.f, 0.f), turn, 1.f / float(times)));
  glm::mat3       sum(0.f), so(1.f);
  for(uint32_t i = 0; i < times; i++)
  {
    sum += so;
    so = each * so;
  }
  glm::mat4 out(each);
  out[3] = glm::vec4(glm::inverse(sum) * glm::vec3(whole[3]), 1.f);
  return out;
}

// What the passes read of a frame that asks `step` in `steps` small steps and is `share` of one past the last.
// `asked`: it is the frame's first run, so that the move it asks is still to be carried
inline shaderio::HairFrame hairFrame(const HairStep& step, uint32_t steps, float share, bool start, bool asked, const HairField* field, const HairTables& tables)
{
  shaderio::HairFrame f{};
  const float         h    = float(kHairSmallStep);
  const auto          rows = [](const glm::mat4& m, glm::vec4& a, glm::vec4& b, glm::vec4& c) {
    a = {m[0][0], m[1][0], m[2][0], m[3][0]};
    b = {m[0][1], m[1][1], m[2][1], m[3][1]};
    c = {m[0][2], m[1][2], m[2][2], m[3][2]};
  };
  rows(!asked ? glm::mat4(1.f) : step.whole ? hairMoveEach(step.carry, steps) : step.carry, f.carry0, f.carry1, f.carry2);
  f.gravity     = {step.gravity * (h * h), h};
  f.motion      = {std::pow(1.f - std::clamp(step.damping, 0.f, 1.f), h * 60.f), shaderio::kHairMostSpeed * h, std::max(step.stiffness, 0.f), float(steps)};
  f.frame       = {share, start ? 1.f : 0.f, std::clamp(step.cling, 0.f, 1.f), step.weight * h * h};
  f.fieldOrigin = field ? glm::vec4(field->origin, field->cell) : glm::vec4(0, 0, 0, 1);
  f.fieldSize   = field ? glm::uvec4(field->size, 1u) : glm::uvec4(0u);
  rows(step.fieldFrom, f.fieldFrom0, f.fieldFrom1, f.fieldFrom2);
  f.whole = {step.whole ? 1.f : 0.f, std::max(step.hold, 0.f), std::max(step.bend, 0.f), std::max(step.drag, 0.f)};
  f.air   = {step.air, std::clamp(step.gusts, 0.f, 1.f)};
  f.waves = {step.waves, std::max(step.root, 0.f)};
  // (a frame with no small step has nothing to press)
  const bool crowd = step.whole && step.crowd > 0.f && steps > 0u && tables.crowdSize.x > 0u;
  f.crowdOrigin    = tables.crowdOrigin;
  f.crowdSize      = {tables.crowdSize, crowd ? 1u : 0u};
  f.crowd          = {std::max(step.crowd, 0.f), 0.f, 0.f, 0.f};
  return f;
}

// Makes a hair's grid for how crowded its strands are, and what each point has to know for that, on a pose `cage` that
// it keeps: in its mesh's space it moves by its swing alone. `margin`: how far off the pose it still counts, cm
inline void hairCrowdOf(HairTables& tables, const std::vector<glm::vec3>& cage, float cell = 2.5f, float margin = 15.f)
{
  if(tables.points.empty())
    return;
  glm::vec3              least(1e9f), most(-1e9f);
  std::vector<glm::vec4> at;
  for(const shaderio::HairPoint& p : tables.points)
  {
    at.emplace_back(cage[p.info.x], 0.f);
    least = glm::min(least, glm::vec3(at.back()));
    most  = glm::max(most, glm::vec3(at.back()));
  }
  tables.crowdOrigin = {least - margin, cell};
  tables.crowdSize   = glm::uvec3(glm::ceil((most - least + 2.f * margin) / cell)) + 1u;

  std::vector<uint32_t> crowded(size_t(tables.crowdSize.x) * tables.crowdSize.y * tables.crowdSize.z, 0u);
  shaderio::HairBuffers b{};
  b.strands          = tables.strands.data();
  b.points           = tables.points.data();
  b.x                = at.data();
  b.crowded          = crowded.data();
  b.step.crowdOrigin = tables.crowdOrigin;
  b.step.crowdSize   = {tables.crowdSize, 1u};
  for(uint32_t i = 0; i < uint32_t(at.size()); i++)
    shaderio::hairCrowdAdd(&b, i);
  double sum = 0.0;
  for(size_t i = 0; i < at.size(); i++)
  {
    shaderio::float3 more{};
    sum += tables.points[i].rest.z = shaderio::hairCrowdAt(&b, b.step, glm::vec3(at[i]), more);
  }
  // one that hangs by itself has room for some more than its own before it is pressed
  const float few = 0.5f * float(sum / double(at.size()));
  for(shaderio::HairPoint& p : tables.points)
    p.rest.z = std::max(p.rest.z, few);
}

struct HairSim
{
  std::shared_ptr<const HairTables> tables;
  std::shared_ptr<const HairField>  field;  // none: nothing to meet
  HairStep                          step;
};

}  // namespace rs
