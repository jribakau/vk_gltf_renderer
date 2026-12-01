#pragma once

// Dynamic strand hair on the GPU, as the retained scene holds it (RetainedScene::setHairSim): what a
// hair's compute passes (shaders/hair_sim.h.slang) need beyond its mesh, per drawn entity and mesh. The
// tables are made once a hair (fv::physics::hair::Dynamic's strands, leads and points), the colliders'
// distance grid when the bones they're skinned by move, and a step every frame while the hair moves: the
// residency uploads the first two when they change and steps the hair in the frame's deform chain,
// between the cage's skin and its refinement (docs/developer.md, Dynamic strand hair).

#include <cstdint>
#include <memory>
#include <vector>

#include <glm/glm.hpp>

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
};

struct HairSim
{
  std::shared_ptr<const HairTables> tables;
  std::shared_ptr<const HairField>  field;  // none: nothing to meet
  HairStep                          step;
};

}  // namespace rs
