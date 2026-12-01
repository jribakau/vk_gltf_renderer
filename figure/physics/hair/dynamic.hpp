#pragma once

// Dynamic strand hair (experimental, Cloth::setHairDynamic): the settle's strands (strands.hpp) stepped
// without end, as a game steps its hair, so a figure moved, posed or played shows its hair lagging,
// swinging and coming back to its shape. Each strand's simulated points (every few centimetres, as the
// settle's) keep their positions and speeds from frame to frame; what changes between frames is where
// each point is drawn toward, its target: the hair's shape at the pose now (its style, or the drape a
// settle left), skinned. A step, per small step `h`:
//
// - The root is on its target (the scalp), every small step: targets are eased across a frame's small
//   steps from where the last frame left them, so a fast move doesn't jerk the strands.
// - Each point goes on as it was going, its speed lightly damped and clamped (kMostSpeed), and gravity.
// - An implicit spring toward its target: x += (target - x) * k / (k + c), k = stiffness * h^2, its
//   compliance c (s^2) geometric from kComplianceRoot at the root to kComplianceTip at the tip, so the
//   hair near the scalp holds the pose and the tips trail (dynamicPull).
// - Root to tip, follow-the-leader (particles::projectLeader): each span back to its length, leaning
//   toward its own direction on the targets by the file's shape stiffness, out of the colliders'
//   distance field; Mueller et al.'s velocity correction keeps the speed the next point's correction
//   would add out of the point. The lean is also applied to the point's previous position and kept out
//   of that correction, and so is a contact's push away from the surface, so neither adds speed: at
//   light damping either kept a strand swinging or bouncing for good. (The settle leans toward the
//   authored bend turned as the span above turned; with the spring that pumped a curl.)
//
// The state is carried across what changes the targets (a pose, a dial, the settle landing again): only
// a change of strands starts it again from its targets. Moving the figure in the world carries the
// points (carry) so they stay where they were while the targets move away, which is the strands' inertia.
//
// Not DAZ's solver, and nothing a game ships: the technique is the one the settle already uses, with the
// spring and the light damping of a real-time hair system. Units: centimetres and seconds.

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include <figure/math/xform.hpp>
#include <figure/physics/hair/strands.hpp>
#include <figure/physics/p3.hpp>

namespace fv::physics {
class DistanceField;
}

namespace fv::physics::hair {

// The spring's compliance at the root and at the tip, s^2: at the root a small step of 1/120 s takes a
// point 98% of the way to its target, as rigid as the scalp; at the tip it takes it about a 400th, a
// spring a second's swing long, so a 30 cm strand's tip trails a head moved 10 cm in a tenth of a second
// by several centimetres, swings past and settles back within a couple of seconds (test_hair_dynamic).
constexpr float kComplianceRoot = 1.0e-6f;
constexpr float kComplianceTip  = 3.0e-2f;
// The fastest a point goes on its own, cm/s: a jerk of the head (a drag's steps come in jumps) flings
// nothing faster, which would throw it past its length and snap it back, a flicker
constexpr float kMostSpeed = 800.f;
// A root whose target moved this far in one frame, cm, has jumped (the figure put somewhere else, a new
// pose typed in): its strand is put on its targets, still, rather than flung there
constexpr float kJump = 40.f;
// A strand whose points all moved less than this over a step, cm, counts as still (moving())
constexpr float kStillMove = 0.02f;
// The most strands simulated: on hair with more, as many spread over the scalp, every other strand
// following the simulated one whose root is nearest its own (a game simulates one to two thousand guides
// and grows the rest from them; DAZ's strand hair has tens of thousands of guides)
constexpr size_t kMostSimulated = 4096;
// ... and the fewest and most a user may ask for (Cloth::setHairStrands)
constexpr size_t kFewestSimulated = 512, kMostSimulatedAsked = 8192;
// A strand that follows moves as its kLeads nearest simulated strands do, each by the inverse square of
// how far its root is from theirs, nearer than kLeadNear (cm) counting as that near: one lead each left
// neighbours following different leads parting and crossing as they swung, which read as fuzz
constexpr size_t kLeads    = 3;
constexpr float  kLeadNear = 0.3f;

// What the GPU's step (shaders/hair_sim.h.slang) takes of a Dynamic, made once a hair: per strand its
// simulated points, leads and settings, per simulated point its cage vertex, place and span, per cage
// vertex its strand and place on it (kNone: on no strand)
struct GpuTables
{
  static constexpr uint32_t kNone = 0xFFFFFFFFu;
  struct Strand
  {
    uint32_t first = 0, count = 0, collide = 0;
    int32_t  leads[3]   = {-1, -1, -1};
    float    weights[3] = {0, 0, 0};
    float    strength = 0, offset = 0, lift = 0, friction = 0, shapeRoot = 0, shapeTip = 0;
  };
  struct Point
  {
    uint32_t vertex = 0, at = 0, strand = 0;
    float    along = 0, length = 0;
  };
  std::vector<Strand>   strands;
  std::vector<Point>    points;
  std::vector<uint32_t> cageStrand, cageAt;
  std::vector<float>    cageAlong;
  // per cage vertex: the simulated point that begins its span on each lead (kNone: none) and on its own
  // strand when simulated, and how far along each lead's span it is
  std::vector<std::array<uint32_t, 4>> cageLead;
  std::vector<std::array<float, 4>>    cageShare;
};

// The colliders' distance grid for the GPU (physics::DistanceField's numbers), in the space it steps in
struct GpuField
{
  std::vector<float>   distance;
  std::array<float, 3> origin{0, 0, 0};
  float                cell = 1;
  std::array<int, 3>   size{0, 0, 0};
};

struct DynamicOptions
{
  // The pull toward the target, as a share of the tuned spring: 1 as tuned, 0 none (the strands hang)
  float stiffness = 1;
  // The share of a point's speed lost every 1/60 s
  float damping = 0.03f;
  // How much it clings to what it falls on (clingMove), 0 to 1
  float cling = 0.5f;
  // The longest small step, s, and the most a frame takes (a slow frame steps less far than it took)
  float substep      = 1.f / 120.f;
  int   mostSubsteps = 4;
};

// The share of the way to its target one small step `h` s long takes a point `t` along its strand (0 at
// the root, 1 at the tip), the spring scaled by `stiffness`: k / (k + c), k = stiffness * h^2.
float dynamicPull(float t, float stiffness, float h);
// The share a span leans toward its direction on the targets a small step: the file's shape stiffness
// `shape` (kShapeScale applied), the first span's kRootShape times over and as filed, so the hair leaves
// the scalp the way it grows; the rest's scaled by `stiffness` too. Unscaled, it held every span to the
// haircut's bends whatever the stiffness, so turned down the hair still stood in its style.
float shapePull(bool first, float shape, float stiffness);

// Body cling: a point up to kClingReach cm past its gap off a collider is drawn toward it, a share of the
// way a small step (kClingRate at a cling of 1, less the further it is), as hair lies on what it falls
// on. A strand alone, inextensible, spans straight from the head to a shoulder's ridge or hangs plumb
// clear of the back, 4 to 6 cm off the body (measured on long hair, an arm raised), where real hair,
// soft, clinging and a mass, lies on it. Only on what faces up by kClingFacing or more (the dot of its
// way out with up): a shoulder, the chest, a back bent forward; a wall, a cheek or an arm's underside
// holds nothing to it (unlimited, hair beside the face lay on the cheek).
constexpr float kClingReach = 8.f, kClingRate = 0.1f, kClingFacing = 0.3f;
// What it is drawn toward clings too: its target, the style or the settle's drape, which spans in the air
// over a shoulder as the strands alone do, is let down onto what it hangs over up to kClingAimReach cm
// past its gap, all of the way near and less further off. Else the spring, at its weakest still the
// stronger along the first half of a strand, held the hair where its shape spans out from the head.
constexpr float kClingAimReach = 10.f;
// How far a point `beyond` cm past its gap is drawn in a small step, its collider's way out `facing` up by
// that much, at `cling` (0 none, 1 most)
inline float clingMove(float beyond, float facing, float cling)
{
  if(beyond <= 0.f || beyond >= kClingReach || facing < kClingFacing || cling <= 0.f)
    return 0.f;
  return beyond * std::min(cling, 1.f) * kClingRate * (1.f - beyond / kClingReach);
}
// How far a target `beyond` cm past its gap is let down onto what it hangs over (kClingAimReach)
inline float clingAim(float beyond, float facing, float cling)
{
  if(beyond <= 0.f || beyond >= kClingAimReach || facing < kClingFacing || cling <= 0.f)
    return 0.f;
  const float r = beyond / kClingAimReach;
  return beyond * std::min(cling, 1.f) * (1.f - r * r);
}

class Dynamic
{
public:
  // The strands of `s` (in the job's space, `s.posed` their targets now), at most `mostStrands` of them
  // simulated, each every `spacing` cm as the settle simulates them. The points start on their targets,
  // still; or, given `from` with the same strands simulated the same way, where it left them, at its
  // speeds (sameStrands).
  Dynamic(const StrandSet& s, float spacing, const Dynamic* from = nullptr, size_t mostStrands = kMostSimulated);

  // Whether `other` simulates the same strands at the same points: its state can be carried over.
  bool sameStrands(const Dynamic& other) const;

  // The cage vertices simulated, strand by strand, root first: what targets and points list.
  const std::vector<int32_t>& simulated() const { return m_vertex; }
  size_t                      strands() const { return m_chainStart.empty() ? 0 : m_chainStart.size() - 1; }
  // how many of them are simulated (the rest follow one that is)
  size_t simulatedStrands() const { return m_simulatedStrands; }

  // The targets now, xyz per simulated() vertex: the strands' shape at the pose, in the job's space.
  // The next step eases from the last ones to these.
  void setTargets(std::span<const float> targets);
  // Every point put on its target, still (a hair whose state can't be carried, starting from its shape).
  void restOnTargets();
  // The figure moved in the world: `m` takes the job's space as it was to the job's space now, and the
  // points (and the targets they were eased from) are moved by it, so they stay where they were.
  void carry(const Mat4& m);
  // Steps `seconds` against `field` (none: nothing to meet) with `gravity` (cm/s^2, the job's space).
  // The furthest any point moved, cm.
  float step(float seconds, const DistanceField* field, const std::array<float, 3>& gravity, const DynamicOptions& options);
  // How many strands the last step moved a point of by `kStillMove` or more: a strand caught on a
  // collider can tremble by a millimetre for good, so rest goes by how many move, as the settle's does
  size_t moving() const { return m_moving; }

  // The points now, xyz per simulated() vertex.
  std::vector<float> points() const;
  // Its tables for the GPU's step, over a cage of `cageVertices`
  GpuTables gpuTables(size_t cageVertices) const;
  // Every point of each strand from `moved` (xyz per simulated() vertex) and `target` (xyz per cage
  // vertex, the shape the targets were taken from, in the same space as `moved`): on a simulated strand,
  // each point between two simulated ones follows its span from where `target` has it, its offset from
  // the span turned as the span turned (so the waves shorter than a span stay); on one that follows,
  // each point is moved off its target as far as its lead's point as far along the lead is; then as far
  // from `target` as its strand's strength. Written into `out` (xyz per cage vertex) at the strands'
  // points only, less `minus` there when it is given (the rest, for a drape's deltas).
  void follow(std::span<const float> moved, std::span<const float> target, std::span<float> out, std::span<const float> minus = {}) const;

private:
  // per strand, from the StrandSet: its first point in m_vertex/m_x (m_chainStart) and its cage
  // points (m_first, m_count into the set's verts, copied: m_verts)
  std::vector<uint32_t> m_chainStart;
  std::vector<int32_t>  m_vertex;  // the cage vertex of each simulated point
  std::vector<int32_t>  m_at;      // each simulated point's place along its strand's own points
  std::vector<int32_t>  m_strandStart, m_strandVerts;
  // per strand: the simulated strand it follows most (itself when simulated; -1: none, it stays on its
  // targets), and the kLeads it follows, with their shares (a simulated strand: itself, all of it)
  std::vector<int32_t>                       m_lead;
  std::vector<std::array<int32_t, kLeads>>   m_leads;
  std::vector<std::array<float, kLeads>>     m_leadWeight;
  // per strand point (m_strandVerts' order): its place along its strand, 0 at the root to 1 at the tip
  std::vector<float> m_along;
  std::vector<P3>       m_x, m_prev, m_target, m_targetWas;
  std::vector<float>    m_length;  // per simulated point past a root: its span's rest length (the chord)
  std::vector<float>    m_strength, m_offset, m_lift, m_friction, m_shapeRoot, m_shapeTip;
  std::vector<uint8_t>  m_collide;
  size_t                m_moving = 0, m_simulatedStrands = 0;
};

}  // namespace fv::physics::hair
