// Dynamic strand hair on the GPU (figure/physics/hair/dynamic.hpp is its CPU reference, Cloth's fallback):
// a hair's simulated guides stepped and its drawn strands made from them, four compute passes in the
// figure's deform chain (rs::Residency::refineChains), between the skin of its cage and the refinement
// of that cage into the drawn ribbons. Everything runs in the space the skin writes the cage in (the
// mesh's own, centimetres), the targets being that skinned cage, this frame's pose.
//
//   pass 0, per simulated point (hairPreparePoint): last frame's targets kept to ease from, this
//           frame's read from the skinned cage, and the state carried by the figure's move in the world
//   pass 1, per simulated strand (hairStepStrand): the frame's fixed small steps, root to tip: the
//           spring toward the target, light damping, follow-the-leader with Mueller's correction, the
//           lean toward the target's shape and a collider's push kept out of the speed
//   pass 3, per simulated point (hairDrawPoint): where it is drawn, between the last two small steps by
//           how far the frame has come past the last, its root on this frame's scalp
//   pass 2, per cage vertex (hairFollowVertex): every strand point from the drawn simulated ones (a
//           simulated strand's own span, a following strand's three nearest leads at the spans and shares
//           made once with the tables), into the cage the refinement reads
//
// and for the free motion, before pass 1, what tells it how crowded the strands are (HairFrame::crowdSize):
//
//   pass 4, per node of a coarse grid about the head (hairCrowdClear): emptied
//   pass 5, per simulated point (hairCrowdAdd): the length of strand it stands for, added to the nodes about it
//
// The math is dynamic.cpp's, point for point; tests/figure/test_hair_dynamic.cpp runs these functions
// as C++ against it.
//
// HairFrame::whole.x asks for another motion, where a strand is free from its root on (hairStepWhole): each
// span keeps its bend against the one before it, the pull to the pose is weak and gives way, and air drags at
// each span by how much it lies across it. What follows turns with its leads there (hairFollowWhole). It has
// no reference on the CPU, and asks that the cage runs strand by strand, each from its root.
#ifndef HAIR_SIM_H_SLANG
#define HAIR_SIM_H_SLANG

#include "nvshaders/slang_types.h"

NAMESPACE_SHADERIO_BEGIN()

// Many threads add to a node of the crowd's grid at once
#ifdef __cplusplus
#define HAIR_ADD(to, much) (to) += (much)
#else
#define HAIR_ADD(to, much) InterlockedAdd(to, much)
#endif

#define HAIR_WORKGROUP 64
#define HAIR_NONE 0xFFFFFFFFu
#define HAIR_LEADS 3

// dynamic.hpp's, the same numbers (static_assert'ed in dynamic.cpp)
static const float kHairComplianceRoot = 1.0e-6f;
static const float kHairComplianceTip  = 3.0e-2f;
static const float kHairMostSpeed      = 800.0f;
static const float kHairJump           = 40.0f;
static const float kHairStillMove      = 0.02f;
static const float kHairShapeScale     = 0.25f;  // strands.hpp's kShapeScale
static const float kHairRootShape      = 12.0f;  // and kRootShape
static const float kHairFollowDamping  = 0.9f;   // and kFollowDamping
static const float kHairDeepest        = 3.0f;   // DistanceField::kDeepest
static const float kHairUnset          = 1e9f;   // DistanceField::kUnset
static const float kHairLiftReach      = 0.3f;   // dynamic.hpp's kLiftReach
static const float kHairClingReach     = 8.0f;   // and kClingReach
static const float kHairClingRate      = 0.1f;   // and kClingRate
static const float kHairClingFacing    = 0.3f;   // and kClingFacing
static const float kHairClingAimReach  = 10.0f;  // and kClingAimReach

// The free motion's (hairStepWhole). Pulls are per second squared: 100 is a swing of 10 radians a second
static const float kHairRootHold  = 3000.0f;  // to the pose, at the root
static const float kHairRootFirm  = 1.8f;     // cm along that it takes to fall to a third
static const float kHairHoldNear  = 200.0f;   // ... and what is left of it past there, along the strand
static const float kHairHoldFar   = 45.0f;
static const float kHairYields    = 12.0f;    // cm off the pose at which the pull is half what a spring's is
static const float kHairBendNear  = 5200.0f;  // of a span to its bend against the one before
static const float kHairBendFar   = 1300.0f;
static const float kHairPassed    = 0.6f;     // what of a point's way back to its length the one before gets as speed.
                                              // With more of it a strand never comes to rest, with less its tip whips
static const float kHairTug       = 0.5f;     // of how far the next point gets ahead of its span
static const float kHairRubs      = 0.1f;     // of its speed against the point before that a point loses a small step
static const float kHairGivesWay  = 4.0f;     // times further along a collider a small step takes a span that points into it
static const float kHairSunkEnds  = 0.5f;     // cm that it may lie less deep in a collider for each it is off the pose
// Where strands are closer together than on the pose they press each other apart (hairCrowdPush)
static const float kHairCrowdOne   = 4096.0f;  // a centimetre of strand on the grid, which counts in whole numbers
static const float kHairCrowdLoose = 1.2f;     // times as crowded as on the pose before they press
static const float kHairCrowdPress = 2500.0f;  // cm/s^2, where they are as crowded again as that
static const float kHairCrowdMost  = 1.5f;     // ... and what more of it than so many times over counts for nothing
static const float kHairCrowdStops = 0.35f;    // of a point's way in among them it loses a small step there
static const float kHairFollowOut = 0.5f;     // cm off its pose from which what follows is kept off the colliders

// A strand: its simulated points (span.x first, span.y how many; none: it follows `leads`), whether it
// collides (span.z), its leads (-1: none) and their shares (weights.xyz), its strength (weights.w), how
// far off a collider it stays and lifts (contact.xy), its friction (contact.z), its shape stiffness at the
// root and tip (contact.w, shape.x), already scaled by kHairShapeScale, and a chance of its own, 0 to 1
// (shape.y: no two swing quite alike). leads.w has nothing to do with the strand: the first so many have the
// numbers of those that are simulated, which pass 1 has a thread for each of
struct HairStrand
{
  uint4  span;
  int4   leads;
  float4 weights;
  float4 contact;
  float4 shape;
};

// A simulated point: its cage vertex (info.x), its place among its strand's points (info.y) and its
// strand (info.z), its place along the strand, 0 to 1 (rest.x), its span's length from the point
// before (rest.y). For the free motion, how crowded it is there on the pose (rest.z, rs::hairCrowdOf), and by how much
// it may come nearer to a collider than its strand is kept, being so on the pose, cm (rest.w)
struct HairPoint
{
  uint4  info;
  float4 rest;
};

// What a frame asks of the passes
struct HairFrame
{
  // the figure's move in the world as a carry of the state (rows of a 3x4 matrix; carry.w.x 1: carried).
  // For the free motion it is that of each small step, or the frame's where there is none
  float4 carry0, carry1, carry2;
  // gravity times the small step squared (xyz), the small step, s (w)
  float4 gravity;
  // the speed kept a small step, the most a point moves one, the spring's stiffness, the small steps
  float4 motion;
  // the colliders' distance grid: its first node (xyz) and spacing (w), cm; nodes along each axis, and
  // whether there is one (w)
  float4 fieldOrigin;
  uint4  fieldSize;
  // where a point of the mesh's space now is in the grid's (rows of a 3x4 matrix): the colliders as they
  // were baked, carried since by the bone the hair follows (Cloth::askHairGpu), so a grid baked a moment
  // ago still sits on the head; the identity at the pose it was baked at
  float4 fieldFrom0, fieldFrom1, fieldFrom2;
  // x: how far the frame is past the last small step, as a share of one (the drawn points between the
  // last two); y: 1 when the state starts from the targets this frame; z: how much it clings, 0 to 1;
  // w: the weight that the pose already hangs under, down its y, times the small step squared (free motion)
  float4 frame;
  // the free motion: 1 for it (x), how much of the pull to the pose (y) and of the bend (z), and what air
  // does to it: the drag of a span across it, 1/cm (w)
  float4 whole;
  // how fast the air goes, cm/s in the mesh's space (xyz), and how much that comes and goes (w)
  float4 air;
  // where the three waves that it comes and goes by are, radians (xyz), and how firm the roots are (w)
  float4 waves;
  // the grid that tells how crowded the strands are, in the mesh's space: its first node (xyz) and spacing (w), cm;
  // its nodes along each axis (xyz) and whether it is asked for (w); how much the strands press each other apart (x)
  float4 crowdOrigin;
  uint4  crowdSize;
  float4 crowd;
};

// What every pass reads, in a buffer of its own (HairPushConstant::hair)
struct HairBuffers
{
  HairStrand* strands;
  HairPoint*  points;
  float4*     x;       // where each simulated point is
  float4*     prev;    // and was, for its speed
  float4*     last;    // where it was before the last small step (the drawn points are between)
  float4*     target;  // this frame's target
  float4*     was;     // last frame's, which a frame's small steps ease from
  float4*     drawn;   // where it is drawn this frame (pass 3)
  uint2*      cageMap;    // per cage vertex: its strand (HAIR_NONE: none) and its place among the strand's points
  float*      cageAlong;  // per cage vertex: its place along its strand
  // per cage vertex: the simulated point that begins its span on each of its leads (xyz) and on its own
  // strand (w), and how far along each lead's span it is (xyz)
  uint4*      cageLead;
  float4*     cageShare;
  float3*     posed;      // the skinned cage: the targets
  float3*     out;        // the cage drawn
  float*      field;      // the colliders' distance grid, x fastest (none: nothing to meet)
  float4*     turn;       // how each simulated point has turned from its pose (pass 3, the free motion alone)
  uint*       crowded;    // how much strand is about each node of the crowd's grid, x fastest
  uint4       counts;     // strands, simulated points, cage vertices, 0
  HairFrame   step;
};

struct HairPushConstant
{
  HairBuffers* hair;
  uint         pass;
  uint         count;
};

// ---- the math, C++ and Slang alike

// The share a span leans toward its direction on the targets (hair::shapePull): the file's shape
// stiffness, the first span's kHairRootShape times over and as filed, the rest's scaled by the stiffness
inline float hairShapePull(bool first, float shape, float stiffness)
{
  return first ? min(1.0f, kHairRootShape * shape) : min(1.0f, shape * clamp(stiffness, 0.0f, 1.0f));
}

inline float hairPull(float t, float stiffness, float h)
{
  const float c = kHairComplianceRoot * pow(kHairComplianceTip / kHairComplianceRoot, clamp(t, 0.0f, 1.0f));
  const float k = max(stiffness, 0.0f) * h * h;
  return k / (k + c);
}

inline float3 hairUnit(float3 a, float3 fallback)
{
  const float l = length(a);
  return l > 1e-6f ? a * (1.0f / l) : fallback;
}

// `v` turned by the shortest rotation that takes unit `from` to unit `to` (p3.hpp's turned)
inline float3 hairTurned(float3 v, float3 from, float3 to)
{
  const float c = dot(from, to);
  if(c > 0.9999f)
    return v;
  if(c < -0.9999f)
    return v * -1.0f;
  const float3 axis = cross(from, to);
  const float  k    = 1.0f / (1.0f + c);
  return v * c + cross(axis, v) + axis * (dot(axis, v) * k);
}

inline float3 hairCarried(HairFrame f, float3 p)
{
  return float3(dot(float3(f.carry0.x, f.carry0.y, f.carry0.z), p) + f.carry0.w, dot(float3(f.carry1.x, f.carry1.y, f.carry1.z), p) + f.carry1.w,
                dot(float3(f.carry2.x, f.carry2.y, f.carry2.z), p) + f.carry2.w);
}

// a + (b - a) t, for vectors (C++'s lerp wants one type)
inline float3 hairMix(float3 a, float3 b, float t)
{
  return a + (b - a) * t;
}

inline float3 hairXyz(float4 v)
{
  return float3(v.x, v.y, v.z);
}

inline float4 hairPoint4(float3 v)
{
  return float4(v.x, v.y, v.z, 0.0f);
}

// The gap a point `along` its strand keeps off a collider: its offset, and its volume's lift near the root
// fading out by kHairLiftReach (dynamic.hpp's collisionGap)
inline float hairGap(float offset, float lift, float along)
{
  const float r = max(0.0f, 1.0f - along / kHairLiftReach);
  return offset + lift * r * r;
}

// DistanceField::sample over the grid `d`: the distance at `p` and the way out there (unit, the mesh's
// space); false outside the grid, too far to say, too deep or where the way can't be told
inline bool hairFieldSample(float* d, HairFrame f, float3 p, NVSHADERS_INOUT_TYPE(float) dist, NVSHADERS_INOUT_TYPE(float3) normal,
                            NVSHADERS_INOUT_TYPE(float) scale)
{
  if(f.fieldSize.w == 0u)
    return false;
  // the point in the grid's space (a rigid move: distances are the same in both)
  const float3 q = float3(dot(hairXyz(f.fieldFrom0), p) + f.fieldFrom0.w, dot(hairXyz(f.fieldFrom1), p) + f.fieldFrom1.w,
                          dot(hairXyz(f.fieldFrom2), p) + f.fieldFrom2.w);
  const float  cell = f.fieldOrigin.w;
  const float fx = (q.x - f.fieldOrigin.x) / cell, fy = (q.y - f.fieldOrigin.y) / cell, fz = (q.z - f.fieldOrigin.z) / cell;
  const int   nx = int(f.fieldSize.x), ny = int(f.fieldSize.y), nz = int(f.fieldSize.z);
  if(fx < 0.0f || fy < 0.0f || fz < 0.0f || fx >= float(nx - 1) || fy >= float(ny - 1) || fz >= float(nz - 1))
    return false;
  const int  ix = int(fx), iy = int(fy), iz = int(fz);
  const uint sy = uint(nx), sz = uint(nx) * uint(ny);
  const uint at = uint(ix) + sy * uint(iy) + sz * uint(iz);
  const float c000 = d[at], c100 = d[at + 1u], c010 = d[at + sy], c110 = d[at + sy + 1u];
  const float c001 = d[at + sz], c101 = d[at + sz + 1u], c011 = d[at + sz + sy], c111 = d[at + sz + sy + 1u];
  if(max(max(max(c000, c100), max(c010, c110)), max(max(c001, c101), max(c011, c111))) >= kHairUnset)
    return false;
  const float tx = fx - float(ix), ty = fy - float(iy), tz = fz - float(iz);
  const float x00 = lerp(c000, c100, tx), x10 = lerp(c010, c110, tx), x01 = lerp(c001, c101, tx), x11 = lerp(c011, c111, tx);
  const float y0 = lerp(x00, x10, ty), y1 = lerp(x01, x11, ty);
  dist = lerp(y0, y1, tz);
  if(dist <= -kHairDeepest)
    return false;
  const float3 slope = float3(lerp(lerp(c100 - c000, c110 - c010, ty), lerp(c101 - c001, c111 - c011, ty), tz), lerp(x10 - x00, x11 - x01, tz), y1 - y0);
  const float steep = length(slope);
  if(steep < 1e-5f)
    return false;
  // the grid's way out turned back into the mesh's space (the transpose of the move's rotation)
  const float3 away = slope / steep;
  // Where body parts meet, the field can change by several cm per cm of travel.
  // Limit the correction to the local distance to contact so it cannot kick a resting strand back out.
  scale = min(1.0f, cell / steep);
  normal = hairUnit(hairXyz(f.fieldFrom0) * away.x + hairXyz(f.fieldFrom1) * away.y + hairXyz(f.fieldFrom2) * away.z, away);
  return true;
}

inline bool hairFieldSample(float* d, HairFrame f, float3 p, NVSHADERS_INOUT_TYPE(float) dist, NVSHADERS_INOUT_TYPE(float3) normal)
{
  float scale = 1.0f;
  return hairFieldSample(d, f, p, dist, normal, scale);
}

// DistanceField::pushOut over the grid `d`: keeps `p` `gap` off the surfaces; true on a contact, with
// `normal` the way it was pushed
inline bool hairPushOut(float* d, HairFrame f, NVSHADERS_INOUT_TYPE(float3) p, float gap, NVSHADERS_INOUT_TYPE(float3) normal)
{
  float  dist = 0.0f;
  float3 away = float3(0.0f, 1.0f, 0.0f);
  float  scale = 1.0f;
  if(!hairFieldSample(d, f, p, dist, away, scale) || dist >= gap)
    return false;
  normal = away;
  p      = p + normal * ((gap - dist) * scale);
  return true;
}

// How far a point `beyond` cm past its gap is drawn toward its collider a small step (dynamic.hpp's clingMove)
inline float hairClingMove(float beyond, float facing, float cling)
{
  if(beyond <= 0.0f || beyond >= kHairClingReach || facing < kHairClingFacing || cling <= 0.0f)
    return 0.0f;
  return beyond * min(cling, 1.0f) * kHairClingRate * (1.0f - beyond / kHairClingReach);
}

// How far a target `beyond` cm past its gap is let down onto what it hangs over (dynamic.hpp's clingAim)
inline float hairClingAim(float beyond, float facing, float cling)
{
  if(beyond <= 0.0f || beyond >= kHairClingAimReach || facing < kHairClingFacing || cling <= 0.0f)
    return 0.0f;
  const float r = beyond / kHairClingAimReach;
  return beyond * min(cling, 1.0f) * (1.0f - r * r);
}

// pass 0: point `i`'s targets, and its state carried (or started on them)
inline void hairPreparePoint(HairBuffers* hb, uint i)
{
  const HairFrame f      = hb->step;
  const float3    target = hb->posed[hb->points[i].info.x];
  if(f.frame.y > 0.5f)
  {
    hb->x[i] = hb->prev[i] = hb->last[i] = hb->was[i] = hb->target[i] = hairPoint4(target);
    return;
  }
  hb->was[i]    = hb->target[i];
  hb->target[i] = hairPoint4(target);
  if(f.whole.x > 0.5f && f.motion.w > 0.5f)
    return;  // carried a small step at a time
  if(f.carry0.w != 0.0f || f.carry1.w != 0.0f || f.carry2.w != 0.0f || f.carry0.x != 1.0f || f.carry1.y != 1.0f || f.carry2.z != 1.0f)
  {
    hb->x[i]    = hairPoint4(hairCarried(f, hairXyz(hb->x[i])));
    hb->prev[i] = hairPoint4(hairCarried(f, hairXyz(hb->prev[i])));
    hb->last[i] = hairPoint4(hairCarried(f, hairXyz(hb->last[i])));
  }
}

// ---- the free motion

// The rotation from unit `from` to unit `to`, the short way, as a quaternion (w last)
inline float4 hairArc(float3 from, float3 to)
{
  const float c = dot(from, to);
  if(c < -0.9995f)
  {
    // right round: about anything across it
    const float3 side = abs(from.x) < 0.7f ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 0.0f, 1.0f);
    const float3 axis = normalize(cross(from, side));
    return float4(axis.x, axis.y, axis.z, 0.0f);
  }
  const float3 axis = cross(from, to);
  return normalize(float4(axis.x, axis.y, axis.z, 1.0f + c));
}

inline float4 hairThen(float4 first, float4 then)
{
  const float3 a = hairXyz(then), b = hairXyz(first);
  const float3 v = b * then.w + a * first.w + cross(a, b);
  return float4(v.x, v.y, v.z, then.w * first.w - dot(a, b));
}

inline float3 hairSpun(float4 q, float3 v)
{
  const float3 a = hairXyz(q);
  return v + cross(a, cross(a, v) + v * q.w) * 2.0f;
}

// A pull of `rate` per second squared over a small step, as a share of the way there: never past it
inline float hairShare(float rate, float h)
{
  const float k = max(rate, 0.0f) * h * h;
  return k / (1.0f + k);
}

// ---- how crowded the strands are

// The node of the crowd's grid nearest to `p` and how far past it that is, in cells (-0.5 to 0.5 along each axis).
// False where the nodes about it aren't all on the grid
inline bool hairCrowdNode(HairFrame f, float3 p, NVSHADERS_INOUT_TYPE(float3) node, NVSHADERS_INOUT_TYPE(float3) past)
{
  const float3 g = (p - hairXyz(f.crowdOrigin)) * (1.0f / f.crowdOrigin.w);
  node           = float3(floor(g.x + 0.5f), floor(g.y + 0.5f), floor(g.z + 0.5f));
  past           = g - node;
  return node.x >= 1.0f && node.y >= 1.0f && node.z >= 1.0f && node.x + 2.0f <= float(f.crowdSize.x)
         && node.y + 2.0f <= float(f.crowdSize.y) && node.z + 2.0f <= float(f.crowdSize.z);
}

// What of a point `past` its nearest node goes to that one (n 0) and to those either side of it (-1 and 1), and how
// that changes with `past`: a quadratic B-spline, so that nothing jumps as a point moves from cell to cell
inline float hairBell(float past, int n)
{
  const float to = 0.5f + float(n) * past;
  return n == 0 ? 0.75f - past * past : 0.5f * to * to;
}

inline float hairBellSlope(float past, int n)
{
  return n == 0 ? -2.0f * past : float(n) * (0.5f + float(n) * past);
}

inline uint hairCrowdPlace(HairFrame f, float3 node, int x, int y, int z)
{
  return uint(int(node.x) + x) + f.crowdSize.x * (uint(int(node.y) + y) + f.crowdSize.y * uint(int(node.z) + z));
}

// pass 4: node `i` emptied
inline void hairCrowdClear(HairBuffers* hb, uint i)
{
  hb->crowded[i] = 0u;
}

// pass 5: simulated point `c` added
inline void hairCrowdAdd(HairBuffers* hb, uint c)
{
  float3 node = float3(0.0f, 0.0f, 0.0f), past = float3(0.0f, 0.0f, 0.0f);
  if(!hairCrowdNode(hb->step, hairXyz(hb->x[c]), node, past))
    return;
  // half of the span before it and half of the one after
  const uint4 span   = hb->strands[hb->points[c].info.z].span;
  const float before = c > span.x ? hb->points[c].rest.y : 0.0f, after = c + 1u < span.x + span.y ? hb->points[c + 1u].rest.y : 0.0f;
  for(int z = -1; z <= 1; z++)
    for(int y = -1; y <= 1; y++)
      for(int x = -1; x <= 1; x++)
      {
        const float share = hairBell(past.x, x) * hairBell(past.y, y) * hairBell(past.z, z);
        const uint  much  = uint(0.5f * (before + after) * share * kHairCrowdOne + 0.5f);
        HAIR_ADD(hb->crowded[hairCrowdPlace(hb->step, node, x, y, z)], much);
      }
}

// How much strand is about `p`, cm to a cell, and which way there is more of it, for each cell that way
inline float hairCrowdAt(HairBuffers* hb, HairFrame f, float3 p, NVSHADERS_INOUT_TYPE(float3) more)
{
  more        = float3(0.0f, 0.0f, 0.0f);
  float3 node = float3(0.0f, 0.0f, 0.0f), past = float3(0.0f, 0.0f, 0.0f);
  if(!hairCrowdNode(f, p, node, past))
    return 0.0f;
  float sum = 0.0f;
  for(int z = -1; z <= 1; z++)
    for(int y = -1; y <= 1; y++)
      for(int x = -1; x <= 1; x++)
      {
        const float much = float(hb->crowded[hairCrowdPlace(f, node, x, y, z)]) * (1.0f / kHairCrowdOne);
        const float a = hairBell(past.x, x), b = hairBell(past.y, y), c = hairBell(past.z, z);
        sum += much * a * b * c;
        more = more + float3(hairBellSlope(past.x, x) * b * c, a * hairBellSlope(past.y, y) * c, a * b * hairBellSlope(past.z, z)) * much;
      }
  return sum;
}

// What the strands about a point do to its `move` in a small step: where it is more crowded than on the pose, `own`,
// they press it to where there are fewer, and take from its way in among them, so that nothing swings by it
inline float3 hairCrowdPush(HairBuffers* hb, HairFrame f, float3 p, float own, float3 move)
{
  float3      more = float3(0.0f, 0.0f, 0.0f);
  const float over = min(hairCrowdAt(hb, f, p, more) / max(own, 1e-4f) - kHairCrowdLoose, kHairCrowdMost);
  const float much = length(more);
  if(over <= 0.0f || much < 1e-4f)
    return float3(0.0f, 0.0f, 0.0f);
  // (hardly a way there is more of it: hardly a way to go)
  const float3 in = more * (1.0f / (much + 0.1f * own));
  const float  h  = f.gravity.w;
  return in * -(over * kHairCrowdPress * f.crowd.x * h * h + max(dot(move, in), 0.0f) * min(over * f.crowd.x, 1.0f) * kHairCrowdStops);
}

// The way that the air goes past `p` in a small step: `air` with waves in it, some along it and some across
inline float3 hairAir(HairFrame f, float3 p, float own)
{
  const float3 air  = hairXyz(f.air) * f.gravity.w;
  const float  much = f.air.w;
  if(much <= 0.0f)
    return air;
  const float a = sin(f.waves.x + dot(p, float3(0.19f, 0.09f, 0.15f)) + own * 1.7f);
  const float b = sin(f.waves.y + dot(p, float3(-0.23f, 0.21f, 0.31f)) + own * 3.9f);
  const float c = sin(f.waves.z + dot(p, float3(0.41f, -0.37f, 0.27f)) + own * 6.1f);
  const float3 across = float3(air.z, length(air) * 0.5f, -air.x);
  return air * (1.0f + much * (0.55f * a + 0.3f * b + 0.15f * c)) + across * (much * (0.35f * b * c + 0.25f * c));
}

// What the ground and her moves do to a span in a small step, `fall`, with the weight it has on the pose, `rest`.
// There the strand holds that up by how it is bent, and by its length what pulls along it. Bent as it is, it goes on
// doing so once it has turned by `own` and `lies` another way: so what is left is the weight that brings it back, and
// one that hangs is not thrown up before it is lifted by more than it weighs
inline float3 hairWeighs(float3 fall, float3 rest, float4 own, float3 lies)
{
  const float3 full  = fall + rest;
  const float3 holds = hairSpun(own, rest);
  const float3 left  = full - holds;
  const float  along = dot(full, lies);
  return left + lies * (min(along, 0.0f) + max(along - max(dot(holds, lies), 0.0f), 0.0f) - dot(left, lies));
}

// pass 1: strand `s`'s small steps where all of it is free, and the most that a point of it moved
inline float hairStepWhole(HairBuffers* hb, uint s)
{
  const HairStrand st    = hb->strands[s];
  const uint       first = st.span.x, count = st.span.y;
  if(count < 2u)
    return 0.0f;
  const HairFrame f = hb->step;
  const uint      n = uint(f.motion.w);
  if(length(hairXyz(hb->target[first]) - hairXyz(hb->was[first])) > kHairJump || length(hairXyz(hb->target[first]) - hairXyz(hb->x[first])) > kHairJump)
  {
    for(uint j = 0u; j < count; j++)
      hb->x[first + j] = hb->prev[first + j] = hb->last[first + j] = hb->target[first + j];
    return 0.0f;
  }
  const float  h        = f.gravity.w;
  const float  own      = st.shape.y;
  const float  hold     = f.whole.y * (0.75f + 0.5f * own);
  const float  bend     = f.whole.z * (0.75f + 0.5f * own);
  const float  drag     = f.whole.w * (1.3f - 0.6f * own);
  const float  firm     = f.waves.w;
  const float3 fall     = hairXyz(f.gravity);
  const float3 rest     = float3(0.0f, -f.frame.w, 0.0f);
  const bool   collide  = st.span.z != 0u && f.fieldSize.w != 0u;
  const bool   crowded  = f.crowdSize.w != 0u;
  float        went     = 0.0f;
  for(uint k = 0u; k < n; k++)
  {
    const float ease = float(k + 1u) / float(n);
    // Here her head stands still and the world goes by: what a point had of speed is told by where it is and
    // was once both are carried, and what it does against her head has the carry in it too
    const float3 rootFrom = hairCarried(f, hairXyz(hb->x[first]));
    float3       before   = hairMix(hairXyz(hb->was[first]), hairXyz(hb->target[first]), ease);  // the point before, done
    float3       aimPrev  = before;
    float3       fromPrev = rootFrom;                   // ... and where it was, carried
    float3       heldPrev = float3(0.0f, 0.0f, 0.0f);   // what of its move is not to be in its speed
    float3       wentPrev = before - rootFrom;          // ... and its speed
    float4       turned   = float4(0.0f, 0.0f, 0.0f, 1.0f);  // the span before, from how it is on the pose
    float        cm       = 0.0f;
    hb->last[first]       = hairPoint4(rootFrom);
    hb->x[first] = hb->prev[first] = hairPoint4(before);

    float3 at    = hairXyz(hb->x[first + 1u]);
    float3 from  = hairCarried(f, at);
    float3 speed = from - hairCarried(f, hairXyz(hb->prev[first + 1u]));
    for(uint j = 1u; j < count; j++)
    {
      const uint   i     = first + j;
      const bool   tip   = j + 1u == count;
      const float  along = hb->points[i].rest.x, len = hb->points[i].rest.y;
      const float3 aim   = hairMix(hairXyz(hb->was[i]), hairXyz(hb->target[i]), ease);
      cm += len;
      float3 atNext = at, fromNext = from, speedNext = speed;
      if(!tip)
      {
        atNext    = hairXyz(hb->x[i + 1u]);
        fromNext  = hairCarried(f, atNext);
        speedNext = fromNext - hairCarried(f, hairXyz(hb->prev[i + 1u]));
      }
      // on as it goes against her head, which slows it, and by what the air and the ground pull
      float3 move = (speed + (from - at)) * f.motion.x;
      // bending uses up speed, or its last spans would flick on by themselves when all else has come to rest
      move = move - (speed - wentPrev) * kHairRubs;
      if(length(move) > f.motion.y)
        move = move * (f.motion.y / length(move));
      const float3 goal   = hairSpun(turned, hairUnit(aim - aimPrev, float3(0.0f, -1.0f, 0.0f)));
      const float3 lies   = hairUnit(from - fromPrev, goal);
      const float3 wind   = hairAir(f, from, own) - speed;
      const float3 across = wind - lies * dot(wind, lies);
      const float  a      = drag * length(across);
      float3       pred   = at + move + across * (a / (1.0f + a)) + hairWeighs(fall, rest, hairThen(turned, hairArc(goal, lies)), lies);
      if(crowded)
        pred = pred + hairCrowdPush(hb, f, from, hb->points[i].rest.z, pred - from);
      // to its place on the pose: less than a spring would, the further it is from there
      const float rate = firm * kHairRootHold * exp(-cm / kHairRootFirm) + hold * lerp(kHairHoldNear, kHairHoldFar, along);
      pred             = pred + (aim - pred) * hairShare(rate / (1.0f + length(aim - pred) / kHairYields), h);
      // the next one takes it along where that is getting away
      if(!tip)
      {
        const float3 to   = fromNext + speedNext - pred;
        const float  over = length(to) / max(hb->points[i + 1u].rest.y, 1e-4f) - 1.0f;
        pred              = pred + to * (kHairTug * clamp(over, 0.0f, 1.0f));
      }
      // back to its length from the point before, bent as it is on the pose against the span before
      const float3 now     = hairUnit(pred - before, goal);
      const float3 dir     = hairUnit(now + (goal - now) * hairShare(bend * lerp(kHairBendNear, kHairBendFar, along), h), now);
      const float3 shorter = before + now * len - pred;
      const float3 bent    = (dir - now) * len;
      pred                 = before + dir * len;
      // off her, and slower along her
      float3 held   = float3(0.0f, 0.0f, 0.0f);
      float3 normal = float3(0.0f, 1.0f, 0.0f);
      // (what lies in the collider on the pose does so there alone: any further off it is kept out like the rest)
      const float sunk = max(hb->points[i].rest.w - kHairSunkEnds * length(pred - aim), 0.0f);
      if(collide && hairPushOut(hb->field, f, pred, hairGap(st.contact.x, st.contact.y, along) - sunk, normal))
      {
        const float3 slid = pred - at;
        pred              = pred - (slid - normal * dot(slid, normal)) * st.contact.z;
        // as long as its span again along the collider: along the span, one that points into it would go back in there
        const float3 to   = pred - before;
        const float  rise = dot(to, normal);
        const float3 flat = to - normal * rise;
        const float  wide = sqrt(max(len * len - rise * rise, 0.0f));
        pred              = before + hairUnit(normal * rise + flat * clamp(wide / max(length(flat), 1e-4f), 1.0f, kHairGivesWay), dir) * len;
        // (none of which is speed: it would swing by it without end)
        const float3 gave = pred - (before + hairUnit(to, dir) * len);
        held              = normal * max(dot(pred - at, normal), 0.0f) + gave - normal * dot(gave, normal);
      }
      // the speed of the point before has in it what this one's length and bend do to it
      if(j >= 2u)
        hb->prev[i - 1u] = hairPoint4(fromPrev + heldPrev + shorter * kHairPassed + bent);
      if(tip)
        hb->prev[i] = hairPoint4(from + held);
      hb->last[i] = hairPoint4(from);
      hb->x[i]    = hairPoint4(pred);
      went        = max(went, length(pred - at));
      turned      = hairThen(turned, hairArc(goal, hairUnit(pred - before, goal)));
      aimPrev     = aim;
      before      = pred;
      fromPrev    = from;
      heldPrev    = held;
      wentPrev    = speed;
      at          = atNext;
      from        = fromNext;
      speed       = speedNext;
    }
  }
  return went;
}

// pass 1: strand `s`'s small steps (dynamic.cpp's Dynamic::step, a strand at a time); the most a point
// of it moved over the frame
inline float hairStepStrand(HairBuffers* hb, uint s)
{
  const HairStrand st    = hb->strands[s];
  const uint       first = st.span.x, count = st.span.y;
  if(count < 2u)
    return 0.0f;
  const HairFrame f = hb->step;
  const uint      n = uint(f.motion.w);
  // a root that jumped: the strand put on its targets, still
  if(length(hairXyz(hb->target[first]) - hairXyz(hb->was[first])) > kHairJump || length(hairXyz(hb->target[first]) - hairXyz(hb->x[first])) > kHairJump)
  {
    for(uint j = 0u; j < count; j++)
      hb->x[first + j] = hb->prev[first + j] = hb->last[first + j] = hb->target[first + j];
    return 0.0f;
  }
  if(n == 0u)
    return 0.0f;
  const float  h        = f.gravity.w;
  const float  keep     = f.motion.x;
  const float  most     = f.motion.y;
  const float  stiff    = f.motion.z;
  const float3 fall     = hairXyz(f.gravity);
  const bool   collide  = st.span.z != 0u && f.fieldSize.w != 0u;
  const float  friction = st.contact.z;
  const float  cling    = f.frame.z;
  const float3 up       = hairUnit(fall * -1.0f, float3(0.0f, 1.0f, 0.0f));
  float        went     = 0.0f;
  for(uint k = 0u; k < n; k++)
  {
    const float ease = float(k + 1u) / float(n);
    // the root on its target; the rest on as they were going, damped, clamped, down, and toward their
    // targets by the spring. pred, correction and the lean are kept in the points' own slots: `last`
    // holds where each was, `target` and `was` the eased aims
    float3 predPrev = hairMix(hairXyz(hb->was[first]), hairXyz(hb->target[first]), ease);
    // root to tip in one pass: each point's prediction, then its span back to its length from the
    // point before, leaning toward the targets' direction, off the colliders; a point's velocity is
    // set once the next point's correction is known, so it is carried one point behind
    float3 xPrevOld   = hairXyz(hb->x[first]);  // the point before, where it was this small step
    float3 shapedPrev = float3(0.0f, 0.0f, 0.0f);
    float3 aimPrev    = predPrev;
    hb->last[first]   = hb->x[first];
    hb->x[first]      = hairPoint4(predPrev);
    hb->prev[first]   = hb->x[first];
    for(uint j = 1u; j < count; j++)
    {
      const uint   i   = first + j;
      const float3 xi  = hairXyz(hb->x[i]);
      float3       aim = hairMix(hairXyz(hb->was[i]), hairXyz(hb->target[i]), ease);
      const float  along = float(j - 1u) / float(max(1u, count - 2u));
      {
        // over a shoulder or the like, let down onto it (dynamic.cpp)
        float  aimDist = 0.0f;
        float3 aimOut  = float3(0.0f, 1.0f, 0.0f);
        if(collide && cling > 0.0f && hairFieldSample(hb->field, f, aim, aimDist, aimOut))
          aim = aim - aimOut * hairClingAim(aimDist - hairGap(st.contact.x, st.contact.y, along), dot(aimOut, up), cling);
      }
      float3       v   = (xi - hairXyz(hb->prev[i])) * keep;
      if(length(v) > most)
        v = v * (most / length(v));
      float3 pred = xi + v + fall;
      pred        = pred + (aim - pred) * hairPull(float(j) / float(count - 1u), stiff, h);
      // the span: toward its direction on the targets, back to its length, off the colliders
      const float3 before   = pred;
      const float3 authored = hairUnit(aim - aimPrev, float3(0.0f, -1.0f, 0.0f));
      const float  pull     = hairShapePull(j == 1u, lerp(st.contact.w, st.shape.x, along), stiff);
      const float  len      = hb->points[i].rest.y;
      const float3 now      = hairUnit(pred - predPrev, authored);
      const float3 dir      = hairUnit(now * (1.0f - pull) + authored * pull, now);
      float3       shaped   = (predPrev + dir * len) - (predPrev + now * len);
      pred                  = predPrev + dir * len;
      const float3 correction = pred - before - shaped;
      // drawn toward what it hangs near, at its length from the point before, into its speed (dynamic.cpp)
      float  clingDist = 0.0f;
      float3 clingOut  = float3(0.0f, 1.0f, 0.0f);
      if(collide && cling > 0.0f && hairFieldSample(hb->field, f, pred, clingDist, clingOut))
      {
        const float move = hairClingMove(clingDist - hairGap(st.contact.x, st.contact.y, along), dot(clingOut, up), cling);
        if(move > 0.0f)
          pred = predPrev + hairUnit(pred - clingOut * move - predPrev, dir) * len;
      }
      float3       normal     = float3(0.0f, 1.0f, 0.0f);
      if(collide && hairPushOut(hb->field, f, pred, hairGap(st.contact.x, st.contact.y, along), normal))
      {
        const float3 move    = pred - xi;
        const float3 tangent = move - normal * dot(move, normal);
        pred                 = pred - tangent * friction;
        pred                 = predPrev + hairUnit(pred - predPrev, dir) * len;
        const float away     = dot(pred - xi - shaped, normal);
        if(away > 0.0f)
          shaped = shaped + normal * away;
      }
      // the point before's speed, now that this one's correction is known (Mueller's)
      if(j >= 2u)
        hb->prev[i - 1u] = hairPoint4(xPrevOld + correction * kHairFollowDamping + shapedPrev);
      went               = max(went, length(pred - hairXyz(hb->last[i])));
      hb->last[i]        = hb->x[i];
      hb->x[i]           = hairPoint4(pred);
      if(j + 1u == count)
        hb->prev[i] = hairPoint4(xi + shaped);
      xPrevOld   = xi;
      shapedPrev = shaped;
      predPrev   = pred;
      aimPrev    = aim;
    }
  }
  return went;
}

// pass 3: simulated point `c` as drawn: between its last two small steps by the frame's share, and the
// root on this frame's target (the gap a share of a small step leaves at the scalp taken out, fading to
// nothing at the tip)
inline float3 hairDrawnAt(HairBuffers* hb, uint c)
{
  const uint   first = hb->strands[hb->points[c].info.z].span.x;
  const float  a     = hb->step.frame.x;
  const float3 at    = hairMix(hairXyz(hb->last[c]), hairXyz(hb->x[c]), a);
  const float3 root  = hairMix(hairXyz(hb->last[first]), hairXyz(hb->x[first]), a);
  const float3 fixer = hairXyz(hb->target[first]) - root;
  return at + fixer * (1.0f - hb->points[c].rest.x);
}

inline void hairDrawPoint(HairBuffers* hb, uint c)
{
  const float3 at = hairDrawnAt(hb, c);
  hb->drawn[c]    = hairPoint4(at);
  if(hb->step.whole.x > 0.5f)
  {
    // how it has turned: by the way from the point before it to the one after, on the pose and as drawn
    const uint2  span = uint2(hb->strands[hb->points[c].info.z].span.x, hb->strands[hb->points[c].info.z].span.y);
    const uint   a = c > span.x ? c - 1u : c, b = c + 1u < span.x + span.y ? c + 1u : c;
    const float3 down = float3(0.0f, -1.0f, 0.0f);
    const float3 was  = hairUnit(hairXyz(hb->target[b]) - hairXyz(hb->target[a]), down);
    hb->turn[c]       = hairArc(was, hairUnit((b == c ? at : hairDrawnAt(hb, b)) - (a == c ? at : hairDrawnAt(hb, a)), was));
  }
}

// pass 2 for the free motion: a point goes as its leads do there, and how its strand differs from each of
// theirs turns with them. Those that have come far off their pose are kept out of the colliders too
inline float3 hairFollowWhole(HairBuffers* hb, uint v)
{
  const uint2  m     = hb->cageMap[v];
  const float3 posed = hb->posed[v];
  if(m.x == HAIR_NONE || m.y == 0u)
    return posed;
  const HairStrand st    = hb->strands[m.x];
  const uint4      span  = hb->cageLead[v];
  const float4     share = hb->cageShare[v];
  const bool       leads = st.span.y >= 2u;
  const float3     root  = hb->posed[v - m.y];
  float3           d     = float3(0.0f, 0.0f, 0.0f);
  for(uint k = 0u; k < (leads ? 1u : uint(HAIR_LEADS)); k++)
  {
    const uint  c    = leads ? span.w : k == 0u ? span.x : k == 1u ? span.y : span.z;
    const float w    = leads ? 1.0f : k == 0u ? st.weights.x : k == 1u ? st.weights.y : st.weights.z;
    const int   lead = leads ? int(m.x) : k == 0u ? st.leads.x : k == 1u ? st.leads.y : st.leads.z;
    if(c == HAIR_NONE || w <= 0.0f || lead < 0)
      continue;
    const float a0 = hb->points[c].rest.x, a1 = hb->points[c + 1u].rest.x;
    const float u  = leads ? clamp((hb->cageAlong[v] - a0) / max(a1 - a0, 1e-5f), 0.0f, 1.0f) : k == 0u ? share.x : k == 1u ? share.y : share.z;
    const float3 on    = hairMix(hairXyz(hb->target[c]), hairXyz(hb->target[c + 1u]), u);
    const float3 now   = hairMix(hairXyz(hb->drawn[c]), hairXyz(hb->drawn[c + 1u]), u);
    const float4 t0    = hb->turn[c], t1 = hb->turn[c + 1u];
    const float4 turn  = normalize(t0 * (1.0f - u) + t1 * (dot(t0, t1) < 0.0f ? -u : u));
    const float3 apart = root - hairXyz(hb->target[hb->strands[lead].span.x]);
    d                  = d + (now + apart + hairSpun(turn, posed - on - apart) - posed) * w;
  }
  float3      p    = posed + d * st.weights.w;
  const float off  = length(p - posed);
  if(!leads && off > kHairFollowOut && hb->cageAlong[v] > 0.2f)
  {
    const float3 in     = p;
    float3       normal = float3(0.0f, 1.0f, 0.0f);
    if(hairPushOut(hb->field, hb->step, p, st.contact.x, normal))
      p = hairMix(in, p, clamp(off / kHairFollowOut - 1.0f, 0.0f, 1.0f));
  }
  return p;
}

// pass 2: cage vertex `v` as drawn (dynamic.cpp's Dynamic::follow, a vertex at a time)
inline float3 hairFollowVertex(HairBuffers* hb, uint v)
{
  const uint2  m     = hb->cageMap[v];
  const float3 posed = hb->posed[v];
  if(m.x == HAIR_NONE)
    return posed;
  const HairStrand st       = hb->strands[m.x];
  const float      strength = st.weights.w;
  const uint4      span     = hb->cageLead[v];
  if(st.span.y >= 2u)
  {
    // a simulated strand: its point between two simulated ones follows their span, its offset from the
    // span turned as the span turned
    const uint   c     = span.w;
    const float3 ta    = hairXyz(hb->target[c]), tb = hairXyz(hb->target[c + 1u]);
    const float3 shape = tb - ta;
    const float3 ma = hairXyz(hb->drawn[c]), mb = hairXyz(hb->drawn[c + 1u]);
    const float3 from = hairUnit(shape, float3(0.0f, -1.0f, 0.0f)), to = hairUnit(mb - ma, from);
    const float  l    = max(1e-5f, length(shape));
    const float  u    = dot(posed - ta, from) / l;
    const float3 onSpan = ta + shape * u;
    const float3 now    = ma + (mb - ma) * u + hairTurned(posed - onSpan, from, to);
    return posed + (now - posed) * strength;
  }
  if(st.leads.x < 0)
    return posed;
  // one that follows: moved off its target as its leads' points as far along them are, by their shares
  const float4 share = hb->cageShare[v];
  float3       d     = float3(0.0f, 0.0f, 0.0f);
  for(uint k = 0u; k < uint(HAIR_LEADS); k++)
  {
    const uint  c = k == 0u ? span.x : k == 1u ? span.y : span.z;
    const float w = k == 0u ? st.weights.x : k == 1u ? st.weights.y : st.weights.z;
    if(c == HAIR_NONE || w <= 0.0f)
      continue;
    const float  u  = k == 0u ? share.x : k == 1u ? share.y : share.z;
    const float3 da = hairXyz(hb->drawn[c]) - hairXyz(hb->target[c]);
    const float3 db = hairXyz(hb->drawn[c + 1u]) - hairXyz(hb->target[c + 1u]);
    d               = d + (da + (db - da) * u) * w;
  }
  return posed + d * strength;
}

NAMESPACE_SHADERIO_END()

#endif  // HAIR_SIM_H_SLANG
