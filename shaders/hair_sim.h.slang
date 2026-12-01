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
// The math is dynamic.cpp's, point for point; tests/figure/test_hair_dynamic.cpp runs these functions
// as C++ against it.
#ifndef HAIR_SIM_H_SLANG
#define HAIR_SIM_H_SLANG

#include "nvshaders/slang_types.h"

NAMESPACE_SHADERIO_BEGIN()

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

// A strand: its simulated points (span.x first, span.y how many; none: it follows `leads`), whether it
// collides (span.z), its leads (-1: none) and their shares (weights.xyz), its strength (weights.w), how
// far off a collider it stays and lifts (contact.xy), its friction (contact.z), its shape stiffness at the
// root and tip (contact.w, shape.x), already scaled by kHairShapeScale
struct HairStrand
{
  uint4  span;
  int4   leads;
  float4 weights;
  float4 contact;
  float4 shape;
};

// A simulated point: its cage vertex (info.x), its place among its strand's points (info.y) and its
// strand (info.z), its place along the strand, 0 to 1 (rest.x), and its span's length from the point
// before (rest.y)
struct HairPoint
{
  uint4  info;
  float4 rest;
};

// What a frame asks of the passes
struct HairFrame
{
  // the figure's move in the world as a carry of the state (rows of a 3x4 matrix; carry.w.x 1: carried)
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
  // last two); y: 1 when the state starts from the targets this frame; z: how much it clings, 0 to 1
  float4 frame;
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
  float*      unused;     // (16-byte alignment for what follows)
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
inline bool hairFieldSample(float* d, HairFrame f, float3 p, NVSHADERS_INOUT_TYPE(float) dist, NVSHADERS_INOUT_TYPE(float3) normal)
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
  if(length(slope) < 1e-5f)
    return false;
  // the grid's way out turned back into the mesh's space (the transpose of the move's rotation)
  const float3 away = normalize(slope);
  normal = hairUnit(hairXyz(f.fieldFrom0) * away.x + hairXyz(f.fieldFrom1) * away.y + hairXyz(f.fieldFrom2) * away.z, away);
  return true;
}

// DistanceField::pushOut over the grid `d`: keeps `p` `gap` off the surfaces; true on a contact, with
// `normal` the way it was pushed
inline bool hairPushOut(float* d, HairFrame f, NVSHADERS_INOUT_TYPE(float3) p, float gap, NVSHADERS_INOUT_TYPE(float3) normal)
{
  float  dist = 0.0f;
  float3 away = float3(0.0f, 1.0f, 0.0f);
  if(!hairFieldSample(d, f, p, dist, away) || dist >= gap)
    return false;
  normal = away;
  p      = p + normal * (gap - dist);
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
  if(f.carry0.w != 0.0f || f.carry1.w != 0.0f || f.carry2.w != 0.0f || f.carry0.x != 1.0f || f.carry1.y != 1.0f || f.carry2.z != 1.0f)
  {
    hb->x[i]    = hairPoint4(hairCarried(f, hairXyz(hb->x[i])));
    hb->prev[i] = hairPoint4(hairCarried(f, hairXyz(hb->prev[i])));
    hb->last[i] = hairPoint4(hairCarried(f, hairXyz(hb->last[i])));
  }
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
inline void hairDrawPoint(HairBuffers* hb, uint c)
{
  const uint   first = hb->strands[hb->points[c].info.z].span.x;
  const float  a     = hb->step.frame.x;
  const float3 at    = hairMix(hairXyz(hb->last[c]), hairXyz(hb->x[c]), a);
  const float3 root  = hairMix(hairXyz(hb->last[first]), hairXyz(hb->x[first]), a);
  const float3 fixer = hairXyz(hb->target[first]) - root;
  hb->drawn[c]       = hairPoint4(at + fixer * (1.0f - hb->points[c].rest.x));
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
