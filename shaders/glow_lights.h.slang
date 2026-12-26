#ifndef GLOW_LIGHTS_H
#define GLOW_LIGHTS_H

// What an emitting surface sends about, for the rasterizer: a sign, a strip lamp or a screen as a box
// (GlowLight, gltf_scene_io.h.slang) whose six sides each have a radiance of their own. The host fits the
// boxes to the emitters' triangles (buildEmissiveTable); the light lists have them beside the lamps
// (light_clusters.slang), and what lights a surface there is worked out here.
//
// The light of an evenly bright polygon on a matt surface is exact (Lambert's formula, with the edge
// integral's fit of Heitz et al. 2016, "Real-Time Polygonal-Light Shading with Linearly Transformed
// Cosines"), so a strip lights the wall it hangs on as it should. A box that goes under the surface's
// horizon is cut there side by side; far off, where it counts as a point, as a sphere of the same size
// would be (Hill and Heitz 2017).
//
// Slang and C++ (tests/test_glow_lights.cpp), so the tests run the shader's arithmetic; needs GlowLight
// before it.

#include "light_clusters.h.slang"

NAMESPACE_SHADERIO_BEGIN()

// A light's place in the lists from here on is a glow light's, less this
static const int LC_GLOW = 0x40000000;

// From how many times its own radius a box counts as a point. The seam is under half a hundredth.
static const float GLOW_FAR = 10.0F;

// The least light a box is worth a frame's work for: lux on a white surface, times the exposure the picture is shown
// with. In a mid tone of the picture that is under two steps of a display.
static const float GLOW_LEAST = 0.0125F;

// An edge's part of the vector a polygon's light comes to, its ends one long from the lit point
inline float3 glowEdge(float3 a, float3 b)
{
  const float x = dot(a, b);
  const float y = abs(x);
  const float v = (0.8543985F + (0.4965155F + 0.0145206F * y) * y) / (3.4175940F + (4.1616724F + y) * y);
  return cross(a, b) * (x > 0.0F ? v : 0.5F / sqrt(max(1.0F - x * x, 1.0e-7F)) - v);
}

// One side of a box: `to` its middle from the lit point, `u` and `v` its half edges, turning about the box's
// axis, of which it is the `side` (1 or -1), `up` how far the point is in front of it. The rest as glowForm's.
inline float3 glowSide(float3 to, float3 u, float3 v, float side, float up, bool far_, float3 n, bool cut)
{
  if(far_)
  {
    const float d2 = dot(to, to);
    return to * (4.0F * length(u) * length(v) * up / (3.14159265F * d2 * d2));
  }
  float3 form = float3(0.0F, 0.0F, 0.0F);
  if(!cut)
  {
    const float3 a = normalize(to - u - v);
    const float3 b = normalize(to + u - v);
    const float3 c = normalize(to + u + v);
    const float3 d = normalize(to - u + v);
    form           = glowEdge(a, b) + glowEdge(b, c) + glowEdge(c, d) + glowEdge(d, a);
  }
  else
  {
    // What is over the horizon of its four edges, and the edge along it that closes them
    const float3 corner[4] = {to - u - v, to + u - v, to + u + v, to - u + v};
    float3       leaves    = float3(0.0F, 0.0F, 0.0F);
    float3       returns   = float3(0.0F, 0.0F, 0.0F);
    bool         crosses   = false;
    for(int i = 0; i < 4; i++)
    {
      float3      a  = corner[i];
      float3      b  = corner[(i + 1) & 3];
      const float da = dot(a, n);
      const float db = dot(b, n);
      if(da <= 0.0F && db <= 0.0F)
        continue;
      if(da <= 0.0F || db <= 0.0F)
      {
        const float3 at = a + (b - a) * (da / (da - db));
        crosses         = true;
        if(da <= 0.0F)
        {
          a       = at;
          returns = at;
        }
        else
        {
          b      = at;
          leaves = at;
        }
      }
      form += glowEdge(normalize(a), normalize(b));
    }
    if(crosses)
      form += glowEdge(normalize(leaves), normalize(returns));
  }
  return form * -side;
}

// Where `p` is seen from the box's middle, along its axes
inline float3 glowLocal(GlowLight g, float3 p)
{
  const float3 d = p - g.center;
  return float3(dot(d, g.axisX), dot(d, g.axisY), dot(d, cross(g.axisX, g.axisY)));
}

inline float3 glowWorld(GlowLight g, float3 v)
{
  return g.axisX * v.x + g.axisY * v.y + cross(g.axisX, g.axisY) * v.z;
}

// The light the box sends to `p` as one vector: its length is what a surface facing it gets, over pi and the
// box's radiance; 0 long for a point inside. `cut`: without what is under the horizon of a surface of normal
// `n` there (not of a box far off).
inline float3 glowForm(GlowLight g, float3 p, float3 n, bool cut)
{
  const float3 q    = glowLocal(g, p);
  const float3 m    = float3(dot(n, g.axisX), dot(n, g.axisY), dot(n, cross(g.axisX, g.axisY)));
  const float3 h    = g.halfSize;
  const bool   far_ = dot(q, q) > GLOW_FAR * GLOW_FAR * g.radius * g.radius;
  float3       form = float3(0.0F, 0.0F, 0.0F);
  if(abs(q.x) > h.x)
  {
    const float s = q.x > 0.0F ? 1.0F : -1.0F;
    form += glowSide(float3(s * h.x, 0.0F, 0.0F) - q, float3(0.0F, h.y, 0.0F), float3(0.0F, 0.0F, h.z), s, abs(q.x) - h.x, far_, m, cut)
            * (q.x > 0.0F ? g.front.x : g.back.x);
  }
  if(abs(q.y) > h.y)
  {
    const float s = q.y > 0.0F ? 1.0F : -1.0F;
    form += glowSide(float3(0.0F, s * h.y, 0.0F) - q, float3(0.0F, 0.0F, h.z), float3(h.x, 0.0F, 0.0F), s, abs(q.y) - h.y, far_, m, cut)
            * (q.y > 0.0F ? g.front.y : g.back.y);
  }
  if(abs(q.z) > h.z)
  {
    const float s = q.z > 0.0F ? 1.0F : -1.0F;
    form += glowSide(float3(0.0F, 0.0F, s * h.z) - q, float3(h.x, 0.0F, 0.0F), float3(0.0F, h.y, 0.0F), s, abs(q.z) - h.z, far_, m, cut)
            * (q.z > 0.0F ? g.front.z : g.back.z);
  }
  return glowWorld(g, form);
}

// One over how far a box is worth lighting with (GLOW_LEAST). `scale` is SceneFrameInfo::rasterLightScale, 64
// times the exposure.
inline float glowInvRange(GlowLight g, float scale)
{
  return 1.0F / sqrt(max(g.power * scale / (64.0F * GLOW_LEAST), 1.0e-12F));
}

// The most the box can light anything in a cluster's box `in_`, in lux facing it, as lightClusterReach has it of a
// lamp: 0 where it reaches nothing, never too low. `center`, `x` and `y` are its middle and axes in view space,
// `invRange` is glowInvRange's. A side counts by how far the cluster gets in front of it, so a window lights
// nothing behind its wall.
inline float glowReach(LightClusterBox in_, float3 center, float3 x, float3 y, GlowLight g, float invRange)
{
  if(!(lightClusterReach(in_, center, float3(0.0F, 0.0F, 0.0F), g.power, invRange, g.radius, -1.0F, 0.0F) > 0.0F))
    return 0.0F;
  const float3 half_  = (in_.hi - in_.lo) * 0.5F;
  const float3 to     = (in_.lo + in_.hi) * 0.5F - center;
  const float  dx     = max(abs(to.x) - half_.x, 0.0F);
  const float  dy     = max(abs(to.y) - half_.y, 0.0F);
  const float  dz     = max(abs(to.z) - half_.z, 0.0F);
  const float  near_  = max(sqrt(dx * dx + dy * dy + dz * dz) - g.radius, 1.0e-4F);
  const float3 z      = cross(x, y);
  const float3 along  = float3(dot(to, x), dot(to, y), dot(to, z));
  const float3 across = float3(abs(x.x) * half_.x + abs(x.y) * half_.y + abs(x.z) * half_.z,
                               abs(y.x) * half_.x + abs(y.y) * half_.y + abs(y.z) * half_.z,
                               abs(z.x) * half_.x + abs(z.y) * half_.y + abs(z.z) * half_.z)
                        - g.halfSize;
  // the widest each pair of sides is seen, times what it sends
  const float3 h  = g.halfSize;
  const float  sx = h.y * h.z * max(g.front.x * clamp((across.x + along.x) / near_, 0.0F, 1.0F), g.back.x * clamp((across.x - along.x) / near_, 0.0F, 1.0F));
  const float  sy = h.z * h.x * max(g.front.y * clamp((across.y + along.y) / near_, 0.0F, 1.0F), g.back.y * clamp((across.y - along.y) / near_, 0.0F, 1.0F));
  const float  sz = h.x * h.y * max(g.front.z * clamp((across.z + along.z) / near_, 0.0F, 1.0F), g.back.z * clamp((across.z - along.z) / near_, 0.0F, 1.0F));
  const float  most = 4.0F * sqrt(sx * sx + sy * sy + sz * sz) * max(g.radiance.x, max(g.radiance.y, g.radiance.z));
  return most > 0.0F ? lightClusterReach(in_, center, float3(0.0F, 0.0F, 0.0F), most, invRange, g.radius, -1.0F, 0.0F) : 0.0F;
}

// The share of its light a box sends to `p` as a light of the frame's lists: all of it near, less and less of it
// toward its range. The rest is the probes' (giGlowRest, gi_rays.h.slang).
inline float glowShare(GlowLight g, float3 p, float scale)
{
  const float3 d   = p - g.center;
  const float  inv = glowInvRange(g, scale);
  const float  r2  = dot(d, d) * inv * inv;
  return r2 < 1.0F ? 1.0F - r2 * r2 : 0.0F;
}

// The box as a lamp of no size that lights the surface as much: what the lamps' own formulas take
struct GlowSeen
{
  float3 dir;       // to it, one long, and never from under the surface
  float  light;     // lux facing `dir`, over the box's radiance; 0: none arrives
  float  sinAlpha;  // half the angle it is seen under
};

// `through`: the surface is lit from behind as well
inline GlowSeen glowSeen(GlowLight g, float3 p, float3 n, bool through)
{
  GlowSeen seen;
  seen.dir      = n;
  seen.light    = 0.0F;
  seen.sinAlpha = 0.0F;

  const float3 to = g.center - p;
  // How far its middle is over the surface's horizon, and how much farther its corners are
  const float  over  = dot(to, n);
  const float3 z     = cross(g.axisX, g.axisY);
  const float  reach = abs(dot(n, g.axisX)) * g.halfSize.x + abs(dot(n, g.axisY)) * g.halfSize.y + abs(dot(n, z)) * g.halfSize.z;
  if(!through && over <= -reach)
    return seen;
  const bool   whole = through || over >= reach;
  const float3 form  = glowForm(g, p, n, !whole);
  const float  f     = length(form);
  if(!(f > 0.0F))
    return seen;
  const float3 dir     = form / f;
  const float  facing  = dot(n, dir);
  const bool   far_    = dot(to, to) > GLOW_FAR * GLOW_FAR * g.radius * g.radius;
  const float  arrives = whole || !far_ ? f * facing : f * (f + facing) / (f + 1.0F);
  if(!through && !(arrives > 0.0F))
    return seen;
  // what is partly under the horizon comes from just over it
  seen.dir      = through || facing >= 0.05F ? dir : normalize(dir + n * (0.05F - facing));
  seen.light    = 3.14159265F * (through ? f : arrives / max(dot(n, seen.dir), 1.0e-3F));
  seen.sinAlpha = sqrt(min(f, 1.0F));
  return seen;
}

// A point on the sides that face `p`, by the light each sends there; `u` three numbers from 0 to 1
inline float3 glowPoint(GlowLight g, float3 p, float3 u)
{
  const float3 q = glowLocal(g, p);
  const float3 h = g.halfSize;
  const float3 s = float3(q.x > 0.0F ? 1.0F : -1.0F, q.y > 0.0F ? 1.0F : -1.0F, q.z > 0.0F ? 1.0F : -1.0F);
  const float  x = max(abs(q.x) - h.x, 0.0F) * h.y * h.z * (q.x > 0.0F ? g.front.x : g.back.x);
  const float  y = max(abs(q.y) - h.y, 0.0F) * h.z * h.x * (q.y > 0.0F ? g.front.y : g.back.y);
  const float  z = max(abs(q.z) - h.z, 0.0F) * h.x * h.y * (q.z > 0.0F ? g.front.z : g.back.z);
  const float  k = u.z * (x + y + z);
  const float  a = u.x * 2.0F - 1.0F;
  const float  b = u.y * 2.0F - 1.0F;
  const float3 at = k < x ? float3(s.x * h.x, a * h.y, b * h.z) : k < x + y ? float3(b * h.x, s.y * h.y, a * h.z) : float3(a * h.x, b * h.y, s.z * h.z);
  return g.center + glowWorld(g, at);
}

NAMESPACE_SHADERIO_END()

#endif
