#ifndef GI_PROBES_H
#define GI_PROBES_H

// The rasterizer's bounced light: probes in the air around the eye, each knowing the light that arrives
// there from every side (Majercik et al. 2019, "Dynamic Diffuse Global Illumination with Ray-Traced
// Irradiance Fields"). A surface takes the light of the eight probes about it.
//
//  - The probes stand on GI_CASCADES grids around the eye, each spaced twice as wide as the one before
//    and reaching twice as far. A grid's points are fixed in the world: as the eye moves, probes come
//    into it on one side and leave on the other, and the rest keep what they know. A probe's place in the
//    table is its point modulo the grid's size, and the point it holds is written beside it, so one that
//    has just come in is known by holding another's.
//  - Each frame some probes trace GI_RAYS rays (gi_probes.slang). What a ray's hit sends back is its own
//    glow, plus what the lights and *the probes* give it: so each round adds a bounce, and an emissive
//    surface lights the room as a lamp does.
//  - A probe keeps its light as two bands of spherical harmonics, the mean over all directions and the
//    mean by direction (GI_LIGHT), read back without the ringing two bands otherwise have (giMean); the
//    share of its rays that met the sky, the same way (GI_SKY), which is how much of the sky's
//    reflection a surface there may show; and how far its rays went, by direction, with the square of it
//    (GI_DEPTH), from which a surface tells a probe on the far side of a wall (giVisible).
//
// Slang and C++ (tests/test_gi_probes.cpp), so the tests run the shader's arithmetic.

NAMESPACE_SHADERIO_BEGIN()

static const int GI_CASCADES = 5;
// Probes along each axis of a cascade
static const int GI_NX = 24;
static const int GI_NY = 12;
static const int GI_NZ = 24;
static const int GI_CASCADE_PROBES = GI_NX * GI_NY * GI_NZ;
static const int GI_PROBES         = GI_CASCADES * GI_CASCADE_PROBES;

// A probe's row in the table, GI_STRIDE words. The table begins with GI_HEADER words: the first
// cascade's spacing in metres.
static const int GI_CELL   = 0;   // three ints: the grid point it stands on
static const int GI_COUNT  = 3;   // the rounds of rays it holds, up to GI_MAX_COUNT; 0: nothing yet
static const int GI_SOLID  = 4;   // the share of its rays that met a surface from behind
static const int GI_LIGHT  = 5;   // four colours: the mean radiance about it, then times direction x, y, z
static const int GI_SKY    = 17;  // the same four of the share of its rays that met the sky
static const int GI_DEPTH  = 21;  // GI_DEPTH_SIDE^2 texels, octahedral: mean distance and square, two halves
static const int GI_TREND  = 85;  // two floats: GiTrend
static const int GI_STRIDE = 87;
static const int GI_HEADER = 4;
static const int GI_DEPTH_SIDE = 8;

// The rays of a round
static const int GI_RAYS = 64;
// ...and the points of lamps' bright spots picked beside them (gi_rays.h.slang)
static const int GI_SPOTS = 8;
// ...and of what glows too far off to be one of the frame's lights
static const int GI_GLOWS = 4;
static const int GI_PICKS = GI_SPOTS + GI_GLOWS;
// The floats of a round: four a ray, and eight a pick
static const int GI_ROUND = 4 * GI_RAYS + 8 * GI_PICKS;
// The rounds a probe averages over: the newest weighs one in this many
static const float GI_MAX_COUNT = 32.0F;
// ...and one whose light is on its way somewhere (giChanging) keeps no more than this many
static const float GI_CHANGED_COUNT = 1.0F;
// The most a ray brings a probe, against the brightest it holds on the mean: what is thousands of times as
// bright as the room, met by one ray in as many rounds, would light the probe's whole surroundings for all
// of them, a pale blob on the wall by it. A pick has the same bound, by the share of the ball it stands for
// (giCapped).
static const float GI_BRIGHTEST_RAY = 64.0F;
// How fast that is judged, and how one-sided its rounds must be (test_gi_probes.cpp has what these give)
static const float GI_TREND_RATE    = 0.0625F;
static const float GI_TREND_ONE_WAY = 0.6F;
// A probe is inside something when more of its rays than this meet backs of surfaces, and lights nothing
static const float GI_MAX_SOLID = 0.25F;
// How sharply a texel of the distances gathers the rays near its direction
static const float GI_DEPTH_SHARPNESS = 50.0F;
// How far a surface looks up its probes from itself, in the cascade's spacing: along its normal, and
// toward the eye. Off the surface, so its own probes' distances don't take it for being behind itself.
static const float GI_NORMAL_BIAS = 0.2F;
static const float GI_VIEW_BIAS   = 0.15F;

// The table keeps floats as their bits
#ifdef __cplusplus
inline float giFloat(uint bits)
{
  return glm::uintBitsToFloat(bits);
}
inline uint giBits(float f)
{
  return glm::floatBitsToUint(f);
}
inline uint giPack(float a, float b)
{
  return glm::packHalf2x16(glm::vec2(a, b));
}
inline float2 giUnpack(uint bits)
{
  return glm::unpackHalf2x16(bits);
}
#else
#define giFloat asfloat
#define giBits asuint
uint giPack(float a, float b)
{
  return f32tof16(a) | (f32tof16(b) << 16);
}
float2 giUnpack(uint bits)
{
  return float2(f16tof32(bits & 0xFFFFu), f16tof32(bits >> 16));
}
#endif

inline float giClamp01(float v)
{
  return min(max(v, 0.0F), 1.0F);
}

inline float giSpacing(float first, int cascade)
{
  return first * float(1 << cascade);
}

// The distance a probe's rays are cut to for its table of distances: past the far corner of its cell
// nothing asks. Bounded, so one ray to the horizon does not drown the wall beside it.
inline float giMaxDepth(float spacing)
{
  return 2.6F * spacing;
}

// `i` modulo `n`, 0 to n - 1. No remainder of a negative number is taken: Vulkan leaves that undefined
// (OpSRem), and an NVIDIA GPU takes it as unsigned
inline int giWrap(int i, int n)
{
  if(i >= 0)
    return i % n;
  return n - 1 - (-1 - i) % n;
}

// The first word of the row of grid point (x, y, z) of `cascade`
inline int giRow(int cascade, int x, int y, int z)
{
  const int at = (giWrap(z, GI_NZ) * GI_NY + giWrap(y, GI_NY)) * GI_NX + giWrap(x, GI_NX);
  return GI_HEADER + (cascade * GI_CASCADE_PROBES + at) * GI_STRIDE;
}

// The lowest grid point of a cascade along an axis of `n` probes, for an eye at `eye` along it
inline int giFirst(float eye, float spacing, int n)
{
  return int(floor(eye / spacing)) - n / 2 + 1;
}

// The grid point the `slot`-th probe along an axis stands on: the one that falls in the window
inline int giPointOfSlot(int slot, int first, int n)
{
  return first + giWrap(slot - first, n);
}

// Ray `i` of a round, over the whole sphere (a spherical Fibonacci lattice), before the round's turn
inline float3 giRayDirection(int i)
{
  const float phi = 2.39996323F * float(i);
  const float z   = 1.0F - (2.0F * float(i) + 1.0F) / float(GI_RAYS);
  const float r   = sqrt(max(1.0F - z * z, 0.0F));
  return float3(r * cos(phi), r * sin(phi), z);
}

// A vector turned by a unit quaternion
inline float3 giTurn(float4 q, float3 v)
{
  const float3 u = float3(q.x, q.y, q.z);
  const float3 t = cross(u, v) * 2.0F;
  return v + t * q.w + cross(u, t);
}

// A uniformly random unit quaternion, from three numbers in [0, 1) (Shoemake 1992)
inline float4 giRandomTurn(float a, float b, float c)
{
  const float r1 = sqrt(1.0F - a);
  const float r2 = sqrt(a);
  const float t1 = 6.28318531F * b;
  const float t2 = 6.28318531F * c;
  return float4(r1 * sin(t1), r1 * cos(t1), r2 * sin(t2), r2 * cos(t2));
}

//-------------------------------------------------------------------------------------------------------
// Directions as the texels of a square (octahedral)

inline float giSign(float v)
{
  return v >= 0.0F ? 1.0F : -1.0F;
}

// A direction's place on the square, 0 to 1 each way
inline float2 giOctEncode(float3 d)
{
  const float s = 1.0F / (abs(d.x) + abs(d.y) + abs(d.z));
  float       x = d.x * s;
  float       y = d.y * s;
  if(d.z < 0.0F)
  {
    const float ox = x;
    x              = (1.0F - abs(y)) * giSign(ox);
    y              = (1.0F - abs(ox)) * giSign(y);
  }
  return float2(x * 0.5F + 0.5F, y * 0.5F + 0.5F);
}

inline float3 giOctDecode(float u, float v)
{
  float       x = u * 2.0F - 1.0F;
  float       y = v * 2.0F - 1.0F;
  const float z = 1.0F - abs(x) - abs(y);
  if(z < 0.0F)
  {
    const float ox = x;
    x              = (1.0F - abs(y)) * giSign(ox);
    y              = (1.0F - abs(ox)) * giSign(y);
  }
  return normalize(float3(x, y, z));
}

// The direction texel (x, y) of the distances stands for
inline float3 giDepthDirection(int x, int y)
{
  return giOctDecode((float(x) + 0.5F) / float(GI_DEPTH_SIDE), (float(y) + 0.5F) / float(GI_DEPTH_SIDE));
}

// Texel (x, y), up to one step over an edge of the square: there the octahedron folds back on the same
// edge, mirrored about its middle
inline int giDepthTexel(int x, int y)
{
  const int n = GI_DEPTH_SIDE;
  if(x < 0 || x >= n)
  {
    x = x < 0 ? 0 : n - 1;
    y = n - 1 - y;
  }
  if(y < 0 || y >= n)
  {
    y = y < 0 ? 0 : n - 1;
    x = n - 1 - x;
  }
  // (past a corner both have folded)
  x = x < 0 ? 0 : (x >= n ? n - 1 : x);
  return y * n + x;
}

// The mean distance and mean square distance a probe (its row at `row`) saw toward `d`
inline float2 giDepth(uint* table, int row, float3 d)
{
  const float2 uv = giOctEncode(d);
  const float  x  = uv.x * float(GI_DEPTH_SIDE) - 0.5F;
  const float  y  = uv.y * float(GI_DEPTH_SIDE) - 0.5F;
  const int    ix = int(floor(x));
  const int    iy = int(floor(y));
  const float  fx = x - float(ix);
  const float  fy = y - float(iy);
  const int    at = row + GI_DEPTH;
  const float2 a  = giUnpack(table[at + giDepthTexel(ix, iy)]);
  const float2 b  = giUnpack(table[at + giDepthTexel(ix + 1, iy)]);
  const float2 c  = giUnpack(table[at + giDepthTexel(ix, iy + 1)]);
  const float2 e  = giUnpack(table[at + giDepthTexel(ix + 1, iy + 1)]);
  return (a * (1.0F - fx) + b * fx) * (1.0F - fy) + (c * (1.0F - fx) + e * fx) * fy;
}

// How likely a point `distance` from a probe is to be seen by it, by the distances it saw that way
// (Chebyshev's bound, as a variance shadow map has it), cubed to stop what the bound leaks
inline float giVisible(float2 depth, float distance)
{
  if(distance <= depth.x)
    return 1.0F;
  const float variance = max(abs(depth.x * depth.x - depth.y), 1.0e-6F);
  const float behind   = distance - depth.x;
  const float bound    = variance / (variance + behind * behind);
  return bound * bound * bound;
}

//-------------------------------------------------------------------------------------------------------
// The light about a point

// The mean radiance about a point and its mean times direction, a colour each; and the same of the share
// of directions the sky shows in
struct GiLight
{
  float3 mean;
  float3 x;
  float3 y;
  float3 z;
  float4 sky;     // mean, x, y, z
  float  weight;  // 0: no probe knew
};

inline GiLight giNone()
{
  GiLight l;
  l.mean   = float3(0.0F, 0.0F, 0.0F);
  l.x      = float3(0.0F, 0.0F, 0.0F);
  l.y      = float3(0.0F, 0.0F, 0.0F);
  l.z      = float3(0.0F, 0.0F, 0.0F);
  l.sky    = float4(0.0F, 0.0F, 0.0F, 0.0F);
  l.weight = 0.0F;
  return l;
}

inline GiLight giAdd(GiLight a, GiLight b, float w)
{
  a.mean += b.mean * w;
  a.x += b.x * w;
  a.y += b.y * w;
  a.z += b.z * w;
  a.sky += b.sky * w;
  a.weight += b.weight * w;
  return a;
}

// One channel's mean over the hemisphere about `n`, weighted by its cosine: what a white matt surface
// of normal `n` sends back. From the mean `m` and the mean times direction (vx, vy, vz).
//
// Up to half as one-sided as light can be, that is their plain sum, which is exact under an open sky. Past
// that the sum goes under nothing behind the light, so a power of the cosine takes over that has the same
// energy and the same slope: m (p + 1) q^p, q from 0 behind to 1 before. It meets the sum at p = 1, and p
// stops at 3, which is right for a surface that faces a single lamp. (Geomerics' form, "Reconstructing
// Diffuse Lighting from Spherical Harmonic Data", 2015, is 17% too bright under half a sky.)
inline float giMean(float m, float vx, float vy, float vz, float3 n)
{
  if(!(m > 0.0F))
    return 0.0F;
  const float along = vx * n.x + vy * n.y + vz * n.z;
  const float len   = sqrt(vx * vx + vy * vy + vz * vz);
  const float r     = min(len / m, 1.0F);
  if(r <= 0.5F)
    return max(m + 2.0F * along, 0.0F);
  const float p = min(4.0F * r / (3.0F - 2.0F * r), 3.0F);
  return m * (p + 1.0F) * pow(giClamp01(0.5F + 0.5F * along / len), p);
}

// The light arriving about normal `n`, over pi: a surface's albedo times this is what it sends back
inline float3 giIrradiance(GiLight l, float3 n)
{
  return float3(giMean(l.mean.x, l.x.x, l.y.x, l.z.x, n), giMean(l.mean.y, l.x.y, l.y.y, l.z.y, n), giMean(l.mean.z, l.x.z, l.y.z, l.z.z, n));
}

// The share of the sky seen about `n`, 0 to 1
inline float giSkySeen(GiLight l, float3 n)
{
  return giClamp01(giMean(l.sky.x, l.sky.y, l.sky.z, l.sky.w, n));
}

inline float3 giLoad3(uint* table, int at)
{
  return float3(giFloat(table[at]), giFloat(table[at + 1]), giFloat(table[at + 2]));
}

// What the eight probes of `cascade` around `p` know of the light there, for a surface of normal `n`
// seen along `v` (toward the eye). `weight` 0 where none does: not reached yet, or all in the walls.
inline GiLight giGatherCascade(uint* table, int cascade, float3 p, float3 n, float3 v)
{
  const float  s  = giSpacing(giFloat(table[0]), cascade);
  const float3 at = p + (n * GI_NORMAL_BIAS + v * GI_VIEW_BIAS) * s;
  const int    bx = int(floor(at.x / s));
  const int    by = int(floor(at.y / s));
  const int    bz = int(floor(at.z / s));
  const float  fx = at.x / s - float(bx);
  const float  fy = at.y / s - float(by);
  const float  fz = at.z / s - float(bz);

  GiLight sum = giNone();
  for(int i = 0; i < 8; i++)
  {
    const int ox  = i & 1;
    const int oy  = (i >> 1) & 1;
    const int oz  = i >> 2;
    const int row = giRow(cascade, bx + ox, by + oy, bz + oz);
    if(int(table[row]) != bx + ox || int(table[row + 1]) != by + oy || int(table[row + 2]) != bz + oz)
      continue;  // another point's: this one has not been reached yet
    if(!(giFloat(table[row + GI_COUNT]) > 0.0F) || giFloat(table[row + GI_SOLID]) > GI_MAX_SOLID)
      continue;

    const float3 probe = float3(float(bx + ox), float(by + oy), float(bz + oz)) * s;
    // a probe behind the surface lights it little, one before it wholly
    const float3 to     = probe - p;
    const float  toLen  = max(sqrt(dot(to, to)), 1.0e-6F);
    const float  facing = (dot(to, n) / toLen + 1.0F) * 0.5F;
    float        w      = facing * facing + 0.05F;
    // one a wall stands before, next to nothing
    const float3 from    = at - probe;
    const float  fromLen = sqrt(dot(from, from));
    if(fromLen > 1.0e-6F)
      w *= giVisible(giDepth(table, row, from * (1.0F / fromLen)), fromLen);
    // the little that still leaks, less
    if(w < 0.2F)
      w *= w * w * 25.0F;
    w *= (ox != 0 ? fx : 1.0F - fx) * (oy != 0 ? fy : 1.0F - fy) * (oz != 0 ? fz : 1.0F - fz);
    if(!(w > 0.0F))
      continue;

    GiLight l;
    l.mean   = giLoad3(table, row + GI_LIGHT);
    l.x      = giLoad3(table, row + GI_LIGHT + 3);
    l.y      = giLoad3(table, row + GI_LIGHT + 6);
    l.z      = giLoad3(table, row + GI_LIGHT + 9);
    l.sky    = float4(giFloat(table[row + GI_SKY]), giFloat(table[row + GI_SKY + 1]), giFloat(table[row + GI_SKY + 2]),
                      giFloat(table[row + GI_SKY + 3]));
    l.weight = 1.0F;
    sum      = giAdd(sum, l, w);
  }
  if(!(sum.weight > 1.0e-7F))
    return giNone();
  return giAdd(giNone(), sum, 1.0F / sum.weight);
}

// How far inside cascade `cascade` around `eye` the point `p` is: 1 well within, falling to 0 over its
// last two cells, so the change to the next cascade does not show
inline float giWithin(float first, int cascade, float3 eye, float3 p)
{
  const float s  = giSpacing(first, cascade);
  const int   fx = giFirst(eye.x, s, GI_NX);
  const int   fy = giFirst(eye.y, s, GI_NY);
  const int   fz = giFirst(eye.z, s, GI_NZ);
  // in cells from the nearest side, one in hand for the bias a lookup takes; measured from the eye and
  // not the window, whose sides jump a cell at a time
  const float dx = float(GI_NX / 2 - 1) - abs(p.x - eye.x) / s;
  const float dy = float(GI_NY / 2 - 1) - abs(p.y - eye.y) / s;
  const float dz = float(GI_NZ / 2 - 1) - abs(p.z - eye.z) / s;
  const bool  in_ = p.x / s >= float(fx) && p.y / s >= float(fy) && p.z / s >= float(fz);
  return in_ ? giClamp01(0.5F * (min(dx, min(dy, dz)) - 1.0F)) : 0.0F;
}

// The light at `p`, from the finest cascade that knows it. `weight` is how much of it is known: under 1
// at the outermost cascade's edge and where no probe has been yet; what is missing is the caller's.
inline GiLight giGather(uint* table, float3 eye, float3 p, float3 n, float3 v)
{
  GiLight sum = giNone();
  for(int c = 0; c < GI_CASCADES; c++)
  {
    const float share = giWithin(giFloat(table[0]), c, eye, p) * (1.0F - sum.weight);
    if(!(share > 0.0F))
      continue;
    sum = giAdd(sum, giGatherCascade(table, c, p, n, v), share);
    if(sum.weight >= 0.999F)
      break;
  }
  return sum;
}

// The eight probes a surface at `p` reads first, as a colour (Visualization::eLightProbes): red the share
// of them shut in something, green the share that lights it, blue the share not yet known
inline float3 giState(uint* table, float3 eye, float3 p, float3 n, float3 v)
{
  int c = 0;
  while(c < GI_CASCADES - 1 && giWithin(giFloat(table[0]), c, eye, p) <= 0.0F)
    c++;
  const float  s     = giSpacing(giFloat(table[0]), c);
  const float3 at    = p + (n * GI_NORMAL_BIAS + v * GI_VIEW_BIAS) * s;
  float3       state = float3(0.0F, 0.0F, 0.0F);
  for(int i = 0; i < 8; i++)
  {
    const int  x     = int(floor(at.x / s)) + (i & 1);
    const int  y     = int(floor(at.y / s)) + ((i >> 1) & 1);
    const int  z     = int(floor(at.z / s)) + (i >> 2);
    const int  row   = giRow(c, x, y, z);
    const bool known = int(table[row]) == x && int(table[row + 1]) == y && int(table[row + 2]) == z && giFloat(table[row + GI_COUNT]) > 0.0F;
    if(!known)
      state.z += 0.125F;
    else if(giFloat(table[row + GI_SOLID]) > GI_MAX_SOLID)
      state.x += 0.125F;
    else
      state.y += 0.125F;
  }
  return state;
}

// What a surface has about it: the probes' light, whole however many of them knew it, and how far out of
// their reach the surface is (1: beyond the last cascade, where the sky is all there is to go by)
struct GiAround
{
  GiLight light;
  float   outside;
};

inline GiAround giAround(uint* table, float3 eye, float3 p, float3 n, float3 v)
{
  GiAround a;
  a.light   = giGather(table, eye, p, n, v);
  a.outside = 1.0F - giWithin(giFloat(table[0]), GI_CASCADES - 1, eye, p);
  if(a.light.weight > 1.0e-3F)
    a.light = giAdd(giNone(), a.light, 1.0F / a.light.weight);
  return a;
}

//-------------------------------------------------------------------------------------------------------
// What a round of rays does to a probe

// How a probe's rounds have fallen lately about the mean it holds, by their light's largest channel: by
// how much on the whole, over and under cancelling, and by how much at all
struct GiTrend
{
  float drift;
  float scatter;
};

// ...after a round of `now` where the probe holds `was`; `first`: it held nothing before
inline GiTrend giFollow(GiTrend t, float now, float was, bool first)
{
  GiTrend r;
  r.drift   = first ? 0.0F : t.drift + (now - was - t.drift) * GI_TREND_RATE;
  r.scatter = first ? 0.0F : t.scatter + (abs(now - was) - t.scatter) * GI_TREND_RATE;
  return r;
}

// Whether the light is on its way somewhere, rather than that few rays make it uneven: the rounds fall
// mostly to one side. A lamp's going on or off, a door's opening, each bounce of a light just come on.
inline bool giChanging(GiTrend t, float was)
{
  return abs(t.drift) > GI_TREND_ONE_WAY * t.scatter + 0.002F * was;
}

// What a ray or a pick brings, `l` the radiance of the share of the ball it stands for, cut to the most a probe
// takes that holds `most` on the mean (GI_BRIGHTEST_RAY; 0: it holds nothing). Bounding what is *added* to the
// mean instead would starve a probe few of the lamps reach: with less than a pick a round getting through, and
// that one cut to what is held, it holds less after every round.
inline float3 giCapped(float3 l, float most)
{
  const float top = max(l.x, max(l.y, l.z));
  const float cap = most * GI_BRIGHTEST_RAY;
  return cap > 0.0F && top > cap ? l * (cap / top) : l;
}

// How many rounds' worth a probe keeps before a new one is added, of the `held` it has: none if it is
// another point's
inline float giKeep(bool sameCell, float held, bool changing)
{
  if(!sameCell || !(held > 0.0F))
    return 0.0F;
  const float kept = min(held, GI_MAX_COUNT - 1.0F);
  return changing ? min(kept, GI_CHANGED_COUNT) : kept;
}

// How much a ray along `ray` that went to a depth counts for the texel of the distances toward `d`
inline float giDepthWeight(float3 ray, float3 d)
{
  const float c = dot(ray, d);
  return c > 0.0F ? pow(c, GI_DEPTH_SHARPNESS) : 0.0F;
}

NAMESPACE_SHADERIO_END()

#endif
