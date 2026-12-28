#ifndef RASTER_RAYS_H
#define RASTER_RAYS_H

// The real-time view's traced rays: shadows of the lights the shadow map does not cover and ambient
// occlusion of the environment light, through the path tracer's opacity. Shared by the occlusion
// pass (raster_occlusion.slang), which traces them once per pixel, and the raster's fragment shader
// (gltf_raster.slang), which traces them only for what that pass does not see (blended and cutout
// surfaces). Reads the including shader's g_tlas, its pushConst.frameInfo and pushConst.lightClusters, and
// what surface_opacity.h.slang reads.

#include "get_hit.h.slang"
#include "nvshaders/functions.h.slang"  // orthonormalBasis
#include "light_clusters.h.slang"
#include "glow_lights.h.slang"
#include "scene_rays.h.slang"

// How far the traced ambient occlusion reaches, in metres
static const float AO_RADIUS_SURFACE = 0.3;  // the figure: folds, the chin, under the arms
static const float AO_RADIUS_FLOOR   = 1.0;  // the floor: the figure's contact shadow

// Interleaved gradient noise (Jimenez 2014): a per-pixel rotation that turns the filter's banding
// into fine grain.
float interleavedGradientNoise(float2 pixel)
{
  return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}

// Two numbers in [0, 1) for a pixel, others every frame (SceneFrameInfo::rasterFrame) and for each `k`: a
// few frames of them, added up at a pixel or seen side by side, are spread evenly
float2 rasterNoise(float2 pixel, int k)
{
  const int frame = pushConst.frameInfo.rasterFrame & 1023;
  const float2 start = float2(interleavedGradientNoise(pixel + float2(7.0, 3.0) * float(k)),
                              interleavedGradientNoise(pixel.yx + float2(113.5 + 11.0 * float(k), 47.7)));
  // (from frame to frame by the R2 sequence, whose pairs fill the square evenly. Two steps nearly alike keep a
  // pixel's pairs on one line, and 32 frames of them are worth no more than chance's)
  return frac(start + float(frame) * float2(0.75487767, 0.56984029));
}

// The i-th of n points of a disk of radius 1, even over it across the frames: a Vogel disk's, turned by the
// first number of `noise`, the ring it is on taken anywhere across its width by the second
float2 diskPoint(int i, int n, float2 noise)
{
  const float r     = sqrt((float(i) + noise.y) / float(n));
  const float theta = float(i) * 2.39996323 + noise.x * 6.28318531;
  return r * float2(cos(theta), sin(theta));
}

// The i-th of n points of a Vogel (golden-angle) disk of radius 1, turned by `phi`.
float2 vogelDisk(int i, int n, float phi)
{
  const float r     = sqrt((float(i) + 0.5) / float(n));
  const float theta = float(i) * 2.39996323 + phi;
  return r * float2(cos(theta), sin(theta));
}

// A light's shadow traced against the scene: `rays` rays over the light's sphere (point, spot:
// GltfLight.radius) or the sun's disc (directional: its angular size), a disk turned per pixel and
// frame, so the penumbra is the one the path tracer gives. From the hit's terminator-safe point,
// stepped off the surface on the light's side by the hit's own rounding bound.
// `reach`: how far along a directional light's rays anything counts
float rayTracedShadow(int lightIndex, GltfLight light, HitState hit, float3 geoNormal, float2 pixel, int rays, float reach = 1e30)
{
  float3 toLight;
  float  maxT, tanHalf;
  if(light.type == LightType::eLightTypeDirectional)
  {
    toLight = -light.direction;
    maxT    = reach;
    tanHalf = tan(0.5 * light.angularSizeOrInvRange);
  }
  else
  {
    const float3 d    = light.position - hit.pos;
    const float  dist = length(d);
    if(dist <= light.radius)
      return 1.0;
    toLight = d / dist;
    maxT    = dist - light.radius;
    tanHalf = light.radius / dist;
  }
  const float3 n      = dot(geoNormal, toLight) < 0.0 ? -geoNormal : geoNormal;
  const float3 origin = (dot(hit.nrm, toLight) > 0.0 ? hit.shadowPos : hit.pos) + n * max(2.0 * hit.offsetDistance, 1e-5);
  float3       t, b;
  orthonormalBasis(toLight, t, b);
  const float2 noise = rasterNoise(pixel, 2 + lightIndex);
  // what shadows no light is passed, and what a linked lamp casts no shadow of (GltfLight::shadowMask)
  const uint  mask = light.shadowMask & uint(SHADOW_RAY_INSTANCES);
  float       lit  = 0.0;
  for(int i = 0; i < rays; ++i)
  {
    const float2 o = diskPoint(i, rays, noise) * tanHalf;
    lit += rayVisibility(origin, normalize(toLight + o.x * t + o.y * b), maxT, mask);
  }
  return lit / float(rays);
}

// ... and an emitter's, to points of the sides it has toward the hit. Those under the surface's horizon count
// for nothing: glowSeen has left their light out.
float rayTracedGlowShadow(int place, GlowLight glow, HitState hit, float3 geoNormal, float2 pixel, int rays)
{
  const float3 n      = dot(geoNormal, glow.center - hit.pos) < -glow.radius ? -geoNormal : geoNormal;
  const float3 origin = (dot(hit.nrm, n) > 0.0 ? hit.shadowPos : hit.pos) + n * max(2.0 * hit.offsetDistance, 1e-5);
  const float2 noise  = rasterNoise(pixel, 2 + place);
  const float3 first  = float3(noise, frac(noise.x * 7.31 + noise.y * 3.77));
  float        lit    = 0.0;
  int          count  = 0;
  for(int i = 0; i < rays; ++i)
  {
    // (Roberts' R3 sequence: even over the sides for a few points as for many)
    const float3 to = glowPoint(glow, origin, frac(first + float(i) * float3(0.8191725, 0.6710436, 0.5497005))) - origin;
    const float  d  = length(to);
    if(!(dot(to, n) > 0.0) || !(d > 1e-4))
      continue;
    lit += rayVisibility(origin, to / d, d * 0.998, uint(SHADOW_RAY_INSTANCES));
    count++;
  }
  return count > 0 ? lit / float(count) : 1.0;
}

// How open the hemisphere over `N` is within `radius`: `rays` cosine-distributed rays on a disk turned
// per pixel and frame, alpha-tested hits letting (1 - opacity) through.
float rayTracedOcclusion(HitState hit, float3 N, float radius, float2 pixel, int rays)
{
  if(rays <= 0)
    return 1.0;
  const float3 n      = dot(hit.geonrm, N) < 0.0 ? -hit.geonrm : hit.geonrm;
  const float3 origin = hit.pos + n * max(2.0 * hit.offsetDistance, 1e-5);
  float3       t, b;
  orthonormalBasis(N, t, b);
  const float2 noise = rasterNoise(pixel, 0);
  float        open  = 0.0;
  for(int i = 0; i < rays; ++i)
  {
    // a point on the unit disk lifted onto the hemisphere: cosine-distributed directions
    const float2 d   = diskPoint(i, rays, noise);
    const float3 dir = d.x * t + d.y * b + sqrt(saturate(1.0 - dot(d, d))) * N;
    // a direction under the geometry (a normal-mapped N) sees the surface itself (an if: ?: would
    // trace it anyway)
    if(dot(dir, n) > 0.0)
      open += rayVisibility(origin, dir, radius, 0xFFu);
  }
  return open / float(rays);
}

// The occlusion pass's result at a texel (Rasterizer::traceOcclusion), kept in RASTER_OCCLUSION_LAYERS
// layers of an image: the ambient occlusion; the texel's depth in front of the eye's plane, 0 where it has no
// surface; the shadows of its cluster's lights (light_clusters.h.slang), one each for the first
// LC_SHADOW_SLOTS of the list, then one for all the rest.
static const int RASTER_SHADOW_LAYERS = 3;
struct RasterOcclusion
{
  float4 layers[RASTER_SHADOW_LAYERS];
};

// ... and, in the layers after those, the light bounced off the surfaces about: what a white matt surface
// facing the texel's normal sends back of it, times SceneFrameInfo::rasterLightScale, as a luminance and two
// differences of colour (toYCoCg). A struct of its own, as occlusionInCluster has only the shadows to move.
static const int RASTER_LAYER_LIGHT  = RASTER_SHADOW_LAYERS;
static const int RASTER_LAYER_COLOUR = RASTER_SHADOW_LAYERS + 1;
struct RasterBounced
{
  // the luminance, and its sum times the direction it came from, by which a surface turned a little
  // otherwise (a normal map's) tells how much it has of it (gatheredLight)
  float4 light;
  // the two differences; for how many frames the texel has added up; its luminance lately
  float4 colour;
};

float3 toYCoCg(float3 c)
{
  return float3(dot(c, float3(0.25, 0.5, 0.25)), 0.5 * (c.x - c.z), dot(c, float3(-0.25, 0.5, -0.25)));
}

float3 fromYCoCg(float3 c)
{
  const float t = c.x - c.z;
  return max(float3(t + c.y, c.x + c.z, t - c.y), float3(0.0));
}

// The bounced light of a texel of normal `N`, for a surface there of normal `n`. Of light from all over
// the two have the same; the more of it comes one way, the more it is as a lamp's there, by the cosines.
float3 gatheredLight(RasterBounced o, float3 N, float3 n)
{
  const float4 l     = o.light;
  const float3 light = fromYCoCg(float3(l.x, o.colour.xy)) / pushConst.frameInfo.rasterLightScale;
  const float  len   = length(l.yzw);
  if(!(l.x > 0.0) || !(len > 0.0))
    return light;
  // (even light's directions, drawn by the cosine, have a mean 2/3 long)
  const float  oneWay = saturate(3.0 * len / l.x - 2.0);
  const float3 dir    = l.yzw / len;
  const float  turned = saturate(dot(n, dir)) / max(dot(N, dir), 0.25);
  // ... and light from all about loses a little to a surface turned away from the open side
  return light * lerp(saturate(0.5 + 0.5 * dot(n, N)), min(turned, 2.0), oneWay);
}

static const int RASTER_OCCLUSION_REST = LC_SHADOW_SLOTS;  // the slot the rest of a list shares

float rasterOcclusionShadow(RasterOcclusion o, int slot)
{
  return o.layers[(slot + 2) >> 2][(slot + 2) & 3];
}

void setRasterOcclusionShadow(inout RasterOcclusion o, int slot, float lit)
{
  o.layers[(slot + 2) >> 2][(slot + 2) & 3] = lit;
}

RasterOcclusion rasterOcclusionNone()
{
  RasterOcclusion o;
  for(int i = 0; i < RASTER_SHADOW_LAYERS; i++)
    o.layers[i] = float4(1.0);
  return o;
}

RasterBounced rasterBouncedNone()
{
  return {float4(0.0), float4(0.0)};
}

// How far `p` is in front of the eye's plane
float viewDepth(float3 p)
{
  SceneFrameInfo* fi   = pushConst.frameInfo;
  const float3    eye  = float3(fi.viewInv[3].x, fi.viewInv[3].y, fi.viewInv[3].z);
  const float3    back = normalize(float3(fi.viewInv[2].x, fi.viewInv[2].y, fi.viewInv[2].z));
  return dot(eye - p, back);
}

// ...as a texel keeps it, in half precision. A texel's cluster is worked out from this and nothing
// finer, so the passes that write and read it agree on it.
float occlusionDepth(float3 p)
{
  return f16tof32(f32tof16(clamp(viewDepth(p), 1e-3, 65504.0)));
}

// The light cluster of a texel of the pass, which stands for the top-left pixel of its 2x2 block
int occlusionCluster(int2 texel, float depth)
{
  const float2 size  = pushConst.frameInfo.imageSize;
  const float2 pixel = min(float2(texel * 2) + 0.5, size - 0.5);
  return lightClusterIndex(pixel.x, pixel.y, size.x, size.y, depth);
}

// The shadow of light `light` at a texel of cluster `cluster` of `table`, or -1 where no lamp of that name
// reaches
float occlusionShadowOf(RasterOcclusion o, uint* table, int cluster, uint light)
{
  const int at = lightClusterFind(table, cluster, light);
  return at < 0 ? -1.0 : rasterOcclusionShadow(o, min(at, RASTER_OCCLUSION_REST));
}

// A texel of cluster `from` as cluster `to` would have its slots: a list's order is its cluster's own,
// so what is mixed across a line between two clusters is matched light by light. A light the texel's
// cluster does not have takes `own`'s shadow. `table`: the lists `from` is of, the frame's or, for a texel
// of the frame before, that frame's.
RasterOcclusion occlusionInCluster(RasterOcclusion o, uint* table, int from, int to, RasterOcclusion own)
{
  uint*     row   = pushConst.lightClusters + to * LC_STRIDE;
  const int count = int(row[0]);
  if(table == pushConst.lightClusters && from == to)
    return o;
  if(table != pushConst.lightClusters)
  {
    // (mostly the list has not changed)
    uint* old  = table + from * LC_STRIDE;
    bool  same = old[0] == row[0];
    for(int s = 0; s < min(count, LC_SHADOW_SLOTS + 4) && same; s++)
      same = old[1 + s] == row[1 + s];
    if(same)
      return o;
  }
  RasterOcclusion r = own;
  r.layers[0]       = float4(o.layers[0].xy, own.layers[0].zw);
  for(int s = 0; s < min(count, LC_SHADOW_SLOTS); s++)
  {
    const float lit = occlusionShadowOf(o, table, from, row[1 + s]);
    if(lit >= 0.0)
      setRasterOcclusionShadow(r, s, lit);
  }
  // the rest's one shadow: the mean of what its strongest few have there
  float sum = 0.0;
  int   n   = 0;
  for(int s = LC_SHADOW_SLOTS; s < min(count, LC_SHADOW_SLOTS + 4); s++)
  {
    const float lit = occlusionShadowOf(o, table, from, row[1 + s]);
    if(lit >= 0.0)
    {
      sum += lit;
      n++;
    }
  }
  if(n > 0)
    setRasterOcclusionShadow(r, RASTER_OCCLUSION_REST, sum / float(n));
  return r;
}

// A plane through a point, as the pixels see it: how deep each one's ray meets it. What a texel is judged
// by to be of the same surface: its depth alone would tell a floor seen at a slant from itself.
struct SeenPlane
{
  float3 n;
  float  d;  // the point's distance from the eye along n
};

SeenPlane seenPlane(float3 p, float3 n)
{
  SceneFrameInfo* fi = pushConst.frameInfo;
  SeenPlane       s;
  s.n = n;
  s.d = dot(n, p - float3(fi.viewInv[3].x, fi.viewInv[3].y, fi.viewInv[3].z));
  return s;
}

// The ray of pixel `pixel` (its centre at + 0.5), 1 long along the view
float3 pixelRay(float2 pixel)
{
  SceneFrameInfo* fi  = pushConst.frameInfo;
  const float2    ndc = (pixel + fi.jitter) * 2.0 / fi.imageSize - 1.0;
  float4          v   = mul(float4(ndc, 0.5, 1.0), fi.projInv);
  v.xyz /= -v.z;
  return mul(float4(v.xyz, 0.0), fi.viewInv).xyz;
}

// The depth plane `s` has at pixel `pixel`; 0 where the pixel's ray does not meet it
float planeDepth(SeenPlane s, float2 pixel)
{
  const float along = dot(s.n, pixelRay(pixel));
  return s.d * along > 0.0 ? s.d / along : 0.0;
}

// How far off a surface's plane a texel may be and count as the same surface's, by its depth
static const float SAME_SURFACE = 0.015;

// ... and how much a texel of depth `depth` counts there: 1 on the plane, 0 at that distance from it
float samePlane(SeenPlane s, int2 texel, float depth)
{
  const float d = planeDepth(s, min(float2(texel * 2), pushConst.frameInfo.imageSize - 1.0) + 0.5);
  return d > 0.0 && depth > 0.0 ? saturate(1.0 - abs(depth - d) / (SAME_SURFACE * depth)) : 0.0;
}

// Octahedral normal encoding in 29 bits. The top three bits describe the surface in the prepass.
uint packOctNormal(float3 n)
{
  n /= abs(n.x) + abs(n.y) + abs(n.z);
  float2 e = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  const uint2 q = uint2(round(saturate(e * 0.5 + 0.5) * float2(32766.0, 16382.0)));  // (never all ones: that is "no surface")
  return q.x | (q.y << 15);
}

float3 unpackOctNormal(uint p)
{
  const float2 e = float2(float(p & 0x7FFFu), float((p >> 15) & 0x3FFFu)) / float2(32766.0, 16382.0) * 2.0 - 1.0;
  float3       n = float3(e, 1.0 - abs(e.x) - abs(e.y));
  if(n.z < 0.0)
    n.xy = (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  return normalize(n);
}

static const uint RASTER_GBUFFER_EMPTY = 0xFFFFFFFFu;
static const uint RASTER_GBUFFER_STRAND = 0x20000000u;
static const uint RASTER_GBUFFER_SKIN   = 0x40000000u;
// The last bit of the G-buffer's normal: the surface may let light through, so that lights behind it count
static const uint RASTER_GBUFFER_THROUGH = 0x80000000u;

#endif
