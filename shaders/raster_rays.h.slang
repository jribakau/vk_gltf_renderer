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

// The i-th of n points of a Vogel (golden-angle) disk of radius 1, turned by `phi`.
float2 vogelDisk(int i, int n, float phi)
{
  const float r     = sqrt((float(i) + 0.5) / float(n));
  const float theta = float(i) * 2.39996323 + phi;
  return r * float2(cos(theta), sin(theta));
}

// A light's shadow traced against the scene: `rays` rays over the light's sphere (point, spot:
// GltfLight.radius) or the sun's disc (directional: its angular size), a Vogel disk turned per
// pixel, so the penumbra is the one the path tracer gives. From the hit's terminator-safe point,
// stepped off the surface on the light's side by the hit's own rounding bound.
float rayTracedShadow(int lightIndex, GltfLight light, HitState hit, float3 geoNormal, float2 pixel, int rays)
{
  float3 toLight;
  float  maxT, tanHalf;
  if(light.type == LightType::eLightTypeDirectional)
  {
    toLight = -light.direction;
    maxT    = 1e30;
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
  const float phi = interleavedGradientNoise(pixel + float2(float(lightIndex) * 7.0, 0.0)) * 6.28318531;
  // what shadows no light is passed, and what a linked lamp casts no shadow of (GltfLight::shadowMask)
  const uint  mask = light.shadowMask & uint(SHADOW_RAY_INSTANCES);
  float       lit  = 0.0;
  for(int i = 0; i < rays; ++i)
  {
    const float2 o = vogelDisk(i, rays, phi) * tanHalf;
    lit += rayVisibility(origin, normalize(toLight + o.x * t + o.y * b), maxT, mask);
  }
  return lit / float(rays);
}

// How open the hemisphere over `N` is within `radius`: `rays` cosine-distributed rays on a Vogel
// disk turned per pixel, alpha-tested hits letting (1 - opacity) through.
float rayTracedOcclusion(HitState hit, float3 N, float radius, float2 pixel, int rays)
{
  if(rays <= 0)
    return 1.0;
  const float3 n      = dot(hit.geonrm, N) < 0.0 ? -hit.geonrm : hit.geonrm;
  const float3 origin = hit.pos + n * max(2.0 * hit.offsetDistance, 1e-5);
  float3       t, b;
  orthonormalBasis(N, t, b);
  const float phi  = interleavedGradientNoise(pixel + float2(3.0, 11.0)) * 6.28318531;
  float       open = 0.0;
  for(int i = 0; i < rays; ++i)
  {
    // a point on the unit disk lifted onto the hemisphere: cosine-distributed directions
    const float2 d   = vogelDisk(i, rays, phi);
    const float3 dir = d.x * t + d.y * b + sqrt(saturate(1.0 - dot(d, d))) * N;
    // a direction under the geometry (a normal-mapped N) sees the surface itself (an if: ?: would
    // trace it anyway)
    if(dot(dir, n) > 0.0)
      open += rayVisibility(origin, dir, radius, 0xFFu);
  }
  return open / float(rays);
}

// The occlusion pass's result at a texel (Rasterizer::traceOcclusion), RASTER_OCCLUSION_LAYERS layers of
// it: the ambient occlusion; the texel's depth in front of the eye's plane, 0 where it has no surface;
// and the shadows of its cluster's lights (light_clusters.h.slang): one each for the first
// LC_SHADOW_SLOTS of the list, then one for all the rest.
struct RasterOcclusion
{
  float4 layers[RASTER_OCCLUSION_LAYERS];
};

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
  for(int i = 0; i < RASTER_OCCLUSION_LAYERS; i++)
    o.layers[i] = float4(1.0);
  return o;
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

// The shadow of light `light` at a texel of cluster `cluster`, or -1 where no lamp of that name reaches
float occlusionShadowOf(RasterOcclusion o, int cluster, uint light)
{
  const int at = lightClusterFind(pushConst.lightClusters, cluster, light);
  return at < 0 ? -1.0 : rasterOcclusionShadow(o, min(at, RASTER_OCCLUSION_REST));
}

// A texel of cluster `from` as cluster `to` would have its slots: a list's order is its cluster's own,
// so what is mixed across a line between two clusters is matched light by light. A light the texel's
// cluster does not have takes `own`'s shadow.
RasterOcclusion occlusionInCluster(RasterOcclusion o, int from, int to, RasterOcclusion own)
{
  if(from == to)
    return o;
  RasterOcclusion r     = own;
  r.layers[0].xy        = o.layers[0].xy;
  uint*           row   = pushConst.lightClusters + to * LC_STRIDE;
  const int       count = int(row[0]);
  for(int s = 0; s < min(count, LC_SHADOW_SLOTS); s++)
  {
    const float lit = occlusionShadowOf(o, from, row[1 + s]);
    if(lit >= 0.0)
      setRasterOcclusionShadow(r, s, lit);
  }
  // the rest's one shadow: the mean of what its strongest few have there
  float sum = 0.0;
  int   n   = 0;
  for(int s = LC_SHADOW_SLOTS; s < min(count, LC_SHADOW_SLOTS + 4); s++)
  {
    const float lit = occlusionShadowOf(o, from, row[1 + s]);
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

// Octahedral normal encoding in 32 bits (16 per axis), for the prepass's G-buffer
uint packOctNormal(float3 n)
{
  n /= abs(n.x) + abs(n.y) + abs(n.z);
  float2 e = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  const uint2 q = uint2(round(saturate(e * 0.5 + 0.5) * 65534.0));  // 65535 never: 0xFFFFFFFF is "no surface"
  return q.x | (q.y << 16);
}

float3 unpackOctNormal(uint p)
{
  const float2 e = float2(float(p & 0xFFFFu), float(p >> 16)) / 65534.0 * 2.0 - 1.0;
  float3       n = float3(e, 1.0 - abs(e.x) - abs(e.y));
  if(n.z < 0.0)
    n.xy = (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  return normalize(n);
}

static const uint RASTER_GBUFFER_EMPTY = 0xFFFFFFFFu;

#endif
