#ifndef GI_RAYS_H
#define GI_RAYS_H

// The rays the rasterizer's bounced light is gathered with, and what a surface one meets sends back: its
// glow, and of the lamps' light and the probes'. What is small and bright, so that few rays would meet it
// and those few be specks, is left out of what they bring and picked instead, a point of it at a time: the
// emitters (giGlowLight), and the bright spots lamps throw on what is close to them (giLampSpot). While the
// emitters are among the frame's lights (SceneFrameInfo::rasterGlow) a ray that meets one brings nothing of it:
// what it meets is lit by them (giGlowBoxes), and of what they send straight to where the light is gathered only
// what is beyond their reach as such lights is picked (giGlowRest). Shared by the probes
// (gi_probes.slang) and the occlusion pass (raster_occlusion.slang), which sends a few from each texel. Reads the
// including shader's g_tlas, textures and pushConst (frameInfo, gltfScene, probes, eye).

#include "dlss_util.h"  // EnvBRDFApprox2
#include "gi_probes.h.slang"
#include "glow_lights.h.slang"

// Whether a number is one, by its bits: a shader compiler may take isnan and isinf for never true, and what
// is averaged over frames never gets rid of such a one
bool giFinite(float x)
{
  return (asuint(x) & 0x7F800000u) != 0x7F800000u;
}

bool giFinite(float3 v)
{
  return giFinite(v.x) && giFinite(v.y) && giFinite(v.z);
}

bool giFinite(float4 v)
{
  return giFinite(v.xyz) && giFinite(v.w);
}

// A ray's four floats: what it brought back, then how far it went, negative when it met the back of a
// surface; GI_TO_SKY when it met nothing
static const float GI_TO_SKY = 1.0e20;

// How blurred the sky is for a ray, as the roughness its prefiltered cube is read at: a round has few
// rays, and a small bright spot met by one in a hundred of them would flicker
static const float GI_SKY_BLUR = 0.4;

// The most of the light it receives a surface sends on: the bounces add up, so one near white would keep
// what the interpolation between probes puts in
static const float GI_MAX_ALBEDO = 0.95;

// How near an emitter is met by a ray sent all about, and past which it is picked (giGlowLight): near, it
// fills enough of what a surface sees for rays to find it, and a point picked on it would be too bright
static const float GI_GLOW_NEAR = 0.3;

// How near its lamp a lit surface counts as its bright spot, and is giLampSpot's to pick: under a ceiling's
// lamp half its light goes there, onto a hundredth of what a room sees
static const float GI_LAMP_NEAR = 1.0;

// Whether giGlowLight picks triangle `triangle` of render node `node` among the emitters
bool giGlowSampled(uint node, uint triangle)
{
  GltfScene* scene = pushConst.gltfScene;
  if(scene.numEmissiveGroups <= 0 || node >= uint(scene.numEmissiveLeafOfNode))
    return false;
  const int leaf = scene.emissiveLeafOfNode[node];
  if(leaf < 0 || triangle >= scene.emissiveGroups[leaf].count)
    return false;
  return scene.emissiveTriangles[scene.emissiveGroups[leaf].first + triangle].weight > 0.0;
}

// Light from one side: over pi, as a white matt surface sends it back
struct GiSample
{
  float3 light;
  float3 dir;
};

// An emitter for a surface at `p` of normal `n`, picked by the light tree (light_tree.h.slang) as the path
// tracer picks its light samples: a leaf of it, or -1, and the chance it had
struct GiEmitter
{
  int   leaf;
  float chance;
};

GiEmitter giPickEmitter(float3 p, float3 n, inout uint seed)
{
  GiEmitter  none  = {-1, 0.0};
  GltfScene* scene = pushConst.gltfScene;
  float      sum   = 0.0;
  float      mine  = 0.0;
  int        node  = -1;
  float      u     = rand(seed);
  for(int i = 0; i < scene.numEmissiveGroups; i++)
  {
    const float e = emissiveNodeEstimate(scene.emissiveGroups[i], p, n, true);
    if(!(e > 0.0))
      continue;
    sum += e;
    const float share = e / sum;
    if(u < share)
    {
      u /= share;
      node = i;
      mine = e;
    }
    else
      u = (u - share) / max(1.0 - share, 1.0e-6);
  }
  if(node < 0)
    return none;
  const EmissiveTreeWalk walk = emissiveTreeDescend(scene.emissiveGroups, node, p, n, true, min(u, 0.99999994));
  if(walk.leaf < 0)
    return none;
  const GiEmitter picked = {walk.leaf, (mine / sum) * walk.prob};
  return picked;
}

// What the emitters farther than GI_GLOW_NEAR send a surface at `p` of normal `n`, from a point on one of
// them. A small strip fills so little of the sky over a surface that rays sent all about seldom meet it.
GiSample giGlowLight(float3 p, float3 n, float offset, inout uint seed)
{
  GiSample        s      = {float3(0.0), n};
  GltfScene*      scene  = pushConst.gltfScene;
  const GiEmitter picked = giPickEmitter(p, n, seed);
  if(picked.leaf < 0)
    return s;
  const EmissiveGroup leaf   = scene.emissiveGroups[picked.leaf];
  const float         scaled = rand(seed) * float(leaf.count);
  const uint          bin    = min(uint(scaled), leaf.count - 1);
  EmissiveTriangle    t      = scene.emissiveTriangles[leaf.first + bin];
  if(scaled - float(bin) >= t.aliasProb)
    t = scene.emissiveTriangles[t.aliasIndex];
  if(!(t.weight > 0.0))
    return s;

  const GltfRenderNode      emitter = scene.renderNodes[t.renderNodeID];
  const GltfRenderPrimitive prim    = scene.renderPrimitives[t.renderPrimID];
  const uint3               idx     = getTriangleIndices(prim, int(t.triangleID));
  const float3              a       = mul(float4(getVertexPosition(prim, idx.x), 1.0), emitter.objectToWorld).xyz;
  const float3              ab      = mul(float4(getVertexPosition(prim, idx.y), 1.0), emitter.objectToWorld).xyz - a;
  const float3              ac      = mul(float4(getVertexPosition(prim, idx.z), 1.0), emitter.objectToWorld).xyz - a;
  const float               root    = sqrt(rand(seed));
  const float               second  = rand(seed);
  const float3              to      = a + ab * (root * (1.0 - second)) + ac * (root * second) - p;
  const float               d2      = dot(to, to);
  if(d2 <= GI_GLOW_NEAR * GI_GLOW_NEAR)
    return s;  // a ray's to meet
  const float  d       = sqrt(d2);
  const float3 dir     = to / d;
  float3       face    = cross(ab, ac);  // twice the area long; a mirroring instance turns it round
  face                 = determinant((float3x3)emitter.objectToWorld) < 0.0 ? -face : face;
  const float facing   = t.doubleSided != 0 ? abs(dot(face, dir)) : -dot(face, dir);
  const float received = dot(n, dir);
  if(!(facing > 0.0) || !(received > 0.0))
    return s;
  // the area it was picked from times the cosine it is seen at, over the chance of the pick
  const float share = picked.chance * (t.weight / leaf.weight);
  s.dir             = dir;
  s.light = t.radiance * (0.5 * facing * received / (d2 * share)) * M_1_PI
            * rayVisibility(p + n * offset, dir, d * 0.999 - offset, uint(SHADOW_RAY_INSTANCES));
  return s;
}

// The same light by the boxes the frame's own surfaces have it by (glow_lights.h.slang), near or far, over pi: for
// what a ray meets
float3 giGlowBoxes(float3 p, float3 n, float offset, inout uint seed)
{
  GltfScene*      scene  = pushConst.gltfScene;
  const GiEmitter picked = giPickEmitter(p, n, seed);
  if(picked.leaf < 0 || scene.emissiveGroups[picked.leaf].glow < 0)
    return float3(0.0);
  const int       first = scene.emissiveGroups[picked.leaf].glow;
  const uint      parts = scene.glowLights[first].parts;
  const GlowLight glow  = scene.glowLights[first + int(min(uint(rand(seed) * float(parts)), parts - 1))];
  const GlowSeen  seen  = glowSeen(glow, p, n, false);
  if(!(seen.light > 0.0))
    return float3(0.0);
  const float u  = rand(seed);
  const float v  = rand(seed);
  const float w  = rand(seed);
  float3      to = glowPoint(glow, p, float3(u, v, w)) - p;
  const float d  = length(to);
  to             = dot(to, n) > 0.0 ? to / d : seen.dir;
  return glow.radiance * (seen.light * dot(n, seen.dir) * float(parts) / picked.chance) * M_1_PI
         * rayVisibility(p + n * offset, to, max(d * 0.998 - offset, 0.0), uint(SHADOW_RAY_INSTANCES));
}

// ... and what of it the frame's surfaces do not have from the boxes themselves, those being too far (glowShare): lux
// facing `dir` at `p`, a place in the air, of one box picked by about what each brings. `offset`: how far from `p`
// its ray starts.
GiSample giGlowRest(float3 p, float offset, inout uint seed)
{
  GiSample        s     = {float3(0.0), float3(0.0, 1.0, 0.0)};
  GltfScene*      scene = pushConst.gltfScene;
  const float     scale = pushConst.frameInfo.rasterLightScale;
  float           sum   = 0.0;
  float           mine  = 0.0;
  int             box   = -1;
  float           u     = rand(seed);
  for(int i = 0; i < scene.numGlowLights; i++)
  {
    const GlowLight g  = scene.glowLights[i];
    const float3    to = g.center - p;
    const float     w  = (1.0 - glowShare(g, p, scale)) * g.power / max(dot(to, to), 1.0e-6);
    if(!(w > 0.0))
      continue;
    sum += w;
    const float share = w / sum;
    if(u < share)
    {
      u /= share;
      box  = i;
      mine = w;
    }
    else
      u = (u - share) / max(1.0 - share, 1.0e-6);
  }
  if(box < 0)
    return s;
  const GlowLight g    = scene.glowLights[box];
  const GlowSeen  seen = glowSeen(g, p, float3(0.0), true);
  if(!(seen.light > 0.0))
    return s;
  const float  a  = rand(seed);
  const float  b  = rand(seed);
  const float  c  = rand(seed);
  const float3 to = glowPoint(g, p, float3(a, b, c)) - p;
  const float  d  = length(to);
  s.dir           = seen.dir;
  s.light         = g.radiance * (seen.light * (1.0 - glowShare(g, p, scale)) * sum / mine)
            * rayVisibility(p + to / d * offset, to / d, max(d * 0.998 - offset, 0.0), uint(SHADOW_RAY_INSTANCES));
  return s;
}

// One light picked out of those offered, by what each would bring: a lone random number, used again for each
// offer. (Two of these, not arrays with a place for each: in the occlusion pass those came back with next to
// none of the lamps' light, with NVIDIA's driver 621.47, though the probes' pass had it all.)
struct GiPicked
{
  float3 light;
  float3 dir;
  float  dist;
  uint   mask;
  float  sum;
  float  weight;
  float  u;

  [mutating]
  void offer(float3 brings, float3 from, float far, uint sees)
  {
    const float w = max(brings.x, max(brings.y, brings.z));
    if(!(w > 0.0))
      return;
    sum += w;
    const float share = w / sum;
    if(u < share)
    {
      u /= share;
      weight = w;
      light  = brings;
      dir    = from;
      dist   = far;
      mask   = sees;
    }
    else
      u = (u - share) / max(1.0 - share, 1.0e-6);
  }

  // What of all those offered arrives at `p`, as the one picked stands for them
  float3 arrives(float3 p)
  {
    if(!(weight > 0.0))
      return float3(0.0);
    return light * (sum / weight) * rayVisibility(p, dir, dist, mask);
  }
};

// The light that reaches `p`, a surface of normal `n`, from the scene's lights but those close to it
// (GI_LAMP_NEAR), over pi. A ray to one sun and one to one lamp, each picked by what it would bring: the
// cost is the same for one lamp or a hundred, and the mean is all of them.
float3 giDirectLight(GltfRenderNode* node, float3 p, float3 n, float offset, inout uint seed)
{
  SceneFrameInfo* fi        = pushConst.frameInfo;
  GltfScene*      scene     = pushConst.gltfScene;
  const int       numLights = scene.numLights + (fi.rendererSunLight != 0 ? 1 : 0);
  GiPicked        sun       = {};
  GiPicked        lamp      = {};
  sun.u                     = rand(seed);
  lamp.u                    = rand(seed);
  for(int i = 0; i < numLights; i++)
  {
    GltfLight light = (i >= scene.numLights) ? makeSkySunLight(fi) : scene.lights[i];
    applySkySunLight(light, i, fi);
    if(node != nullptr && (node.unlit & light.litBit) != 0)
      continue;
    const bool         far     = light.type == LightType::eLightTypeDirectional;
    const LightContrib contrib = singleLightContribution(light, p, n);
    if(!far && contrib.distance < GI_LAMP_NEAR)
      continue;  // its bright spot: giLampSpot's
    const float3 arrives = contrib.intensity * max(dot(n, -contrib.incidentVector), 0.0) * evalIesFactor(scene, light, p);
    const float  dist    = far ? 1.0e30 : max(contrib.distance - light.radius, 0.0);
    const uint   mask    = light.shadowMask & uint(SHADOW_RAY_INSTANCES);
    if(far)
      sun.offer(arrives, -contrib.incidentVector, dist, mask);
    else
      lamp.offer(arrives, -contrib.incidentVector, dist, mask);
  }
  return (sun.arrives(p + n * offset) + lamp.arrives(p + n * offset)) * M_1_PI;
}

// What a matt surface at `p` sends back of the light on it: the lights', and what the probes know of the rest
float3 giBounce(GltfRenderNode* node, float3 albedo, float3 p, float3 n, float3 v, float offset, inout uint seed)
{
  SceneFrameInfo* fi    = pushConst.frameInfo;
  float3          light = giDirectLight(node, p, n, offset, seed);
  if(fi.rasterGlow != 0)
    light += giGlowBoxes(p, n, offset, seed);
  GiAround        about;
  about.light   = giNone();
  about.outside = 1.0;
  if(pushConst.probes != nullptr)
    about = giAround(pushConst.probes, pushConst.eye, p, n, v);
  float3          rest  = giIrradiance(about.light, n) * (1.0 - about.outside);
  if(about.outside > 0.0 && !hasFlag(fi.flags, SceneFrameInfoFlags::eSceneUseNoEnvironment))
    rest += getIBLDiffuse(texturesCube[HDR_DIFFUSE_INDEX], n, fi.envRotation, fi.envIntensity) * about.outside;
  return min(albedo, float3(GI_MAX_ALBEDO)) * (light + rest);
}

// The surface a ray ends at
struct GiHit
{
  GltfRenderNode* node = nullptr;  // null: the ground plane's
  int             instance = -1;   // the TLAS's, and the triangle there; -1: the ground plane's, or none
  uint            triangle = 0;
  float           t        = GI_TO_SKY;  // as a ray's four floats have it (above)
  float3          pos      = float3(0.0);
  float3          nrm      = float3(0.0);  // the shading normal, turned toward where the ray came from
  float3          albedo   = float3(0.0);
  float3          emissive = float3(0.0);
  float           offset   = 0.0;  // how far to step off it for a ray from it
};

// The surface a ray from `origin` along `dir` meets within `maxT`, of the TLAS's instances in `mask`.
// `spread`: how wide the cone it stands for is, for the mips the surface is read at.
GiHit giMeet(float3 origin, float3 dir, float maxT, uint mask, float spread, inout uint seed)
{
  SceneFrameInfo* fi  = pushConst.frameInfo;
  GiHit           h   = {};
  RayDesc         ray;
  ray.Origin    = origin;
  ray.Direction = dir;
  ray.TMin      = 0.0;
  ray.TMax      = maxT;
  RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
  q.TraceRayInline(g_tlas, RAY_FLAG_FORCE_NON_OPAQUE, mask, ray);
  while(q.Proceed())
  {
    if(q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE)
      continue;
    // a surface that lets half the light through or more is as if not there: glass, thin hair
    if(rayOpacity(q.CandidateInstanceIndex(), q.CandidateInstanceID(), q.CandidatePrimitiveIndex(),
                  q.CandidateTriangleBarycentrics(), dir) >= 0.5)
      q.CommitNonOpaqueTriangleHit();
  }
  const bool  hitScene = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
  const float t        = hitScene ? q.CommittedRayT() : maxT;

  // the ground plane, which is in no acceleration structure; where it fades, as often as it is there
  if(!hasFlag(fi.flags, SceneFrameInfoFlags::eSceneInfinitePlaneShadowCatcher))
  {
    const float tGround = infinitePlaneCrossing(origin, dir, t, fi);
    if(tGround > 0.0)
    {
      const float3 p = origin + dir * tGround;
      if(rand(seed) < groundFadeWeight(p, fi))
      {
        h.t      = tGround;
        h.pos    = p;
        h.nrm    = float3(0.0, 1.0, 0.0);
        h.albedo = fi.infinitePlaneBaseColor;
        h.offset = 1.0e-5 * max(1.0, max(abs(p.x), max(abs(p.y), abs(p.z))));
        return h;
      }
    }
  }
  if(!hitScene)
    return h;

  h.node     = pushConst.gltfScene->renderNodes + q.CommittedInstanceIndex();
  h.instance = int(q.CommittedInstanceIndex());
  h.triangle = q.CommittedPrimitiveIndex();
  const GltfRenderNode      n         = *h.node;
  const GltfRenderPrimitive primitive = pushConst.gltfScene->renderPrimitives[q.CommittedInstanceID()];
  GltfShadeMaterial         material  = pushConst.gltfScene->materials[max(0, n.materialID)];
  const float2              b         = q.CommittedTriangleBarycentrics();
  const HitState            hit = getHitState(primitive, float3(1.0 - b.x - b.y, b.x, b.y), n.worldToObject, n.objectToWorld,
                                              q.CommittedPrimitiveIndex(), dir);
  h.t      = t;
  h.pos    = hit.pos;
  h.offset = max(2.0 * hit.offsetDistance, 1.0e-5);
  if(!hit.frontFace && material.doubleSided == 0)
  {
    h.t = -t;
    return h;
  }
  MeshState mesh          = MeshState(hit.nrm, hit.tangent, hit.bitangent, hit.geonrm, hit.uv, false, hit.texelDensity * t * spread);
  mesh.baseColorVertexMul = hit.color;
  mesh.masks              = hit.masks;
  const PbrMaterial mat   = evaluateMaterial(material, mesh, allImages, allSamplers, pushConst.gltfScene->textureInfos);
  h.nrm                   = dot(hit.nrm, dir) > 0.0 ? hit.geonrm : hit.nrm;
  h.emissive = mat.emissive;
  if(material.hairFactor > 0.0 && material.hairStrands > 0.0 && material.hairRootWidth > 0.0)
  {
    // A wide ribbon stands for a porous layer. Only the light it intercepts can
    // scatter back towards nearby skin. The local lock colour includes dye and
    // root darkening. Keep the directional glint out of the diffuse bounce.
    const float along = hasVertexTexCoord(primitive, 0) ? abs(hit.uv[0].y - material.hairRootV) : 1.0;
    h.albedo = saturate(mat.baseColor) * hairLayer(material, along);
    return h;
  }
  // What it sends on of the light on it, as if all of it were matt: its colour, and what the gloss on it adds.
  // A metal's reflection is its colour's.
  const float  step       = (mat.ior2 - mat.ior1) / (mat.ior2 + mat.ior1);
  const float3 gloss      = EnvBRDFApprox2(min(step * step * mat.specularColor, float3(1.0)) * mat.specular, mat.roughness.x, dot(h.nrm, dir));
  h.albedo                = lerp(mat.baseColor * (1.0 - gloss) + gloss, mat.baseColor, mat.metallic);
  return h;
}

// What a ray from `origin` along `dir` brings back, and how far it went (a ray's four floats, above).
// `nearGlow`: an emitter farther than GI_GLOW_NEAR brings nothing, as giGlowLight has it. None brings anything
// where the emitters are among the frame's lights (SceneFrameInfo::rasterGlow).
float4 giTrace(float3 origin, float3 dir, float spread, bool nearGlow, inout uint seed)
{
  SceneFrameInfo* fi = pushConst.frameInfo;
  const GiHit     h  = giMeet(origin, dir, 1.0e6, uint(INSTANCE_MASK_OTHER), spread, seed);
  if(h.t >= GI_TO_SKY)
  {
    float3 sky = float3(0.0);
    if(!hasFlag(fi.flags, SceneFrameInfoFlags::eSceneUseNoEnvironment))
      sky = getIBLRadianceGGX(texturesCube[HDR_GLOSSY_INDEX], dir, dir, GI_SKY_BLUR, fi.envRotation, fi.envIntensity);
    return float4(sky, GI_TO_SKY);
  }
  if(h.t < 0.0)
    return float4(float3(0.0), h.t);
  const bool apart   = fi.rasterGlow != 0 || (nearGlow && h.t > GI_GLOW_NEAR);
  const bool sampled = apart && h.instance >= 0 && giGlowSampled(uint(h.instance), h.triangle);
  return float4((sampled ? float3(0.0) : h.emissive) + giBounce(h.node, h.albedo, h.pos, h.nrm, -dir, h.offset, seed), h.t);
}

// A point of the bright spot a lamp throws on what is within GI_LAMP_NEAR of it
struct GiSpot
{
  float3 pos;
  float3 nrm;
  float3 sends;  // the radiance it sends all about, times the area it stands for; 0: there is none
  float  offset;
};

// ... one for a place `p` to be lit by: of a lamp picked by how much it could bring there, where a ray
// out of it lands. `n`: the normal of the surface there, 0 for a probe's.
GiSpot giLampSpot(float3 p, float3 n, inout uint seed)
{
  GltfScene* scene = pushConst.gltfScene;
  GiSpot     s     = {float3(0.0), float3(0.0), float3(0.0), 0.0};
  float      sum   = 0.0;
  float      mine  = 0.0;
  int        lamp  = -1;
  float      u     = rand(seed);
  for(int i = 0; i < scene.numLights; i++)
  {
    const GltfLight light = scene.lights[i];
    const float3    to    = light.position - p;
    if(light.type == LightType::eLightTypeDirectional || dot(to, n) < -GI_LAMP_NEAR)
      continue;
    const float w = light.intensity * max(light.color.x, max(light.color.y, light.color.z)) / (dot(to, to) + GI_LAMP_NEAR * GI_LAMP_NEAR);
    if(!(w > 0.0))
      continue;
    sum += w;
    const float share = w / sum;
    if(u < share)
    {
      u /= share;
      lamp = i;
      mine = w;
    }
    else
      u = (u - share) / max(1.0 - share, 1.0e-6);
  }
  if(lamp < 0)
    return s;

  // a way out of it, any alike: over the ball, or its cone
  const GltfLight light = scene.lights[lamp];
  const bool      cone  = light.type == LightType::eLightTypeSpot;
  const float3    axis  = cone ? light.direction : float3(0.0, 1.0, 0.0);
  const float     least = cone ? cos(light.outerAngle) : -1.0;
  const float     c     = lerp(least, 1.0, rand(seed));
  const float     turn  = 2.0 * M_PI * rand(seed);
  const float     side  = sqrt(saturate(1.0 - c * c));
  float3          a, b;
  orthonormalBasis(axis, a, b);
  const float3 dir = side * cos(turn) * a + side * sin(turn) * b + c * axis;
  // (from its bulb's surface, where a shadow ray to it ends: its fitting may be round it)
  const GiHit h = giMeet(light.position + dir * light.radius, dir, GI_LAMP_NEAR, light.shadowMask & uint(SHADOW_RAY_INSTANCES), 0.1, seed);
  if(h.t < 0.0 || h.t >= GI_LAMP_NEAR || (h.node != nullptr && (h.node.unlit & light.litBit) != 0))
    return s;
  const LightContrib contrib = singleLightContribution(light, h.pos, h.nrm);
  const float        facing  = dot(h.nrm, -contrib.incidentVector);
  if(!(facing > 0.0) || contrib.distance >= GI_LAMP_NEAR)
    return s;
  // the area there that the way stands for has the cosine under it that the light on it has over it
  const float area = contrib.distance * contrib.distance * 2.0 * M_PI * (1.0 - least) * (sum / mine);
  s.pos            = h.pos;
  s.nrm            = h.nrm;
  s.offset         = h.offset;
  s.sends = contrib.intensity * evalIesFactor(scene, light, h.pos) * min(h.albedo, float3(GI_MAX_ALBEDO)) * (area * M_1_PI);
  return s;
}

// What spot `s` sends to `p`, from which `dir` is the way there: its radiance times how much of what `p`
// sees it fills. `offset`: how far from `p` its ray starts.
float3 giSpotLight(GiSpot s, float3 p, float offset, out float3 dir)
{
  const float3 to = s.pos - p;
  const float  d  = max(length(to), 1.0e-6);
  dir             = to / d;
  const float facing = -dot(s.nrm, dir);
  if(!(facing > 0.0) || all(s.sends == 0.0))
    return float3(0.0);
  // (a place right by it is lit by its lamp, far more: the one point that stands for the whole spot
  // must not be a speck there)
  return s.sends * (facing / max(d * d, 0.0625)) * rayVisibility(p + dir * offset, dir, d - 2.0 * offset - s.offset, uint(SHADOW_RAY_INSTANCES));
}

#endif
