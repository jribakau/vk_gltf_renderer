#ifndef SCENE_RAYS_H
#define SCENE_RAYS_H

// How much of a ray gets through the scene, by the path tracer's opacity. Shared by the rasterizer's
// shadows and occlusion (raster_rays.h.slang) and its probes (gi_probes.slang). Reads the including
// shader's g_tlas and what surface_opacity.h.slang reads.

// How much of a ray from `origin` along `dir` gets past the scene within `maxT`: 0 at an opaque hit,
// the product of (1 - opacity) over the alpha-tested ones (lash and hair cards, cutouts) otherwise,
// so their shadows are soft and need no noise. The path tracer's any-hit opacity (getOpacity).
// A ray through a hair's cards meets dozens of them, each an opacity fetch: the walk stops once
// less than 1/64 gets through (as blocked), or after RAY_VISIBILITY_MAX_CANDIDATES cards (with what
// has got through so far), so a hair's fragments cost a bounded number of fetches per ray.
static const int RAY_VISIBILITY_MAX_CANDIDATES = 8;

// How much of the light a hit stops: the path tracer's opacity, less what a transmitting surface
// (KHR_materials_transmission: a cornea, the eye's moisture) lets through, as the sun's shadow map
// takes it (fragmentShadowMain). Without that, the eye inside its shell saw nothing but the shell
// and went black.
// `dir` is the ray's in the world: a woven cutout's opacity depends on it.
float rayOpacity(uint instance, uint primitive, uint triangle, float2 b, float3 dir)
{
  const GltfRenderNode renderNode = pushConst.gltfScene->renderNodes[instance];
  const float transmission = pushConst.gltfScene->materials[max(0, renderNode.materialID)].transmissionFactor;
  return getOpacity(renderNode, pushConst.gltfScene->renderPrimitives[primitive], int(triangle), float3(1.0 - b.x - b.y, b.x, b.y),
                    mul(float4(dir, 0.0), renderNode.worldToObject).xyz)
         * (1.0 - transmission);
}

// How much a strand of hair stops of the light that goes through it on its way to something. A ray meets the few wide
// ones that stand in for all (rs::SubmeshUse), so each is a layer of the hair: light comes a few of them deep, less and
// less of it, and doesn't end at the first.
static const float HAIR_LAYER = 0.4;

float hairLayer(uint instance)
{
  const int m = max(0, pushConst.gltfScene->renderNodes[instance].materialID);
  return pushConst.gltfScene->materials[m].hairFactor > 0.0 && pushConst.gltfScene->materials[m].hairRootWidth > 0.0 ? HAIR_LAYER : 1.0;
}

// `mask`: the TLAS instances it can meet (shaderio.h INSTANCE_MASK_*)
float rayVisibility(float3 origin, float3 dir, float maxT, uint mask)
{
  RayDesc ray;
  ray.Origin    = origin;
  ray.Direction = dir;
  ray.TMin      = 0.0;
  ray.TMax      = maxT;
  RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
  // every hit a candidate, so a transmitting surface built opaque into the BLAS is tested too; the
  // first one that stops the ray still ends the search
  q.TraceRayInline(g_tlas, RAY_FLAG_FORCE_NON_OPAQUE, mask, ray);
  float transmit   = 1.0;
  int   candidates = 0;
  while(q.Proceed())
  {
    if(q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE)
      continue;
    const float opacity = rayOpacity(q.CandidateInstanceIndex(), q.CandidateInstanceID(), q.CandidatePrimitiveIndex(),
                                     q.CandidateTriangleBarycentrics(), dir) * hairLayer(q.CandidateInstanceIndex());
    if(opacity >= 0.999)
    {
      q.CommitNonOpaqueTriangleHit();  // the search ends here (RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH)
      continue;
    }
    transmit *= 1.0 - opacity;
    if(transmit < 1.0 / 64.0)
    {
      q.Abort();
      return 0.0;
    }
    if(++candidates >= RAY_VISIBILITY_MAX_CANDIDATES)
    {
      q.Abort();
      return transmit;
    }
  }
  return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? 0.0 : transmit;
}

#endif
