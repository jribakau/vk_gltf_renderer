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

// Each intersection covers one layer. The taper and overlap of the actual
// ribbons already account for density. Only absorption varies here.
static const float HAIR_LAYER = 0.4;

float hairLayer(GltfShadeMaterial mat, float along)
{
  const float3 sigma = lerp(mat.hairRootSigma, mat.hairTipSigma, smoothstep(0.04, 1.0, along));
  const float absorption = dot(sigma, float3(0.2126, 0.7152, 0.0722));
  return HAIR_LAYER * lerp(0.50, 1.0, smoothstep(0.025, 0.42, absorption));
}

// GI surface selection uses the material opacity. Visibility rays also
// accumulate the fraction intercepted by each hair layer they cross.
float rayOpacity(uint instance, uint primitive, uint triangle, float2 b, float3 dir, bool visibility = false)
{
  const GltfRenderNode renderNode = pushConst.gltfScene->renderNodes[instance];
  const GltfShadeMaterial mat = pushConst.gltfScene->materials[max(0, renderNode.materialID)];
  const GltfRenderPrimitive prim = pushConst.gltfScene->renderPrimitives[primitive];
  const float3 bary = float3(1.0 - b.x - b.y, b.x, b.y);
  const float opacity = getOpacity(renderNode, prim, int(triangle), bary, mul(float4(dir, 0.0), renderNode.worldToObject).xyz)
                        * (1.0 - mat.transmissionFactor);
  if(!visibility || mat.hairFactor <= 0.0 || mat.hairRootWidth <= 0.0)
    return opacity;
  if(mat.hairStrands <= 0.0)
    return opacity * HAIR_LAYER;

  float along = 1.0;
  if(hasVertexTexCoord(prim, 0))
  {
    const uint3 indices = getTriangleIndices(prim, int(triangle));
    const float2 uv = getInterpolatedVertexTexCoord(prim, 0, indices, bary);
    along = abs(uv.y - mat.hairRootV);
  }
  return opacity * hairLayer(mat, along);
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
                                     q.CandidateTriangleBarycentrics(), dir, true);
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
