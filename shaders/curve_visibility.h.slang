// The camera path works on the simulation's points. The existing per-parent
// shading records are fetched only after visibility, never expanded for copies.
struct CurveSpan
{
  float3 a, b;
  float4 clipA, clipB;
  float2 start, delta;
  float3 offA, offB;
  float width;
};

CurveSpan curveSpan(uint segment, uint copy)
{
  const uint steps = pushConst.curveSteps;
  const uint parent = segment / steps;
  const uint first = segment + parent;
  const float t0 = float(segment % steps) / steps;
  const float t1 = t0 + rcp(float(steps));
  const float4x4 world = pushConst.gltfScene->renderNodes[pushConst.renderNodeID].objectToWorld;
  const float4x4 vp = pushConst.frameInfo.viewProjMatrix;
  CurveSpan s;
  float4 unused;
  s.offA = curveOffset(float2(parent, 0), t0, copy, world, unused);
  s.offB = curveOffset(float2(parent, 0), t1, copy, world, unused);
  s.a = mul(float4(pushConst.curvePoints[first] + s.offA, 1), world).xyz;
  s.b = mul(float4(pushConst.curvePoints[first + 1] + s.offB, 1), world).xyz;
  s.clipA = mul(float4(s.a, 1), vp);
  s.clipB = mul(float4(s.b, 1), vp);
  const float2 size = float2(pushConst.curveExtent);
  s.start = (s.clipA.xy / s.clipA.w + 1) * (size * 0.5);
  s.delta = (s.clipB.xy / s.clipB.w + 1) * (size * 0.5) - s.start;
#ifdef HAS_DLSS_MOTION
  s.start -= pushConst.frameInfo.jitter;
#endif
  const GltfShadeMaterial mat = pushConst.gltfScene->materials[pushConst.materialID];
  const float t = abs((t0 + t1) * 0.5 - mat.hairRootV);
  const float projected = length(float3(vp[0][1], vp[1][1], vp[2][1])) * size.y / max(s.clipA.w + s.clipB.w, 1.e-6);
  s.width = lerp(mat.hairRootWidth, mat.hairTipWidth, t*t*t) * length(world[0].xyz) * projected;
  return s;
}

static const uint kSegmentMask = 0x003fffff;
static const uint kNoCurve = 0xffffffffu;

struct CurvePixel
{
  VertexOutput v;
  float depth;
  float coverage;
  uint triangle;
  float3 bary;
  float4 tint;
};

CurvePixel curvePixel(float4 position, bool depthOnly)
{
  // Quad helpers at an odd render extent can fall outside the allocation.
  const uint2 pixel = min(uint2(position.xy), pushConst.curveExtent - 1u);
  const uint base = (pixel.y * pushConst.curveExtent.x + pixel.x) * 4;
  uint keys[4];
  uint nearest = kNoCurve;
  uint count = 0;
  [unroll]
  for(uint i = 0; i < 4; ++i)
  {
    keys[i] = pushConst.curveSamples[base+i];
    nearest = min(nearest, keys[i]);
    count += keys[i] != kNoCurve ? 1 : 0;
  }
  // Leave the background available under partially covered edge pixels.
  if(count == 0 || (depthOnly && count < 4))
  {
    discard;
    return (CurvePixel)0;
  }
  const uint id = nearest & kSegmentMask;
  const uint segment = id % pushConst.curveSegments;
  const uint copy = id / pushConst.curveSegments;
  const CurveSpan s = curveSpan(segment, copy);
  const float u = saturate(dot(position.xy - s.start, s.delta) / max(dot(s.delta, s.delta), 1.e-8));
  const float t = u * s.clipA.w / lerp(s.clipB.w, s.clipA.w, u);
  const float4 clip = lerp(s.clipA, s.clipB, t);
  const GltfRenderPrimitive prim = pushConst.gltfScene->renderPrimitives[pushConst.renderPrimID];
  const float4x4 world = pushConst.gltfScene->renderNodes[pushConst.renderNodeID].objectToWorld;
  CurvePixel hit = {};
  hit.depth = saturate(clip.z / clip.w);
  hit.coverage = float(count)*0.25;
  hit.triangle = 2*segment;
  hit.bary = float3(1-t, 0, t);
  hit.v.position = position;
  hit.v.position.z = hit.depth;
  hit.v.worldPos = lerp(s.a, s.b, t);
  hit.v.hairOwn = saturate(s.width / (copy != 0 ? 0.68 : 1.0));
  const uint3 idx = getTriangleIndices(prim, int(hit.triangle));
#ifdef HAS_DLSS_MOTION
  hit.v.currClipUnjit = clip;
  float3 local = lerp(pushConst.curvePoints[segment + segment / pushConst.curveSteps],
                      pushConst.curvePoints[segment + segment / pushConst.curveSteps + 1], t);
  if(pushConst.prevVertexPositions != nullptr)
  {
    float3* prev = pushConst.prevVertexPositions[pushConst.renderPrimID];
    if(prev != nullptr)
      local = lerp(prev[idx.x], prev[idx.z], t);
  }
  const float4x4 oldWorld = pushConst.prevRenderNodeObjectToWorld != nullptr ?
      pushConst.prevRenderNodeObjectToWorld[pushConst.renderNodeID] : world;
  hit.v.prevClipUnjit = mul(mul(float4(local + lerp(s.offA, s.offB, t), 1), oldWorld), pushConst.frameInfo.prevMVP);
#endif
  if(!depthOnly)
  {
    // Share one lighting evaluation across samples. Mix the four fibres'
    // pigmentation and exposure, preserving the front fibre's orientation.
    [unroll]
    for(uint i = 0; i < 4; ++i)
      if(keys[i] != kNoCurve)
      {
        const uint other = (keys[i] & kSegmentMask) % pushConst.curveSegments;
        const uint3 corners = getTriangleIndices(prim, int(2*other));
        hit.tint += getInterpolatedVertexColor(prim, corners, hit.bary);
      }
    hit.tint /= float(count);
    float4 a, b;
    followerOffset(idx.x, copy, world, a);
    followerOffset(idx.z, copy, world, b);
    hit.v.fibreDetail = lerp(a, b, t);
  }
  return hit;
}
