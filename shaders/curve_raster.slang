// One thread per parent segment and copy. Bind just the deformed input
// and the visibility target, with their actual ranges.
#include "curve_offset.h.slang"

struct CurveProjection
{
  float4x4 clip;
  float2 jitter, widths;
  uint2 extent;
  uint segments, steps;
};
[[vk::push_constant]] ConstantBuffer<CurveProjection> pc;
[[vk::binding(0,0)]] StructuredBuffer<float> points;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> samples;

float3 pointAt(uint i)
{
  return float3(points[3*i], points[3*i+1], points[3*i+2]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
  if(id.x >= pc.segments)
    return;
  const uint parent = id.x / pc.steps;
  const uint first = id.x + parent;
  const float t0 = float(id.x % pc.steps) / pc.steps;
  const float t1 = t0 + rcp(float(pc.steps));
  float4 unused;
  const float3 p0 = pointAt(first) + curveOffset(float2(parent, 0), t0, id.y, pc.clip, unused);
  const float3 p1 = pointAt(first + 1) + curveOffset(float2(parent, 0), t1, id.y, pc.clip, unused);
  const float4 ca = mul(float4(p0, 1), pc.clip);
  const float4 cb = mul(float4(p1, 1), pc.clip);
  if(!all(isfinite(ca)) || !all(isfinite(cb)) || min(ca.w, cb.w) <= 0.0001)
    return;
  const float2 start = (ca.xy / ca.w + 1) * (float2(pc.extent) * 0.5) - pc.jitter;
  const float2 delta = (cb.xy / cb.w - ca.xy / ca.w) * (float2(pc.extent) * 0.5);
  const float tMid = 0.5 * (t0 + t1);
  const float scale = length(float3(pc.clip[0][1], pc.clip[1][1], pc.clip[2][1])) * pc.extent.y / (ca.w + cb.w);
  const float width = lerp(pc.widths.x, pc.widths.y, tMid*tMid*tMid) * scale;
  // Sweep along the longer screen axis on a 2x2 grid. Round caps avoid
  // gaps at bends. Bound both loops even when crossing the near plane.
  const bool swapXY = abs(delta.y) > abs(delta.x);
  const float2 a = 2 * (swapXY ? start.yx : start);
  const float2 d = 2 * (swapXY ? delta.yx : delta);
  const int2 extent = 2 * int2(swapXY ? pc.extent.yx : pc.extent);
  const float radius = clamp(width * 20.0, 0.08, id.y == 0 ? 1.0 : 0.68);
  if(any(abs(d) > 512.0) || any(a < -514.0) || any(a > float2(extent) + 514.0))
    return;
  const int lo = max(0, int(ceil(min(a.x, a.x+d.x) - radius - 0.5)));
  const int hi = min(extent.x-1, int(floor(max(a.x, a.x+d.x) + radius - 0.5)));
  if(lo > hi || hi - lo > 512)
    return;

  const float3 axis = normalize(float3(pc.clip[0][3], pc.clip[1][3], pc.clip[2][3])
                             + 0.0001 * float3(pc.clip[0][2], pc.clip[1][2], pc.clip[2][2]));
  const float z0 = dot(p0 - pointAt(0), axis) * 0.01;
  const float dz = dot(p1 - p0, axis) * 0.01;
  const uint tag = id.x + id.y * pc.segments;
  const float invLen = rcp(max(dot(d,d), 1.e-10));
  for(int x = lo; x <= hi; ++x)
  {
    const float dx = float(x) + 0.5 - a.x;
    const float mid = a.y + d.y * saturate(abs(d.x) > 1.e-6 ? dx / d.x : 0);
    const int base = int(floor(mid));
    [unroll]
    for(int y = base-1; y <= base+1; ++y)
    {
      const float2 v = float2(dx, float(y) + 0.5 - a.y);
      const float t = saturate(dot(v,d) * invLen);
      const float2 diff = v - t*d;
      if(y < 0 || y >= extent.y || dot(diff,diff) > radius*radius)
        continue;
      const float4 clip = lerp(ca, cb, t);
      if(clip.z < 0 || clip.z > clip.w)
        continue;
      const uint2 p = swapXY ? uint2(y,x) : uint2(x,y);
      if(any(p >= 2u * pc.extent))
        continue;
      const uint slot = ((p.y >> 1)*pc.extent.x + (p.x >> 1))*4 + (p.y & 1)*2 + (p.x & 1);
      const uint depth = uint(saturate(0.5 + z0 + dz*t) * 1022);
      uint previous;
      InterlockedMin(samples[slot], (depth << 22) | tag, previous);
    }
  }
}
