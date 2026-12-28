float3 followerNoise(uint seed)
{
  uint3 h = seed * uint3(2654435761u, 2246822519u, 3266489917u);
  h = (h ^ (h >> 16)) * 2246822519u;
  return float3((h ^ (h >> 13)) & 65535u) * (2.0 / 65535.0) - 1.0;
}

float3 curveOffset(float2 key, float t, uint instanceID, float4x4 objectToWorld, out float4 detail)
{
  detail = float4(0);
  if(instanceID == 0)
    return float3(0);
  // Preserve the first two curves. Each subsequent pair has its own seed
  // range, so adjacent parents never repeat the same spray of fibres.
  const uint pair = (instanceID - 1u) >> 1;
  const uint seed = (uint(key.x) + pair * 65536u) * 4u + ((instanceID - 1u) & 1u) * 2u + 2u;
  const float bow = 4.0 * t * (1.0 - t);
  const float spread = pair == 0 ? 0.175 : 0.36;
  const float3 fan = followerNoise(seed);
  const float3 arc = followerNoise(seed + 1u);
  // Differentiate the very same curve used for position. UV1.y is dt/ds
  // in inverse centimetres. Remove the uniform scale from the head transform.
  const float3 slope = (0.26 * fan + spread * (4.0 - 8.0 * t) * arc) * key.y;
  const float scale = max(length(objectToWorld[0].xyz), 1e-6);
  detail.xyz = mul(float4(slope, 0), objectToWorld).xyz / scale;
  detail.w = followerNoise(seed + 0x9e3779b9u).x;
  return (0.04 + 0.26 * t) * fan + (spread * bow) * arc;
}
