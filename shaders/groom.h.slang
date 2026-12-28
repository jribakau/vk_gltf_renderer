// A strip per fibre. Instance prefixes are nested, so a change of quality
// never changes the seed, root or simulation of a surviving fibre.
struct GroomVertex
{
  float4 position : SV_Position;
  noperspective float3 footprint; // signed distance and radius in pixels, fade
  float3 radiance;
#ifdef HAS_DLSS_MOTION
  float2 velocity;
#endif
};

// Deal successive strands across the asset's contiguous locks, even for
// non-power-of-two source counts. The last row has only the longer bins.
uint groomParent(uint index, uint count)
{
  const uint bins = 127;
  const uint bin = index % bins;
  return bin * (count / bins) + min(bin, count % bins) + index / bins;
}

// Six directional transmissions through the fitted rest volume. These
// rotate with the head, independently of the simulated fibre tangent.
struct LockLight
{
  float3 positive;
  float3 negative;
};

LockLight lockLight(uint bits)
{
  LockLight beam;
  const uint3 pairs = bits.xxx >> uint3(0,10,20);
  beam.positive = float3(pairs & 31u) / 31.0;
  beam.negative = float3((pairs >> 5) & 31u) / 31.0;
  return beam;
}

float lightReach(LockLight beam, float3 d)
{
  const float3 access = lerp(beam.negative,beam.positive,step(0.0,d));
  return dot(d*d,access);
}

float3 groomLight(float3 P, float3 T, float2 pixel, float3 dye, float3 local, LockLight beam, float seed, out float visible)
{
  const GltfShadeMaterial mat = pushConst.gltfScene->materials[pushConst.materialID];
  const float spread = max(0.075, 0.53 * mat.hairLongitudinal);
  const float3 V = normalize(pushConst.frameInfo.viewInv[3].xyz - P);
  const float3x3 world = (float3x3)pushConst.gltfScene->renderNodes[pushConst.renderNodeID].objectToWorld;
  const float3 eyeDir = normalize(mul(world,V));
  visible = lightReach(beam,eyeDir);
  const uint unlit = pushConst.gltfScene->renderNodes[pushConst.renderNodeID].unlit;
  uint* row = pushConst.lightClusters + fragmentCluster(pixel, P) * LC_STRIDE;
  float3 result = dye * (0.04 + 0.14 * beam.positive.y);
  const float3 pale = sqrt(dye);
  // A soft head blocker for lamps behind the face. The rest-volume bake
  // covers fibres only. Head-space positions are in centimetres.
  const float3 invRadius = 1.0 / float3(7.5, 10.1, 9.6);
  const float3 head = (local - float3(0, 7.1, 1.0)) * invRadius;
  const float3 N = normalize(head);
  const float top = smoothstep(-0.09,0.68,N.y);
  // Overlapping locks share the broad turn over the crown. Keep the
  // geometric tangent for the ribbon and the original visibility for depth.
  const float blend = smoothstep(0.22,0.61,N.y) * smoothstep(0.10,0.42,abs(N.x))
                    * (1.0 - smoothstep(0.12,0.61,N.z));
  const float3 flow = normalize(mul(float3(N.y,-N.x,0.0),world) + 1e-8);
  // Let stray fibres crossing the comb direction keep their own glint.
  const float alignment = dot(flow,T);
  const float follow = 0.72 * blend * smoothstep(0.0,0.38,abs(alignment));
  T = normalize(lerp(T, alignment < 0 ? -flow : flow, follow));
  const float tv = clamp(dot(T,V), -1.0, 1.0);
  const float cv = sqrt(saturate(1.0 - tv*tv));
  for(uint j = 1; j <= row[0]; ++j)
  {
    const int i = int(row[j]);
    if(i >= LC_GLOW)
      continue;
    GltfLight light = (i >= pushConst.gltfScene.numLights) ? makeSkySunLight(pushConst.frameInfo) : pushConst.gltfScene.lights[i];
    applySkySunLight(light, i, pushConst.frameInfo);
    if((light.litBit & unlit) != 0u)
      continue;
    const float3 dir = light.type == LightType::eLightTypeDirectional ? -light.direction : normalize(light.position - P);
    const LightContrib source = singleLightContribution(light, P, dir);
    const float3 L = -source.incidentVector;
    const float tl = clamp(dot(T,L), -1.0, 1.0);
    const float cl = sqrt(saturate(1.0 - tl*tl));
    const float front = saturate(0.5 + 0.5 * (dot(L,V) - tl*tv) / max(0.065, cl*cv));
    // Longitudinal lobes for reflection and dyed light passing through a fibre.
    const float h = (tl+tv) * rsqrt(max(0.08, 2.0*(1.0+tl*tv+cl*cv)));
    const float3 angle = (h + float3(0.078,-0.039,-0.117) + 0.018*seed) / (spread*float3(1,0.73,1.85));
    const float3 lobe = exp2(-0.72135*angle*angle);
    const float3 localLight = normalize(mul(world,L));
    const float3 ray = normalize(localLight*invRadius);
    const float3 nearest = head + max(0.0,-dot(head,ray))*ray;
    const float clear = smoothstep(0.78,1.08,length(nearest));
    const float above = saturate(localLight.y*1.6);
    const float wrap = saturate(0.47+0.58*dot(N,localLight));
    const float reach = lerp(lightReach(beam,localLight),wrap*0.83,0.68*blend) * clear;
    const float reflection = (0.024 * mat.hairSpecular / spread) * (0.09 + 0.91*front*front) * lobe.x;
    const float3 through = 0.068 * pale * (1-front)*(1-front) * lobe.y;
    const float3 internal = 0.20 * dye * (0.26+0.74*front) * lobe.z;
    const float3 direct = 0.14*dye*wrap + reflection + through + internal;
    const float3 bounce = 0.42*dye*pale*(sqrt(reach)-reach);
    // Wide softbox response above a curved bundle. The upward and
    // outward transmission shape it independently of the narrow glint.
    const float3 halfDir = V + normalize(L + float3(0,0.45,0));
    const float halfTilt = dot(T,halfDir) * rsqrt(max(dot(halfDir,halfDir),0.01)) + 0.036*seed;
    const float soft = exp2(-(11.0 - 2.0*blend)*halfTilt*halfTilt);
    const float crown = above * top * wrap * (0.23 + 0.77*sqrt(lerp(beam.positive.y,0.80,0.76*blend)));
    float3 sheen = 0.097 * mat.hairSpecular * soft * crown * float3(1.0,0.91,0.87);
    const float rim = (1.0-top) * (1-front)*(1-front);
    const float grazing = 1.0-saturate(dot(N,eyeDir));
    sheen += (0.042 * mat.hairSpecular * reach * lobe.x * rim * grazing) * float3(0.90,0.94,1.0);
    result += source.intensity * (cl * (reach*direct*(0.61+0.42*top) + bounce) + sheen);
  }
  return result * (0.72 + 0.20*seed);
}

[shader("vertex")]
GroomVertex vertexGroom(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
  const uint steps = pushConst.curveSteps;
  const uint parents = pushConst.curveSegments / steps;
  // Draw generated fibres as the underlayer. Keep the authored centre
  // lines on top even at the highest count so the locks stay distinct.
  const bool solid = pushConst.blendPass == int(RasterBlendPass::eRasterBlendSolid);
  const uint id = solid ? instanceID : pushConst.curveExtent.x - 1u - instanceID;
  const uint parent = groomParent(id % parents, parents);
  const uint copy = id / parents;
  const uint subdivisions = pushConst.curveExtent.y;
  const uint station = vertexID >> 1;
  const uint span = min(station / subdivisions, steps-1);
  const float u = float(station - span*subdivisions) / subdivisions;
  const float t = (span+u) / steps;
  const uint k = parent*(steps+1) + span;
  const float3 a = pushConst.curvePoints[k], b = pushConst.curvePoints[k+1];
  const float3 before = pushConst.curvePoints[k - min(span,1u)];
  const float3 after = pushConst.curvePoints[k + min(steps-span,2u)];
  const float3 chord = b-a;
  const float len = max(1e-6, length(chord));
  const float3 m = normalize(b-before+1e-8)*len - chord;
  const float3 n = chord - normalize(after-a+1e-8)*len;
  const float3 bend = lerp(m,n,u);
  const float3 local = lerp(a,b,u) + u*(1.0-u)*bend;
  const float3 tangent = (chord + (1.0-2.0*u)*bend + u*(1.0-u)*(n-m)) / len;

  const GltfRenderPrimitive prim = pushConst.gltfScene->renderPrimitives[pushConst.renderPrimID];
  const uint3 idx = getTriangleIndices(prim, int(2*(parent*steps+span)));
  const float4 tint = getInterpolatedVertexColor(prim, idx, float3(1-u,0,u));
  const GltfShadeMaterial mat = pushConst.gltfScene->materials[pushConst.materialID];
  const float4x4 world = pushConst.gltfScene->renderNodes[pushConst.renderNodeID].objectToWorld;
  const float4x4 vp = pushConst.frameInfo.viewProjMatrix;
  const float speed = lerp(prim.vertexBuffer.texCoord1[idx.x].y, prim.vertexBuffer.texCoord1[idx.z].y, u);
  float4 detail;
  // Keep the generated fibres close enough to read as part of the parent lock.
  const float spread = copy <= 2 ? 0.46 : 0.79;
  const float3 offset = spread * curveOffset(float2(parent,speed),t,copy,world,detail);
  detail.xyz *= spread;
  const float3 P = mul(float4(local+offset,1),world).xyz;
  const float3 T = normalize(normalize(mul(float4(tangent+1e-8,0),world).xyz) + detail.xyz);
  const float4 clip = mul(float4(P,1),vp);
  const float4 deriv = mul(float4(T,0),vp);
  const float2 size = pushConst.frameInfo.imageSize;
  const float2 axis = (deriv.xy * clip.w - clip.xy * deriv.w) * size;
  const float2 perp = float2(-axis.y,axis.x) * rsqrt(max(dot(axis,axis),1e-12));
  const float2 pixel = saturate(0.5 + 0.5 * clip.xy / max(clip.w,1e-6))*size;
  const float px = length(float3(vp[0][1],vp[1][1],vp[2][1])) * size.y * 0.5 / max(clip.w,1e-6);
  const float3 seed = followerNoise(parent + 65536u*copy + 733u);
  const float taper = smoothstep(0.0, 0.275+0.14*seed.y, 1.0-t);
  const float width = lerp(mat.hairTipWidth, mat.hairRootWidth, taper) * (1.0 + 0.24*seed.x);
  const float layers = float(pushConst.curveExtent.x) / parents;
  // The first two followers thicken the lock, the next pair breaks up
  // its boundary. Share the projected width while retaining a fine taper.
  const float extras = max(0.0, layers-1.0);
  const float share = copy == 0 ? 1.0 : (copy <= 2 ? 0.46 : 0.24);
  const float total = min(1.0,layers) + 0.46*min(2.0,extras) + 0.24*max(0.0,extras-2.0);
  const float weight = 9.2 * share / max(0.8,total);
  const float radius = min(8.0, 0.5 * width * length(world[0].xyz) * px * clamp(weight,1.0,5.0));
  const float edge = (radius+0.56) * ((vertexID & 1u) != 0 ? 1.0 : -1.0);
  // Below full density, let each strand cover some of its missing neighbours.
  // Above it, preserve fine edges by sharing opacity across the extra fibres.
  const float coverage = min(1.0, weight);
  const float fade = smoothstep(0.0,0.068+0.02*seed.x,t) * smoothstep(0.0,0.065,1.0-t);
  GroomVertex output;
  LockLight beam;
  beam.positive = beam.negative = tint.aaa;
  if(prim.vertexBuffer.masks != nullptr)
  {
    const LockLight begin = lockLight(prim.vertexBuffer.masks[idx.x]);
    const LockLight end = lockLight(prim.vertexBuffer.masks[idx.z]);
    beam.positive = lerp(begin.positive,end.positive,u);
    beam.negative = lerp(begin.negative,end.negative,u);
  }
  float visible;
  output.radiance = groomLight(P,T,pixel,mat.pbrBaseColorFactor.rgb*tint.rgb*(1.0+0.1*detail.w),local,beam,seed.z,visible);
  // Only occluded fibres buried inside a lock can close off its interior.
  // Leave flyaways, translucent edges and tapered tips in the blend pass.
  // A fixed variation by strand keeps adjacent hairs from all changing
  // layers on the same line as the view rotates.
  const float interior = 1.0 - smoothstep(0.16,0.61,visible + 0.085*seed.y);
  const float amount = solid ? interior : coverage*(0.26 + 0.74*sqrt(visible));
  output.footprint = float3(edge,radius,fade*amount);
  output.position = clip;
#ifdef HAS_DLSS_MOTION
  float3 old = local;
  if(pushConst.prevVertexPositions != nullptr)
  {
    float3* prev = pushConst.prevVertexPositions[pushConst.renderPrimID];
    if(prev != nullptr)
      old += lerp(prev[idx.x]-a,prev[idx.z]-b,u);
  }
  const float4x4 oldWorld = pushConst.prevRenderNodeObjectToWorld != nullptr ?
      pushConst.prevRenderNodeObjectToWorld[pushConst.renderNodeID] : world;
  const float4 was = mul(mul(float4(old+offset,1),oldWorld),pushConst.frameInfo.prevMVP);
  output.velocity = clip.w * was.w > 1e-8 ? calculateMotionVector(clip,was,size) : float2(0);
  output.position.xy -= pushConst.frameInfo.jitter * (2.0/size) * clip.w;
#endif
  output.position.xy += perp * edge * (2.0/size) * clip.w;
  return output;
}

struct GroomOutput
{
  float4 color : SV_TARGET0;
  float4 selection : SV_TARGET1;
#ifdef HAS_DLSS_MOTION
  float4 motion : SV_TARGET2;
#endif
};

[shader("fragment")]
GroomOutput fragmentGroom(GroomVertex input)
{
  const float3 f = input.footprint;
  float alpha = (smoothstep(-0.56,0.56,f.x+f.y) - smoothstep(-0.56,0.56,f.x-f.y))*f.z;
  if(pushConst.blendPass == int(RasterBlendPass::eRasterBlendSolid))
  {
    if(alpha < 0.075)
      discard;
    alpha = 1.0;
  }
  else if(alpha < 0.0001)
    discard;
  GroomOutput output;
  output.color = float4(input.radiance,alpha);
  output.selection = float4(asfloat(pushConst.renderNodeID+1),0,0,0);
#ifdef HAS_DLSS_MOTION
  output.motion = float4(input.velocity,0,alpha);
#endif
  return output;
}
