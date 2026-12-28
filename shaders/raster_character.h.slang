#ifndef RASTER_CHARACTER_H
#define RASTER_CHARACTER_H

// What people are made of, as the rasterizer shades it: skin, eyes and strands of hair, where the path tracer
// has its walk under the skin, its rays through the cornea and its fibre between bounces. Nothing here takes a
// pass of its own. The including shader (gltf_raster.slang) has lightShadow() and specularOcclusion() before this,
// and includes raster_ibl.h.slang and raster_rays.h.slang.

#include "skin_albedo.h.slang"
#include "skin_slab.h.slang"
#include "skin_spread.h.slang"
#include "skin_shade.h.slang"
#include "hair_bsdf.h.slang"
#include "hair_shade.h.slang"

// Soften strong colour casts in diffuse fill. Match the luminance after the
// skin colours the light, so peeling away red doesn't also darken a face.
float3 characterFill(float3 light, float3 albedo)
{
  const float  peak   = max3(light);
  const float  chroma = peak - min(light.r, min(light.g, light.b));
  const float  fade   = smoothstep(0.58, 0.92, chroma / max(peak, 1e-6));
  const float3 weight = albedo * float3(0.2126, 0.7152, 0.0722);
  const float  y      = dot(light, weight) / max(weight.r + weight.g + weight.b, 1e-6);
  return lerp(light, float3(y), 0.72 * fade);
}

// ---------- Skin ----------

// How sharply a surface curves that is 1 in the red of its thickness map (tools/metahuman/skin-maps.mjs), one over metres
static const float SKIN_CURVES = 200.0;
static const float SKIN_HEAD_CURVES = 14.0;
// How large the bumps of a normal map are on skin without that map, in metres: a simpler model, whose wrinkles are in it
static const float SKIN_WRINKLES = 0.01;

struct RasterSkin
{
  bool   on;
  float3 rate;     // skinSpreadRate
  float3 angle;    // skinAngle
  float3 soft;     // skinSoftening
  float3 through;  // what gets to this side of light on the other
  float  broadShare;  // share of a lamp's reflection in the wider lobe
  float  thickness;  // metres
};

// Measured skin: it has a scatter distance and scatters, and is not drawn as something to see through
bool isRasterSkin(GltfShadeMaterial material)
{
  return material.scatterStrengthFactor > 0.0 && material.transmissionFactor <= 0.0 && any(material.scatterDistance > 0.0);
}

RasterSkin rasterSkin(GltfShadeMaterial material, PbrMaterial mat, HitState hit)
{
  RasterSkin skin = {};
  skin.on         = pushConst.frameInfo.rasterPeople > 0 && isRasterSkin(material);
  if(!skin.on)
    return skin;
  // green is how thick it is (KHR_materials_volume), red how much it curves; with no such map as thick as light
  // needs to be stopped, and as round as a head
  float2     baked  = float2(SKIN_HEAD_CURVES / SKIN_CURVES, 1.0);
  const bool mapped = isTexturePresent(material.thicknessTexture);
  if(mapped)
    baked = getTexture(allImages, allSamplers, pushConst.gltfScene->textureInfos[material.thicknessTexture], hit.uv, 0.0).rg;
  const float3 A = clamp(mat.baseColor, float3(1e-3), float3(0.999));
  skin.rate      = skinSpreadRate(faceOnSingleScatterAlbedo(A), material.scatterDistance);
  skin.angle     = skinAngle(skin.rate, baked.x * SKIN_CURVES);
  skin.soft      = skinSoftening(material.scatterDistance, mapped ? PREVIEW_BUMP_SCALE : SKIN_WRINKLES);
  // Vertex alpha scales the roughness of opaque skin. A light film gives a soft sheen,
  // then the sharp reflection takes over at the oiliest spots. Keep unpainted skin as it was.
  const float oil = 1.0 - hit.color.a;
  const float broad = lerp(0.80, 0.18, smoothstep(0.15, 0.26, oil));
  skin.broadShare = lerp(SKIN_BROAD_SHARE, broad, smoothstep(0.0, 0.10, oil));
  skin.thickness = material.thicknessFactor * baked.y;
  // (no thickness known, or all the map holds: too thick for any light)
  if(material.thicknessFactor > 0.0 && baked.y < 0.99)
    skin.through = skinSlab(A, skin.thickness / max(material.scatterDistance, float3(1e-6))).transmittance;
  return skin;
}

// A lamp's shadow on skin, and beside it on the skin's other side. The horizon of the surface itself is no
// edge to light that spreads under it: about it the shadow is taken from as far over the skin as the light
// spreads, which sees past it. Where the lamp is behind, from the far side. One more look at the lamp at the
// most, and only there.
void skinShadows(RasterSkin skin, int place, int lightIndex, GltfLight light, float3 L, HitState hit, float2 pixel, float2 receiverSlope,
                 bool haveOcclusion, RasterOcclusion occ, out float lit, out float beyond)
{
  beyond         = 0.0;
  if(pushConst.frameInfo.rasterPeople < 2)
  {
    lit = lightShadow(place, lightIndex, light, hit, hit.geonrm, pixel, receiverSlope, haveOcclusion, occ);
    return;
  }
  const float c  = dot(hit.nrm, L);
  const float up = smoothstep(0.05, 0.25, c);
  lit            = up > 0.0 ? lightShadow(place, lightIndex, light, hit, hit.geonrm, pixel, receiverSlope, haveOcclusion, occ) : 0.0;
  if(up >= 1.0 || place >= LC_SHADOW_SLOTS)
    return;
  HitState from = hit;
  if(c > -3.75 * skin.angle.x)
  {
    from.pos       = hit.pos + hit.nrm * (2.5 / skin.rate.x);
    from.shadowPos = from.pos;
    lit = lerp(lightShadow(place, lightIndex, light, from, hit.geonrm, pixel, float2(0.0), false, occ), lit, up);
  }
  else if(max3(skin.through) > 0.01)
  {
    from.pos       = hit.pos - hit.nrm * (skin.thickness + 0.001);
    from.shadowPos = from.pos;
    beyond         = lightShadow(place, lightIndex, light, from, -hit.geonrm, pixel, float2(0.0), false, occ);
  }
}

// What a lamp of `lux` along `L` does to skin
float3 skinLit(PbrMaterial mat, RasterSkin skin, float3 V, float3 L, float3 lux, float lit, float beyond, float lightSinAlpha)
{
  const float3 H       = normalize(L + V);
  const float  VdotH   = clampedDot(V, H);
  const float  F       = schlickFresnel(SKIN_F0, 1.0, VdotH);
  const float  NdotL   = clampedDot(mat.N, L);
  const float  NdotV   = max(clampedDot(mat.N, V), 1e-3);
  const float  NdotH   = clampedDot(mat.N, H);
  const float  smooth_ = dot(mat.Ns, L);

  const float3 front   = skinCosines(dot(mat.N, L), smooth_, skin.soft, skin.angle) * skinShadow(lit, skin.rate);
  const float3 back    = skin.through * (max(-smooth_, 0.0) * beyond);
  const float3 diffuse = (mat.baseColor * front + back) * M_1_PI;

  float film = 0.0;
  if(NdotL > 0.0 && lit > 0.0)
  {
    const float r     = sqrt(mat.roughness.y);
    const float tight = sphereLightAlpha(r * r * SKIN_TIGHT * SKIN_TIGHT, lightSinAlpha, VdotH);
    const float broad = sphereLightAlpha(min(r * r * SKIN_BROAD * SKIN_BROAD, 1.0), lightSinAlpha, VdotH);
    film = lerp(D_GGX(NdotH, tight) * V_GGX(NdotL, NdotV, tight), D_GGX(NdotH, broad) * V_GGX(NdotL, NdotV, broad), skin.broadShare)
           * NdotL * lit;
  }
  return lux * (diffuse * (1.0 - F) + float3(film * F));
}

// The light about it: what is matt by the spread's own normals, red by the surface's and blue by more of the
// map's, and what comes through from behind
float3 skinAbout(PbrMaterial mat, RasterSkin skin, float3 V, RasterIbl ibl, float3 diffuseOcclusion, float specularOcclusion)
{
  PbrMaterial film = mat;
  film.baseColor   = float3(0.0);  // the film's reflection alone
  const float  F     = getIBLGGXFresnelMS(ibl.ggxLut, mat.N, V, sqrt(mat.roughness.y), float3(SKIN_F0), 1.0).x;
  const float3 light = characterFill(lerp(ibl.diffuse(mat.N), ibl.diffuse(mat.Ns), skin.soft), mat.baseColor);
  const float3 back  = max3(skin.through) > 0.01 ? characterFill(ibl.diffuse(-mat.Ns), skin.through) * skin.through : float3(0.0);
  return evalRasterIBL(film, V, ibl, 0.0, float3(0.0), false, diffuseOcclusion, specularOcclusion)
         + (light * mat.baseColor + back) * diffuseOcclusion * (1.0 - F);
}

// ---------- Cloth ----------

// The fuzz on cloth lets light from behind it through, most along the outline (Charlie's sheen has only what it sends
// back): black clothes against a lit room have a bright edge, and are no hole in the picture
static const float CLOTH_FACING = 0.4;   // of the sheen's colour, where cloth faces the eye
static const float CLOTH_EDGE   = 4.0;   // ... and at its outline
float3 clothAbout(PbrMaterial mat, float3 V, RasterIbl ibl, float3 occlusion)
{
  const float away = 1.0 - clampedDot(mat.N, V);
  return ibl.diffuse(-V) * mat.sheenColor * (CLOTH_FACING + CLOTH_EDGE * away * away * away) * occlusion;
}

// ---------- Eyes ----------

static const float EYE_IOR = 1.376;  // the cornea's
// What the eye's round and the cornea's bulge on it are the radii of, in metres
static const float EYE_ROUND    = 0.0143;
static const float CORNEA_ROUND = 0.0078;

// An eye in one piece, the iris in the middle of its picture: its thickness map is how deep that lies (green) under
// the clear coat that is its cornea (red)
bool isRasterEye(GltfShadeMaterial material)
{
  return material.scatterStrengthFactor <= 0.0 && any(material.scatterDistance > 0.0) && material.clearcoatFactor > 0.0
         && isTexturePresent(material.thicknessTexture);
}

struct RasterEye
{
  bool   on;
  float3 cornea;  // the normal of what it is seen through, which the mesh, a plain ball, has not; it catches the light
  float3 gaze;    // where it looks
  float3 up;      // ... and what is up to it
};

// Where on its picture the eye is seen (`hit.uv`), through the cornea: the iris stays behind as one looks round it.
// The mesh's bitangent goes to smaller v.
RasterEye rasterEye(GltfShadeMaterial material, inout HitState hit, float3 V)
{
  RasterEye eye = {};
  eye.on        = pushConst.frameInfo.rasterPeople > 0 && isRasterEye(material);
  eye.cornea    = hit.nrm;
  if(!eye.on)
    return eye;
  const float2 depth  = getTexture(allImages, allSamplers, pushConst.gltfScene->textureInfos[material.thicknessTexture], hit.uv, 0.0).rg;
  const float3 across = hit.tangent * hit.frameSign;
  const float3 down   = -hit.bitangent * hit.frameSign;  // to greater v
  const float2 off    = (hit.uv[0] - 0.5) / max(hit.texelDensity, 1e-3);
  const float3 out_   = across * off.x + down * off.y;
  eye.cornea          = normalize(hit.nrm + out_ * (depth.x * (1.0 / CORNEA_ROUND - 1.0 / EYE_ROUND)));
  eye.gaze            = normalize(hit.nrm - out_ / EYE_ROUND);
  eye.up              = normalize(eye.gaze * dot(down, eye.gaze) - down);
  const float3 in_    = refract(-V, eye.cornea, 1.0 / EYE_IOR);
  const float3 over   = (in_ + hit.nrm * dot(-in_, hit.nrm)) * (material.thicknessFactor * depth.y / max(-dot(in_, hit.nrm), 0.3));
  hit.uv[0] += float2(dot(over, across), dot(over, down)) * hit.texelDensity;
  return eye;
}

// What her lids and lashes leave of the matt light on an eye, and what they, being skin, send on of the rest. They are
// millimetres off, too near for the occlusion pass, so an eye has rays of its own.
static const float3 LIDS_SEND = float3(0.3, 0.12, 0.07);
float3 eyeShade(HitState hit, float2 pixel)
{
  float open = 0.5;
  if(pushConst.frameInfo.rasterPeople > 1 && pushConst.aoRays > 0)
    open = rayTracedOcclusion(hit, hit.nrm, 0.03, pixel, pushConst.aoRays);
  return lerp(LIDS_SEND, float3(1.0), open);
}

// The glint of a lamp of `lux` along `L` on the cornea, `coat` its GGX alpha. Lamps hang high, and their glint
// would be under the lid most of the time, or in the corner of the eye, which leaves an eye dead. It is kept on the
// iris, as an eye light does on a film set: where it is, how large and how bright are else the lamp's.
static const float EYE_GLINT_UP    = 0.33;  // the sine of how far over the middle of the iris
static const float EYE_GLINT_ASIDE = 0.45;  // ... and beside it
float3 eyeGlint(RasterEye eye, float3 V, float3 L, float3 lux, float coat, float lightSinAlpha)
{
  const float before = smoothstep(-0.1, 0.25, dot(L, eye.gaze));
  if(before <= 0.0)
    return float3(0.0);
  float3      H     = normalize(L + V);
  const float VdotH = clampedDot(V, H);
  const float3 aside = cross(eye.gaze, eye.up);
  const float  over  = dot(H, eye.up), by = dot(H, aside);
  H                  = normalize(H - eye.up * max(over - EYE_GLINT_UP, 0.0) - aside * (by - clamp(by, -EYE_GLINT_ASIDE, EYE_GLINT_ASIDE)));
  const float a     = sphereLightAlpha(max(coat, 0.03), lightSinAlpha, VdotH);
  const float F     = schlickFresnel(0.025, 1.0, VdotH);
  return lux * (before * F * D_GGX(clampedDot(eye.cornea, H), a) * 0.25 / max(VdotH, 0.3));
}

// How much of a lamp gets to the cornea: past her brow and lashes, which are before the eye and not on it
float eyeGlintLit(RasterEye eye, int place, int lightIndex, GltfLight light, HitState hit, float2 pixel, RasterOcclusion occ, float lit)
{
  if(pushConst.frameInfo.rasterPeople < 2)
    return lit;
  HitState from  = hit;
  from.pos       = hit.pos + eye.gaze * 0.02;
  from.shadowPos = from.pos;
  return lightShadow(place, lightIndex, light, from, eye.gaze, pixel, float2(0.0), false, occ, false);
}

// How much of what an eye mirrors along `r` is not her own lids and lashes: they are over it and under it, and the
// occlusion's rays, matt, don't tell where
float eyeOpen(HitState hit, float3 r)
{
  const float up = dot(r, hit.bitangent) * hit.frameSign;
  return lerp(0.2, 1.0, smoothstep(0.7, 0.3, up) * smoothstep(-0.95, -0.5, up));
}

// ---------- Hair ----------

// How much of the light about it a strand has among the others, on the outside of her hair and deep in it: they stand
// before most of the sky, closer than the occlusion's rays can tell (by the path tracer's pictures)
static const float HAIR_OPEN = 0.65;
static const float HAIR_DEEP = 0.2;

// Keep ordinary room lights and daylight on the calibrated neutral response.
float hairChroma(float3 light)
{
  const float peak = max3(light);
  const float chroma = peak - min(light.r, min(light.g, light.b));
  return smoothstep(0.45, 0.94, chroma / max(peak, 1e-6));
}

// What a lamp of `lux` along `L` does to a strand drawn 1 / `own` times as wide as it is. (The fibre's terms have the
// cosine in them.)
float3 hairLit(HairHit hair, HairScatter scatter, float3 V, float3 L, float3 lux, float lit, float own)
{
  // Looking into a light, keep the narrow transmission peak on exposed fibres.
  // Inside a pale lock the light crosses overlapping layers on both paths. Use
  // the existing shadow for the second path as well, leaving a clear rim alone.
  const float against = smoothstep(0.50, 0.92, -dot(V, L));
  const float pale    = smoothstep(0.0, 0.32, scatter.share);
  lit *= lerp(1.0, lit, against * pale);
  scatter.share *= 1.0 - against;
  // A broad scattering lobe can mix opposed lights across a lock. Keep the
  // coloured light near the exposed fibres, using each lamp's own visibility.
  const float local = hairChroma(lux) * pale * (1.0 - against);
  lit *= lerp(1.0, lit, local);
  const float3 f = hairAcross(V, L, hair, scatter, lit);
  return any(isnan(f)) ? float3(0.0) : lux * f * (hairDepthLit(own) + 0.42 * local * lit);
}

// Probes average both sides of a lock. In a room lit by coloured lamps keep
// their spectrum, but reduce that broad wash so the local highlights and
// transmission can still describe which side the lamp is on.
float3 hairFill(float3 light)
{
  return light * (1.0 - 0.78 * hairChroma(light));
}

// The light about it, `open` of it not kept off by the rest of her hair: what the strand throws back of the
// light on the eye's side of it, and what comes through of that behind, which other strands are mostly before
float3 hairAbout(HairHit hair, HairScatter scatter, float3 V, RasterIbl ibl, float open)
{
  const float  along  = clamp(dot(V, hair.strand), -1.0, 1.0);
  const float3 facing = normalize(V - hair.strand * along + hair.phiZ * 1e-4);
  const float  seen   = lerp(HAIR_DEEP, HAIR_OPEN, open);
  float3       back = scatter.back, through = scatter.through;
  if(scatter.density <= 0.0)
    hairShares(along, hair, back, through);
  // Share the same two environment samples between the sharp and scattered light.
  const float3 front = hairFill(ibl.diffuse(facing));
  const float3 rear  = hairFill(ibl.diffuse(-facing));
  // Integrate the local return on the eye side. For the other hemisphere,
  // use the ambient opening as the mean visibility to the next lock.
  const float3 returned = scatter.density * scatter.returned;
  const float3 forward = through * (seen + scatter.density * (1.0 - seen) * through);
  return seen * (front * (back + returned) + rear * forward);
}

#endif
