#ifndef LIGHT_CLUSTERS_H
#define LIGHT_CLUSTERS_H

// Which lights reach where, for the rasterizer: the view cut into clusters (LC_TILES_X by LC_TILES_Y
// tiles of the image, LC_SLICES deep), each with a list of the lights that can light something in it
// (Olsson et al. 2012, "Clustered Deferred and Forward Shading"). A fragment looks up its cluster and
// loops over that list alone, whatever it is: opaque, blended or the floor.
//
// A list is ordered by how much light its lamp can at most send into the cluster, strongest first, and
// that order is what the traced shadows go by (raster_occlusion.slang): the first LC_SHADOW_SLOTS lamps
// of a cluster have a shadow each, the rest one between them. Two clusters side by side may order the
// same lamps differently, so a shadow is always asked for by its lamp and never by its place.
//
// Nothing is left out for being dim: a lamp is in every cluster its range and cone reach, and one
// without a range reaches them all. So a lamp in a large level needs a range. Only a cluster reached by
// more than LC_MAX_LIGHTS drops some, its weakest.
//
// What glows is listed among the lamps, as boxes (glow_lights.h.slang), whose reach goes with the exposure.
//
// Slang and C++ (tests/test_light_clusters.cpp), so the tests run the shader's arithmetic.

NAMESPACE_SHADERIO_BEGIN()

static const int LC_TILES_X  = 24;
static const int LC_TILES_Y  = 14;
static const int LC_SLICES   = 24;
static const int LC_CLUSTERS = LC_TILES_X * LC_TILES_Y * LC_SLICES;
// A cluster's row in the table: how many lights, then their indices
static const int LC_STRIDE     = 64;
static const int LC_MAX_LIGHTS = LC_STRIDE - 1;
// The lights of a list whose traced shadows are kept apart
static const int LC_SHADOW_SLOTS = 9;

// The first slice ends at LC_NEAR metres from the eye's plane, the last begins at LC_FAR and has no end;
// those between grow by the same ratio each
static const float LC_NEAR = 0.25F;
static const float LC_FAR  = 300.0F;
// Where the last slice is taken to end, for its box
static const float LC_END = 1.0e7F;
// A cluster's box is made this much deeper than its slice at either end: a depth is kept in half
// precision between the passes, and is rounded across the line now and then
static const float LC_DEPTH_SLACK = 0.002F;

// A directional light's strength in the order: before every lamp
static const float LC_EVERYWHERE = 1.0e30F;

// The slice `depth` metres in front of the eye's plane
inline int lightClusterSlice(float depth)
{
  if(!(depth > LC_NEAR))
    return 0;
  const int slice = 1 + int(log2(depth / LC_NEAR) * float(LC_SLICES - 2) / log2(LC_FAR / LC_NEAR));
  return slice < LC_SLICES - 1 ? slice : LC_SLICES - 1;
}

// Where slice `slice` begins, in metres; the next one's beginning is its end
inline float lightClusterSliceStart(int slice)
{
  if(slice <= 0)
    return 0.0F;
  if(slice >= LC_SLICES)
    return LC_END;
  return LC_NEAR * exp2(float(slice - 1) * log2(LC_FAR / LC_NEAR) / float(LC_SLICES - 2));
}

// The cluster of image position `x`, `y` (pixels, their centres at .5) of an image `width` by `height`,
// `depth` metres in front of the eye's plane
inline int lightClusterIndex(float x, float y, float width, float height, float depth)
{
  int tx = int(x * float(LC_TILES_X) / width);
  int ty = int(y * float(LC_TILES_Y) / height);
  tx     = tx < 0 ? 0 : (tx < LC_TILES_X ? tx : LC_TILES_X - 1);
  ty     = ty < 0 ? 0 : (ty < LC_TILES_Y ? ty : LC_TILES_Y - 1);
  return (lightClusterSlice(depth) * LC_TILES_Y + ty) * LC_TILES_X + tx;
}

// A box along the view's axes (x right, y up, z behind the eye)
struct LightClusterBox
{
  float3 lo;
  float3 hi;
};

// The box holding a cluster's share of a slice: `near4` and `far4` are two points on each of the
// tile's corner rays, any two of different depth, in view space. A line through them serves an
// orthographic camera as well as a perspective one, whose first slice alone has something behind it:
// that camera sees behind its own plane.
inline LightClusterBox lightClusterBox(float3 near4[4], float3 far4[4], int slice, bool orthographic)
{
  const float d0 = slice == 0 && orthographic ? -LC_END : lightClusterSliceStart(slice) * (1.0F - LC_DEPTH_SLACK);
  const float d1 = lightClusterSliceStart(slice + 1) * (1.0F + LC_DEPTH_SLACK);

  LightClusterBox box;
  box.lo = float3(1.0e30F, 1.0e30F, 1.0e30F);
  box.hi = float3(-1.0e30F, -1.0e30F, -1.0e30F);
  for(int i = 0; i < 8; i++)
  {
    const float3 a = near4[i & 3];
    const float3 b = far4[i & 3];
    const float  z = i < 4 ? -d0 : -d1;
    const float  t = (z - a.z) / (b.z - a.z);
    const float3 p = float3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, z);
    box.lo = float3(min(box.lo.x, p.x), min(box.lo.y, p.y), min(box.lo.z, p.z));
    box.hi = float3(max(box.hi.x, p.x), max(box.hi.y, p.y), max(box.hi.z, p.z));
  }
  return box;
}

// The most a lamp at `position` can light anything in `box`, in lux facing it, by the falloff the
// shaders light with (nvshaders/light_contrib.h.slang); 0 where it reaches nothing. Both in view space.
// `power` is its intensity times its colour's largest channel, `invRange` one over its range (0: none),
// `radius` its sphere's, `cosOuter` and `sinOuter` its cone's (a point light: -1, 0). Never too low, so
// nothing that is lit is culled; a cone is met with the box's sphere, so it may be too high.
inline float lightClusterReach(LightClusterBox box, float3 position, float3 direction, float power, float invRange, float radius, float cosOuter, float sinOuter)
{
  const float dx = max(max(box.lo.x - position.x, position.x - box.hi.x), 0.0F);
  const float dy = max(max(box.lo.y - position.y, position.y - box.hi.y), 0.0F);
  const float dz = max(max(box.lo.z - position.z, position.z - box.hi.z), 0.0F);
  const float d2 = dx * dx + dy * dy + dz * dz;

  float smoothing = 1.0F;
  if(invRange > 0.0F)
  {
    const float r2 = d2 * invRange * invRange;
    if(r2 >= 1.0F)
      return 0.0F;
    smoothing = 1.0F - r2 * r2;
  }

  if(cosOuter > -1.0F)
  {
    const float3 half_ = (box.hi - box.lo) * 0.5F;
    const float3 to    = (box.lo + box.hi) * 0.5F - position;
    const float  r     = sqrt(half_.x * half_.x + half_.y * half_.y + half_.z * half_.z);
    const float  along = to.x * direction.x + to.y * direction.y + to.z * direction.z;
    const float  away2 = to.x * to.x + to.y * to.y + to.z * to.z - along * along;
    // how far the sphere's centre is outside the cone's side, and behind its apex
    if(cosOuter * sqrt(max(away2, 0.0F)) - along * sinOuter > r || along < -r)
      return 0.0F;
  }

  return power * smoothing / max(max(d2, radius * radius), 1.0e-4F);
}

// Where light `light` is in cluster `cluster`'s list, or -1
inline int lightClusterFind(uint* table, int cluster, uint light)
{
  const int row   = cluster * LC_STRIDE;
  const int count = int(table[row]);
  for(int i = 0; i < count; i++)
    if(table[row + 1 + i] == light)
      return i;
  return -1;
}

NAMESPACE_SHADERIO_END()

#endif
