#include <figure/mesh/mesh_build.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include <figure/io/timing.hpp>
#include <figure/jobs/pool.hpp>
#include <figure/mesh/normals.hpp>

namespace fv::mesh {

namespace {

// Triangles fanned from each polygon's first corner, as vertex triplets.
std::vector<uint32_t> fan(std::span<const int32_t> start, std::span<const int32_t> verts, int count)
{
  std::vector<uint32_t> out;
  size_t                n = 0;
  for(int f = 0; f < count; f++)
    n += size_t(std::max(0, start[f + 1] - start[f] - 2));
  out.reserve(n * 3);
  for(int f = 0; f < count; f++)
    for(int k = start[f] + 2; k < start[f + 1]; k++)
    {
      out.push_back(uint32_t(verts[start[f]]));
      out.push_back(uint32_t(verts[k - 1]));
      out.push_back(uint32_t(verts[k]));
    }
  return out;
}

}  // namespace

std::vector<int32_t> cornerUvs(const MeshInput& m)
{
  std::vector<int32_t> out(m.polyVerts);
  const auto&          o = m.overrides;
  for(size_t i = 0; i + 2 < o.size(); i += 3)
  {
    const int pi = o[i];
    if(pi < 0 || pi + 1 >= int(m.polyStart.size()))
      continue;
    for(int k = m.polyStart[pi]; k < m.polyStart[pi + 1]; k++)
      if(m.polyVerts[k] == o[i + 1])
        out[k] = o[i + 2];
  }
  return out;
}

namespace {

// Box min and max, and the sphere around the box's centre (as three computes them).
Bounds boundsOf(std::span<const float> position)
{
  Bounds b;
  b.min = {INFINITY, INFINITY, INFINITY};
  b.max = {-INFINITY, -INFINITY, -INFINITY};
  for(size_t i = 0; i + 2 < position.size(); i += 3)
    for(int c = 0; c < 3; c++)
    {
      b.min[c] = std::min(b.min[c], position[i + c]);
      b.max[c] = std::max(b.max[c], position[i + c]);
    }
  const double cx = (double(b.min[0]) + b.max[0]) / 2, cy = (double(b.min[1]) + b.max[1]) / 2, cz = (double(b.min[2]) + b.max[2]) / 2;
  double       r2 = 0;
  for(size_t i = 0; i + 2 < position.size(); i += 3)
  {
    const double dx = position[i] - cx, dy = position[i + 1] - cy, dz = position[i + 2] - cz;
    r2              = std::max(r2, dx * dx + dy * dy + dz * dz);
  }
  b.radius = float(std::sqrt(r2));
  return b;
}

struct Strands
{
  // point c of the lines (lines.verts[c]) becomes drawn vertices 2c and 2c + 1; past the lines'
  // points come the segments' midpoints, in the order of the segments
  subdiv::Refinement refinement;
  // per point: the unit direction across the ribbon, root-to-tip position, and its line
  std::vector<float>   side, along;
  std::vector<int32_t> line;
  // per point, where along its strand the root's fade ends (Ribbon::rootFade)
  std::vector<float> rootFade;
  float              spacing = 0;
  // per point, a grown strand's offset from its guide (xyz); empty when the lines grow none
  std::vector<float> shift;
};

// The file's lines, then the PR hairs they grow (Growth): a grown strand is its guide's points over
// again, moved off it by Strands::shift. `guide` is each line's line in the file, `spot` (two per
// line) where in the unit half-disc across and out from the guide a grown one sits.
struct GrownLines
{
  Lines                lines;
  std::vector<int32_t> guide;
  std::vector<float>   spot;
  // a hair grown by density: its whole offset from its guide, xyz per point (Lines::verts), where
  // spot and the radius don't apply; empty when none is
  std::vector<float> placed;
};

uint64_t splitmix(uint64_t x)
{
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

double unitOf(uint64_t h)
{
  return double(h >> 11) * 0x1p-53;
}

// Perlin's bias and gain, which leave t as it is at 0.5.
double biasOf(double t, double b)
{
  return b == 0.5 ? t : std::pow(t, std::log(std::clamp(b, 1e-4, 1 - 1e-4)) / std::log(0.5));
}
double gainOf(double t, double g)
{
  return t < 0.5 ? biasOf(2 * t, 1 - g) / 2 : 1 - biasOf(2 - 2 * t, 1 - g) / 2;
}

double smoothStep(double t)
{
  t = std::clamp(t, 0.0, 1.0);
  return t * t * (3 - 2 * t);
}

// Smooth noise from -1 to 1, one cycle per unit of x: `key` tells one curve from another.
double wander(uint64_t key, double x)
{
  const double  floorX = std::floor(x);
  const int64_t i      = int64_t(floorX);
  const double  a      = unitOf(splitmix(key ^ uint64_t(i) * 0x9e3779b97f4a7c15ull)) * 2 - 1;
  const double  b      = unitOf(splitmix(key ^ uint64_t(i + 1) * 0x9e3779b97f4a7c15ull)) * 2 - 1;
  return a + (b - a) * smoothStep(x - floorX);
}

// One hair of a density, before it has points.
struct SurfaceHair
{
  int                mat = 0, nearest = 0, kept = 0, points = 0;
  std::array<int, 3> guides{};
  std::array<float, 3> weights{}, root{};
};

// A root within this far (cm) of a surface's vertex is on it: guides are grown from the vertices.
constexpr double kOnVertexCm = 0.01;
// A grown hair's points are this far apart, or as far as its guide's or the file's count has them.
// The file's own 0.3 cm would make a 40 cm tail a thousand triangles a hair.
constexpr double kGrownSegmentCm = 1;
// So a product can't run a machine out of memory; the hairs are thinned evenly past this.
constexpr double kMostHairsGrown = 500000;
// Frizz and scraggle come in over this much of a hair (cm), so that its root stays on the surface.
constexpr double kFrizzInCm = 1, kScraggleInCm = 2;

// Each guide of a material with a density, on the surface vertex it is rooted on: per material, per
// surface vertex, a line or -1.
std::vector<std::vector<int>> guidesOnVertices(const MeshInput& m)
{
  const Lines&         L     = *m.lines;
  const GrowthSurface& S     = *L.surface;
  const auto&          p     = m.positions;
  const int            nv    = int(p.size() / 3);
  const int            sv    = int(S.positions.size() / 3);
  const int            lines = int(L.start.size()) - 1;
  std::vector<std::vector<int>> out(L.grow.size());

  // the surface's vertices on a grid of cells wider than the reach, so a root looks in 27 of them
  constexpr double cell = 0.05;
  auto             keyOf = [&](double x, double y, double z, int dx, int dy, int dz) {
    const int64_t ix = int64_t(std::floor(x / cell)) + dx, iy = int64_t(std::floor(y / cell)) + dy, iz = int64_t(std::floor(z / cell)) + dz;
    return ((ix & 0x1fffff) << 42) | ((iy & 0x1fffff) << 21) | (iz & 0x1fffff);
  };
  std::unordered_map<int64_t, std::vector<int>> grid;
  for(int v = 0; v < sv; v++)
    grid[keyOf(S.positions[v * 3], S.positions[v * 3 + 1], S.positions[v * 3 + 2], 0, 0, 0)].push_back(v);

  for(int l = 0; l < lines; l++)
  {
    const int mat = L.material[l];
    if(mat < 0 || mat >= int(L.grow.size()) || L.grow[mat].density <= 0 || L.start[l + 1] - L.start[l] < 2)
      continue;
    bool valid = true;
    for(int c = L.start[l]; c < L.start[l + 1]; c++)
      valid = valid && L.verts[c] >= 0 && L.verts[c] < nv;
    if(!valid)
      continue;
    const int    r = L.verts[L.start[l]];
    const double x = p[r * 3], y = p[r * 3 + 1], z = p[r * 3 + 2];
    int          found = -1;
    double       best  = kOnVertexCm;
    for(int dx = -1; dx <= 1; dx++)
      for(int dy = -1; dy <= 1; dy++)
        for(int dz = -1; dz <= 1; dz++)
        {
          const auto it = grid.find(keyOf(x, y, z, dx, dy, dz));
          if(it == grid.end())
            continue;
          for(int v : it->second)
          {
            const double d = std::hypot(S.positions[v * 3] - x, S.positions[v * 3 + 1] - y, S.positions[v * 3 + 2] - z);
            if(d <= best)
            {
              best  = d;
              found = v;
            }
          }
        }
    if(found < 0)
      continue;
    if(out[mat].empty())
      out[mat].assign(size_t(sv), -1);
    if(out[mat][found] < 0)
      out[mat][found] = l;
  }
  return out;
}

// Where a hair roots, and among which guides: every polygon whose corners all carry a guide of a
// material, in triangles fanned from its first corner.
std::vector<SurfaceHair> scatterHairs(const MeshInput& m)
{
  const Lines&         L     = *m.lines;
  const GrowthSurface& S     = *L.surface;
  const int            sv    = int(S.positions.size() / 3);
  const int            polys = int(S.polyStart.size()) - 1;
  const auto           on    = guidesOnVertices(m);

  // each triangle of a polygon with guides all round, per material
  struct Cell
  {
    int                mat;
    std::array<int, 3> corner;
    double             hairs;
  };
  std::vector<Cell> cells;
  double            wanted = 0;
  for(int mat = 0; mat < int(on.size()); mat++)
  {
    if(on[mat].empty())
      continue;
    for(int f = 0; f < polys; f++)
    {
      const int s = S.polyStart[f], e = S.polyStart[f + 1];
      if(e - s < 3 || !std::all_of(S.polyVerts.begin() + s, S.polyVerts.begin() + e, [&](int v) { return v >= 0 && v < sv && on[mat][v] >= 0; }))
        continue;
      for(int k = s + 1; k + 1 < e; k++)
      {
        const std::array<int, 3> c{S.polyVerts[s], S.polyVerts[k], S.polyVerts[k + 1]};
        double                   u[3], w[3];
        for(int a = 0; a < 3; a++)
        {
          u[a] = double(S.positions[c[1] * 3 + a]) - S.positions[c[0] * 3 + a];
          w[a] = double(S.positions[c[2] * 3 + a]) - S.positions[c[0] * 3 + a];
        }
        const double area  = 0.5 * std::hypot(u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]);
        const double hairs = area * L.grow[mat].density;
        cells.push_back({mat, c, hairs});
        wanted += hairs;
      }
    }
  }

  const double             thin = wanted > kMostHairsGrown ? kMostHairsGrown / wanted : 1;
  std::vector<SurfaceHair> out;
  out.reserve(size_t(wanted * thin) + cells.size());
  for(size_t i = 0; i < cells.size(); i++)
  {
    const Cell&   cell = cells[i];
    const Growth& g    = L.grow[cell.mat];
    uint64_t      h    = splitmix((uint64_t(g.seed) << 32) ^ (uint64_t(cell.mat) << 24) ^ uint64_t(i));
    const double  n    = cell.hairs * thin;
    // the fraction of a hair at random, so a mesh of small polygons grows what a large one would
    const int count = int(n) + (unitOf(h) < n - std::floor(n) ? 1 : 0);
    for(int k = 0; k < count; k++)
    {
      h               = splitmix(h);
      const double r1 = std::sqrt(unitOf(h));
      h               = splitmix(h);
      const double r2 = unitOf(h);
      SurfaceHair  hair;
      hair.mat     = cell.mat;
      hair.weights = {float(1 - r1), float(r1 * (1 - r2)), float(r1 * r2)};
      int nearest  = 0;
      for(int a = 0; a < 3; a++)
      {
        hair.guides[a] = on[cell.mat][cell.corner[a]];
        if(hair.weights[a] > hair.weights[nearest])
          nearest = a;
        for(int b = 0; b < 3; b++)
          hair.root[b] += hair.weights[a] * S.positions[cell.corner[a] * 3 + b];
      }
      hair.nearest = hair.guides[nearest];
      out.push_back(hair);
    }
  }
  return out;
}

// The hairs a density grows, after `out`'s lines: each runs along the part of its nearest guide its
// length keeps, moved off it by GrownLines::placed. That way its skin and morphs are the guide's, as a
// hair grown per guide has them.
void growOnSurface(const MeshInput& m, GrownLines& out)
{
  const Lines& L     = *m.lines;
  const auto&  p     = m.positions;
  auto         hairs = scatterHairs(m);
  if(hairs.empty())
    return;

  const auto point = [&](int c, int k) { return double(p[L.verts[c] * 3 + k]); };
  // where a guide is, `u` of the way along its points
  const auto along = [&](int line, double u, double* at) {
    const int    s = L.start[line], n = L.start[line + 1] - s;
    const double x = u * (n - 1);
    const int    i = std::min(int(x), n - 2);
    for(int k = 0; k < 3; k++)
      at[k] = point(s + i, k) + (point(s + i + 1, k) - point(s + i, k)) * (x - i);
  };
  const auto lengthOf = [&](int line) {
    double length = 0;
    for(int c = L.start[line]; c + 1 < L.start[line + 1]; c++)
      length += std::hypot(point(c + 1, 0) - point(c, 0), point(c + 1, 1) - point(c, 1), point(c + 1, 2) - point(c, 2));
    return length;
  };

  // how much of its guide each hair keeps, and so how many points it has
  std::vector<int32_t> pointStart(hairs.size() + 1, 0);
  for(size_t i = 0; i < hairs.size(); i++)
  {
    SurfaceHair&  hair   = hairs[i];
    const Growth& g      = L.grow[hair.mat];
    const int     points = L.start[hair.nearest + 1] - L.start[hair.nearest];
    const double  length = lengthOf(hair.nearest);
    const double  lost   = g.reduceLength + g.randomLength * unitOf(splitmix((uint64_t(g.lengthSeed) << 32) ^ uint64_t(i)));
    // a tenth at least: a short hair keeps its root's tuft rather than going
    const double keep = length > 0 ? std::max(0.1, 1 - lost / length) : 1;
    hair.kept         = std::max(2, int(keep * (points - 1)) + 1);
    hair.points       = std::clamp(int(std::ceil(keep * length / kGrownSegmentCm)) + 1, std::min(std::max(2, g.points), hair.kept), hair.kept);
    pointStart[i + 1] = pointStart[i] + hair.points;
  }

  const size_t linesBefore = out.lines.start.size() - 1;
  const int    pointsBefore = int(out.lines.verts.size());
  out.lines.verts.resize(size_t(pointsBefore) + pointStart.back());
  out.lines.start.reserve(linesBefore + hairs.size() + 1);
  for(size_t i = 0; i < hairs.size(); i++)
  {
    out.lines.start.push_back(pointsBefore + pointStart[i + 1]);
    out.lines.material.push_back(hairs[i].mat);
    out.guide.push_back(hairs[i].nearest);
    out.spot.push_back(0.f);
    out.spot.push_back(0.f);
  }
  out.placed.assign(out.lines.verts.size() * 3, 0.f);

  jobs::parallelFor(hairs.size(), 256, [&](size_t begin, size_t end) {
    for(size_t i = begin; i < end; i++)
    {
      const SurfaceHair& hair = hairs[i];
      const Growth&      g    = L.grow[hair.mat];
      const int          s    = L.start[hair.nearest];
      const int          full = L.start[hair.nearest + 1] - s;
      const uint64_t     key  = splitmix((uint64_t(g.frizzSeed) << 32) ^ uint64_t(i));
      double             guideRoot[3];
      along(hair.nearest, 0, guideRoot);
      double walked = 0;
      double last[3];
      for(int q = 0; q < hair.points; q++)
      {
        const int    at = int(std::lround(double(q) / (hair.points - 1) * (hair.kept - 1)));
        const int    c  = pointsBefore + pointStart[i] + q;
        const double u  = double(at) / (full - 1);
        out.lines.verts[c] = L.verts[s + at];

        // between the three guides at the root, and toward running alongside the nearest as the
        // single guide settings have it (the hair stays this side of it, parallel to it)
        double guide[3], between[3] = {0, 0, 0}, other[3];
        along(hair.nearest, u, guide);
        for(int a = 0; a < 3; a++)
        {
          along(hair.guides[a], u, other);
          for(int k = 0; k < 3; k++)
            between[k] += hair.weights[a] * other[k];
        }
        const double single = g.singleGuide * (g.singleBase + (g.singleTip - g.singleBase) * biasOf(u, g.singleBias));
        if(q > 0)
          walked += std::hypot(guide[0] - last[0], guide[1] - last[1], guide[2] - last[2]);
        std::copy(guide, guide + 3, last);

        const double frizz = (g.frizzBase + (g.frizzTip - g.frizzBase) * u) * g.segment * smoothStep(walked / kFrizzInCm);
        for(int k = 0; k < 3; k++)
        {
          const double beside = guide[k] + double(hair.root[k]) - guideRoot[k];
          double       to     = between[k] + (beside - between[k]) * single;
          if(frizz > 0)
            to += frizz * (unitOf(splitmix(key ^ (uint64_t(q) << 8) ^ uint64_t(k))) * 2 - 1);
          for(size_t w = 0; w < g.scraggle.size(); w++)
          {
            const Scraggle& sc = g.scraggle[w];
            if(sc.amount <= 0 || sc.frequency <= 0)
              continue;
            double amount = sc.amount * smoothStep(walked / kScraggleInCm), frequency = sc.frequency;
            for(int d = 0; d < std::max(1, sc.depth) && amount > 0; d++)
            {
              to += amount * wander(key ^ (uint64_t(w + 1) << 40) ^ (uint64_t(d + 1) << 44) ^ (uint64_t(k + 1) << 48), walked * frequency);
              amount *= sc.ratio;
              frequency *= sc.mult;
            }
          }
          out.placed[size_t(c) * 3 + k] = float(to - guide[k]);
        }
      }
    }
  });
}

GrownLines grownLines(const MeshInput& m)
{
  const Lines& L = *m.lines;
  GrownLines   out;
  out.lines    = L;
  const int nl = int(L.start.size()) - 1;
  out.guide.resize(size_t(nl));
  std::iota(out.guide.begin(), out.guide.end(), 0);
  out.spot.assign(size_t(nl) * 2, 0.f);
  for(int l = 0; l < nl; l++)
  {
    const int mat = L.material[l];
    if(mat < 0 || mat >= int(L.grow.size()))
      continue;
    const Growth& g = L.grow[mat];
    for(int k = 0; k < g.perGuide; k++)
    {
      out.lines.verts.insert(out.lines.verts.end(), L.verts.begin() + L.start[l], L.verts.begin() + L.start[l + 1]);
      out.lines.start.push_back(int32_t(out.lines.verts.size()));
      out.lines.material.push_back(mat);
      out.guide.push_back(l);
      // uniform over the half-disc: the radius as the root of a uniform draw
      const uint64_t h1 = splitmix((uint64_t(g.seed) << 32) ^ (uint64_t(l) << 8) ^ uint64_t(k));
      const uint64_t h2 = splitmix(h1);
      const double   r  = std::sqrt(double(h1 >> 11) * 0x1p-53);
      const double   a  = 3.14159265358979323846 * (double(h2 >> 11) * 0x1p-53);
      out.spot.push_back(float(r * std::cos(a)));
      out.spot.push_back(float(r * std::sin(a)));
    }
  }
  if(L.surface && std::any_of(L.grow.begin(), L.grow.end(), [](const Growth& g) { return g.density > 0; }))
    growOnSurface(m, out);
  return out;
}

// Leaves the share of the lines Lines::keep draws: each by its place in a golden-ratio sequence, which
// spreads them evenly along the file's order, where neighbours mostly lie together, and makes a smaller
// share's lines some of a larger one's. The first always stays. How many of the first `guides` stay.
int thinLines(GrownLines& g, double keep, int guides)
{
  const int            nl = int(g.lines.start.size()) - 1;
  std::vector<int32_t> start{0}, verts, material, guide;
  std::vector<float>   spot, placed;
  int                  kept = 0;
  for(int l = 0; l < nl; l++)
  {
    const double place = l * 0.6180339887498949;
    if(place - std::floor(place) >= keep)
      continue;
    kept += l < guides ? 1 : 0;
    const int s = g.lines.start[l], e = g.lines.start[l + 1];
    verts.insert(verts.end(), g.lines.verts.begin() + s, g.lines.verts.begin() + e);
    start.push_back(int32_t(verts.size()));
    material.push_back(g.lines.material[l]);
    guide.push_back(g.guide[l]);
    spot.insert(spot.end(), g.spot.begin() + size_t(l) * 2, g.spot.begin() + size_t(l) * 2 + 2);
    if(!g.placed.empty())
      placed.insert(placed.end(), g.placed.begin() + size_t(s) * 3, g.placed.begin() + size_t(e) * 3);
  }
  g.lines.start    = std::move(start);
  g.lines.verts    = std::move(verts);
  g.lines.material = std::move(material);
  g.guide          = std::move(guide);
  g.spot           = std::move(spot);
  g.placed         = std::move(placed);
  return kept;
}

// Median distance from each root to its nearest neighbour, on a grid of half-centimetre cells.
float rootSpacing(std::span<const float> p, const Lines& lines, const std::function<bool(int)>& ok)
{
  constexpr double cell = 0.5;
  auto             cellOf = [&](int v, int dx, int dy, int dz) {
    const int64_t ix = int64_t(std::floor(p[v * 3] / cell)) + dx, iy = int64_t(std::floor(p[v * 3 + 1] / cell)) + dy,
                  iz = int64_t(std::floor(p[v * 3 + 2] / cell)) + dz;
    // 21 bits a coordinate is ±5 km of half-centimetre cells
    return ((ix & 0x1fffff) << 42) | ((iy & 0x1fffff) << 21) | (iz & 0x1fffff);
  };
  std::unordered_map<int64_t, std::vector<int>> grid;
  std::vector<int>                              roots;
  for(size_t l = 0; l + 1 < lines.start.size(); l++)
  {
    const int c = lines.start[l];
    if(c >= lines.start[l + 1] || !ok(c))
      continue;
    const int v = lines.verts[c];
    roots.push_back(v);
    grid[cellOf(v, 0, 0, 0)].push_back(v);
  }
  std::vector<double> found;
  for(int v : roots)
  {
    double best = INFINITY;
    for(int dx = -1; dx <= 1; dx++)
      for(int dy = -1; dy <= 1; dy++)
        for(int dz = -1; dz <= 1; dz++)
        {
          auto it = grid.find(cellOf(v, dx, dy, dz));
          if(it == grid.end())
            continue;
          for(int u : it->second)
          {
            if(u == v)
              continue;
            const double d = std::hypot(double(p[u * 3]) - p[v * 3], double(p[u * 3 + 1]) - p[v * 3 + 1], double(p[u * 3 + 2]) - p[v * 3 + 2]);
            // roots that share a point are one root drawn twice
            if(d > 1e-5 && d < best)
              best = d;
          }
        }
    if(best < INFINITY)
      found.push_back(best);
  }
  if(found.empty())
    return 0;
  std::sort(found.begin(), found.end());
  return float(found[found.size() >> 1]);
}

// Flat ribbons along polylines, as a one-level "refinement" that copies each line point into two
// drawn vertices. Everything refined from the cage (skin weights, morphs, fits) reaches both copies
// through it unchanged. A ribbon lies across the strand and the direction out from the roots'
// centre, so it lies flat on the hair's volume and faces outward like a card would. Its UVs are its
// own (across, along), so a texture on the file's UV set does not reach it.
//
// Each segment is drawn in pieces (Lines::pieces), split at points the refinement places between its
// ends, so they follow them through the pose: a ray tracer bounds each triangle with a box, and a long
// thin segment lying diagonally fills its box with little but air. Halving the length halves how far the
// boxes of a lock's thousands of strands reach into one another. The split points lie on the chord, so
// one piece draws the same shape in half the triangles: the memory fit's first step down for a hair.
//
// The PR hairs a material grows (Growth) are drawn after the file's lines, each a copy of its guide's
// points moved by a fixed offset in the rest shape (Strands::shift), so the skin and morphs carry
// them as they carry the guide.
Strands strandRibbons(const MeshInput& m)
{
  GrownLines   G      = grownLines(m);
  int          guides = int(m.lines->start.size()) - 1;
  if(m.lines->keep < 1)
    guides = thinLines(G, m.lines->keep, guides);
  const Lines& L      = G.lines;
  const auto&  p      = m.positions;
  const int    nv     = int(p.size() / 3);
  const int    nl     = int(L.start.size()) - 1;
  const int    points = L.start[nl];
  auto         ok     = [&](int c) { return L.verts[c] >= 0 && L.verts[c] < nv; };

  // the segments drawn: their first point and their line
  std::vector<std::array<int, 2>> segments;
  for(int l = 0; l < nl; l++)
    for(int c = L.start[l]; c + 1 < L.start[l + 1]; c++)
      if(ok(c) && ok(c + 1))
        segments.push_back({c, l});
  // each segment drawn as this many: 2 (the default) took a still frame 57.7 -> 49.0 ms and the moving
  // trace 18.6 -> 15.3 against 1; 4 took the still 3% further for 360 MB more and the moving view
  // nowhere (2026-10-29)
  const int kPieces = std::clamp(m.lines->pieces, 1, 2);
  const int kInner  = kPieces - 1;
  const int     total   = points + int(segments.size()) * kInner;  // the lines' points, then the inner points
  // segment s's inner point j (0..kInner-1), at t = (j + 1) / kPieces of the way from its first point
  auto inner = [&](size_t s, int j) { return points + int(s) * kInner + j; };

  subdiv::Stencils stencil;
  stencil.rowStart.assign(size_t(total) * 2 + 1, 0);
  stencil.parentCount = nv;
  for(int c = 0; c < points; c++)
    for(int k = 0; k < 2; k++)
    {
      stencil.col.push_back(ok(c) ? L.verts[c] : 0);
      stencil.weight.push_back(1.f);
      stencil.rowStart[c * 2 + k + 1] = int(stencil.col.size());
    }
  for(size_t s = 0; s < segments.size(); s++)
    for(int j = 0; j < kInner; j++)
    {
      const int   c = segments[s][0], l = segments[s][1], mid = inner(s, j);
      const float t = float(j + 1) / kPieces;
      // The points about it and what each counts for. Curved, those of a Catmull-Rom spline, which past an
      // end of the line goes on as it came
      std::array<std::pair<int, float>, 4> by{{{c, 1.f - t}, {c + 1, t}, {-1, 0.f}, {-1, 0.f}}};
      if(m.lines->curved)
      {
        const float before = t * (-0.5f + t * (1.f - 0.5f * t)), after = t * t * (-0.5f + 0.5f * t);
        by[0].second = 1.f + t * t * (-2.5f + 1.5f * t);
        by[1].second = t * (0.5f + t * (2.f - 1.5f * t));
        if(c > L.start[l] && ok(c - 1))
          by[2] = {c - 1, before};
        else
        {
          by[0].second += 2.f * before;
          by[1].second -= before;
        }
        if(c + 2 < L.start[l + 1] && ok(c + 2))
          by[3] = {c + 2, after};
        else
        {
          by[1].second += 2.f * after;
          by[0].second -= after;
        }
      }
      for(int k = 0; k < 2; k++)
      {
        for(const auto& [point, weight] : by)
          if(point >= 0)
          {
            stencil.col.push_back(L.verts[point]);
            stencil.weight.push_back(weight);
          }
        stencil.rowStart[mid * 2 + k + 1] = int(stencil.col.size());
      }
    }

  Strands out;
  auto&   r = out.refinement;
  for(size_t s = 0; s < segments.size(); s++)
  {
    const int c = segments[s][0], d = c + 1;
    for(int j = 0; j < kPieces; j++)
    {
      const int a = j == 0 ? c : inner(s, j - 1), b = j == kInner ? d : inner(s, j);
      for(int v : {a * 2, a * 2 + 1, b * 2 + 1, b * 2})
      {
        r.quads.push_back(v);
        // one UV per drawn vertex (below), so the tangent frame runs along the strand
        r.quadValues.push_back(v);
      }
      r.quadParent.push_back(G.guide[segments[s][1]]);
    }
  }

  // the roots' centre, which a ribbon faces away from
  double cx = 0, cy = 0, cz = 0;
  int    roots = 0;
  for(int l = 0; l < guides; l++)
  {
    const int c = L.start[l];
    if(c >= L.start[l + 1] || !ok(c))
      continue;
    cx += p[L.verts[c] * 3];
    cy += p[L.verts[c] * 3 + 1];
    cz += p[L.verts[c] * 3 + 2];
    roots++;
  }
  if(roots)
  {
    cx /= roots;
    cy /= roots;
    cz /= roots;
  }

  out.side.assign(size_t(points) * 3, 0.f);
  out.along.assign(points, 0.f);
  out.line.assign(points, 0);
  out.rootFade.assign(points, 0.f);
  for(int l = 0; l < nl; l++)
  {
    const int s = L.start[l], e = L.start[l + 1];
    double    px = 0, py = 0, pz = 0;
    bool      have = false;
    // the strand grows from nothing over the first 6% of it, so the root is not a full-width sheet
    // and the body can stay opaque (no any-hit on every card), but over no more than 1 cm: on long
    // hair a share of its length left the crown thin, 60 cm strands at a sixth of their width 1.5 cm out
    constexpr double kRootShare = 0.06, kRootCm = 1;
    double           length     = 0;
    for(int c = s; c + 1 < e; c++)
      if(ok(c) && ok(c + 1))
        length += std::hypot(double(p[L.verts[c + 1] * 3]) - p[L.verts[c] * 3], double(p[L.verts[c + 1] * 3 + 1]) - p[L.verts[c] * 3 + 1],
                             double(p[L.verts[c + 1] * 3 + 2]) - p[L.verts[c] * 3 + 2]);
    const float fade = float(length > kRootCm / kRootShare ? kRootCm / length : kRootShare);
    for(int c = s; c < e; c++)
    {
      out.line[c]     = G.guide[l];
      out.along[c]    = e - s > 1 ? float(double(c - s) / (e - s - 1)) : 0.f;
      out.rootFade[c] = fade;
      if(!ok(c))
        continue;
      const int    a  = c > s && ok(c - 1) ? L.verts[c - 1] : L.verts[c];
      const int    b  = c + 1 < e && ok(c + 1) ? L.verts[c + 1] : L.verts[c];
      const double tx = double(p[b * 3]) - p[a * 3], ty = double(p[b * 3 + 1]) - p[a * 3 + 1], tz = double(p[b * 3 + 2]) - p[a * 3 + 2];
      const int    v  = L.verts[c];
      const double rx = p[v * 3] - cx, ry = p[v * 3 + 1] - cy, rz = p[v * 3 + 2] - cz;
      double       sx = ty * rz - tz * ry, sy = tz * rx - tx * rz, sz = tx * ry - ty * rx;
      double       len = std::hypot(sx, sy, sz);
      const double tl  = std::hypot(tx, ty, tz);
      if(len < 1e-6 * tl * std::hypot(rx, ry, rz) || len == 0)
      {
        // the strand runs straight out from the centre here: keep the last direction, or take any across it
        if(have)
        {
          sx = px;
          sy = py;
          sz = pz;
        }
        else if(std::abs(ty) < 0.9 * tl)
        {
          sx = tz;
          sy = 0;
          sz = -tx;
        }
        else
        {
          sx = 0;
          sy = -tz;
          sz = ty;
        }
        len = std::hypot(sx, sy, sz);
        if(len == 0)
          len = 1;
      }
      sx /= len;
      sy /= len;
      sz /= len;
      out.side[c * 3]     = float(px = sx);
      out.side[c * 3 + 1] = float(py = sy);
      out.side[c * 3 + 2] = float(pz = sz);
      have                = true;
    }
  }

  // A grown strand sits at its spot across the guide (side) and out from the head (side x the
  // strand, turned away from the roots' centre), the radius shrinking toward the tip as its tip
  // separation has it.
  if(nl > guides)
  {
    out.shift.assign(size_t(total) * 3, 0.f);
    jobs::parallelFor(size_t(nl - guides), 256, [&](size_t begin, size_t end) {
      for(size_t i = begin; i < end; i++)
      {
        const int     l = guides + int(i), s = L.start[l], e = L.start[l + 1];
        const Growth& g = L.grow[L.material[l]];
        for(int c = s; c < e; c++)
        {
          if(!ok(c))
            continue;
          if(g.density > 0)
          {
            for(int k = 0; k < 3; k++)
              out.shift[c * 3 + k] = G.placed[size_t(c) * 3 + k];
            continue;
          }
          const int    a = c > s && ok(c - 1) ? L.verts[c - 1] : L.verts[c];
          const int    b = c + 1 < e && ok(c + 1) ? L.verts[c + 1] : L.verts[c];
          const double t[3] = {double(p[b * 3]) - p[a * 3], double(p[b * 3 + 1]) - p[a * 3 + 1], double(p[b * 3 + 2]) - p[a * 3 + 2]};
          const float* sd   = &out.side[c * 3];
          double       o[3] = {sd[1] * t[2] - sd[2] * t[1], sd[2] * t[0] - sd[0] * t[2], sd[0] * t[1] - sd[1] * t[0]};
          const double len  = std::hypot(o[0], o[1], o[2]);
          const int    v    = L.verts[c];
          const double away = o[0] * (p[v * 3] - cx) + o[1] * (p[v * 3 + 1] - cy) + o[2] * (p[v * 3 + 2] - cz);
          for(double& x : o)
            x = len > 0 ? (away < 0 ? -x : x) / len : 0;
          const double spread = g.radius * std::max(0.0, 1 + g.tipSeparation * gainOf(biasOf(out.along[c], g.bias), g.gain));
          const float  across = G.spot[size_t(l) * 2], outward = G.spot[size_t(l) * 2 + 1];
          for(int k = 0; k < 3; k++)
            out.shift[c * 3 + k] = float(spread * (across * sd[k] + outward * o[k]));
        }
      }
    });
  }

  // a midpoint lies across the strand between its ends' directions, halfway along
  out.side.resize(size_t(total) * 3);
  out.along.resize(total);
  out.line.resize(total);
  out.rootFade.resize(total);
  for(size_t s = 0; s < segments.size(); s++)
    for(int j = 0; j < kInner; j++)
    {
      const int   c = segments[s][0], mid = inner(s, j), d = c + 1;
      const float t = float(j + 1) / kPieces;
      float       dir[3];
      for(int k = 0; k < 3; k++)
        dir[k] = (1.f - t) * out.side[c * 3 + k] + t * out.side[d * 3 + k];
      const float len = std::hypot(dir[0], dir[1], dir[2]);
      for(int k = 0; k < 3; k++)
        out.side[mid * 3 + k] = len > 1e-6f ? dir[k] / len : out.side[c * 3 + k];
      out.along[mid] = (1.f - t) * out.along[c] + t * out.along[d];
      out.line[mid]  = out.line[c];
      out.rootFade[mid] = out.rootFade[c];
      if(!out.shift.empty())
        for(int k = 0; k < 3; k++)
          out.shift[mid * 3 + k] = (1.f - t) * out.shift[c * 3 + k] + t * out.shift[d * 3 + k];
    }

  // UVs across (0 on the -side edge, 1 on the +side) and along (0 root, 1 tip) the ribbon, not the
  // file's: those are each strand's root on the scalp, the same all along it, which leaves no
  // strand direction for an anisotropic highlight to follow
  r.values.assign(size_t(total) * 4, 0.f);
  for(int c = 0; c < total; c++)
  {
    r.values[c * 4 + 1] = out.along[c];
    r.values[c * 4 + 2] = 1;
    r.values[c * 4 + 3] = out.along[c];
  }
  r.levels.push_back(std::move(stencil));
  r.vertexCount = total * 2;
  // of the file's lines, thinned or not: it stands for the strands' width (ribbonWidths)
  out.spacing   = rootSpacing(p, *m.lines, [&](int c) { return m.lines->verts[c] >= 0 && m.lines->verts[c] < nv; });
  return out;
}

// Bone influences per vertex as compressed rows: vertex v's are [start[v], start[v + 1]).
struct Influences
{
  std::vector<int32_t> start, bone;
  std::vector<double>  weight;
};

// Sorts entries [from, to) of a row by weight, strongest first, keeping ties in order.
void strongestFirst(Influences& inf, int from, int to)
{
  for(int i = from + 1; i < to; i++)
  {
    const int32_t b = inf.bone[i];
    const double  w = inf.weight[i];
    int           j = i - 1;
    for(; j >= from && inf.weight[j] < w; j--)
    {
      inf.bone[j + 1]   = inf.bone[j];
      inf.weight[j + 1] = inf.weight[j];
    }
    inf.bone[j + 1]   = b;
    inf.weight[j + 1] = w;
  }
}

// Rows worked a chunk at a time side by side, each chunk into lists of its own, then put one after
// another: `row(r, out)` appends row r's entries to the chunk's lists. What comes out is what one
// pass over the rows makes.
template <class Row>
Influences rowsSideBySide(int rows, Row&& row)
{
  constexpr int           kChunk = 8192;
  const int               chunks = (rows + kChunk - 1) / kChunk;
  std::vector<Influences> parts(size_t(std::max(chunks, 0)));
  jobs::parallelFor(parts.size(), 1, [&](size_t begin, size_t end) {
    for(size_t c = begin; c < end; c++)
    {
      Influences& part  = parts[c];
      const int   first = int(c) * kChunk, last = std::min(rows, first + kChunk);
      part.start.assign(size_t(last - first) + 1, 0);
      for(int r = first; r < last; r++)
      {
        row(r, part);
        part.start[size_t(r - first) + 1] = int32_t(part.bone.size());
      }
    }
  });
  std::vector<size_t> base(parts.size() + 1, 0);
  for(size_t c = 0; c < parts.size(); c++)
    base[c + 1] = base[c] + parts[c].bone.size();
  Influences out;
  out.start.assign(size_t(std::max(rows, 0)) + 1, 0);
  out.bone.resize(base.back());
  out.weight.resize(base.back());
  jobs::parallelFor(parts.size(), 1, [&](size_t begin, size_t end) {
    for(size_t c = begin; c < end; c++)
    {
      const Influences& part = parts[c];
      std::copy(part.bone.begin(), part.bone.end(), out.bone.begin() + base[c]);
      std::copy(part.weight.begin(), part.weight.end(), out.weight.begin() + base[c]);
      for(size_t r = 1; r < part.start.size(); r++)
        out.start[c * kChunk + r] = int32_t(base[c] + size_t(part.start[r]));
    }
  });
  return out;
}

// One subdivision level's influences: each child vertex sums its parents' by the stencil weights,
// bones in the order first met. Under 1e-6 is dropped, and past eight only the strongest stay.
Influences refineInfluences(const Influences& src, const subdiv::Stencils& lv, int bones)
{
  // per bone, on each thread: its sum in this row, and the row it was last met in
  struct Scratch
  {
    std::vector<double>  acc;
    std::vector<int32_t> seen, order;
  };
  thread_local Scratch t;
  return rowsSideBySide(lv.rows(), [&](int row, Influences& out) {
    if(t.acc.size() < size_t(bones))
    {
      t.acc.resize(size_t(bones), 0.0);
      t.seen.resize(size_t(bones), -1);
      t.order.resize(size_t(bones), 0);
    }
    // the bones a row met are unmarked when it is done, so the next row (or call) starts clean
    int met = 0;
    for(int k = lv.rowStart[row]; k < lv.rowStart[row + 1]; k++)
    {
      const double w = lv.weight[k];
      const int    p = lv.col[k];
      for(int j = src.start[p]; j < src.start[p + 1]; j++)
      {
        const int b = src.bone[j];
        if(t.seen[b] != row)
        {
          t.seen[b]      = row;
          t.acc[b]       = 0;
          t.order[met++] = b;
        }
        t.acc[b] += src.weight[j] * w;
      }
    }
    for(int i = 0; i < met; i++)
      t.seen[t.order[i]] = -1;
    const int from = int(out.bone.size());
    for(int i = 0; i < met; i++)
    {
      const int b = t.order[i];
      if(t.acc[b] > 1e-6)
      {
        out.bone.push_back(b);
        out.weight.push_back(t.acc[b]);
      }
    }
    if(int(out.bone.size()) - from > 8)
    {
      strongestFirst(out, from, int(out.bone.size()));
      out.bone.resize(from + 8);
      out.weight.resize(from + 8);
    }
  });
}

}  // namespace

// Opens the zero-width ribbons to `widths[material]` (root, tip in cm), then welds normals across them.
void widenRibbons(mesh::BuiltMesh& m, const std::vector<std::array<double, 2>>& widths)
{
  if(!m.ribbon || !m.ribbon->offsets.empty())
    return;
  auto&              r = *m.ribbon;
  r.widths           = widths;
  std::vector<float> half(r.along.size(), 0.f);
  // each vertex moves on its own, and a hair has millions of them
  jobs::parallelFor(r.along.size(), 16384, [&](size_t begin, size_t end) {
    for(size_t i = begin; i < end; i++)
    {
      const int  mat = r.material[i];
      const auto w   = mat >= 0 && mat < int(widths.size()) ? widths[mat] : (widths.empty() ? std::array<double, 2>{0.1, 0.05} : widths[0]);
      // along is 0 at the root
      double gate = 1;
      if(r.along[i] < r.rootFade[i])
      {
        const double t = r.along[i] / r.rootFade[i];
        gate           = t * t * (3.0 - 2.0 * t);
      }
      const double across = (w[0] + (w[1] - w[0]) * r.along[i]) / 2 * gate;
      half[i]             = float(across);
      for(int k = 0; k < 3; k++)
        m.position[i * 3 + k] = float(m.position[i * 3 + k] + r.side[i * 3 + k] * across);
    }
  });
  NormalWelder(m.renderIndex, m.firstSplit, m.nextSplit, m.renderTris, m.renderVertexCount).full(m.position, m.normal);
  // what a drawer adds to each strand point: nothing reads the rest again, and it is a third of the mesh
  const size_t n = std::min(size_t(std::max(m.renderVertexCount, 0)), m.firstSplit.size());
  r.offsets.assign(size_t(std::max(m.renderVertexCount, 0)) * 3, 0.f);
  jobs::parallelFor(n, 16384, [&](size_t begin, size_t end) {
    for(size_t v = begin; v < end; v++)
    {
      const int32_t d = m.firstSplit[v];
      if(d < 0 || size_t(d) >= half.size())
        continue;
      for(size_t k = 0; k < 3; k++)
        r.offsets[v * 3 + k] = r.side[size_t(d) * 3 + k] * half[size_t(d)] + (r.shift.empty() ? 0.f : r.shift[size_t(d) * 3 + k]);
    }
  });
  std::vector<float>().swap(r.side);
  std::vector<float>().swap(r.along);
  std::vector<int32_t>().swap(r.material);
  std::vector<float>().swap(r.rootFade);
  std::vector<float>().swap(r.shift);
}

BuiltMesh build(const MeshInput& m)
{
  BuiltMesh out;
  const int nv = int(m.positions.size() / 3);
  const int np = int(m.polyStart.size()) - 1;
  out.dsonTris        = fan(m.polyStart, m.polyVerts, np);
  out.dsonVertexCount = nv;
  out.polyCount       = std::max(np, 0);
  out.subdivisionSurface = m.subdivisionSurface;
  out.cagePositions   = m.positions;
  if(m.lines || m.subdivisionSurface)
  {
    auto source = std::make_shared<MeshInput>(m);
    std::vector<float>().swap(source->positions);
    out.source = std::move(source);
  }
  if(np > 0)
  {
    out.cagePolyStart = m.polyStart;
    out.cagePolyVerts = m.polyVerts;
  }
  else if(m.lines && m.lines->start.size() > 1)
  {
    out.cageLineStart = m.lines->start;
    out.cageLineVerts = m.lines->verts;
  }
  const std::vector<int32_t> uvOfCorner = cornerUvs(m);

  // the faces drawn: the cage's polygons, or the refined quads with the cage polygon each came from
  int                      faceCount = 0;
  std::span<const int32_t> faceStart;  // empty: quads, four corners each
  std::span<const int32_t> faceVerts, faceUvs, facePoly;  // facePoly empty: face f is polygon f
  std::vector<float>       renderPositions;
  int                      renderCount = 0;
  std::span<const float>   uvValues;
  std::optional<Strands>   strands;
  if(np <= 0 && m.lines && m.lines->start.size() > 1)
    strands = strandRibbons(m);
  // a strand's material is its line's
  std::span<const int32_t>               faceMaterial = strands ? std::span<const int32_t>(m.lines->material) : std::span<const int32_t>(m.polyMaterial);
  std::shared_ptr<subdiv::Refinement>    refinement;
  if(strands)
  {
    refinement      = std::make_shared<subdiv::Refinement>(std::move(strands->refinement));
    renderPositions = subdiv::refineDense(*refinement, m.positions, 3);
    renderCount     = refinement->vertexCount;
    // point c's two drawn vertices are 2c and 2c + 1
    if(!strands->shift.empty())
      for(size_t v = 0; v * 3 < renderPositions.size(); v++)
        for(int k = 0; k < 3; k++)
          renderPositions[v * 3 + k] += strands->shift[(v >> 1) * 3 + k];
  }
  else if(m.level > 0 && np > 0)
  {
    int maxUv = int(m.uvs.size() / 2) - 1;
    for(int32_t uv : uvOfCorner)
      maxUv = std::max(maxUv, uv);
    std::vector<float> values(size_t(maxUv + 1) * 2, 0.f);
    std::copy_n(m.uvs.begin(), std::min(m.uvs.size(), values.size()), values.begin());
    refinement      = std::make_shared<subdiv::Refinement>(subdiv::refine({nv, m.polyStart, m.polyVerts, uvOfCorner, values}, m.level, m.boundary));
    renderPositions = subdiv::refineDense(*refinement, m.positions, 3);
    renderCount     = refinement->vertexCount;
  }
  else
  {
    renderPositions = m.positions;
    renderCount     = nv;
    faceCount       = std::max(np, 0);
    faceStart       = m.polyStart;
    faceVerts       = m.polyVerts;
    faceUvs         = uvOfCorner;
    uvValues        = m.uvs;
  }
  if(refinement)
  {
    faceCount = int(refinement->quadParent.size());
    faceVerts = refinement->quads;
    faceUvs   = refinement->quadValues;
    facePoly  = refinement->quadParent;
    uvValues  = refinement->values;
  }
  out.renderVertexCount = renderCount;

  // Split the render vertices by UV: each corner takes the split of its vertex with its UV, made when
  // first seen. A vertex's splits form a list in the order they were made (firstSplit, nextSplit).
  const int            corners = faceStart.empty() ? faceCount * 4 : faceStart[faceCount];
  std::vector<int32_t> firstSplit(renderCount, -1);
  std::vector<int32_t> nextSplitAll(corners), splitUv(corners);
  std::vector<uint32_t> splitVertex(corners), cornerSplit(corners);
  int                  count = 0;
  for(int c = 0; c < corners; c++)
  {
    const int v = faceVerts[c], uv = faceUvs.empty() ? v : faceUvs[c];
    int       sp = firstSplit[v], last = -1;
    while(sp >= 0 && splitUv[sp] != uv)
    {
      last = sp;
      sp   = nextSplitAll[sp];
    }
    if(sp < 0)
    {
      sp               = count++;
      splitVertex[sp]  = uint32_t(v);
      splitUv[sp]      = uv;
      nextSplitAll[sp] = -1;
      if(last < 0)
        firstSplit[v] = sp;
      else
        nextSplitAll[last] = sp;
    }
    cornerSplit[c] = uint32_t(sp);
  }
  out.renderIndex.assign(splitVertex.begin(), splitVertex.begin() + count);
  out.nextSplit.assign(nextSplitAll.begin(), nextSplitAll.begin() + count);
  out.firstSplit = std::move(firstSplit);
  out.position.assign(size_t(count) * 3, 0.f);
  out.uv.assign(size_t(count) * 2, 0.f);
  for(int i = 0; i < count; i++)
  {
    const size_t v       = size_t(out.renderIndex[i]) * 3;
    out.position[i * 3]     = renderPositions[v];
    out.position[i * 3 + 1] = renderPositions[v + 1];
    out.position[i * 3 + 2] = renderPositions[v + 2];
    const int u          = splitUv[i];
    if(u >= 0 && size_t(u) * 2 + 1 < uvValues.size())
    {
      out.uv[i * 2]     = uvValues[u * 2];
      out.uv[i * 2 + 1] = uvValues[u * 2 + 1];
    }
  }

  // Triangles: fanned per face, in face order (renderTris, on render vertices), and grouped by
  // material for drawing (fullIndex, on the splits, with the polygon of each in triPoly). A face whose
  // material index is negative is drawn by no group.
  auto startOf  = [&](int f) { return faceStart.empty() ? f * 4 : faceStart[f]; };
  auto sizeOf   = [&](int f) { return faceStart.empty() ? 4 : faceStart[f + 1] - faceStart[f]; };
  auto polyOf   = [&](int f) { return facePoly.empty() ? f : facePoly[f]; };
  int  materials = m.materialCount;
  for(int32_t mat : faceMaterial)
    materials = std::max(materials, mat + 1);
  std::vector<int32_t> perMaterial(materials, 0);
  size_t               triCount = 0;
  for(int f = 0; f < faceCount; f++)
  {
    const int n   = std::max(0, sizeOf(f) - 2);
    const int mat = faceMaterial[polyOf(f)];
    triCount += n;
    if(mat >= 0)
      perMaterial[mat] += n;
  }
  std::vector<int32_t> next(materials, 0);
  uint32_t             drawn = 0;
  for(int mi = 0; mi < materials; mi++)
  {
    next[mi] = int32_t(drawn);
    if(perMaterial[mi])
      out.groups.push_back({drawn * 3, uint32_t(perMaterial[mi]) * 3, mi});
    drawn += perMaterial[mi];
  }
  out.renderTris.assign(triCount * 3, 0);
  out.fullIndex.assign(size_t(drawn) * 3, 0);
  out.triPoly.assign(drawn, 0);
  size_t rt = 0;
  for(int f = 0; f < faceCount; f++)
  {
    const int pi = polyOf(f);
    const int mat = faceMaterial[pi];
    const int s = startOf(f), n = sizeOf(f);
    for(int k = 1; k + 1 < n; k++)
    {
      out.renderTris[rt++] = uint32_t(faceVerts[s]);
      out.renderTris[rt++] = uint32_t(faceVerts[s + k]);
      out.renderTris[rt++] = uint32_t(faceVerts[s + k + 1]);
      if(mat < 0)
        continue;
      const int t               = next[mat]++;
      out.fullIndex[t * 3]     = cornerSplit[s];
      out.fullIndex[t * 3 + 1] = cornerSplit[s + k];
      out.fullIndex[t * 3 + 2] = cornerSplit[s + k + 1];
      out.triPoly[t]           = uint32_t(pi);
    }
  }

  out.normal.assign(size_t(count) * 3, 0.f);
  // Strand ribbons have no width yet, so every triangle is degenerate and a weld would write zeros:
  // widenRibbons welds them once it has opened them.
  if(!strands)
  {
    timing::Scope tw("weld", 10);
    NormalWelder(out.renderIndex, out.firstSplit, out.nextSplit, out.renderTris, renderCount).full(out.position, out.normal);
  }

  // drawn vertex 2c is point c's edge on the -side, 2c + 1 on the +side
  if(strands)
  {
    Ribbon ribbon;
    ribbon.side.assign(size_t(count) * 3, 0.f);
    ribbon.along.assign(count, 0.f);
    ribbon.rootFade.assign(count, 0.f);
    ribbon.material.assign(count, 0);
    if(!strands->shift.empty())
      ribbon.shift.assign(size_t(count) * 3, 0.f);
    for(int i = 0; i < count; i++)
    {
      const uint32_t rv   = out.renderIndex[i];
      const uint32_t c    = rv >> 1;
      const float    sign = rv & 1 ? 1.f : -1.f;
      for(int k = 0; k < 3; k++)
        ribbon.side[i * 3 + k] = strands->side[c * 3 + k] * sign;
      if(!ribbon.shift.empty())
        for(int k = 0; k < 3; k++)
          ribbon.shift[i * 3 + k] = strands->shift[c * 3 + k];
      ribbon.along[i]    = strands->along[c];
      ribbon.rootFade[i] = strands->rootFade[c];
      ribbon.material[i] = m.lines->material[strands->line[c]];
    }
    ribbon.spacing = strands->spacing;
    out.ribbon     = std::move(ribbon);
  }
  // the faces were only for here: the mesh keeps the stencils
  if(refinement)
  {
    const size_t n = size_t(std::max(renderCount, 0));
    out.normalStart.assign(n + 1, 0);
    for(uint32_t v : out.renderTris)
      if(v < n)
        out.normalStart[v + 1]++;
    for(size_t v = 0; v < n; v++)
      out.normalStart[v + 1] += out.normalStart[v];
    std::vector<uint32_t> fill(out.normalStart.begin(), out.normalStart.end() - 1);
    out.normalTriangles.assign(out.normalStart[n], 0);
    for(size_t i = 0; i < out.renderTris.size(); i++)
      if(out.renderTris[i] < n)
        out.normalTriangles[fill[out.renderTris[i]]++] = uint32_t(i / 3);
    std::vector<int32_t>().swap(refinement->quads);
    std::vector<int32_t>().swap(refinement->quadValues);
    std::vector<int32_t>().swap(refinement->quadParent);
    std::vector<float>().swap(refinement->values);
  }
  out.refinement = std::move(refinement);
  out.bounds     = boundsOf(out.position);
  return out;
}

std::shared_ptr<BuiltMesh> remade(const BuiltMesh& mesh, std::span<const float> cage, int level, float keep, int pieces)
{
  if(!mesh.source)
    return nullptr;
  MeshInput input = *mesh.source;
  input.positions.assign(cage.begin(), cage.end());
  if(input.subdivisionSurface)
    input.level = level;
  if(input.lines)
  {
    input.lines->keep   = keep;
    input.lines->pieces = pieces;
  }
  auto out = std::make_shared<BuiltMesh>(build(input));
  if(out->ribbon && mesh.ribbon && !mesh.ribbon->widths.empty())
  {
    // what the strands left in have to cover
    const double                       scale = double(mesh.source->lines->keep) / double(keep);
    std::vector<std::array<double, 2>> widths = mesh.ribbon->widths;
    for(std::array<double, 2>& w : widths)
      w = {w[0] * scale, w[1] * scale};
    widenRibbons(*out, widths);
  }
  return out;
}

uint64_t buildBytes(const MeshInput& m)
{
  // from what they held when counted (docs/scene-memory-plan.md): a strand's triangle takes more, as it
  // has a ribbon and a stencil row of its own
  constexpr uint64_t kBytesPerStrandTriangle = 300, kBytesPerSmoothTriangle = 100;
  if(m.lines)
  {
    const Lines& l        = *m.lines;
    uint64_t     triangles = 0;
    for(size_t line = 0; line + 1 < l.start.size(); line++)
    {
      const uint64_t   segments = uint64_t(std::max(l.start[line + 1] - l.start[line] - 1, 0));
      const int32_t    material = line < l.material.size() ? l.material[line] : 0;
      const uint64_t   copies   = material >= 0 && size_t(material) < l.grow.size() ? 1 + uint64_t(std::max(l.grow[size_t(material)].perGuide, 0)) : 1;
      triangles += segments * 2 * uint64_t(std::clamp(l.pieces, 1, 2)) * copies;
    }
    return uint64_t(double(triangles) * std::clamp(double(l.keep), 0.0, 1.0)) * kBytesPerStrandTriangle;
  }
  // a level turns each polygon's corners into quads, and every level after makes each quad four
  uint64_t quads = m.polyVerts.size();
  for(int level = 1; level < m.level; level++)
    quads *= 4;
  return m.level > 0 ? quads * 2 * kBytesPerSmoothTriangle : 0;
}

uint64_t ramBytes(const BuiltMesh& m)
{
  const auto of = [](const auto& v) { return uint64_t(v.size()) * sizeof(v[0]); };
  uint64_t   bytes = of(m.position) + of(m.uv) + of(m.normal) + of(m.fullIndex) + of(m.groups) + of(m.triPoly) + of(m.renderIndex) + of(m.firstSplit)
                   + of(m.nextSplit) + of(m.renderTris) + of(m.normalStart) + of(m.normalTriangles) + of(m.dsonTris) + of(m.cagePolyStart) + of(m.cagePolyVerts) + of(m.cageLineStart)
                   + of(m.cageLineVerts) + of(m.cagePositions);
  if(m.source)
  {
    bytes += of(m.source->polyStart) + of(m.source->polyVerts) + of(m.source->polyMaterial) + of(m.source->uvs) + of(m.source->overrides);
    if(m.source->lines)
      bytes += of(m.source->lines->start) + of(m.source->lines->verts) + of(m.source->lines->material);
  }
  if(m.ribbon)
    bytes += of(m.ribbon->side) + of(m.ribbon->along) + of(m.ribbon->material) + of(m.ribbon->rootFade) + of(m.ribbon->shift) + of(m.ribbon->offsets);
  if(m.refinement)
    for(const subdiv::Stencils& s : m.refinement->levels)
      bytes += of(s.rowStart) + of(s.col) + of(s.weight);
  return bytes;
}

SkinOutput skin(const BuiltMesh& mesh, const SkinInput& s)
{
  // the cage's influences, without the zero ones
  const int rows  = int(s.start.size()) - 1;
  int       bones = s.rootBone + 1;
  for(size_t k = 0; k < s.bone.size(); k++)
    if(s.weight[k] > 0)
      bones = std::max(bones, s.bone[k] + 1);
  Influences inf = rowsSideBySide(std::max(rows, 0), [&](int v, Influences& out) {
    for(int k = s.start[v]; k < s.start[v + 1]; k++)
      if(s.weight[k] > 0)
      {
        out.bone.push_back(s.bone[k]);
        out.weight.push_back(s.weight[k]);
      }
  });
  if(mesh.refinement)
    for(const auto& lv : mesh.refinement->levels)
      inf = refineInfluences(inf, lv, bones);

  // the rows that keep four of more, strongest first; then each drawn vertex (a vertex's splits
  // share its row) takes its row's first four, side by side
  const int ninf = int(inf.start.size()) - 1;
  jobs::parallelFor(size_t(std::max(ninf, 0)), 16384, [&](size_t begin, size_t end) {
    for(size_t v = begin; v < end; v++)
      if(inf.start[v + 1] - inf.start[v] > 4)
        strongestFirst(inf, inf.start[v], inf.start[v + 1]);
  });
  const size_t count = mesh.renderIndex.size();
  SkinOutput   out;
  out.skinIndex.assign(count * 4, 0);
  out.skinWeight.assign(count * 4, 0.f);
  // eight kept only where some vertex has more than four
  bool more = false;
  for(int v = 0; v < ninf && !more; v++)
    more = inf.start[v + 1] - inf.start[v] > 4;
  if(more)
  {
    out.skinIndex8.assign(count * 8, 0);
    out.skinWeight8.assign(count * 8, 0.f);
  }
  jobs::parallelFor(count, 16384, [&](size_t begin, size_t end) {
    for(size_t i = begin; i < end; i++)
    {
      const uint32_t v    = mesh.renderIndex[i];
      const bool     has  = v + 1 < inf.start.size();
      const int      from = has ? inf.start[v] : 0;
      const int      n    = has ? inf.start[v + 1] - from : 0;
      const int      m    = std::min(4, n);
      double         sum  = 0;
      for(int k = 0; k < m; k++)
        sum += inf.weight[from + k];
      if(sum <= 0)
      {
        out.skinIndex[i * 4]  = uint16_t(s.rootBone);
        out.skinWeight[i * 4] = 1;
        continue;
      }
      for(int k = 0; k < m; k++)
      {
        out.skinIndex[i * 4 + k]  = uint16_t(inf.bone[from + k]);
        out.skinWeight[i * 4 + k] = float(inf.weight[from + k] / sum);
      }
      if(!more)
        continue;
      const int m8    = std::min(8, n);
      double    sum8  = 0;
      for(int k = 0; k < m8; k++)
        sum8 += inf.weight[from + k];
      for(int k = 0; k < m8; k++)
      {
        out.skinIndex8[i * 8 + k]  = uint16_t(inf.bone[from + k]);
        out.skinWeight8[i * 8 + k] = float(inf.weight[from + k] / sum8);
      }
    }
  });
  // where there were no weights the four above hold the root bone alone: so do the eight
  if(more)
    for(size_t i = 0; i < count; i++)
      if(out.skinWeight8[i * 8] == 0.f)
      {
        out.skinIndex8[i * 8]  = out.skinIndex[i * 4];
        out.skinWeight8[i * 8] = out.skinWeight[i * 4];
      }

  // the dual quaternion share: a map is refined like positions, then each drawn vertex takes its row's
  out.dualQuat = s.dualQuat;
  if(!s.dualQuatMap.empty() && int(s.dualQuatMap.size()) == rows)
  {
    std::vector<double> share(s.dualQuatMap.begin(), s.dualQuatMap.end());
    if(mesh.refinement)
      for(const auto& lv : mesh.refinement->levels)
      {
        std::vector<double> next(size_t(std::max(lv.rows(), 0)), 0.0);
        for(int row = 0; row < lv.rows(); row++)
          for(int k = lv.rowStart[row]; k < lv.rowStart[row + 1]; k++)
            if(size_t(lv.col[k]) < share.size())
              next[size_t(row)] += double(lv.weight[k]) * share[size_t(lv.col[k])];
        share = std::move(next);
      }
    out.dualQuatShare.assign(count, s.dualQuat);
    for(size_t i = 0; i < count; i++)
      if(mesh.renderIndex[i] < share.size())
        out.dualQuatShare[i] = float(share[mesh.renderIndex[i]]);
  }
  return out;
}

RenderTarget target(const BuiltMesh& mesh, const CageDeltas& d)
{
  return target(mesh.dsonVertexCount, d);
}

std::vector<int32_t> refinedQuads(const BuiltMesh& mesh)
{
  if(!mesh.refinement || mesh.refinement->levels.empty())
    return {};
  if(!mesh.refinement->quads.empty())
    return mesh.refinement->quads;
  // the faces are the finest quads, each fanned into two triangles in face order
  const size_t quads = mesh.renderTris.size() / 6;
  if(mesh.renderTris.size() != quads * 6)
    return {};
  std::vector<int32_t> out(quads * 4);
  for(size_t q = 0; q < quads; q++)
  {
    const uint32_t* t = &mesh.renderTris[q * 6];
    out[q * 4]        = int32_t(t[0]);
    out[q * 4 + 1]    = int32_t(t[1]);
    out[q * 4 + 2]    = int32_t(t[2]);
    out[q * 4 + 3]    = int32_t(t[5]);
  }
  return out;
}

RenderTarget target(int cageVertices, const CageDeltas& d)
{
  std::vector<uint32_t> cageIndices;
  std::vector<float>    cageDeltas;
  for(size_t i = 0; i < d.verts.size(); i++)
  {
    const int v = d.verts[i];
    if(v < 0 || v >= cageVertices)
      continue;
    cageIndices.push_back(uint32_t(v));
    cageDeltas.insert(cageDeltas.end(), d.deltas.begin() + i * 3, d.deltas.begin() + i * 3 + 3);
  }
  RenderTarget out;
  out.cageIndices = std::move(cageIndices);
  out.cageDeltas  = std::move(cageDeltas);
  return out;
}

RenderTarget target(const BuiltMesh&, std::vector<uint32_t> cageIndices, std::vector<float> cageDeltas)
{
  RenderTarget out;
  out.cageIndices = std::move(cageIndices);
  out.cageDeltas  = std::move(cageDeltas);
  return out;
}

const RenderTarget::Drawn& RenderTarget::drawn(const BuiltMesh& mesh) const
{
  const size_t key  = mesh.position.size() + 1;
  const auto   made = [&] {
    const size_t had = m_lazy->madeFor.load(std::memory_order_acquire);
    return had == key || had == kGiven;
  };
  if(made())
    return m_lazy->drawn;
  std::lock_guard lock(m_lazy->mutex);
  if(!made())
  {
    Drawn          out;
    subdiv::Sparse render;
    if(mesh.refinement)
      render = subdiv::refineSparse(*mesh.refinement, cageIndices, cageDeltas, 3);
    else
      render = {cageIndices, cageDeltas};
    // every split of a vertex that moves takes its delta: counted, then written, a chunk at a time
    // side by side, in the order one pass would write them
    constexpr size_t    kChunk = 16384;
    const size_t        n = render.indices.size(), chunks = (n + kChunk - 1) / kChunk;
    std::vector<size_t> at(chunks + 1, 0);
    const auto moves = [&](size_t i) { return render.data[i * 3] != 0 || render.data[i * 3 + 1] != 0 || render.data[i * 3 + 2] != 0; };
    const auto split = [&](uint32_t v) { return v < mesh.firstSplit.size() ? mesh.firstSplit[v] : -1; };
    jobs::parallelFor(chunks, 1, [&](size_t begin, size_t end) {
      for(size_t c = begin; c < end; c++)
        for(size_t i = c * kChunk; i < std::min(n, (c + 1) * kChunk); i++)
          if(moves(i))
            for(int32_t s = split(render.indices[i]); s >= 0; s = mesh.nextSplit[s])
              at[c + 1]++;
    });
    std::partial_sum(at.begin(), at.end(), at.begin());
    out.indices.resize(at[chunks]);
    out.deltas.resize(at[chunks] * 3);
    jobs::parallelFor(chunks, 1, [&](size_t begin, size_t end) {
      for(size_t c = begin; c < end; c++)
      {
        size_t o = at[c];
        for(size_t i = c * kChunk; i < std::min(n, (c + 1) * kChunk); i++)
          if(moves(i))
            for(int32_t s = split(render.indices[i]); s >= 0; s = mesh.nextSplit[s], o++)
            {
              out.indices[o] = uint32_t(s);
              std::copy_n(&render.data[i * 3], 3, &out.deltas[o * 3]);
            }
      }
    });
    m_lazy->drawn = std::move(out);
    m_lazy->madeFor.store(key, std::memory_order_release);
  }
  return m_lazy->drawn;
}

const RenderTarget::Drawn* RenderTarget::drawnIfMade() const
{
  return m_lazy->madeFor.load(std::memory_order_acquire) != 0 ? &m_lazy->drawn : nullptr;
}

void RenderTarget::setDrawn(Drawn d)
{
  std::lock_guard lock(m_lazy->mutex);
  if(m_lazy->madeFor.load(std::memory_order_acquire) != 0)
    return;
  m_lazy->drawn = std::move(d);
  m_lazy->madeFor.store(kGiven, std::memory_order_release);
}

bool RenderTarget::moves() const
{
  const auto any = [](const std::vector<float>& v) { return std::any_of(v.begin(), v.end(), [](float x) { return x != 0.f; }); };
  if(const Drawn* d = drawnIfMade(); d && cageDeltas.empty())
    return any(d->deltas);
  return any(cageDeltas);
}

bool drawnFromCage(const BuiltMesh& mesh)
{
  return mesh.refinement && (!mesh.ribbon || !mesh.ribbon->offsets.empty());
}

std::vector<float> shiftCage(BuiltMesh& mesh, std::span<const float> positions)
{
  if(positions.size() != mesh.cagePositions.size())
    throw std::runtime_error("the cage has " + std::to_string(mesh.cagePositions.size() / 3) + " vertices");
  std::vector<float> cageDelta(positions.size());
  for(size_t i = 0; i < positions.size(); i++)
    cageDelta[i] = float(double(positions[i]) - mesh.cagePositions[i]);
  std::copy(positions.begin(), positions.end(), mesh.cagePositions.begin());
  const std::vector<float> render = mesh.refinement ? subdiv::refineDense(*mesh.refinement, cageDelta, 3) : cageDelta;
  std::vector<float>       delta(mesh.renderIndex.size() * 3);
  for(size_t i = 0; i < mesh.renderIndex.size(); i++)
  {
    const size_t v   = size_t(mesh.renderIndex[i]) * 3;
    delta[i * 3]     = render[v];
    delta[i * 3 + 1] = render[v + 1];
    delta[i * 3 + 2] = render[v + 2];
  }
  return delta;
}

namespace {
// one letting go or making again at a time, whichever thread asks
std::mutex g_drawnMutex;
}  // namespace

bool letGoOfDrawn(BuiltMesh& m)
{
  std::lock_guard lock(g_drawnMutex);
  if(m.drawnLetGo || !m.refinement || !m.ribbon || m.ribbon->offsets.empty() || m.cagePositions.empty()
     || m.position.size() != m.renderIndex.size() * 3 || m.ribbon->offsets.size() != size_t(std::max(m.renderVertexCount, 0)) * 3)
    return false;
  m.letGoNormals = m.normal.size() == m.position.size();
  std::vector<float>().swap(m.position);
  std::vector<float>().swap(m.normal);
  std::vector<int32_t>().swap(m.firstSplit);
  std::vector<int32_t>().swap(m.nextSplit);
  m.drawnLetGo = true;
  m.drawnRev++;
  return true;
}

void ensureDrawn(const BuiltMesh& mesh)
{
  std::lock_guard lock(g_drawnMutex);
  if(!mesh.drawnLetGo)
    return;
  timing::Scope t("drawn vertices made again", 10);
  BuiltMesh&    m      = const_cast<BuiltMesh&>(mesh);
  const size_t  drawn  = m.renderIndex.size();
  const size_t  render = size_t(std::max(m.renderVertexCount, 0));
  // each render vertex's drawn vertices, chained in the order build made them, which is theirs
  m.firstSplit.assign(render, -1);
  m.nextSplit.assign(drawn, -1);
  {
    std::vector<int32_t> last(render, -1);
    for(size_t i = 0; i < drawn; i++)
    {
      const uint32_t v = m.renderIndex[i];
      if(v >= render)
        continue;
      if(last[v] < 0)
        m.firstSplit[v] = int32_t(i);
      else
        m.nextSplit[size_t(last[v])] = int32_t(i);
      last[v] = int32_t(i);
    }
  }
  // the cage refined, each strand point moved off its guide and across by its width
  const std::vector<float>  refined = subdiv::refineDense(*m.refinement, m.cagePositions, 3);
  const std::vector<float>& offsets = m.ribbon->offsets;
  m.position.assign(drawn * 3, 0.f);
  jobs::parallelFor(drawn, 16384, [&](size_t begin, size_t end) {
    for(size_t i = begin; i < end; i++)
    {
      const size_t v = size_t(m.renderIndex[i]) * 3;
      if(v + 2 < refined.size() && v + 2 < offsets.size())
        for(size_t k = 0; k < 3; k++)
          m.position[i * 3 + k] = refined[v + k] + offsets[v + k];
    }
  });
  m.normal.assign(m.letGoNormals ? drawn * 3 : 0, 0.f);
  if(m.letGoNormals)
    NormalWelder(m.renderIndex, m.firstSplit, m.nextSplit, m.renderTris, m.renderVertexCount).full(m.position, m.normal);
  m.drawnLetGo = false;
}

}  // namespace fv::mesh
