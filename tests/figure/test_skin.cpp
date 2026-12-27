// Skin weights per drawn vertex, worked a chunk of rows at a time side by side (a hair has millions):
// the indices and weights are the one-pass loop's, bit for bit, on a subdivided mesh with a seam, rows
// past four and past eight influences, and vertices with none.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iterator>
#include <set>
#include <vector>

#include <figure/dson/rig.hpp>
#include <figure/dson/store.hpp>
#include <figure/mesh/mesh_build.hpp>
#include <figure/subdiv/catmark.hpp>

namespace {

struct Influences
{
  std::vector<int32_t> start, bone;
  std::vector<double>  weight;
};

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

// mesh::skin as it was, one pass over the rows
fv::mesh::SkinOutput serialSkin(const fv::mesh::BuiltMesh& mesh, const fv::mesh::SkinInput& s)
{
  const int  rows = int(s.start.size()) - 1;
  Influences inf;
  inf.start.assign(size_t(std::max(rows, 0)) + 1, 0);
  int bones = s.rootBone + 1;
  for(int v = 0; v < rows; v++)
  {
    for(int k = s.start[v]; k < s.start[v + 1]; k++)
      if(s.weight[k] > 0)
      {
        inf.bone.push_back(s.bone[k]);
        inf.weight.push_back(s.weight[k]);
        bones = std::max(bones, s.bone[k] + 1);
      }
    inf.start[v + 1] = int32_t(inf.bone.size());
  }
  if(mesh.refinement)
    for(const auto& lv : mesh.refinement->levels)
    {
      const int  n = lv.rows();
      Influences out;
      out.start.assign(size_t(n) + 1, 0);
      std::vector<double>  acc(bones, 0.0);
      std::vector<int32_t> seen(bones, -1), order(bones, 0);
      for(int row = 0; row < n; row++)
      {
        int met = 0;
        for(int k = lv.rowStart[row]; k < lv.rowStart[row + 1]; k++)
          for(int j = inf.start[lv.col[k]]; j < inf.start[lv.col[k] + 1]; j++)
          {
            const int b = inf.bone[j];
            if(seen[b] != row)
            {
              seen[b]      = row;
              acc[b]       = 0;
              order[met++] = b;
            }
            acc[b] += inf.weight[j] * double(lv.weight[k]);
          }
        const int from = int(out.bone.size());
        for(int i = 0; i < met; i++)
          if(acc[order[i]] > 1e-6)
          {
            out.bone.push_back(order[i]);
            out.weight.push_back(acc[order[i]]);
          }
        if(int(out.bone.size()) - from > 8)
        {
          strongestFirst(out, from, int(out.bone.size()));
          out.bone.resize(from + 8);
          out.weight.resize(from + 8);
        }
        out.start[row + 1] = int32_t(out.bone.size());
      }
      inf = std::move(out);
    }
  const size_t         count = mesh.renderIndex.size();
  fv::mesh::SkinOutput out;
  out.skinIndex.assign(count * 4, 0);
  out.skinWeight.assign(count * 4, 0.f);
  std::vector<uint8_t> sorted(inf.start.size(), 0);
  for(size_t i = 0; i < count; i++)
  {
    const uint32_t v    = mesh.renderIndex[i];
    const bool     has  = v + 1 < inf.start.size();
    const int      from = has ? inf.start[v] : 0;
    const int      n    = has ? inf.start[v + 1] - from : 0;
    if(n > 4 && !sorted[v])
    {
      strongestFirst(inf, from, from + n);
      sorted[v] = 1;
    }
    const int m   = std::min(4, n);
    double    sum = 0;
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
  }
  return out;
}

}  // namespace

TEST(Skin, MadeSideBySideItIsTheOnePassResultBitForBit)
{
  // a 120 x 120 grid at SubD 2 with a seam down column 40
  constexpr int       n = 120;
  fv::mesh::MeshInput in;
  for(int y = 0; y <= n; y++)
    for(int x = 0; x <= n; x++)
      in.positions.insert(in.positions.end(), {float(x), float(y), 0.f});
  in.polyStart.push_back(0);
  for(int y = 0; y < n; y++)
    for(int x = 0; x < n; x++)
    {
      const int a = y * (n + 1) + x;
      in.polyVerts.insert(in.polyVerts.end(), {a, a + 1, a + n + 2, a + n + 1});
      in.polyStart.push_back(int(in.polyVerts.size()));
      in.polyMaterial.push_back(0);
    }
  in.uvs.assign(size_t(n + 1) * (n + 1) * 2, 0.f);
  for(int y = 0; y < n; y++)
    for(int v : {y * (n + 1) + 40, (y + 1) * (n + 1) + 40})
    {
      in.overrides.insert(in.overrides.end(), {y * n + 40, v, int(in.uvs.size() / 2)});
      in.uvs.insert(in.uvs.end(), {0.5f, float(y) / n});
    }
  in.level        = 2;
  const auto mesh = fv::mesh::build(in);
  ASSERT_GT(mesh.renderIndex.size(), size_t(mesh.renderVertexCount));

  // 40 bones: each vertex weighted to a few that change across the grid, so subdivided rows meet
  // more than eight; a corner left with none, and some zero weights
  fv::mesh::SkinInput s;
  s.rootBone = 3;
  s.start.push_back(0);
  for(int v = 0; v < (n + 1) * (n + 1); v++)
  {
    const int x = v % (n + 1), y = v / (n + 1);
    if(x > 100 && y > 100)
    {
      s.start.push_back(int32_t(s.bone.size()));
      continue;
    }
    for(int k = 0; k < 3 + (v % 3); k++)
    {
      s.bone.push_back((x / 7 + y / 5 + k * 3) % 40);
      s.weight.push_back(k == 1 && v % 11 == 0 ? 0.f : float(1 + std::sin(double(v + k))) / float(k + 1));
    }
    s.start.push_back(int32_t(s.bone.size()));
  }

  const auto got = fv::mesh::skin(mesh, s), want = serialSkin(mesh, s);
  ASSERT_EQ(got.skinIndex.size(), want.skinIndex.size());
  EXPECT_EQ(got.skinIndex, want.skinIndex);
  ASSERT_EQ(got.skinWeight.size(), want.skinWeight.size());
  EXPECT_EQ(std::memcmp(got.skinWeight.data(), want.skinWeight.data(), got.skinWeight.size() * sizeof(float)), 0);
}

// DAZ's skinning (gpu-figures-plan.md F3): up to eight influences a drawn vertex, summing to 1, whose
// first four renormalised are glTF's four; a dual quaternion map is refined as positions are (a map
// linear across the grid stays so).
TEST(Skin, EightInfluencesAndADualQuaternionMapFollowTheRefinement)
{
  constexpr int       n = 6;
  fv::mesh::MeshInput in;
  for(int y = 0; y <= n; y++)
    for(int x = 0; x <= n; x++)
      in.positions.insert(in.positions.end(), {float(x), float(y), 0.f});
  in.polyStart.push_back(0);
  for(int y = 0; y < n; y++)
    for(int x = 0; x < n; x++)
    {
      const int a = y * (n + 1) + x;
      in.polyVerts.insert(in.polyVerts.end(), {a, a + 1, a + n + 2, a + n + 1});
      in.polyStart.push_back(int(in.polyVerts.size()));
      in.polyMaterial.push_back(0);
    }
  in.level        = 1;
  const auto mesh = fv::mesh::build(in);

  fv::mesh::SkinInput s;
  s.start.push_back(0);
  for(int v = 0; v < (n + 1) * (n + 1); v++)
  {
    for(int k = 0; k < (v % 2 ? 6 : 2); k++)
    {
      s.bone.push_back((v + k) % 10);
      s.weight.push_back(1.f + float(k));
    }
    s.start.push_back(int32_t(s.bone.size()));
    s.dualQuatMap.push_back(float(v % (n + 1)) / n);
  }
  s.dualQuat = 1.f;
  const auto out   = fv::mesh::skin(mesh, s);
  const size_t count = mesh.renderIndex.size();
  ASSERT_EQ(out.skinIndex8.size(), count * 8);
  ASSERT_EQ(out.skinWeight8.size(), count * 8);
  size_t more = 0;
  for(size_t i = 0; i < count; i++)
  {
    double sum = 0, first4 = 0;
    for(int k = 0; k < 8; k++)
      sum += out.skinWeight8[i * 8 + k];
    for(int k = 0; k < 4; k++)
      first4 += out.skinWeight8[i * 8 + k];
    EXPECT_NEAR(sum, 1.0, 1e-5) << i;
    more += out.skinWeight8[i * 8 + 4] > 0;
    for(int k = 0; k < 4; k++)
    {
      EXPECT_EQ(out.skinIndex[i * 4 + k], out.skinIndex8[i * 8 + k]) << i;
      EXPECT_NEAR(out.skinWeight[i * 4 + k], out.skinWeight8[i * 8 + k] / first4, 1e-5) << i;
    }
  }
  EXPECT_GT(more, 0u);
  ASSERT_EQ(out.dualQuatShare.size(), count);
  for(size_t i = 0; i < count; i++)
    EXPECT_NEAR(out.dualQuatShare[i], mesh.position[i * 3] / n, 1e-5) << i;

  // four at most: the eight are not kept
  fv::mesh::SkinInput few;
  few.start = {0};
  for(int v = 0; v < (n + 1) * (n + 1); v++)
  {
    few.bone.push_back(v % 3);
    few.weight.push_back(1.f);
    few.start.push_back(int32_t(few.bone.size()));
  }
  EXPECT_TRUE(fv::mesh::skin(mesh, few).skinIndex8.empty());
}

// A skin modifier's settings (Genesis 3, 8 and 9 files): DualQuat is all dual quaternion; a blend map
// blends it with linear, kept as one value when uniform (Genesis 9's is 0.5 everywhere).
TEST(Skin, TheSkinSettingsGiveTheDualQuaternionShare)
{
  fv::dson::Rig rig;
  rig.root  = 0;
  rig.bones = {{"hip", 0}, {"thigh", 1}};
  const auto binding = [&](const std::string& extra) {
    const auto doc = fv::dson::parseDoc(R"({"skin": {"joints": [
        {"id": "hip", "node": "#hip", "node_weights": {"count": 3, "values": [[0, 1], [1, 0.5], [2, 1]]}},
        {"id": "thigh", "node": "#thigh", "node_weights": {"count": 1, "values": [[1, 0.5]]}}]})"
                                        + extra + "}");
    return fv::dson::skinBinding(*doc, doc->json, rig, 3);
  };
  const auto linear = binding("");
  ASSERT_TRUE(linear);
  EXPECT_EQ(linear->input.dualQuat, 0.f);
  EXPECT_TRUE(linear->input.dualQuatMap.empty());
  const auto dq = binding(R"(, "extra": [{"type": "skin_settings", "general_map_mode": "DualQuat"}])");
  EXPECT_EQ(dq->input.dualQuat, 1.f);
  const auto half = binding(R"(, "extra": [{"type": "skin_settings", "general_map_mode": "DualQuat",
      "blend_mode": "BlendLinearDualQuat", "blend_weights": {"count": 3, "values": [[0, 0.5], [1, 0.5], [2, 0.5]]}}])");
  EXPECT_EQ(half->input.dualQuat, 0.5f);
  EXPECT_TRUE(half->input.dualQuatMap.empty());
  const auto mapped = binding(R"(, "extra": [{"type": "skin_settings", "general_map_mode": "DualQuat",
      "blend_mode": "BlendLinearDualQuat", "blend_weights": {"count": 2, "values": [[0, 0.25], [2, 1]]}}])");
  EXPECT_EQ(mapped->input.dualQuatMap, (std::vector<float>{0.25f, 0.f, 1.f}));
}

// A hair drawn with a share of its strands: the cage keeps them all for the skin, morphs and a
// simulation, the ones drawn are spread evenly, and a smaller share's are some of a larger one's.
TEST(Skin, AHairDrawsAShareOfItsStrandsAndKeepsThemAllInItsCage)
{
  constexpr int       kStrands = 64, kPoints = 5;
  constexpr float     kApart   = 0.1f;
  fv::mesh::MeshInput input;
  fv::mesh::Lines     lines;
  lines.start = {0};
  for(int s = 0; s < kStrands; s++)
  {
    for(int p = 0; p < kPoints; p++)
    {
      lines.verts.push_back(int32_t(input.positions.size() / 3));
      input.positions.insert(input.positions.end(), {float(s) * kApart, -float(p), 0.f});
    }
    lines.start.push_back(int32_t(lines.verts.size()));
    lines.material.push_back(0);
  }
  input.lines = lines;
  const auto built = [&](float keep) {
    fv::mesh::MeshInput in = input;
    in.lines->keep         = keep;
    return fv::mesh::build(in);
  };
  const auto tris  = [](const fv::mesh::BuiltMesh& g) { return double(g.fullIndex.size() / 3); };
  const auto roots = [](const fv::mesh::BuiltMesh& g) {
    std::set<float> out;
    for(size_t i = 0; i < g.ribbon->along.size(); i++)
      if(g.ribbon->along[i] == 0.f)
        out.insert(g.position[i * 3]);
    return out;
  };
  const fv::mesh::BuiltMesh full = built(1.f), half = built(0.5f), quarter = built(0.25f);
  const double              perStrand = tris(full) / kStrands;
  EXPECT_NEAR(tris(half), kStrands / 2 * perStrand, perStrand);
  EXPECT_NEAR(tris(quarter), kStrands / 4 * perStrand, perStrand);
  for(const fv::mesh::BuiltMesh* g : {&half, &quarter})
  {
    EXPECT_EQ(g->cagePositions, full.cagePositions);
    EXPECT_EQ(g->cageLineStart, full.cageLineStart);
    EXPECT_EQ(g->cageLineVerts, full.cageLineVerts);
    EXPECT_EQ(g->dsonVertexCount, full.dsonVertexCount);
    EXPECT_EQ(g->ribbon->spacing, full.ribbon->spacing);
  }
  const std::set<float> all = roots(full), most = roots(half), few = roots(quarter);
  EXPECT_TRUE(std::includes(all.begin(), all.end(), most.begin(), most.end()));
  EXPECT_TRUE(std::includes(most.begin(), most.end(), few.begin(), few.end()));
  for(auto a = most.begin(), b = std::next(a); b != most.end(); ++a, ++b)
    EXPECT_LE(*b - *a, 3.5f * kApart);

  // what a hair grows goes with it, and so few still draws one
  fv::mesh::Growth grow;
  grow.perGuide    = 3;
  grow.radius      = 0.05f;
  input.lines->grow = {grow};
  const fv::mesh::BuiltMesh grown = built(1.f), thinned = built(0.5f), least = built(0.001f);
  EXPECT_NEAR(tris(grown), tris(full) * 4, 1e-6);
  EXPECT_NEAR(tris(thinned), tris(grown) / 2, perStrand);
  EXPECT_EQ(thinned.ribbon->shift.size(), thinned.ribbon->along.size() * 3);
  EXPECT_GE(tris(least), perStrand);
}

// A hair drawn one piece a segment, the memory fit's first step down for it: every strand and the same
// shape, as the second piece's point lies on the segment's chord, in half the triangles and vertices;
// the cage and the drawn line points are the same, and made again it is as it was.
TEST(Skin, AHairInOnePieceASegmentDrawsTheSameShapeInHalfTheTriangles)
{
  constexpr int       kStrands = 16, kPoints = 6;
  fv::mesh::MeshInput input;
  fv::mesh::Lines     lines;
  lines.start = {0};
  for(int s = 0; s < kStrands; s++)
  {
    for(int p = 0; p < kPoints; p++)
    {
      lines.verts.push_back(int32_t(input.positions.size() / 3));
      // a curl, so a segment's chord is not the strand's line
      const float a = 0.7f * float(p) + 0.3f * float(s);
      input.positions.insert(input.positions.end(), {float(s) * 0.2f + 0.3f * std::cos(a), -float(p), 0.3f * std::sin(a)});
    }
    lines.start.push_back(int32_t(lines.verts.size()));
    lines.material.push_back(0);
  }
  input.lines = lines;
  const auto built = [&](int pieces) {
    fv::mesh::MeshInput in = input;
    in.lines->pieces       = pieces;
    return fv::mesh::build(in);
  };
  const fv::mesh::BuiltMesh two = built(2), one = built(1);
  constexpr int             kSegments = kStrands * (kPoints - 1), kLinePoints = kStrands * kPoints;
  EXPECT_EQ(two.fullIndex.size() / 3, size_t(kSegments) * 4);
  EXPECT_EQ(one.fullIndex.size() / 3, size_t(kSegments) * 2);
  EXPECT_EQ(one.position.size() / 3, size_t(kLinePoints) * 2);
  EXPECT_EQ(two.position.size() / 3, size_t(kLinePoints + kSegments) * 2);
  EXPECT_EQ(one.cagePositions, two.cagePositions);
  EXPECT_EQ(one.cageLineVerts, two.cageLineVerts);
  EXPECT_EQ(one.dsonVertexCount, two.dsonVertexCount);
  // what one piece draws, two pieces draw too; the rest of two pieces' points lie on their segments'
  // chords, halfway, so the shape is the same
  const auto at = [](const std::vector<float>& p, size_t v) { return std::array<float, 3>{p[v * 3], p[v * 3 + 1], p[v * 3 + 2]}; };
  std::multiset<std::array<float, 3>> left;
  for(size_t v = 0; v < two.position.size() / 3; v++)
    left.insert(at(two.position, v));
  for(size_t v = 0; v < one.position.size() / 3; v++)
  {
    const auto found = left.find(at(one.position, v));
    ASSERT_NE(found, left.end()) << v;
    left.erase(found);
  }
  ASSERT_EQ(left.size(), size_t(kSegments) * 2);
  std::vector<std::array<float, 3>> halfway;
  for(int s = 0; s < kStrands; s++)
    for(int p = 0; p + 1 < kPoints; p++)
    {
      const float* a = &input.positions[size_t(s * kPoints + p) * 3];
      const float* b = &input.positions[size_t(s * kPoints + p + 1) * 3];
      halfway.push_back({0.5f * (a[0] + b[0]), 0.5f * (a[1] + b[1]), 0.5f * (a[2] + b[2])});
    }
  for(const std::array<float, 3>& q : left)
  {
    float nearest = INFINITY;
    for(const std::array<float, 3>& h : halfway)
      nearest = std::min(nearest, std::hypot(q[0] - h[0], q[1] - h[1], q[2] - h[2]));
    EXPECT_LT(nearest, 1e-5f);
  }
  EXPECT_EQ(fv::mesh::buildBytes(input) / 2, [&] {
    fv::mesh::MeshInput in = input;
    in.lines->pieces       = 1;
    return fv::mesh::buildBytes(in);
  }());

  const auto made  = fv::mesh::remade(two, two.cagePositions, 0, 1.f, 1);
  ASSERT_NE(made, nullptr);
  EXPECT_EQ(made->fullIndex, one.fullIndex);
  EXPECT_EQ(made->position, one.position);
  EXPECT_EQ(made->source->lines->pieces, 1);
  const auto again = fv::mesh::remade(*made, made->cagePositions, 0, 1.f, 2);
  EXPECT_EQ(again->fullIndex, two.fullIndex);
  EXPECT_EQ(again->position, two.position);
}

// A strand of few points shows no corners where its middle points are on a curve through them: those of one
// round a circle are nearly on it, and not on the chords inside it; and a straight one stays straight and even,
// out to its ends
TEST(Skin, AStrandCanBeDrawnAsACurveThroughItsPoints)
{
  constexpr float     kRadius = 5.f, kTurn = 0.35f;
  constexpr int       kPoints = 9;
  fv::mesh::MeshInput input;
  fv::mesh::Lines     lines{.curved = true};
  lines.start = {0};
  for(int p = 0; p < kPoints; p++)
    input.positions.insert(input.positions.end(), {kRadius * std::cos(kTurn * float(p)), kRadius * std::sin(kTurn * float(p)), 0.f});
  for(int p = 0; p < kPoints; p++)
    input.positions.insert(input.positions.end(), {20.f, -float(p), 0.f});
  for(int l = 0; l < 2; l++)
  {
    for(int p = 0; p < kPoints; p++)
      lines.verts.push_back(l * kPoints + p);
    lines.start.push_back(int32_t(lines.verts.size()));
    lines.material.push_back(0);
  }
  input.lines                    = lines;
  const fv::mesh::BuiltMesh geo  = fv::mesh::build(input);  // (not widened: both its edges are on the strand)
  constexpr int             kMid = 2 * kPoints * 2;         // drawn after the points, two to a middle
  ASSERT_EQ(geo.renderVertexCount, kMid + 2 * (kPoints - 1) * 2);
  std::vector<std::array<float, 3>> at(size_t(geo.renderVertexCount));
  for(size_t i = 0; i < geo.renderIndex.size(); i++)
    at[geo.renderIndex[i]] = {geo.position[i * 3], geo.position[i * 3 + 1], geo.position[i * 3 + 2]};
  const float chord = kRadius * std::cos(kTurn / 2);
  for(int s = 1; s + 1 < kPoints - 1; s++)
  {
    const auto& mid = at[size_t(kMid + s * 2)];
    EXPECT_NEAR(std::hypot(mid[0], mid[1]), kRadius, 0.1f * (kRadius - chord)) << s;
  }
  for(int s = 0; s < kPoints - 1; s++)
  {
    const auto& mid = at[size_t(kMid + (kPoints - 1 + s) * 2)];
    EXPECT_NEAR(mid[0], 20.f, 1e-5f) << s;
    EXPECT_NEAR(mid[1], -(float(s) + 0.5f), 1e-5f) << s;
  }
}

// A strand's width grows in from its root over 6% of it, and over no more than 1 cm: as a share alone,
// 60 cm hair stayed under its width for 3.6 cm, and the crown looked thin.
TEST(Skin, ALongStrandReachesItsWidthWithinACentimetre)
{
  fv::mesh::MeshInput input;
  fv::mesh::Lines     lines;
  lines.start = {0};
  const auto strand = [&](int points, float step, int material) {
    const int first = int(input.positions.size() / 3);
    for(int p = 0; p < points; p++)
    {
      input.positions.insert(input.positions.end(), {float(material) * 5.f, -step * float(p), 0.f});
      lines.verts.push_back(first + p);
    }
    lines.start.push_back(int32_t(lines.verts.size()));
    lines.material.push_back(material);
  };
  strand(61, 1.f, 0);    // 60 cm
  strand(51, 0.2f, 1);   // 10 cm
  input.materialCount = 2;
  input.lines         = lines;
  auto geo            = fv::mesh::build(input);
  ASSERT_TRUE(geo.ribbon);
  const fv::mesh::Ribbon r = *geo.ribbon;  // what widening lets go of
  fv::mesh::widenRibbons(geo, {{0.2, 0.2}, {0.2, 0.2}});
  EXPECT_TRUE(geo.ribbon->side.empty());
  EXPECT_TRUE(geo.ribbon->along.empty());
  EXPECT_TRUE(geo.ribbon->material.empty());
  EXPECT_TRUE(geo.ribbon->rootFade.empty());

  const auto half = [&](int material, float along) {
    int   best = -1;
    float gap  = INFINITY;
    for(size_t i = 0; i < r.along.size(); i++)
      if(r.material[i] == material && std::abs(r.along[i] - along) < gap)
      {
        gap  = std::abs(r.along[i] - along);
        best = int(i);
      }
    const float* o = &geo.ribbon->offsets[size_t(geo.renderIndex[size_t(best)]) * 3];
    return std::hypot(o[0], o[1], o[2]);
  };
  EXPECT_EQ(half(0, 0.f), 0.f);
  // the long strand: halfway at half a centimetre, full from a centimetre out
  EXPECT_NEAR(half(0, 0.5f / 60), 0.05f, 0.001f);
  EXPECT_NEAR(half(0, 1.f / 60), 0.1f, 1e-5f);
  EXPECT_NEAR(half(0, 3.f / 60), 0.1f, 1e-5f);
  // the short one keeps its share: halfway at 3%, 3 mm out
  EXPECT_EQ(half(1, 0.f), 0.f);
  EXPECT_NEAR(half(1, 0.03f), 0.05f, 0.001f);
  EXPECT_NEAR(half(1, 0.06f), 0.1f, 1e-5f);
}

// Strand hair with no joints (FE Shawl, Pixie Cut) follows the figure in DAZ Studio through a dForce
// modifier. Left without a skin it stayed where the file puts it, whatever the figure's pose or shape.
TEST(Skin, StrandsWithoutJointsRideTheBoneTheirGroupNames)
{
  fv::dson::Rig rig;
  rig.root  = 0;
  rig.bones = {{"hip", 0}, {"neck2", 1}, {"head", 2}};
  const auto binding = [&](const std::string& joints, const std::string& map, const std::string& polys = "[]") {
    const auto doc = fv::dson::parseDoc(R"({"geo": {"polygon_groups": {"values": ["default", "head", "neck2", "other"]},
        "polylist": {"values": )" + polys + R"(},
        "polyline_list": {"values": [[1, 0, 0, 1], [2, 0, 2, 3], [3, 0, 4, 5]]}},
        "mod": {"skin": {"joints": )" + joints + R"(, "selection_map": [{"id": "m", "mappings": )" + map + R"(}]}}})");
    return fv::dson::strandBinding(*doc, doc->json.at("mod"), doc->json.at("geo"), rig, 7);
  };
  const auto bound = binding("[]", R"([["head", "head"], ["neck2", "neck2"], ["other", "no such bone"]])");
  ASSERT_TRUE(bound);
  // one full influence per vertex: the head's strand, the neck's, the head for a group it can't place,
  // and the head for a vertex on no strand
  ASSERT_EQ(bound->input.start, (std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7}));
  const auto boneOf = [&](int v) { return bound->order[size_t(bound->input.bone[size_t(v)])]; };
  EXPECT_EQ(std::vector<int>({boneOf(0), boneOf(1)}), std::vector<int>({2, 2}));
  EXPECT_EQ(std::vector<int>({boneOf(2), boneOf(3)}), std::vector<int>({1, 1}));
  EXPECT_EQ(std::vector<int>({boneOf(4), boneOf(5), boneOf(6)}), std::vector<int>({2, 2, 2}));
  EXPECT_EQ(bound->input.weight, std::vector<float>(7, 1.f));

  // weights in the file are the file's business, and a mesh with polygons isn't strand hair
  EXPECT_FALSE(binding(R"([{"id": "head", "node": "#head"}])", "[]"));
  EXPECT_FALSE(binding("[]", "[]", "[[0, 0, 0, 1, 2]]"));
}
