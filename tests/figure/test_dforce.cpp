// dForce: the settle drapes cloth over a collider and keeps it outside, holds cloth together under
// its own weight, turns colliders along their bones, the drape is the cage delta whose skinning
// gives the simulated shape, and the cloth settings are read from the scene's modifiers.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <atomic>
#include <thread>

#include <figure/physics/cloth/cloth.hpp>
#include <figure/physics/skin.hpp>
#include <figure/physics/cloth/backend.hpp>
#include <figure/physics/hair/strands.hpp>
#include <figure/dson/dforce.hpp>
#include <figure/figure.hpp>
#include <figure/io/timing.hpp>
#include <figure/jobs/pool.hpp>
#include <figure/morph/morph_set.hpp>

namespace {

using namespace fv;

// An n x n grid of quads in the xz plane at height y, from -n/2 to n/2; faces up
struct Grid
{
  std::vector<float>    pos;
  std::vector<uint32_t> tris;
  std::vector<int32_t>  polyStart{0}, polyVerts;
};

Grid grid(int n, float y)
{
  Grid g;
  for(int z = 0; z <= n; z++)
    for(int x = 0; x <= n; x++)
      g.pos.insert(g.pos.end(), {float(x) - n / 2.f, y, float(z) - n / 2.f});
  const auto at = [&](int x, int z) { return uint32_t(z * (n + 1) + x); };
  for(int z = 0; z < n; z++)
    for(int x = 0; x < n; x++)
    {
      g.tris.insert(g.tris.end(), {at(x, z), at(x, z + 1), at(x + 1, z), at(x + 1, z), at(x, z + 1), at(x + 1, z + 1)});
      g.polyVerts.insert(g.polyVerts.end(), {int32_t(at(x, z)), int32_t(at(x, z + 1)), int32_t(at(x + 1, z + 1)), int32_t(at(x + 1, z))});
      g.polyStart.push_back(int32_t(g.polyVerts.size()));
    }
  return g;
}

physics::cloth::Surface cloth_(const Grid& g);
physics::cloth::Surface cloth(const Grid& g) { return cloth_(g); }
physics::cloth::Surface cloth_(const Grid& g)
{
  physics::cloth::Surface m;
  const size_t       n = g.pos.size() / 3;
  m.rest = m.posed = g.pos;
  m.tris           = g.tris;
  m.polyStart      = g.polyStart;
  m.polyVerts      = g.polyVerts;
  m.kind           = physics::cloth::Surface::Kind::eDynamic;
  m.strength.assign(n, 1.f);
  m.stretch.assign(n, 0.8f);
  m.shear.assign(n, 0.2f);
  m.bend.assign(n, 0.5f);
  m.buckling.assign(n, 0.05f);
  m.bucklingRatio.assign(n, 0.7f);
  m.density.assign(n, 180.f);
  m.contraction.assign(n, 1.f);
  m.damping.assign(n, 0.1f);
  m.friction.assign(n, 0.4f);
  m.offset.assign(n, 0.2f);
  m.layer.assign(n, 0);
  m.selfCollide.assign(n, 1);
  m.collide.assign(n, 1);
  m.visible.assign(n, 1);
  m.gravity = {0, -980, 0};
  return m;
}

}  // namespace

TEST(Dforce, clothFallsOntoAColliderAndStaysOutsideIt)
{
  const Grid body = grid(8, 0);
  const Grid veil = grid(4, 3);
  const auto out  = physics::cloth::settle({physics::cloth::Surface::collider(body.pos, body.pos, body.tris, physics::cloth::kBodyLayer, 0.2f, 0.4f), cloth(veil)});
  ASSERT_EQ(out.size(), 2u);
  // the collider is where it was; the cloth came down to rest above it
  EXPECT_EQ(out[0], body.pos);
  for(size_t v = 0; v < out[1].size() / 3; v++)
  {
    const float y = out[1][v * 3 + 1];
    EXPECT_LT(y, 1.0f) << v;
    EXPECT_GT(y, 0.0f) << v;
  }
}

// What a vertex can't collide with is no work for the start: a hair's own faces, hundreds of thousands in a small
// space around every vertex, took 40 s of a frame (Classic Messy Bob Hair, 342,000 vertices)
TEST(Dforce, theStartPassesOverFacesNoVertexCanTouch)
{
  Grid sheet = grid(400, 0.1f);
  for(size_t v = 0; v < sheet.pos.size() / 3; v++)
  {
    sheet.pos[v * 3] *= 0.01f;
    sheet.pos[v * 3 + 2] *= 0.01f;
  }
  const Grid body = grid(8, 0);
  const auto model = physics::cloth::Model::build({physics::cloth::Surface::collider(body.pos, body.pos, body.tris, physics::cloth::kBodyLayer, 0.2f, 0.4f), cloth(sheet)}, 0.15f, false);
  std::vector<float> x     = model.rest;
  const auto         begun = std::chrono::steady_clock::now();
  physics::cloth::separateStart(model, x);
  EXPECT_LT(std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count(), 5.0);
  // and the start is what it was: out of the body by the gap, and not out of its own faces
  const size_t first = size_t(model.base[1]);
  for(size_t v = 0; v < sheet.pos.size() / 3; v += 997)
    EXPECT_NEAR(x[(first + v) * 3 + 1], 0.2f, 1e-3f) << v;
}

TEST(Dforce, theStartStillMovesAClothOutOfOneUnderIt)
{
  const Grid body = grid(8, 0), under = grid(4, 1), over = grid(4, 1.1f);
  physics::cloth::Surface top = cloth(over);
  top.layer.assign(top.layer.size(), 1);
  const auto model = physics::cloth::Model::build({physics::cloth::Surface::collider(body.pos, body.pos, body.tris, physics::cloth::kBodyLayer, 0.2f, 0.4f), cloth(under), top}, 0.15f, false);
  std::vector<float> x = model.rest;
  physics::cloth::separateStart(model, x);
  EXPECT_NEAR(x[size_t(model.base[1]) * 3 + 1], 1.f, 1e-3f) << "clear of the body, it stays";
  EXPECT_NEAR(x[size_t(model.base[2]) * 3 + 1], 1.2f, 1e-3f) << "by the gap, over the cloth under it";
}

TEST(Dforce, theStartMovesTheLowestLayerFirst)
{
  // the upper cloth comes first in the list, and still sees the lower one where it ended up
  const Grid body = grid(8, 0), under = grid(4, 0.1f), over = grid(4, 0.25f);
  physics::cloth::Surface top = cloth(over);
  top.layer.assign(top.layer.size(), 1);
  const auto model = physics::cloth::Model::build({physics::cloth::Surface::collider(body.pos, body.pos, body.tris, physics::cloth::kBodyLayer, 0.2f, 0.4f), top, cloth(under)}, 0.15f, false);
  std::vector<float> x = model.rest;
  physics::cloth::separateStart(model, x);
  EXPECT_NEAR(x[size_t(model.base[2]) * 3 + 1], 0.2f, 1e-3f) << "by the gap, over the body";
  EXPECT_NEAR(x[size_t(model.base[1]) * 3 + 1], 0.4f, 1e-3f) << "by the gap, over where the cloth under it went";
}

TEST(Dforce, clothLostInsideAColliderIsBroughtBackOut)
{
  // a veil that starts 2.5 cm under the body, deeper than the start separates: every frame puts
  // what lies behind the nearest body face back outside it, so it ends resting on the body
  const Grid body = grid(8, 0), veil = grid(4, -2.5f);
  const auto collider = physics::cloth::Surface::collider(body.pos, body.pos, body.tris, physics::cloth::kBodyLayer, 0.2f, 0.4f);
  const auto out      = physics::cloth::settle({collider, cloth(veil)});
  for(size_t v = 0; v < out[1].size() / 3; v++)
  {
    EXPECT_GT(out[1][v * 3 + 1], 0.0f) << v;
    EXPECT_LT(out[1][v * 3 + 1], 1.0f) << v;
  }
  // without it, the cloth stays under and falls
  physics::cloth::Options opts;
  opts.recoverLost = false;
  const auto under  = physics::cloth::settle({collider, cloth(veil)}, opts);
  for(size_t v = 0; v < under[1].size() / 3; v++)
    EXPECT_LT(under[1][v * 3 + 1], -2.5f) << v;
}

TEST(Dforce, restingClothGripsTheFaceItLiesOn)
{
  // a sheet on a slope of 20 degrees: friction 0.5 holds it, none lets it slide (tan 20 = 0.36)
  const auto slidOver = [](float friction) {
    const float pi = float(std::acos(-1.0)), sn = std::sin(20 * pi / 180), cs = std::cos(20 * pi / 180);
    Grid        slope = grid(60, 0), sheet = grid(12, 0.5f);
    const auto  tilt = [&](std::vector<float>& pos) {
      for(size_t v = 0; v < pos.size() / 3; v++)
      {
        const float x = pos[v * 3], y = pos[v * 3 + 1];
        pos[v * 3]     = x * cs + y * sn;
        pos[v * 3 + 1] = -x * sn + y * cs;
      }
    };
    tilt(slope.pos);
    tilt(sheet.pos);
    physics::cloth::Surface body = physics::cloth::Surface::collider(slope.pos, slope.pos, slope.tris, physics::cloth::kBodyLayer, 0.2f, friction);
    physics::cloth::Surface m    = cloth(sheet);
    std::fill(m.friction.begin(), m.friction.end(), friction);
    physics::cloth::CpuBackend sim({body, m});
    const auto       start = sim.positions()[1];
    for(int f = 0; f < 90; f++)
      sim.frame(1, 1);
    const auto now = sim.positions()[1];
    double     mean = 0;
    for(size_t v = 0; v < now.size() / 3; v++)
      mean += double(now[v * 3] - start[v * 3]) / double(now.size() / 3);
    return float(mean);
  };
  const float gripped = slidOver(0.5f), slippery = slidOver(0.f);
  EXPECT_GT(slippery, 50.f);
  EXPECT_LT(std::fabs(gripped), 2.f);
}

TEST(Dforce, aHangingStripKeepsItsLength)
{
  // a 4 x 30 cm strip pinned along its top edge: it hangs about its rest length. The one-sweep
  // solver leaves a little sag, bounded here; the old solver let it hang several times its length
  const int w = 4, h = 30;
  Grid      strip;
  for(int r = 0; r <= h; r++)
    for(int c = 0; c <= w; c++)
      strip.pos.insert(strip.pos.end(), {float(c), float(-r), 0.f});
  const auto at = [&](int c, int r) { return uint32_t(r * (w + 1) + c); };
  for(int r = 0; r < h; r++)
    for(int c = 0; c < w; c++)
    {
      strip.tris.insert(strip.tris.end(), {at(c, r), at(c, r + 1), at(c + 1, r), at(c + 1, r), at(c, r + 1), at(c + 1, r + 1)});
      strip.polyVerts.insert(strip.polyVerts.end(), {int32_t(at(c, r)), int32_t(at(c, r + 1)), int32_t(at(c + 1, r + 1)), int32_t(at(c + 1, r))});
      strip.polyStart.push_back(int32_t(strip.polyVerts.size()));
    }
  auto m = cloth(strip);
  for(int c = 0; c <= w; c++)
    m.strength[at(c, 0)] = 0;
  const auto out = physics::cloth::settle({m});
  for(int c = 0; c <= w; c++)
  {
    const float bottom = -out[0][at(c, h) * 3 + 1];
    EXPECT_GT(bottom, h * 0.98f) << c;
    EXPECT_LT(bottom, h * 1.05f) << c;
  }
}

namespace {

// A sheet hanging from its top row, `rows` centimetres long, in rows and columns `cell` centimetres apart.
physics::cloth::Surface hangingSheet(int columns, int rows, float cell, float stretch)
{
  Grid g;
  for(int r = 0; r <= rows; r++)
    for(int c = 0; c <= columns; c++)
      g.pos.insert(g.pos.end(), {float(c) * cell, -float(r) * cell, 0.f});
  const auto at = [&](int c, int r) { return uint32_t(r * (columns + 1) + c); };
  for(int r = 0; r < rows; r++)
    for(int c = 0; c < columns; c++)
    {
      g.tris.insert(g.tris.end(), {at(c, r), at(c, r + 1), at(c + 1, r), at(c + 1, r), at(c, r + 1), at(c + 1, r + 1)});
      g.polyVerts.insert(g.polyVerts.end(), {int32_t(at(c, r)), int32_t(at(c, r + 1)), int32_t(at(c + 1, r + 1)), int32_t(at(c + 1, r))});
      g.polyStart.push_back(int32_t(g.polyVerts.size()));
    }
  physics::cloth::Surface m = cloth(g);
  std::fill(m.stretch.begin(), m.stretch.end(), stretch);
  for(int c = 0; c <= columns; c++)
    m.strength[at(c, 0)] = 0.f;
  return m;
}

// How far the sheet's bottom row has come down, over how long it is.
float hangsAt(const std::vector<float>& pos, float length)
{
  float lowest = 0;
  for(size_t v = 0; v < pos.size() / 3; v++)
    lowest = std::min(lowest, pos[v * 3 + 1]);
  return -lowest / length;
}

}  // namespace

TEST(Dforce, reachLinksCarryAHangingSheetToWhatHoldsIt)
{
  // two metres of fine cloth from one row: edge by edge the sweeps can't bring the load up in time
  const auto hang = [](bool links) {
    physics::cloth::Options opts;
    opts.reachLinks = links;
    physics::cloth::CpuBackend sim({hangingSheet(10, 200, 1.f, 0.8f)}, opts);
    for(int f = 0; f < 45; f++)
      sim.frame(1, 1, 3.f);
    return hangsAt(sim.positions()[0], 200.f);
  };
  const float without = hang(false), with = hang(true);
  EXPECT_LT(with - 1.f, (without - 1.f) * 0.5f) << "without " << without << " with " << with;
}

TEST(Dforce, reachLinksFollowTheThreadsAtTheFabricsCompliance)
{
  const physics::cloth::Model flat = physics::cloth::Model::build({hangingSheet(40, 40, 1.f, 0.8f)}, 0.15f);
  int                      links = 0;
  for(const physics::cloth::Distance& e : flat.edges)
  {
    if(e.kind != physics::cloth::DistanceKind::eReach)
      continue;
    links++;
    const float dx = std::fabs(flat.rest[size_t(e.a) * 3] - flat.rest[size_t(e.b) * 3]), dy = std::fabs(flat.rest[size_t(e.a) * 3 + 1] - flat.rest[size_t(e.b) * 3 + 1]);
    // as long as the way along the threads, which no shear can lengthen
    EXPECT_NEAR(e.rest, dx + dy, 1e-3f);
    EXPECT_NEAR(e.alpha, flat.edges[0].alpha, flat.edges[0].alpha * 0.01f);
    // pinned to pinned holds nothing
    EXPECT_TRUE(flat.inv[size_t(e.a)] > 0 || flat.inv[size_t(e.b)] > 0);
  }
  EXPECT_GT(links, 0);
  // the links are few against the edges
  EXPECT_LT(links, int(flat.edges.size()) / 10);
  // another mesh's cloth isn't linked to this one
  const physics::cloth::Model two = physics::cloth::Model::build({hangingSheet(10, 10, 1.f, 0.8f), hangingSheet(10, 10, 1.f, 0.8f)}, 0.15f);
  for(const physics::cloth::Distance& e : two.edges)
    EXPECT_EQ(two.meshOf[size_t(e.a)], two.meshOf[size_t(e.b)]);
}

TEST(Dforce, reachLinksFollowTheFabricsExpansion)
{
  physics::cloth::Surface m = hangingSheet(40, 40, 1.f, 0.8f);
  std::fill(m.contraction.begin(), m.contraction.end(), 1.2f);
  const physics::cloth::Model model = physics::cloth::Model::build({m}, 0.15f);
  int                      links = 0;
  for(const physics::cloth::Distance& e : model.edges)
  {
    if(e.kind != physics::cloth::DistanceKind::eReach)
      continue;
    links++;
    const float dx = std::fabs(model.rest[size_t(e.a) * 3] - model.rest[size_t(e.b) * 3]), dy = std::fabs(model.rest[size_t(e.a) * 3 + 1] - model.rest[size_t(e.b) * 3 + 1]);
    EXPECT_NEAR(e.rest, (dx + dy) * 1.2f, 1e-2f);
  }
  EXPECT_GT(links, 0);
}

TEST(Dforce, aReachLinkOverASoftPanelIsAsSoftAsThePanel)
{
  // stiff above and below a soft band three rows tall
  physics::cloth::Surface m = hangingSheet(40, 40, 1.f, 0.8f);
  for(int r = 20; r < 23; r++)
    for(int c = 0; c <= 40; c++)
      m.stretch[size_t(r * 41 + c)] = 0.05f;
  const physics::cloth::Model model = physics::cloth::Model::build({m}, 0.15f);
  int                      across = 0;
  float                    stiffest = INFINITY, softestEdge = 0;
  for(const physics::cloth::Distance& e : model.edges)
  {
    if(e.kind == physics::cloth::DistanceKind::eStretch)
      softestEdge = std::max(softestEdge, e.alpha);
    if(e.kind != physics::cloth::DistanceKind::eReach)
      continue;
    const float ya = -model.rest[size_t(e.a) * 3 + 1], yb = -model.rest[size_t(e.b) * 3 + 1];
    if(std::min(ya, yb) < 20 && std::max(ya, yb) > 22)
    {
      across++;
      stiffest = std::min(stiffest, e.alpha);
    }
  }
  ASSERT_GT(across, 0);
  EXPECT_NEAR(stiffest, softestEdge, softestEdge * 0.01f);
}

TEST(Dforce, aVertexTakesOnlySoManyLinks)
{
  // a pinned band with strands hanging from it: the band's seeds are within reach of every strand
  const int  strands = 120, points = 30;
  Grid       fringe;
  const auto at = [&](int s, int p) { return uint32_t(s * points + p); };
  for(int s = 0; s < strands; s++)
    for(int p = 0; p < points; p++)
      fringe.pos.insert(fringe.pos.end(), {float(s) * 0.5f, -float(p) * 0.5f, 0.f});
  for(int s = 0; s < strands; s++)
  {
    for(int p = 0; p + 1 < points; p++)
    {
      fringe.polyVerts.insert(fringe.polyVerts.end(), {int32_t(at(s, p)), int32_t(at(s, p + 1))});
      fringe.polyStart.push_back(int32_t(fringe.polyVerts.size()));
    }
    if(s + 1 < strands)
    {
      fringe.polyVerts.insert(fringe.polyVerts.end(), {int32_t(at(s, 0)), int32_t(at(s + 1, 0))});
      fringe.polyStart.push_back(int32_t(fringe.polyVerts.size()));
    }
  }
  physics::cloth::Surface m = cloth(fringe);
  for(int s = 0; s < strands; s++)
    m.strength[at(s, 0)] = 0.f;
  const physics::cloth::Model model = physics::cloth::Model::build({m}, 0.15f);
  std::vector<int>         links(size_t(model.nv), 0);
  int                      total = 0;
  for(const physics::cloth::Distance& e : model.edges)
    if(e.kind == physics::cloth::DistanceKind::eReach)
    {
      links[size_t(e.a)]++;
      links[size_t(e.b)]++;
      total++;
    }
  EXPECT_GT(total, 0);
  EXPECT_LE(*std::max_element(links.begin(), links.end()), 12);
}

TEST(Dforce, reachLinksLeaveShearToTheFabric)
{
  // a loose weave hung from its two top corners sags on the bias, by shear. Against the same cloth with
  // no links and sweeps enough to converge: without those, it falls further only by stretching
  const auto hang = [](bool withLinks) {
    physics::cloth::Surface m = hangingSheet(60, 60, 1.f, 0.8f);
    std::fill(m.strength.begin(), m.strength.end(), 1.f);
    m.strength[0]  = 0.f;
    m.strength[60] = 0.f;
    std::fill(m.shear.begin(), m.shear.end(), 0.05f);
    physics::cloth::Options opts;
    opts.reachLinks = withLinks;
    if(!withLinks)
    {
      opts.stretchSweeps = 40;
      opts.substeps      = 48;
    }
    physics::cloth::CpuBackend sim({m}, opts);
    sim.settle();
    return sim.positions()[0];
  };
  const auto  with = hang(true), converged = hang(false);
  // the middle of the top edge, which only the bias lets fall
  const float fell = -with[30 * 3 + 1], fellConverged = -converged[30 * 3 + 1];
  EXPECT_GT(fellConverged, 3.f);
  EXPECT_NEAR(fell, fellConverged, fellConverged * 0.25f);
}

TEST(Dforce, aStretchyFabricStaysStretchyWithReachLinks)
{
  const auto hang = [](float stretch) {
    physics::cloth::Options opts;
    physics::cloth::CpuBackend      sim({hangingSheet(10, 100, 1.f, stretch)}, opts);
    for(int f = 0; f < 45; f++)
      sim.frame(1, 1, 3.f);
    return hangsAt(sim.positions()[0], 100.f);
  };
  EXPECT_GT(hang(0.02f), hang(0.9f) + 0.01f);
}

TEST(Dforce, aReachLinkOnlyPullsSoClothCanGather)
{
  // both ends brought to half the distance: the cloth between gathers, its links slack
  physics::cloth::Surface m = hangingSheet(40, 2, 1.f, 0.8f);
  std::fill(m.strength.begin(), m.strength.end(), 1.f);
  for(int r = 0; r <= 2; r++)
    for(int c : {0, 40})
    {
      const size_t v = size_t(r) * 41 + size_t(c);
      m.strength[v]  = 0.f;
      m.posed[v * 3] = c == 0 ? 10.f : 30.f;
    }
  physics::cloth::Options opts;
  physics::cloth::CpuBackend      sim({m}, opts);
  sim.settle();
  const auto pos   = sim.positions()[0];
  int        slack = 0;
  for(const physics::cloth::Distance& e : sim.model().edges)
  {
    if(e.kind != physics::cloth::DistanceKind::eReach)
      continue;
    const float len = std::hypot(pos[size_t(e.a) * 3] - pos[size_t(e.b) * 3], pos[size_t(e.a) * 3 + 1] - pos[size_t(e.b) * 3 + 1], pos[size_t(e.a) * 3 + 2] - pos[size_t(e.b) * 3 + 2]);
    if(len < e.rest * 0.8f)
      slack++;
  }
  EXPECT_GT(slack, 0);
}

TEST(Dforce, aSoftBandFollowsItsBoneAndAStrengthGradientDoesNotTear)
{
  // a 4 x 30 cm strip skinned to one bone: its top row pinned, the next three at a fifth of the
  // strength (a skirt's band), then a ramp to free cloth. The bone moves 5 cm and turns 45 degrees:
  // the band goes with it, the rest hangs under gravity, and no edge tears at the gradient
  const int w = 4, h = 30;
  Grid      strip;
  for(int r = 0; r <= h; r++)
    for(int c = 0; c <= w; c++)
      strip.pos.insert(strip.pos.end(), {float(c), float(-r), 0.f});
  const auto at = [&](int c, int r) { return uint32_t(r * (w + 1) + c); };
  for(int r = 0; r < h; r++)
    for(int c = 0; c < w; c++)
    {
      strip.tris.insert(strip.tris.end(), {at(c, r), at(c, r + 1), at(c + 1, r), at(c + 1, r), at(c, r + 1), at(c + 1, r + 1)});
      strip.polyVerts.insert(strip.polyVerts.end(), {int32_t(at(c, r)), int32_t(at(c, r + 1)), int32_t(at(c + 1, r + 1)), int32_t(at(c + 1, r))});
      strip.polyStart.push_back(int32_t(strip.polyVerts.size()));
    }
  auto m = cloth(strip);
  for(int c = 0; c <= w; c++)
  {
    m.strength[at(c, 0)] = 0;
    for(int r = 1; r <= 3; r++)
      m.strength[at(c, r)] = 0.2f;
    for(int r = 4; r <= 8; r++)
      m.strength[at(c, r)] = 0.3f + 0.7f * float(r - 4) / 4;
  }
  const size_t n = strip.pos.size() / 3;
  m.skinIndex.assign(n * 4, 0);
  m.skinWeight.assign(n * 4, 0.f);
  for(size_t v = 0; v < n; v++)
    m.skinWeight[v * 4] = 1;
  const Mat4 bone = compose({5, 0, 0}, quatFromEuler(0, 0, std::acos(-1.0) / 4, "XYZ"), {1, 1, 1});
  m.bones          = {bone};
  m.restLocal      = m.rest;
  m.posed.resize(n * 3);
  physics::cloth::skin(m, m.bones, m.posed.data());

  // half way through the transition the band is at the bone's half turn, on the arc
  {
    physics::cloth::CpuBackend sim({m});
    sim.frame(0, 0.5f);
    const auto p    = sim.positions();
    const Mat4 half = physics::sweepAt(physics::poseOf(Mat4{}), physics::poseOf(bone), 0.5f);
    for(int c = 0; c <= w; c++)
    {
      const uint32_t v = at(c, 2);
      const Vec3     a = half.transformPoint({m.rest[v * 3], m.rest[v * 3 + 1], m.rest[v * 3 + 2]});
      const double   d = std::hypot(p[0][v * 3] - a.x, p[0][v * 3 + 1] - a.y, p[0][v * 3 + 2] - a.z);
      EXPECT_LT(d, 1.0) << c;
    }
  }
  const auto out = physics::cloth::settle({m});
  for(int c = 0; c <= w; c++)
  {
    for(int r = 1; r <= 3; r++)
    {
      const uint32_t v = at(c, r);
      const double   d = std::hypot(out[0][v * 3] - m.posed[v * 3], out[0][v * 3 + 1] - m.posed[v * 3 + 1], out[0][v * 3 + 2] - m.posed[v * 3 + 2]);
      EXPECT_LT(d, 1.5) << c << " " << r;
    }
    // the free end hangs below where the turned bone would hold it
    EXPECT_LT(out[0][at(c, h) * 3 + 1], m.posed[at(c, h) * 3 + 1] - 5) << c;
  }
  for(int r = 0; r <= h; r++)
    for(int c = 0; c <= w; c++)
    {
      const auto len = [&](uint32_t a, uint32_t b) {
        return std::hypot(out[0][a * 3] - out[0][b * 3], out[0][a * 3 + 1] - out[0][b * 3 + 1], out[0][a * 3 + 2] - out[0][b * 3 + 2]);
      };
      if(r < h)
        EXPECT_LT(len(at(c, r), at(c, r + 1)), 1.25) << c << " " << r;
      if(c < w)
        EXPECT_LT(len(at(c, r), at(c + 1, r)), 1.25) << c << " " << r;
    }
}

TEST(Dforce, aSkinnedColliderSweepsAlongItsBone)
{
  // a collider skinned to one bone that turns a quarter about y: half way through the transition it
  // is at the quarter's half, on the arc, not half way along the chord
  const std::vector<float> rest{10, 0, 0, 10, 1, 0};
  physics::cloth::Surface       c = physics::cloth::Surface::collider(rest, {0, 0, -10, 0, 1, -10}, {}, physics::cloth::kBodyLayer, 0.2f, 0.4f);
  c.skinIndex.assign(8, 0);
  c.skinWeight = {1, 0, 0, 0, 1, 0, 0, 0};
  c.bones      = {compose({}, quatFromEuler(0, std::acos(-1.0) / 2, 0, "XYZ"), {1, 1, 1})};
  c.restLocal  = rest;
  physics::cloth::CpuBackend sim({c});
  sim.frame(0, 0.5f);
  const auto p = sim.positions();
  EXPECT_NEAR(p[0][0], 10 * std::cos(std::acos(-1.0) / 4), 1e-3);
  EXPECT_NEAR(p[0][2], -10 * std::sin(std::acos(-1.0) / 4), 1e-3);
  sim.frame(0.5f, 1);
  const auto q = sim.positions();
  EXPECT_NEAR(q[0][0], 0, 1e-3);
  EXPECT_NEAR(q[0][2], -10, 1e-3);
}

TEST(Dforce, aSweepTurnsABoneAboutItsJoint)
{
  // a skin matrix is a turn about the joint: half way through the sweep the joint has not moved and
  // a point beside it is at the half turn about the joint, not about the mesh's origin
  const Vec3 joint{0, 100, 0};
  const Mat4 bone = compose(joint, {}, {1, 1, 1}) * compose({}, quatFromEuler(0, std::acos(-1.0) / 2, 0, "XYZ"), {1, 1, 1})
                    * compose({0, -100, 0}, {}, {1, 1, 1});
  const Mat4 half = physics::sweepAt(physics::poseOf(Mat4{}), physics::poseOf(bone), 0.5f);
  const Vec3 j    = half.transformPoint(joint);
  EXPECT_NEAR(j.x, joint.x, 1e-3);
  EXPECT_NEAR(j.y, joint.y, 1e-3);
  EXPECT_NEAR(j.z, joint.z, 1e-3);
  const Vec3 p = half.transformPoint({10, 100, 0});
  EXPECT_NEAR(p.x, 10 * std::cos(std::acos(-1.0) / 4), 1e-3);
  EXPECT_NEAR(p.y, 100, 1e-3);
  EXPECT_NEAR(p.z, -10 * std::sin(std::acos(-1.0) / 4), 1e-3);
  // the ends are exact
  const Vec3 end = physics::sweepAt(physics::poseOf(Mat4{}), physics::poseOf(bone), 1).transformPoint({10, 100, 0});
  EXPECT_NEAR(end.x, 0, 1e-3);
  EXPECT_NEAR(end.z, -10, 1e-3);
}

TEST(Dforce, aLiveSimulationFollowsATargetThatMovesEveryFrame)
{
  // a veil over a skinned collider whose bone is given a new target every frame, as a drag does:
  // the veil rides the collider and comes to rest once the targets stop
  const Grid body = grid(8, 0), veil = grid(4, 3);
  auto       c    = physics::cloth::Surface::collider(body.pos, body.pos, body.tris, physics::cloth::kBodyLayer, 0.2f, 0.4f);
  const size_t n = body.pos.size() / 3;
  c.skinIndex.assign(n * 4, 0);
  c.skinWeight.assign(n * 4, 0.f);
  for(size_t v = 0; v < n; v++)
    c.skinWeight[v * 4] = 1;
  c.bones     = {Mat4{}};
  c.restLocal = body.pos;
  physics::cloth::CpuBackend sim({c, cloth(veil)});
  // the collider rises 0.2 cm a frame for 20 frames, then holds
  for(int f = 1; f <= 40; f++)
  {
    const double lift = std::min(f, 20) * 0.2;
    sim.setTarget(0, {compose({0, lift, 0}, Quat{}, {1, 1, 1})});
    sim.step(f > 20 ? 6.f : 0.f);
    const auto p = sim.positions();
    EXPECT_NEAR(p[0][1], lift, 1e-4) << "collider at frame " << f;
    if(f >= 10)
      for(size_t v = 0; v < p[1].size() / 3; v++)
        EXPECT_GT(p[1][v * 3 + 1], lift) << "veil vertex " << v << " at frame " << f;
  }
  EXPECT_LT(sim.lastMove(), 0.05f);
  const auto p = sim.positions();
  for(size_t v = 0; v < p[1].size() / 3; v++)
    EXPECT_LT(p[1][v * 3 + 1], 4 + 1.0f) << v;
}

TEST(Dforce, aLiveStepAfterASettleHoldsThePoseItReached)
{
  // a strip pinned along its top row to a bone that has moved 20 cm from the rest pose: settled,
  // it hangs still from the moved bone. A live step with no new target holds that pose; it must not
  // set the pinned row out from the rest pose again and sweep it to the bone every frame, which
  // would drag the hanging cloth centimetres a frame for good
  const int w = 4, h = 10;
  Grid      strip;
  for(int r = 0; r <= h; r++)
    for(int c = 0; c <= w; c++)
      strip.pos.insert(strip.pos.end(), {float(c), float(-r), 0.f});
  const auto at = [&](int c, int r) { return uint32_t(r * (w + 1) + c); };
  for(int r = 0; r < h; r++)
    for(int c = 0; c < w; c++)
    {
      strip.tris.insert(strip.tris.end(), {at(c, r), at(c, r + 1), at(c + 1, r), at(c + 1, r), at(c, r + 1), at(c + 1, r + 1)});
      strip.polyVerts.insert(strip.polyVerts.end(), {int32_t(at(c, r)), int32_t(at(c, r + 1)), int32_t(at(c + 1, r + 1)), int32_t(at(c + 1, r))});
      strip.polyStart.push_back(int32_t(strip.polyVerts.size()));
    }
  auto m = cloth(strip);
  for(int c = 0; c <= w; c++)
    m.strength[at(c, 0)] = 0;
  const size_t n = strip.pos.size() / 3;
  m.skinIndex.assign(n * 4, 0);
  m.skinWeight.assign(n * 4, 0.f);
  for(size_t v = 0; v < n; v++)
    m.skinWeight[v * 4] = 1;
  const Mat4 bone = compose({20, 0, 0}, Quat{}, {1, 1, 1});
  m.bones          = {bone};
  m.restLocal      = m.rest;
  m.posed.resize(n * 3);
  physics::cloth::skin(m, m.bones, m.posed.data());

  physics::cloth::CpuBackend sim({m});
  sim.settle();
  const auto settled = sim.positions();
  for(int f = 0; f < 5; f++)
  {
    sim.step(6.f);
    EXPECT_LT(sim.lastMove(), 0.1f) << "step " << f;
    const auto p = sim.positions();
    for(size_t v = 0; v < n; v++)
    {
      const double d = std::hypot(p[0][v * 3] - settled[0][v * 3], p[0][v * 3 + 1] - settled[0][v * 3 + 1], p[0][v * 3 + 2] - settled[0][v * 3 + 2]);
      EXPECT_LT(d, 0.5) << "vertex " << v << " at step " << f;
    }
    for(int c = 0; c <= w; c++)
      EXPECT_NEAR(p[0][at(c, 0) * 3], 20 + c, 1e-3) << "pinned " << c << " at step " << f;
  }
  // a new target sweeps again: the bone back 10 cm over one step, the pinned row with it
  sim.setTarget(0, {compose({10, 0, 0}, Quat{}, {1, 1, 1})});
  sim.step();
  const auto p = sim.positions();
  for(int c = 0; c <= w; c++)
    EXPECT_NEAR(p[0][at(c, 0) * 3], 10 + c, 1e-3) << "pinned " << c;
}

TEST(Physics, theStepDoesNotDependOnTheThreadCount)
{
  // the swinging thigh's skirt, a row tethered at half strength: settled on the pool and on this
  // thread alone, it lands the same to the bit, and its sweep's blocks are the fixed count
  // (physics/particles), not one from how many cores the machine has
  const int   around = 24, rows = 15;
  const float R = 14, r = 10, len = 45, swing = 45 * float(std::acos(-1.0)) / 180;
  Grid        skirt;
  for(int i = 0; i <= rows; i++)
    for(int j = 0; j < around; j++)
    {
      const float a = 2 * float(std::acos(-1.0)) * j / around;
      skirt.pos.insert(skirt.pos.end(), {R * std::cos(a), -float(i) * (len / rows), R * std::sin(a)});
    }
  const auto at = [&](int j, int i) { return uint32_t(i * around + (j % around)); };
  for(int i = 0; i < rows; i++)
    for(int j = 0; j < around; j++)
    {
      skirt.tris.insert(skirt.tris.end(), {at(j, i), at(j, i + 1), at(j + 1, i), at(j + 1, i), at(j, i + 1), at(j + 1, i + 1)});
      skirt.polyVerts.insert(skirt.polyVerts.end(), {int32_t(at(j, i)), int32_t(at(j, i + 1)), int32_t(at(j + 1, i + 1)), int32_t(at(j + 1, i))});
      skirt.polyStart.push_back(int32_t(skirt.polyVerts.size()));
    }
  auto m = cloth(skirt);
  for(int j = 0; j < around; j++)
    m.strength[at(j, 0)] = 0;
  for(int j = 0; j < around; j++)
    m.strength[at(j, 1)] = 0.5f;
  // the thigh: a cylinder from just under the hip, skinned to one bone that turns about x
  const int             la = 24, lr = 30;
  std::vector<float>    lrest, lposed;
  std::vector<uint32_t> ltris;
  const float           sn = std::sin(swing), cs = std::cos(swing);
  for(int i = 0; i <= lr; i++)
    for(int j = 0; j < la; j++)
    {
      const float a = 2 * float(std::acos(-1.0)) * j / la;
      const float x = r * std::cos(a), y = -float(i) * (len + 15) / lr - 3, z = r * std::sin(a);
      lrest.insert(lrest.end(), {x, y, z});
      lposed.insert(lposed.end(), {x, cs * y - sn * z, sn * y + cs * z});
    }
  const auto lat = [&](int j, int i) { return uint32_t(i * la + (j % la)); };
  for(int i = 0; i < lr; i++)
    for(int j = 0; j < la; j++)
      ltris.insert(ltris.end(), {lat(j, i), lat(j + 1, i), lat(j, i + 1), lat(j + 1, i), lat(j + 1, i + 1), lat(j, i + 1)});
  physics::cloth::Surface leg = physics::cloth::Surface::collider(lrest, lposed, ltris, physics::cloth::kBodyLayer, 0.2f, 0.4f);
  leg.skinIndex.assign(lrest.size() / 3 * 4, 0);
  leg.skinWeight.assign(lrest.size() / 3 * 4, 0.f);
  for(size_t v = 0; v < lrest.size() / 3; v++)
    leg.skinWeight[v * 4] = 1;
  leg.bones     = {compose({}, quatFromEuler(swing, 0, 0, "XYZ"), {1, 1, 1})};
  leg.restLocal = lrest;
  const auto pooled = physics::cloth::settle({leg, m});
  std::vector<std::vector<float>> alone;
  {
    const jobs::Serial serial;
    alone = physics::cloth::settle({leg, m});
  }
  ASSERT_EQ(pooled.size(), alone.size());
  for(size_t k = 0; k < pooled.size(); k++)
    EXPECT_TRUE(pooled[k] == alone[k]) << "mesh " << k << " settled otherwise on one thread";
  const physics::cloth::Model model = physics::cloth::Model::build({leg, m}, 0.f, true);
  EXPECT_EQ(model.blocks.rows.size(), size_t(physics::particles::kBlocks));
}

TEST(Dforce, aSkirtDrapesOverALegThatSwings)
{
  // a tube skirt pinned at the waist over a thigh that swings forward 45 degrees about the hip: the
  // skirt stays outside the leg and its edges stay near their rest length
  const int   around = 24, rows = 15;
  const float R = 14, r = 10, len = 45, swing = 45 * float(std::acos(-1.0)) / 180;
  Grid        skirt;
  for(int i = 0; i <= rows; i++)
    for(int j = 0; j < around; j++)
    {
      const float a = 2 * float(std::acos(-1.0)) * j / around;
      skirt.pos.insert(skirt.pos.end(), {R * std::cos(a), -float(i) * (len / rows), R * std::sin(a)});
    }
  const auto at = [&](int j, int i) { return uint32_t(i * around + (j % around)); };
  for(int i = 0; i < rows; i++)
    for(int j = 0; j < around; j++)
    {
      skirt.tris.insert(skirt.tris.end(), {at(j, i), at(j, i + 1), at(j + 1, i), at(j + 1, i), at(j, i + 1), at(j + 1, i + 1)});
      skirt.polyVerts.insert(skirt.polyVerts.end(), {int32_t(at(j, i)), int32_t(at(j, i + 1)), int32_t(at(j + 1, i + 1)), int32_t(at(j + 1, i))});
      skirt.polyStart.push_back(int32_t(skirt.polyVerts.size()));
    }
  auto m = cloth(skirt);
  for(int j = 0; j < around; j++)
    m.strength[at(j, 0)] = 0;
  // the thigh: a cylinder from just under the hip, skinned to one bone that turns about x
  const int             la = 24, lr = 30;
  std::vector<float>    lrest, lposed;
  std::vector<uint32_t> ltris;
  const float           sn = std::sin(swing), cs = std::cos(swing);
  for(int i = 0; i <= lr; i++)
    for(int j = 0; j < la; j++)
    {
      const float a = 2 * float(std::acos(-1.0)) * j / la;
      const float x = r * std::cos(a), y = -float(i) * (len + 15) / lr - 3, z = r * std::sin(a);
      lrest.insert(lrest.end(), {x, y, z});
      lposed.insert(lposed.end(), {x, cs * y - sn * z, sn * y + cs * z});
    }
  const auto lat = [&](int j, int i) { return uint32_t(i * la + (j % la)); };
  for(int i = 0; i < lr; i++)
    for(int j = 0; j < la; j++)
      ltris.insert(ltris.end(), {lat(j, i), lat(j + 1, i), lat(j, i + 1), lat(j + 1, i), lat(j + 1, i + 1), lat(j, i + 1)});
  physics::cloth::Surface leg = physics::cloth::Surface::collider(lrest, lposed, ltris, physics::cloth::kBodyLayer, 0.2f, 0.4f);
  leg.skinIndex.assign(lrest.size() / 3 * 4, 0);
  leg.skinWeight.assign(lrest.size() / 3 * 4, 0.f);
  for(size_t v = 0; v < lrest.size() / 3; v++)
    leg.skinWeight[v * 4] = 1;
  leg.bones     = {compose({}, quatFromEuler(swing, 0, 0, "XYZ"), {1, 1, 1})};
  leg.restLocal = lrest;
  const auto out = physics::cloth::settle({leg, m});
  ASSERT_EQ(out.size(), 2u);
  // every free skirt vertex alongside the thigh is outside it (distance from the swung axis; the
  // pinned waist cannot move out of its way), and no vertical edge is stretched past a fifth
  const float ax = 0, ay = -cs, az = -sn;
  for(size_t v = 0; v < out[1].size() / 3; v++)
  {
    if(m.strength[v] == 0)
      continue;
    const float* p = &out[1][v * 3];
    const float  d = p[0] * ax + p[1] * ay + p[2] * az;
    if(d < 3 || d > len + 12)
      continue;
    const float dx = p[0] - d * ax, dy = p[1] - d * ay, dz = p[2] - d * az;
    EXPECT_GT(std::sqrt(dx * dx + dy * dy + dz * dz), r - 0.05f) << v;
  }
  for(int i = 0; i < rows; i++)
    for(int j = 0; j < around; j++)
    {
      const float* a = &out[1][at(j, i) * 3];
      const float* b = &out[1][at(j, i + 1) * 3];
      const float  e = std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
      EXPECT_LT(e, (len / rows) * 1.2f) << i << " " << j;
    }
}

TEST(Dforce, aTightSkirtInAStrideStaysOutOfBothThighs)
{
  // a tube skirt too tight for the stride over two thighs, one swung forward and one back: the hem
  // rides up and the tube wraps the legs like a band, folding over itself. No cloth may end inside
  // a thigh, and none is lost and put back at the end (a vertex crossing a face's edge, or caught
  // between a thigh and a fold over it, used to slip in and be recovered every frame)
  const float pi = float(std::acos(-1.0));
  const int   around = 36, rows = 14;
  const float R = 17, r = 7, len = 45, legLen = 70, stride = 25 * pi / 180;
  Grid        skirt;
  for(int i = 0; i <= rows; i++)
    for(int j = 0; j < around; j++)
    {
      const float a = 2 * pi * j / around;
      skirt.pos.insert(skirt.pos.end(), {R * std::cos(a), -float(i) * (len / rows), 0.75f * R * std::sin(a)});
    }
  const auto at = [&](int j, int i) { return uint32_t(i * around + (j % around)); };
  for(int i = 0; i < rows; i++)
    for(int j = 0; j < around; j++)
    {
      skirt.tris.insert(skirt.tris.end(), {at(j, i), at(j, i + 1), at(j + 1, i), at(j + 1, i), at(j, i + 1), at(j + 1, i + 1)});
      skirt.polyVerts.insert(skirt.polyVerts.end(), {int32_t(at(j, i)), int32_t(at(j, i + 1)), int32_t(at(j + 1, i + 1)), int32_t(at(j + 1, i))});
      skirt.polyStart.push_back(int32_t(skirt.polyVerts.size()));
    }
  auto m = cloth(skirt);
  for(int j = 0; j < around; j++)
    m.strength[at(j, 0)] = 0;
  struct Leg
  {
    float hx, hy, angle;
  };
  const Leg                       legs[2] = {{-8.f, -3.f, stride}, {8.f, -3.f, -stride}};
  std::vector<physics::cloth::Surface> meshes;
  for(const Leg& L : legs)
  {
    const int             la = 32, lr = 40;
    std::vector<float>    lrest, lposed;
    std::vector<uint32_t> ltris;
    const float           sn = std::sin(L.angle), cs = std::cos(L.angle);
    for(int i = 0; i <= lr; i++)
      for(int j = 0; j < la; j++)
      {
        const float a = 2 * pi * j / la;
        const float x = L.hx + r * std::cos(a), y = L.hy - float(i) * legLen / lr, z = r * std::sin(a);
        lrest.insert(lrest.end(), {x, y, z});
        lposed.insert(lposed.end(), {x, L.hy + cs * (y - L.hy) - sn * z, sn * (y - L.hy) + cs * z});
      }
    const auto lat = [&](int j, int i) { return uint32_t(i * la + (j % la)); };
    for(int i = 0; i < lr; i++)
      for(int j = 0; j < la; j++)
        ltris.insert(ltris.end(), {lat(j, i), lat(j + 1, i), lat(j, i + 1), lat(j + 1, i), lat(j + 1, i + 1), lat(j, i + 1)});
    physics::cloth::Surface leg = physics::cloth::Surface::collider(lrest, lposed, ltris, physics::cloth::kBodyLayer, 0.2f, 0.4f);
    leg.skinIndex.assign(lrest.size() / 3 * 4, 0);
    leg.skinWeight.assign(lrest.size() / 3 * 4, 0.f);
    for(size_t v = 0; v < lrest.size() / 3; v++)
      leg.skinWeight[v * 4] = 1;
    // the bone turns about the hip joint
    leg.bones = {compose({0, L.hy, 0}, {}, {1, 1, 1}) * compose({}, quatFromEuler(L.angle, 0, 0, "XYZ"), {1, 1, 1}) * compose({0, -L.hy, 0}, {}, {1, 1, 1})};
    leg.restLocal = lrest;
    meshes.push_back(std::move(leg));
  }
  meshes.push_back(m);
  physics::cloth::CpuBackend sim(meshes);
  sim.settle();
  // what is still being put back when a settle ends stops, given the time
  physics::cloth::Options longer;
  longer.maxHold = 3;
  physics::cloth::CpuBackend given(meshes, longer);
  given.settle();
  EXPECT_EQ(given.recovered(), 0);
  const auto out = sim.positions();
  int        inside = 0;
  for(size_t v = 0; v < out[2].size() / 3; v++)
  {
    if(m.strength[v] == 0)
      continue;
    const float* p = &out[2][v * 3];
    for(const Leg& L : legs)
    {
      const float ax = 0, ay = -std::cos(L.angle), az = -std::sin(L.angle);
      const float qx = p[0] - L.hx, qy = p[1] - L.hy, qz = p[2];
      const float d  = qx * ax + qy * ay + qz * az;
      if(d < 2 || d > legLen - 2)
        continue;
      const float ex = qx - d * ax, ey = qy - d * ay, ez = qz - d * az;
      if(std::sqrt(ex * ex + ey * ey + ez * ez) < r - 0.05f)
        inside++;
    }
  }
  EXPECT_EQ(inside, 0);
}

// DISABLED: self-collision lets a falling fold through. Looking for cloth contacts every fourth
// collision pass misses it (505 edges through the lower half at 1 cm, 84 at 2 cm); looking every
// pass catches it (12 and 0) but makes a crumpled pile inflate, since a vertex-face push moves the
// vertex alone and an edge crossing an edge is never seen. Needs edge-edge contacts and one side per
// pair first (app docs/improvements.md, "Self-collision lets a fold through").
TEST(Dforce, DISABLED_aFoldFallingOntoItselfStaysOnTop)
{
  // a ribbon folded in half: the lower half on the floor, the upper half 4 cm over it, falling
  const float h = 1, W = 12, L = 60, half = L / 2;
  const int   nw = int(W / h), nl = int(L / h);
  Grid        g;
  for(int i = 0; i <= nl; i++)
    for(int j = 0; j <= nw; j++)
    {
      const float s = float(i) * h;
      const float z = s <= half ? s : 2 * half - s;
      const float y = s <= half ? 0.4f : 0.4f + 4.f * std::min(1.f, (s - half) / 4.f);
      g.pos.insert(g.pos.end(), {float(j) * h - W / 2, y, z - half / 2});
    }
  const auto at = [&](int j, int i) { return uint32_t(i * (nw + 1) + j); };
  for(int i = 0; i < nl; i++)
    for(int j = 0; j < nw; j++)
    {
      g.tris.insert(g.tris.end(), {at(j, i), at(j, i + 1), at(j + 1, i), at(j + 1, i), at(j, i + 1), at(j + 1, i + 1)});
      g.polyVerts.insert(g.polyVerts.end(), {int32_t(at(j, i)), int32_t(at(j, i + 1)), int32_t(at(j + 1, i + 1)), int32_t(at(j + 1, i))});
      g.polyStart.push_back(int32_t(g.polyVerts.size()));
    }
  const Grid floor = grid(24, 0);
  // the floor grid faces up; scaled out to 72 cm
  std::vector<float> fp = floor.pos;
  for(float& c : fp)
    c *= 3;
  physics::cloth::CpuBackend sim({physics::cloth::Surface::collider(fp, fp, floor.tris, physics::cloth::kBodyLayer, 0.2f, 0.4f), cloth(g)});
  for(int f = 0; f < 60; f++)
    sim.frame(1, 1, f > 30 ? 6.f : 0.f);
  // the upper half lies over the lower: every upper vertex above the lower half's height
  const auto p = sim.positions()[1];
  for(int i = nl / 2 + 5; i <= nl; i++)
    for(int j = 0; j <= nw; j++)
      EXPECT_GT(p[at(j, i) * 3 + 1], 0.45f) << i << " " << j;
}

TEST(Dforce, aPinnedSurfaceStaysOnTheSkinnedPose)
{
  const Grid veil = grid(3, 3);
  auto       m    = cloth(veil);
  m.strength.assign(m.strength.size(), 0.f);
  for(size_t v = 0; v < m.posed.size() / 3; v++)
    m.posed[v * 3] += 1;
  const auto out = physics::cloth::settle({m});
  for(size_t v = 0; v < m.posed.size(); v++)
    EXPECT_NEAR(out[0][v], m.posed[v], 1e-4) << v;
}

TEST(Dforce, aDrapeSkinsBackToTheSimulatedShape)
{
  // one bone turned a quarter about y, and scaled: the blend has a 3x3 that is not a rotation
  Mat4 bone = compose({1, 2, 3}, quatFromEuler(0, std::acos(-1.0) / 2, 0, "XYZ"), {1.5, 1, 1});
  physics::SkinPose pose;
  pose.bones = {bone};
  mesh::SkinInput in;
  in.start  = {0, 1, 2};
  in.bone   = {0, 0};
  in.weight = {1.f, 1.f};
  const physics::CageSkin skin = physics::cageSkin(in);
  const std::vector<float> rest{1, 0, 0, 0, 1, 0};
  const auto posed = physics::skinLocal(rest, skin, pose);
  std::vector<float> simulated = posed;
  simulated[1] -= 0.5f;
  simulated[5] += 0.25f;
  const auto delta = physics::drapeDelta(rest, simulated, skin, pose);
  std::vector<float> draped = rest;
  for(size_t i = 0; i < draped.size(); i++)
    draped[i] += delta[i];
  const auto back = physics::skinLocal(draped, skin, pose);
  for(size_t i = 0; i < back.size(); i++)
    EXPECT_NEAR(back[i], simulated[i], 1e-4) << i;
}

// DAZ's skinning on the CPU (gpu-figures-plan.md F3, E4): a vertex half on a bone twisted half a turn
// about the bone's axis keeps its distance from the axis with dual quaternions (the linear blend puts
// it on the axis), lies half way at a share of 0.5, and a drape through that skin skins back to the
// simulated shape, as with the linear blend
TEST(Dforce, aDualQuaternionSkinKeepsATwistedJointsVolumeAndDrapesBack)
{
  const double     pi = std::acos(-1.0);
  physics::SkinPose pose;
  pose.bones = {Mat4{}, compose({0, 0, 0}, quatFromEuler(pi, 0, 0, "XYZ"), {1, 1, 1})};
  mesh::SkinInput in;
  in.start  = {0, 2, 4};
  in.bone   = {0, 1, 0, 1};
  in.weight = {0.5f, 0.5f, 0.75f, 0.25f};
  const std::vector<float> rest{1, 2, 0, 1, 0, 2};
  for(const float share : {0.f, 0.5f, 1.f})
  {
    in.dualQuat                 = share;
    const physics::CageSkin skin = physics::cageSkin(in);
    const auto             posed = physics::skinLocal(rest, skin, pose);
    EXPECT_NEAR(std::hypot(posed[1], posed[2]), 2.0 * share, 1e-5) << share;
    EXPECT_NEAR(posed[0], 1.0, 1e-5) << share;

    std::vector<float> simulated = posed;
    simulated[1] -= 0.5f;
    simulated[5] += 0.25f;
    const auto         delta  = physics::drapeDelta(rest, simulated, skin, pose);
    std::vector<float> draped = rest;
    for(size_t i = 0; i < draped.size(); i++)
      draped[i] += delta[i];
    const auto back = physics::skinLocal(draped, skin, pose);
    // the half and half vertex's linear blend has no 3x3 to invert (it is left undraped)
    for(size_t i = share > 0.f ? 0 : 3; i < back.size(); i++)
      EXPECT_NEAR(back[i], simulated[i], 1e-4) << share << " " << i;
  }
}

TEST(Dforce, readsTheSettingsOfASimulationSurface)
{
  const auto scene = dson::parseDoc(R"({
    "scene": {"modifiers": [
      {"id": "sim", "url": "#dyn", "parent": "#Dress", "extra": [{"type": "studio/modifier/dynamic_simulation"}]},
      {"id": "surf", "url": "#set", "parent": "#Dress-1", "groups": ["Skirt"], "extra": [{"type": "studio/simulation_settings/dynamic_simulation"}],
       "channel": {"id": "Dynamics Strength", "current_value": 0.5}}
    ]},
    "modifier_library": [
      {"id": "dyn", "extra": [{"type": "studio/modifier/dynamic_simulation", "channels": [
        {"channel": {"id": "Simulation Object Type", "current_value": 1}},
        {"channel": {"id": "Freeze Simulation", "current_value": false}}]}]},
      {"id": "set", "extra": [{"type": "studio/simulation_settings/dynamic_simulation", "channels": [
        {"channel": {"id": "Bend Stiffness", "current_value": 0.9}},
        {"channel": {"id": "Collision Layer", "current_value": 2}}]}]}
    ]
  })");
  const auto geo = dson::parseDoc(R"({
    "vertices": {"count": 4, "values": [[0,0,0],[1,0,0],[1,0,1],[0,0,1]]},
    "polylist": {"count": 1, "values": [[0, 0, 0, 1, 2, 3]]},
    "polygon_material_groups": {"count": 1, "values": ["Skirt"]}
  })");
  const auto data = dson::buildDforce(*scene, nullptr, "Dress", "Dress-1", *geo, geo->json, {});
  ASSERT_TRUE(data);
  EXPECT_EQ(data->kind, dson::DforceKind::eDynamic);
  EXPECT_TRUE(data->simulated());
  ASSERT_EQ(data->bend.size(), 4u);
  EXPECT_NEAR(data->bend[0], 0.9f, 1e-6);
  EXPECT_EQ(data->layer[2], 2);
  EXPECT_EQ(data->polyStart.size(), 2u);
  EXPECT_EQ(data->polyVerts.size(), 4u);

  // a node with no simulation modifier is not a simulation object
  EXPECT_FALSE(dson::buildDforce(*scene, nullptr, "Other", "Other-1", *geo, geo->json, {}));
}

// A strand hair's pre-render hairs, per surface: the definition's values under the scene's, and none
// unless a hair generator on the node has "Generate PR Hairs" on (here in its definition, which the
// geometry's file holds).
TEST(Dforce, readsThePreRenderHairsEachSurfaceGrows)
{
  const auto sceneWith = [](const char* generator) {
    return dson::parseDoc(std::string(R"({
      "scene": {"modifiers": [)") + generator + R"(
        {"id": "back", "url": "#set", "parent": "#geometry", "groups": ["Back"], "extra": [{"type": "studio/simulation_settings/dynamic_simulation",
          "channels": [{"channel": {"id": "PreRender Hairs Per Guide", "current_value": 3}}]}]},
        {"id": "line", "url": "#set", "parent": "#geometry", "groups": ["Hairline"], "extra": [{"type": "studio/simulation_settings/dynamic_simulation"}]}
      ]},
      "modifier_library": [
        {"id": "set", "extra": [{"type": "studio/simulation_settings/dynamic_simulation", "channels": [
          {"channel": {"id": "PreRender Hairs Per Guide", "value": 0}},
          {"channel": {"id": "PreRender Hair Distribution Radius", "value": 0.25}},
          {"channel": {"id": "PreRender Hair Tip Separation", "value": -0.7}},
          {"channel": {"id": "PreRender Hair Seed", "value": 310411}}]}]}
      ]
    })");
  };
  const auto geo = dson::parseDoc(R"({"modifier_library": [
    {"id": "gen", "extra": [{"type": "studio/modifier/dynamic_generate_hair", "generates_for_render": true},
      {"type": "studio_modifier_channels", "channels": [{"channel": {"id": "Generate PreRender Hairs", "type": "bool", "value": true}}]}]}
  ]})");
  const auto on = dson::prHairsFor(*sceneWith(R"({"id": "gen", "url": "/data/hair.dsf#gen", "parent": "#Hair", "extra": [{"type": "studio/modifier/dynamic_generate_hair"}]},)"),
                                   geo.get(), "Hair", "geometry");
  ASSERT_EQ(on.size(), 1u);
  const fv::mesh::Growth& back = on.at("Back");
  EXPECT_EQ(back.perGuide, 3);
  EXPECT_FLOAT_EQ(back.radius, 0.25f);
  EXPECT_FLOAT_EQ(back.tipSeparation, -0.7f);
  EXPECT_FLOAT_EQ(back.bias, 0.5f);
  EXPECT_EQ(back.seed, 310411u);

  // no generator, or one switched off on the node
  EXPECT_TRUE(dson::prHairsFor(*sceneWith(""), geo.get(), "Hair", "geometry").empty());
  const auto off = sceneWith(R"({"id": "gen", "url": "/data/hair.dsf#gen", "parent": "#Hair", "extra": [{"type": "studio/modifier/dynamic_generate_hair"},
    {"type": "studio_modifier_channels", "channels": [{"channel": {"id": "Generate PreRender Hairs", "type": "bool", "current_value": false}}]}]},)");
  EXPECT_TRUE(dson::prHairsFor(*off, geo.get(), "Hair", "geometry").empty());
}

// "Target Surfaces" mode grows by density, at the PR stage or else the PS one, with that stage's look.
// The other mode leaves a density alone, and a stage with its generator off grows nothing.
TEST(Dforce, readsTheDensityASurfaceGrowsAndAtWhichStage)
{
  const auto scene = [](const char* generators, const char* channels) {
    return dson::parseDoc(std::string(R"({"scene": {"modifiers": [)") + generators + R"(
        {"id": "s", "url": "#set", "parent": "#geometry", "groups": ["Back"], "extra": [{"type": "studio/simulation_settings/dynamic_simulation"}]}
      ]},
      "modifier_library": [{"id": "set", "extra": [{"type": "studio/simulation_settings/dynamic_simulation", "channels": [)" + channels + R"(]}]}]
    })");
  };
  const std::string pr = R"({"id": "pr", "parent": "#Hair", "extra": [{"type": "studio/modifier/dynamic_generate_hair"},
    {"type": "studio_modifier_channels", "channels": [{"channel": {"id": "Generate PreRender Hairs", "type": "bool", "value": true}}]}]},)";
  const std::string ps = R"({"id": "ps", "parent": "#Hair", "extra": [{"type": "studio/modifier/dynamic_generate_hair"},
    {"type": "studio_modifier_channels", "channels": [{"channel": {"id": "Generate PreSim Hairs", "type": "bool", "value": true}}]}]},)";
  const char* const channels = R"(
    {"channel": {"id": "Hair Generation Mode", "value": 1}},
    {"channel": {"id": "PreSim Hairs Density", "value": 300}},
    {"channel": {"id": "PreSim Scraggle 1 Mode", "value": 5}},
    {"channel": {"id": "PreSim Scraggliness 1", "value": 0.3}},
    {"channel": {"id": "PreSim Scraggle 1 Frequency ", "value": 0.25}},
    {"channel": {"id": "PreSim Scraggle 2 Mode", "value": 0}},
    {"channel": {"id": "PreSim Scraggliness 2", "value": 0.9}},
    {"channel": {"id": "PreRender Hairs Density", "value": 500}},
    {"channel": {"id": "PreRender Interpolation Single Guide Strength", "value": 1}},
    {"channel": {"id": "PreRender Random Length Amount", "value": 1.5}},
    {"channel": {"id": "PreRender Frizz Tip Amount", "value": 0.5}},
    {"channel": {"id": "PreRender Interpolation Segment Length", "value": 0.3}})";

  const auto both = dson::prHairsFor(*scene((pr + ps).c_str(), channels), nullptr, "Hair", "geometry");
  ASSERT_EQ(both.size(), 1u);
  const fv::mesh::Growth& rendered = both.at("Back");
  EXPECT_FLOAT_EQ(rendered.density, 500.f);
  EXPECT_EQ(rendered.perGuide, 0);
  EXPECT_FLOAT_EQ(rendered.singleGuide, 1.f);
  EXPECT_FLOAT_EQ(rendered.randomLength, 1.5f);
  EXPECT_FLOAT_EQ(rendered.frizzTip, 0.5f);
  EXPECT_FLOAT_EQ(rendered.segment, 0.3f);

  // no PR generator: the PS stage's, its scraggle read and a scraggle of mode None left out
  const auto sim = dson::prHairsFor(*scene(ps.c_str(), channels), nullptr, "Hair", "geometry");
  ASSERT_EQ(sim.size(), 1u);
  EXPECT_FLOAT_EQ(sim.at("Back").density, 300.f);
  EXPECT_FLOAT_EQ(sim.at("Back").scraggle[0].amount, 0.3f);
  EXPECT_FLOAT_EQ(sim.at("Back").scraggle[0].frequency, 0.25f);
  EXPECT_FLOAT_EQ(sim.at("Back").scraggle[1].amount, 0.f);

  EXPECT_TRUE(dson::prHairsFor(*scene("", channels), nullptr, "Hair", "geometry").empty());

  // Root Radius grows per guide, whatever a density says
  const auto radius = dson::prHairsFor(*scene(pr.c_str(), R"({"channel": {"id": "Hair Generation Mode", "value": 0}},
    {"channel": {"id": "PreRender Hairs Density", "value": 120}},
    {"channel": {"id": "PreRender Hairs Per Guide", "value": 3}},
    {"channel": {"id": "PreRender Hair Distribution Radius", "value": 0.1}})"), nullptr, "Hair", "geometry");
  ASSERT_EQ(radius.size(), 1u);
  EXPECT_EQ(radius.at("Back").perGuide, 3);
  EXPECT_FLOAT_EQ(radius.at("Back").density, 0.f);
}

// A strand hair's points are in no polygon: they get no per-vertex settings, which only a polygon
// mesh's constraints read (a million points' worth), and its strands take the settings a polygon
// mesh's loose vertex does.
TEST(Dforce, PointsInNoPolygonGetNoPerVertexSettings)
{
  const auto scene = dson::parseDoc(R"({
    "scene": {"modifiers": [
      {"id": "sim", "url": "#dyn", "parent": "#Hair", "extra": [{"type": "studio/modifier/dynamic_simulation"}]}
    ]},
    "modifier_library": [
      {"id": "dyn", "extra": [{"type": "studio/modifier/dynamic_simulation", "channels": [
        {"channel": {"id": "Simulation Object Type", "current_value": 1}}]}]}
    ]
  })");
  const auto strands = dson::parseDoc(R"({
    "vertices": {"count": 5, "values": [[0,0,0],[1,0,0],[1,0,1],[0,0,1],[2,0,2]]},
    "polyline_list": {"count": 2, "values": [[0, 0, 0, 1, 2], [0, 0, 3, 4]]}
  })");
  const auto mesh    = dson::parseDoc(R"({
    "vertices": {"count": 5, "values": [[0,0,0],[1,0,0],[1,0,1],[0,0,1],[2,0,2]]},
    "polylist": {"count": 1, "values": [[0, 0, 0, 1, 2, 3]]}
  })");
  const auto points = dson::buildDforce(*scene, nullptr, "Hair", "Hair-1", *strands, strands->json, {});
  const auto loose  = dson::buildDforce(*scene, nullptr, "Hair", "Hair-1", *mesh, mesh->json, {});
  ASSERT_TRUE(points && loose);
  for(const auto* a : {&points->strength, &points->stretch, &points->shear, &points->bend, &points->buckling, &points->bucklingRatio,
                       &points->density, &points->contraction, &points->damping, &points->friction, &points->offset})
    EXPECT_TRUE(a->empty());
  EXPECT_TRUE(points->layer.empty());
  EXPECT_TRUE(points->selfCollide.empty());
  EXPECT_TRUE(points->surfaceVisible.empty());
  EXPECT_TRUE(points->surfaceCollide.empty());
  EXPECT_FALSE(points->hasPolygons());
  EXPECT_TRUE(points->polyVerts.empty());
  // the polygon mesh's loose vertex 4 has what each strand has
  ASSERT_EQ(loose->strength.size(), 5u);
  ASSERT_EQ(points->strandStart, (std::vector<int32_t>{0, 3, 5}));
  for(size_t s = 0; s < 2; s++)
  {
    EXPECT_EQ(points->strandStrength[s], loose->strength[4]);
    EXPECT_EQ(points->strandOffset[s], loose->offset[4]);
    EXPECT_EQ(points->strandFriction[s], loose->friction[4]);
    EXPECT_EQ(points->strandCollide[s], loose->surfaceCollide[4]);
  }
  // nothing to loosen past full: a strand's strength stops at 1
  EXPECT_EQ(fv::clothLoosest(points), 1.f);
}

TEST(Dforce, aSparseInfluenceMapLeavesUnlistedVerticesOnTheSkin)
{
  // DAZ writes the influence map sparsely: a vertex it leaves out (a skirt's waistband) has weight
  // 0 and follows the skin; without a map every vertex is free
  const auto geo = dson::parseDoc(R"({
    "vertices": {"count": 4, "values": [[0,0,0],[1,0,0],[1,0,1],[0,0,1]]},
    "polylist": {"count": 1, "values": [[0, 0, 0, 1, 2, 3]]},
    "polygon_material_groups": {"count": 1, "values": ["Skirt"]}
  })");
  const auto sceneWith = [](const char* mapExtra) {
    return dson::parseDoc(std::string(R"({
      "scene": {"modifiers": [
        {"id": "sim", "url": "#dyn", "parent": "#Dress", "extra": [{"type": "studio/modifier/dynamic_simulation"}]},
        {"id": "surf", "url": "#set", "parent": "#Dress-1", "groups": ["Skirt"], "extra": [{"type": "studio/simulation_settings/dynamic_simulation"}],
         "channel": {"id": "Dynamics Strength", "current_value": 0.5}}
      ]},
      "modifier_library": [
        {"id": "dyn", "extra": [{"type": "studio/modifier/dynamic_simulation", "vertex_count": 4)") + mapExtra + R"(}]},
        {"id": "set", "extra": [{"type": "studio/simulation_settings/dynamic_simulation", "channels": []}]}
      ]
    })");
  };
  const auto mapped = dson::buildDforce(*sceneWith(R"(, "influence_weights": {"count": 2, "values": [[0, 1.0], [1, 0.5]]})"), nullptr,
                                        "Dress", "Dress-1", *geo, geo->json, {});
  ASSERT_TRUE(mapped);
  ASSERT_EQ(mapped->influence.size(), 4u);
  ASSERT_EQ(mapped->strength.size(), 4u);
  EXPECT_NEAR(mapped->strength[0], 0.5f, 1e-6);
  EXPECT_NEAR(mapped->strength[1], 0.25f, 1e-6);
  EXPECT_NEAR(mapped->strength[2], 0.f, 1e-6);
  EXPECT_NEAR(mapped->strength[3], 0.f, 1e-6);

  const auto mapless = dson::buildDforce(*sceneWith(""), nullptr, "Dress", "Dress-1", *geo, geo->json, {});
  ASSERT_TRUE(mapless);
  EXPECT_TRUE(mapless->influence.empty());
  for(float s : mapless->strength)
    EXPECT_NEAR(s, 0.5f, 1e-6);
}

TEST(Dforce, aMorphChannelsTargetIsReplacedInPlace)
{
  mesh::BuiltMesh geo;
  geo.position.assign(9, 0.f);
  geo.normal.assign(9, 0.f);
  geo.renderIndex     = {0, 1, 2};
  geo.firstSplit      = {0, 1, 2};
  geo.nextSplit       = {-1, -1, -1};
  geo.renderVertexCount = 3;
  geo.renderTris      = {0, 1, 2};
  geo.dsonVertexCount = 3;
  morph::MorphSet morphs([&](int) { return &geo; });
  const auto make = [](float dy) {
    auto t     = std::make_shared<mesh::RenderTarget>();
    t->setDrawn({.indices = {1}, .deltas = {0, dy, 0}});
    return std::shared_ptr<const mesh::RenderTarget>(t);
  };
  morph::ChannelOptions opts;
  opts.hidden = true;
  opts.value  = 1.0;
  morphs.replaceCpuTarget("dforce:0", 0, make(2), opts);
  morphs.flush();
  EXPECT_NEAR(geo.position[4], 2, 1e-6);
  morphs.replaceCpuTarget("dforce:0", 0, make(5), opts);
  morphs.flush();
  EXPECT_NEAR(geo.position[4], 5, 1e-6);
  ASSERT_TRUE(morphs.cpuTarget("dforce:0", 0));
  morphs.set("dforce:0", 0);
  morphs.flush();
  EXPECT_NEAR(geo.position[4], 0, 1e-6);
}

namespace {

// A grid as a scene mesh: its built geometry and, for the cloth, dForce settings on every vertex.
fv::Mesh sceneMesh(const Grid& g, bool cloth)
{
  fv::mesh::MeshInput in;
  in.positions = g.pos;
  in.polyStart = g.polyStart;
  in.polyVerts = g.polyVerts;
  in.polyMaterial.assign(g.polyStart.size() - 1, 0);
  fv::Mesh m;
  m.geo = std::make_shared<fv::mesh::BuiltMesh>(fv::mesh::build(in));
  m.materialGroups = {"Default"};
  m.materials      = {0};
  if(cloth)
  {
    const auto s   = physics::cloth::Surface(cloth_(g));
    auto       d   = std::make_shared<fv::dson::DforceData>();
    d->strength    = s.strength;
    d->stretch     = s.stretch;
    d->shear       = s.shear;
    d->bend        = s.bend;
    d->buckling    = s.buckling;
    d->bucklingRatio = s.bucklingRatio;
    d->density     = s.density;
    d->contraction = s.contraction;
    d->damping     = s.damping;
    d->friction    = s.friction;
    d->offset      = s.offset;
    d->layer       = s.layer;
    d->selfCollide = s.selfCollide;
    d->surfaceVisible = s.visible;
    d->surfaceCollide = s.collide;
    d->polyStart   = g.polyStart;
    d->polyVerts   = g.polyVerts;
    m.dforce       = d;
  }
  return m;
}

}  // namespace

TEST(Dforce, settlesInTheFiguresCentimetresWhenTheRootIsScaledToMetres)
{
  // as the host has it: the figure root scaled to metres after the load, a body and a cloth under it
  fv::SceneGraph scene;
  fv::Node       root;
  root.scale = {0.01, 0.01, 0.01};
  const int rootNode = scene.add(root);
  const Grid body = grid(8, 0), veil = grid(4, 3);
  scene.meshes.push_back(sceneMesh(body, false));
  scene.meshes.push_back(sceneMesh(veil, true));
  scene.materials.push_back({});
  for(int i = 0; i < 2; i++)
  {
    fv::Node n;
    n.kind = fv::NodeKind::eMesh;
    n.mesh = i;
    scene.add(n, rootNode);
  }
  morph::MorphSet morphs([&](int m) { return scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(scene, morphs, 0, rootNode);
  ASSERT_TRUE(d.active());
  d.resimulate();
  bool wrote = false;
  for(int i = 0; i < 6000 && !wrote; i++)
  {
    wrote = d.pump();
    if(!wrote)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_TRUE(wrote);
  EXPECT_EQ(d.draped(), 1);
  // the drape is a morph on the cloth: it came down from 3 cm to rest just above the body, in cm
  const auto& pos = scene.meshes[1].geo->position;
  for(size_t v = 0; v < pos.size() / 3; v++)
  {
    EXPECT_LT(pos[v * 3 + 1], 1.0f) << v;
    EXPECT_GT(pos[v * 3 + 1], 0.0f) << v;
  }
}

TEST(Dforce, aWornItemWithoutSimulationSettingsIsACollider)
{
  // a plain mesh between the body and the veil (a belt, a bra): the veil rests on it, not on the
  // body, unless the host says it is not one of the figure's colliders
  const auto rig = [](std::optional<bool> plainCollides) {
    fv::SceneGraph scene;
    const int      rootNode = scene.add(fv::Node{});
    const Grid     body = grid(8, 0), belt = grid(6, 1.5f), veil = grid(4, 3);
    scene.meshes.push_back(sceneMesh(body, false));
    scene.meshes.push_back(sceneMesh(belt, false));
    scene.meshes.push_back(sceneMesh(veil, true));
    scene.materials.push_back({});
    for(int i = 0; i < 3; i++)
    {
      fv::Node n;
      n.kind = fv::NodeKind::eMesh;
      n.mesh = i;
      scene.add(n, rootNode);
    }
    morph::MorphSet morphs([&](int m) { return scene.meshes[size_t(m)].geo.get(); });
    physics::Cloth  d(scene, morphs, 0, rootNode);
    if(plainCollides)
      d.collidesWith = [on = *plainCollides](int) { return on; };
    const auto p = d.prepared();
    if(!p)
      return -1.f;
    const auto out = physics::cloth::settle(p->bodies);
    float      low = 1e9f;
    for(const auto& [mesh, slot] : p->drapes)
      for(size_t v = 0; v < out[size_t(slot)].size() / 3; v++)
        low = std::min(low, out[size_t(slot)][v * 3 + 1]);
    return low;
  };
  EXPECT_GT(rig(std::nullopt), 1.5f);
  EXPECT_GT(rig(true), 1.5f);
  const float onBody = rig(false);
  EXPECT_GT(onBody, 0.f);
  EXPECT_LT(onBody, 1.0f);
}

TEST(Dforce, anItemWithoutSimulationSettingsCanBeMadeCloth)
{
  // a worn mesh whose file gives no dForce settings: switched on, it simulates at the defaults over
  // the cage's polygons, at the strength asked; switched off, a file's dynamic surface is held
  const Grid g    = grid(4, 3);
  const auto mesh = sceneMesh(g, false);
  ASSERT_GT(mesh.geo->cagePolyStart.size(), 1u);
  EXPECT_FALSE(clothSettings(*mesh.geo, nullptr, std::nullopt, 1.f));
  const auto cloth = clothSettings(*mesh.geo, nullptr, true, 0.5f);
  ASSERT_TRUE(cloth);
  EXPECT_TRUE(cloth->simulated());
  EXPECT_EQ(cloth->polyStart.size(), size_t(16 + 1));
  ASSERT_EQ(cloth->strength.size(), g.pos.size() / 3);
  for(float s : cloth->strength)
    EXPECT_NEAR(s, 0.5f, 1e-6);
  EXPECT_NEAR(cloth->stretch[0], 0.8f, 1e-6);
  // a file's own settings, held and let go
  const auto file = sceneMesh(g, true).dforce;
  ASSERT_TRUE(file && file->simulated());
  EXPECT_EQ(clothSettings(*mesh.geo, file, std::nullopt, 1.f), file);
  const auto held = clothSettings(*mesh.geo, file, false, 1.f);
  ASSERT_TRUE(held);
  EXPECT_FALSE(held->simulated());
  EXPECT_TRUE(held->freeze);
  const auto scaled = clothSettings(*mesh.geo, file, true, 0.25f);
  ASSERT_TRUE(scaled && scaled->simulated());
  EXPECT_NEAR(scaled->strength[0], 0.25f, 1e-6);
  // no polygons: nothing to simulate
  fv::mesh::BuiltMesh bare;
  bare.dsonVertexCount = 3;
  EXPECT_FALSE(clothSettings(bare, nullptr, true, 1.f));
}

TEST(Dforce, keepShapeRunsFromTheFilesWeightsToClothAndToTheBody)
{
  const Grid g    = grid(4, 3);
  const auto mesh = sceneMesh(g, false);
  auto       soft = std::make_shared<dson::DforceData>(*sceneMesh(g, true).dforce);
  ASSERT_GE(soft->strength.size(), 3u);
  EXPECT_EQ(clothLoosest(soft), 1.f);
  EXPECT_EQ(clothLoosest(nullptr), 1.f);
  soft->strength[0] = 0.5f;
  soft->strength[1] = 0.f;
  soft->strength[2] = 1.f;
  EXPECT_EQ(clothLoosest(soft), kClothLoosest);
  const std::shared_ptr<const dson::DforceData> file = soft;
  // the middle is the file's, untouched
  EXPECT_EQ(clothSettings(*mesh.geo, file, std::nullopt, 1.f), file);
  const auto weights = [&](float strength) {
    const auto data = clothSettings(*mesh.geo, file, std::nullopt, strength);
    return std::array<float, 3>{data->strength[0], data->strength[1], data->strength[2]};
  };
  // towards the body, and towards cloth; what the file holds stays held
  EXPECT_EQ(weights(0.5f), (std::array<float, 3>{0.25f, 0.f, 0.5f}));
  EXPECT_EQ(weights(1.5f), (std::array<float, 3>{0.75f, 0.f, 1.f}));
  EXPECT_EQ(weights(kClothLoosest), (std::array<float, 3>{1.f, 0.f, 1.f}));
  EXPECT_EQ(weights(9.f), weights(kClothLoosest));
}

TEST(Dforce, liveModeDrapesThenStepsOnlyWhileSomethingMoves)
{
  fv::SceneGraph scene;
  const int      rootNode = scene.add(fv::Node{});
  const Grid     body = grid(8, 0), veil = grid(4, 3);
  scene.meshes.push_back(sceneMesh(body, false));
  scene.meshes.push_back(sceneMesh(veil, true));
  scene.materials.push_back({});
  for(int i = 0; i < 2; i++)
  {
    fv::Node n;
    n.kind = fv::NodeKind::eMesh;
    n.mesh = i;
    scene.add(n, rootNode);
  }
  morph::MorphSet morphs([&](int m) { return scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(scene, morphs, 0, rootNode);
  d.setMode(physics::ClothMode::eLive);
  EXPECT_EQ(d.mode(), physics::ClothMode::eLive);
  // live starts with a settle, written when it lands
  bool wrote = false;
  for(int i = 0; i < 6000 && !wrote; i++)
  {
    wrote = d.pump();
    if(!wrote)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_TRUE(wrote);
  EXPECT_EQ(d.draped(), 1);
  const auto& pos = scene.meshes[1].geo->position;
  for(size_t v = 0; v < pos.size() / 3; v++)
  {
    EXPECT_LT(pos[v * 3 + 1], 1.0f) << v;
    EXPECT_GT(pos[v * 3 + 1], 0.0f) << v;
  }
  // nothing moves and the cloth is at rest: within a few frames the steps stop
  int writes = 0;
  for(int i = 0; i < 400; i++)
  {
    if(d.pump())
      writes++;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_LT(writes, 60);
  EXPECT_FALSE(d.busy());
  // a changed mesh builds the simulation again after the debounce, and it drapes once more
  d.changed({1}, false);
  EXPECT_TRUE(d.busy());
  wrote = false;
  for(int i = 0; i < 6000 && !wrote; i++)
  {
    wrote = d.pump();
    if(!wrote)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_TRUE(wrote);
}

TEST(Dforce, aLiveBoneMoveKeepsTheFiguresCentimetres)
{
  // as the host has it: the skins bound, then the figure root scaled to metres. A bone that moves no
  // mesh goes to the simulation as a target, in the mesh's own centimetres as the build's bones are:
  // given the scaled matrices the pinned row and the body would sweep to 1/100 of where they are
  fv::SceneGraph scene;
  fv::Node       root;
  root.scale         = {0.01, 0.01, 0.01};
  const int rootNode = scene.add(root);
  fv::Node  boneNode;
  boneNode.kind  = fv::NodeKind::eBone;
  const int bone = scene.add(boneNode, rootNode);

  const Grid body = grid(8, 0), veil = grid(4, 3);
  const auto skinned = [&](fv::Mesh m) {
    const size_t n = m.geo->cagePositions.size() / 3;
    m.bones        = {bone};
    m.boneInverses = {fv::Mat4{}};
    for(size_t v = 0; v <= n; v++)
      m.cageSkin.start.push_back(int32_t(v));
    m.cageSkin.bone.assign(n, 0);
    m.cageSkin.weight.assign(n, 1.f);
    return m;
  };
  scene.meshes.push_back(skinned(sceneMesh(body, false)));
  scene.meshes.push_back(skinned(sceneMesh(veil, true)));
  // the veil's first row held on the skin
  const int pinned = 5;
  {
    auto settings = std::make_shared<fv::dson::DforceData>(*scene.meshes[1].dforce);
    for(int v = 0; v < pinned; v++)
      settings->strength[size_t(v)] = 0.f;
    scene.meshes[1].dforce = settings;
  }
  scene.materials.push_back({});
  for(int i = 0; i < 2; i++)
  {
    fv::Node n;
    n.kind = fv::NodeKind::eMesh;
    n.mesh = i;
    scene.add(n, rootNode);
  }
  // the drawn vertices run in their own order: the row is the ones at its z
  const std::vector<float> rest = scene.meshes[1].geo->position;
  std::vector<size_t>      row;
  for(size_t v = 0; v < rest.size() / 3; v++)
    if(rest[v * 3 + 2] == veil.pos[2])
      row.push_back(v);
  ASSERT_EQ(row.size(), size_t(pinned));

  morph::MorphSet morphs([&](int m) { return scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(scene, morphs, 0, rootNode);
  d.setMode(physics::ClothMode::eLive);
  bool wrote = false;
  for(int i = 0; i < 6000 && !wrote; i++)
  {
    wrote = d.pump();
    if(!wrote)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_TRUE(wrote);
  for(int i = 0; i < 400 && d.busy(); i++)
  {
    d.pump();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  // what is drawn is the cloth's rest shape plus its drape, skinned on top: the pinned row's drape stays
  // nothing, wherever the bone is, and the free cloth stays in the size it was
  const auto& pos    = scene.meshes[1].geo->position;
  const auto  expect = [&](const char* when) {
    for(size_t v : row)
      for(size_t c = 0; c < 3; c++)
        EXPECT_NEAR(pos[v * 3 + c], rest[v * 3 + c], 0.05f) << when << " vertex " << v;
    float least = 1e9f, most = -1e9f;
    for(size_t v = 0; v < pos.size() / 3; v++)
    {
      least = std::min(least, pos[v * 3]);
      most  = std::max(most, pos[v * 3]);
    }
    EXPECT_GT(most - least, 3.f) << when;
  };
  expect("draped");

  scene.nodes[size_t(bone)].position.x += 2;
  int writes = 0;
  for(int i = 0; i < 300; i++)
  {
    if(d.pump())
    {
      writes++;
      expect("moving");
      if(HasFailure())
        return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  // it did step, and the steps stop again
  EXPECT_GT(writes, 0);
  expect("moved");
}

namespace {

// A veil over a floor, both skinned to one bone: the bone moving is a pose, as a clip's frame is.
struct SkinnedVeil
{
  fv::SceneGraph scene;
  int            rootNode = -1, bone = -1;
  SkinnedVeil()
  {
    rootNode = scene.add(fv::Node{});
    fv::Node boneNode;
    boneNode.kind   = fv::NodeKind::eBone;
    bone            = scene.add(boneNode, rootNode);
    const Grid body = grid(8, 0), veil = grid(4, 3);
    const auto skinned = [&](fv::Mesh m) {
      const size_t n = m.geo->cagePositions.size() / 3;
      m.bones        = {bone};
      m.boneInverses = {fv::Mat4{}};
      for(size_t v = 0; v <= n; v++)
        m.cageSkin.start.push_back(int32_t(v));
      m.cageSkin.bone.assign(n, 0);
      m.cageSkin.weight.assign(n, 1.f);
      return m;
    };
    scene.meshes.push_back(skinned(sceneMesh(body, false)));
    scene.meshes.push_back(skinned(sceneMesh(veil, true)));
    scene.materials.push_back({});
    for(int i = 0; i < 2; i++)
    {
      fv::Node n;
      n.kind = fv::NodeKind::eMesh;
      n.mesh = i;
      scene.add(n, rootNode);
    }
  }
};

// A live GPU simulation as the driver sees it: where each frame's sweep sets out, how long it is, and
// what it was carried through first.
class LateSim final : public physics::cloth::Backend
{
public:
  explicit LateSim(std::vector<physics::cloth::Surface> meshes)
      : m_meshes(std::move(meshes))
  {
  }
  void frame(float t0, float, float, float s) override
  {
    starts.push_back(t0);
    seconds.push_back(s);
  }
  void setTarget(size_t, const std::vector<fv::Mat4>&) override { targetSet(); }
  bool carry(float t) override
  {
    carried.push_back(t);
    return true;
  }
  void  setGravity(const std::array<float, 3>&) override {}
  void  settle() override {}
  float lastMove() const override { return 1.f; }
  bool  ownerThreadOnly() const override { return true; }
  std::vector<std::vector<float>> positions() const override
  {
    std::vector<std::vector<float>> out;
    for(const physics::cloth::Surface& m : m_meshes)
      out.push_back(m.rest);
    return out;
  }
  std::vector<float> starts, seconds, carried;

private:
  std::vector<physics::cloth::Surface> m_meshes;
};

}  // namespace

TEST(Dforce, liveStartsUnderAPlayingClipAndTakesTheBodysCorrectivesInPlace)
{
  // Under a clip the figure's pump reports, every frame and with the bones, the meshes the pose's
  // correctives moved. Live mode built its simulation again for every changed mesh, after a wait each
  // change put off, so it never began while a clip played. Now it begins, and the body's new rest shape
  // (a corrective lifting it 1 cm over a few frames) reaches the cloth lying on it without a rebuild
  SkinnedVeil     v;
  fv::SceneGraph& scene    = v.scene;
  const int       rootNode = v.rootNode, bone = v.bone;
  // and lashes, shown and skinned, that nothing collides with
  scene.meshes.push_back(scene.meshes[0]);
  {
    fv::Node lashes;
    lashes.kind = fv::NodeKind::eMesh;
    lashes.mesh = 2;
    scene.add(lashes, rootNode);
  }
  morph::MorphSet morphs([&](int m) { return scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(scene, morphs, 0, rootNode);
  d.collidesWith = [](int mesh) { return mesh != 2; };
  // a frame of a sixtieth of a second each pump, so each pump can step
  auto now = std::chrono::steady_clock::now();
  d.clock  = [&] { return now; };
  d.setMode(physics::ClothMode::eLive);

  // a clip's frame: the bone sways and the correctives move both meshes, reported with the bones
  int        frame     = 0;
  const auto clipFrame = [&] {
    scene.nodes[size_t(bone)].position.x = 0.02 * std::sin(0.1 * frame++);
    now += std::chrono::microseconds(16667);
    morphs.flush();
    d.changed({0, 1}, true);
    const bool wrote = d.pump();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return wrote;
  };
  bool wrote = false;
  for(int i = 0; i < 6000 && !wrote; i++)
    wrote = clipFrame();
  ASSERT_TRUE(wrote) << "live never began under the clip";
  int busy = 0;
  for(int i = 0; i < 200; i++)
    {
      clipFrame();
      busy += d.busy() ? 1 : 0;
    }
  EXPECT_EQ(busy, 0);

  const auto lowest = [&] {
    morphs.flush();
    const auto& pos = scene.meshes[1].geo->position;
    float       y   = 1e9f;
    for(size_t v = 0; v < pos.size() / 3; v++)
      y = std::min(y, pos[v * 3 + 1]);
    return y;
  };
  const float before = lowest();
  ASSERT_LT(before, 1.f) << "the veil lies on the body";

  // the corrective, 1 cm up over a hundred frames
  {
    mesh::CageDeltas up;
    const auto&      cage = scene.meshes[0].geo->cagePositions;
    for(size_t v = 0; v < cage.size() / 3; v++)
    {
      up.verts.push_back(int32_t(v));
      up.deltas.insert(up.deltas.end(), {0.f, 1.f, 0.f});
    }
    morph::ChannelOptions opts;
    opts.hidden = true;
    opts.value  = 0.0;
    morphs.addTarget("corrective", 0, std::make_shared<const mesh::RenderTarget>(mesh::target(*scene.meshes[0].geo, up)), opts);
  }
  for(int i = 1; i <= 100; i++)
  {
    morphs.set("corrective", i / 100.0);
    {
      clipFrame();
      busy += d.busy() ? 1 : 0;
    }
  }
  for(int i = 0; i < 300; i++)
    {
      clipFrame();
      busy += d.busy() ? 1 : 0;
    }
  EXPECT_EQ(busy, 0) << "the simulation was built again";
  EXPECT_FALSE(d.busy());
  EXPECT_GT(lowest(), before + 0.8f) << "the veil rose with the body";

  // a dent on the body, nothing else moving: in place as well
  d.changed({0}, false);
  EXPECT_FALSE(d.busy());
  // a dial on the lashes, which the simulation isn't made from: nothing to build again (it was, and
  // the cloth settled again from the start)
  d.changed({2}, false);
  EXPECT_FALSE(d.busy());
  // a dial on the cloth itself, nothing else moving: built again
  d.changed({1}, false);
  EXPECT_TRUE(d.busy());
}

namespace {

// A veil over a floor, as liveModeDrapesThenStepsOnlyWhileSomethingMoves has them.
struct VeilScene
{
  fv::SceneGraph scene;
  int            rootNode = -1;
  VeilScene()
  {
    rootNode        = scene.add(fv::Node{});
    const Grid body = grid(8, 0), veil = grid(4, 3);
    scene.meshes.push_back(sceneMesh(body, false));
    scene.meshes.push_back(sceneMesh(veil, true));
    scene.materials.push_back({});
    for(int i = 0; i < 2; i++)
    {
      fv::Node n;
      n.kind = fv::NodeKind::eMesh;
      n.mesh = i;
      scene.add(n, rootNode);
    }
  }
};

// The placement the Transform panel gives a figure it stands on its head.
const fv::Mat4 kUpsideDown = fv::compose({}, fv::Quat{1, 0, 0, 0}, {1, 1, 1});

bool pumpUntilWritten(physics::Cloth& d)
{
  for(int i = 0; i < 6000; i++)
  {
    if(d.pump())
      return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
}

float lowestOf(const std::vector<float>& pos)
{
  float y = INFINITY;
  for(size_t v = 0; v < pos.size() / 3; v++)
    y = std::min(y, pos[v * 3 + 1]);
  return y;
}

// A simulation that never comes to rest, as a vertex caught in a fold doesn't: what's asked of it is kept.
class RestlessSim final : public physics::cloth::Backend
{
public:
  explicit RestlessSim(std::vector<physics::cloth::Surface> meshes)
      : m_meshes(std::move(meshes))
  {
  }
  void frame(float, float, float extra, float s) override
  {
    seconds.push_back(s);
    damping.push_back(extra);
  }
  void setTarget(size_t, const std::vector<fv::Mat4>&) override {}
  void setGravity(const std::array<float, 3>& g) override { gravity.push_back(g); }
  void settle() override {}
  float lastMove() const override { return 1.f; }
  bool  ownerThreadOnly() const override { return true; }
  std::vector<std::vector<float>> positions() const override
  {
    std::vector<std::vector<float>> out;
    for(const physics::cloth::Surface& m : m_meshes)
      out.push_back(m.rest);
    return out;
  }
  std::vector<float>                seconds, damping;
  std::vector<std::array<float, 3>> gravity;

private:
  std::vector<physics::cloth::Surface> m_meshes;
};

// A settle that takes so many slices, on the thread that draws, as the GPU's does: it moves the cloth.
class SlicedSim final : public physics::cloth::Backend
{
public:
  SlicedSim(std::vector<physics::cloth::Surface> meshes, int slices, bool fails)
      : m_meshes(std::move(meshes))
      , m_left(slices)
      , m_fails(fails)
  {
  }
  void  frame(float, float, float, float) override {}
  void  setTarget(size_t, const std::vector<fv::Mat4>&) override {}
  void  setGravity(const std::array<float, 3>&) override {}
  void  settle() override { ADD_FAILURE() << "a settle on the drawing thread goes in slices"; }
  bool  settleSome(double) override { return --m_left <= 0; }
  bool  failed() const override { return m_fails; }
  float lastMove() const override { return 1.f; }
  bool  ownerThreadOnly() const override { return true; }
  std::vector<std::vector<float>> positions() const override
  {
    std::vector<std::vector<float>> out;
    for(const physics::cloth::Surface& m : m_meshes)
    {
      out.push_back(m.rest);
      for(size_t v = 0; v < out.back().size() / 3; v++)
        out.back()[v * 3 + 2] += 1.f;
    }
    return out;
  }

private:
  std::vector<physics::cloth::Surface> m_meshes;
  int                             m_left;
  bool                            m_fails;
};

// A GPU solver on a queue of its own, as the renderer makes one where the device has a second queue: any
// thread may run it, and its settle holds until `release` is set or the settle is out of date.
class PooledSim final : public physics::cloth::Backend
{
public:
  PooledSim(std::vector<physics::cloth::Surface> meshes, physics::cloth::Options opts, bool fails)
      : m_meshes(std::move(meshes))
      , m_opts(std::move(opts))
      , m_fails(fails)
  {
  }
  void frame(float, float, float, float) override {}
  void setTarget(size_t, const std::vector<fv::Mat4>&) override {}
  void setGravity(const std::array<float, 3>&) override {}
  void settle() override
  {
    ranOn = std::this_thread::get_id();
    while(!release.load() && !(m_opts.cancelled && m_opts.cancelled()))
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    sawCancel = m_opts.cancelled && m_opts.cancelled();
    done      = true;
  }
  bool  settleSome(double) override
  {
    ADD_FAILURE() << "a solver with a queue of its own settles on the pool, not in slices here";
    return true;
  }
  bool  failed() const override { return m_fails; }
  float lastMove() const override { return 0.f; }
  bool  ownerThreadOnly() const override { return false; }
  // as the GPU solver's when `restartable`: it takes the new meshes and options and settles again
  bool restart(std::vector<physics::cloth::Surface> meshes, const physics::cloth::Options& opts) override
  {
    if(!restartable)
      return false;
    m_meshes = std::move(meshes);
    m_opts   = opts;
    done     = false;
    restarts++;
    return true;
  }
  bool              restartable = false;
  std::atomic<int>  restarts{0};
  std::vector<std::vector<float>> positions() const override
  {
    std::vector<std::vector<float>> out;
    for(const physics::cloth::Surface& m : m_meshes)
    {
      out.push_back(m.rest);
      for(size_t v = 0; v < out.back().size() / 3; v++)
        out.back()[v * 3 + 2] += 1.f + float(restarts.load());  // each settle its own drape
    }
    return out;
  }
  std::atomic<bool> release{false}, done{false}, sawCancel{false};
  std::thread::id   ranOn;

private:
  std::vector<physics::cloth::Surface> m_meshes;
  physics::cloth::Options           m_opts;
  bool                            m_fails;
};

}  // namespace

TEST(Dforce, aFrameTakesTheTimeItIsGivenAndGravityCanTurn)
{
  // free cloth, nothing under it: a frame twice as long falls four times as far
  const auto fallOver = [](float seconds) {
    physics::cloth::Options opts;
    opts.substeps = 24;
    physics::cloth::CpuBackend sim({cloth(grid(4, 0))}, opts);
    sim.frame(1, 1, 0, seconds);
    return -sim.positions()[0][1];
  };
  EXPECT_NEAR(fallOver(1.f / 30.f) / fallOver(1.f / 15.f), 0.25f, 0.02f);

  physics::cloth::Options opts;
  opts.substeps = 24;
  physics::cloth::CpuBackend sim({cloth(grid(4, 0))}, opts);
  sim.setGravity({0, 980, 0});
  sim.frame(1, 1);
  EXPECT_GT(sim.positions()[0][1], 0.f);
}

TEST(Dforce, aFigureTurnedOverSettlesTheOtherWay)
{
  VeilScene       v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  // turned in the world, the scene graph as it was: the host places a figure's entity
  d.setPlacement(kUpsideDown);
  EXPECT_TRUE(d.busy());
  ASSERT_TRUE(pumpUntilWritten(d));
  EXPECT_GT(lowestOf(v.scene.meshes[1].geo->position), 3.5f);
  // the same turn again is nothing new
  EXPECT_FALSE(d.busy());
  d.setPlacement(kUpsideDown);
  EXPECT_FALSE(d.busy());
}

TEST(Dforce, aSlowTurnAddsUpAndATurnDuringAClipWaitsForItsEnd)
{
  VeilScene       v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  // too little to matter from one frame to the next, not over a hundred
  const auto tilted = [](double degrees) {
    const double half = degrees * 0.5 * 3.14159265358979 / 180.0;
    return fv::compose({}, fv::Quat{std::sin(half), 0, 0, std::cos(half)}, {1, 1, 1});
  };
  d.setPlacement(tilted(0.01));
  EXPECT_FALSE(d.busy());
  for(int i = 2; i <= 100 && !d.busy(); i++)
    d.setPlacement(tilted(0.01 * i));
  EXPECT_TRUE(d.busy());
  d.cancel();

  // turned over during a clip: nothing until it stops, then the settle
  bool playing = true;
  d.playing    = [&] { return playing; };
  d.setPlacement(kUpsideDown);
  EXPECT_FALSE(d.busy());
  playing = false;
  d.setPlacement(kUpsideDown);
  EXPECT_TRUE(d.busy());
}

TEST(Dforce, ACancelledSettleEndsWithinAFrame)
{
  const Grid g = grid(6, 5);
  physics::cloth::Surface cloth = physics::cloth::Surface::collider(g.pos, g.pos, g.tris, 0, 0.2f, 0.4f);
  physics::cloth::Options opts;
  int asked = 0;
  opts.cancelled = [&] { return ++asked > 3; };
  physics::cloth::CpuBackend sim({cloth}, opts);
  sim.settle();
  EXPECT_EQ(asked, 4);
}

TEST(Dforce, ResetAllLeavesTheDrapeAndASettleBringsItBackAtAnyRate)
{
  VeilScene       v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  d.resimulate();
  ASSERT_TRUE(pumpUntilWritten(d));
  const std::string drape = "dforce:1";
  ASSERT_TRUE(morphs.has(drape));
  EXPECT_DOUBLE_EQ(morphs.get(drape), 1.0);
  morphs.resetAll();
  EXPECT_DOUBLE_EQ(morphs.get(drape), 1.0);
  // left at 0 by whatever: a settle's target wouldn't go on, for all it ran
  morphs.setMany({{drape, 0.0}});
  d.resimulate();
  ASSERT_TRUE(pumpUntilWritten(d));
  EXPECT_DOUBLE_EQ(morphs.get(drape), 1.0);
}

TEST(Dforce, WhatChangedWhileAClipPlayedSettlesOnceItStops)
{
  VeilScene       v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  d.resimulate();
  ASSERT_TRUE(pumpUntilWritten(d));
  bool playing = true;
  d.playing    = [&] { return playing; };
  d.poke();
  EXPECT_FALSE(d.busy());
  d.setPlacement(fv::Mat4{});
  EXPECT_FALSE(d.busy());
  playing = false;
  d.setPlacement(fv::Mat4{});  // as the host does every frame
  EXPECT_TRUE(d.busy());
  ASSERT_TRUE(pumpUntilWritten(d));
  d.setPlacement(fv::Mat4{});
  EXPECT_FALSE(d.busy());  // once
}

TEST(Dforce, aSettleOnTheGpuGoesInSlicesAndAnEditDropsItAtOnce)
{
  VeilScene       v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  std::weak_ptr<SlicedSim> sim;
  int                      made = 0;
  d.makeGpuSim = [&](std::vector<physics::cloth::Surface> meshes, const physics::cloth::Options&) {
    auto s = std::make_shared<SlicedSim>(std::move(meshes), 3, false);
    sim    = s;
    made++;
    return s;
  };
  d.resimulate();
  EXPECT_FALSE(d.pump());  // made, and nothing stepped on the frame that made it
  ASSERT_EQ(made, 1);
  EXPECT_TRUE(d.busy());
  EXPECT_FALSE(d.pump());
  EXPECT_FALSE(d.pump());
  EXPECT_TRUE(d.busy());
  EXPECT_TRUE(d.pump());
  EXPECT_FALSE(d.busy());
  // kept for the next settle (cloth::Backend::restart); this one can't start again, so the next makes another
  EXPECT_FALSE(sim.expired());

  // an edit partway: the old settle goes on the next frame, and the new one doesn't wait for it to finish
  d.resimulate();
  EXPECT_FALSE(d.pump());
  ASSERT_EQ(made, 2);
  EXPECT_FALSE(d.pump());
  d.resimulate();
  EXPECT_FALSE(d.pump());
  ASSERT_EQ(made, 3);
  ASSERT_TRUE(pumpUntilWritten(d));

  // turned off partway: it goes, and nothing is written
  d.resimulate();
  EXPECT_FALSE(d.pump());
  d.setEnabled(false);
  EXPECT_TRUE(sim.expired());
  EXPECT_FALSE(d.busy());
  EXPECT_FALSE(d.pump());
}

TEST(Dforce, aSettleTheGpuCouldNotFinishGoesToTheCpu)
{
  VeilScene       v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  d.makeGpuSim = [&](std::vector<physics::cloth::Surface> meshes, const physics::cloth::Options&) { return std::make_shared<SlicedSim>(std::move(meshes), 1, true); };
  const auto before = v.scene.meshes[1].geo->position;
  d.resimulate();
  ASSERT_TRUE(pumpUntilWritten(d));
  EXPECT_FALSE(d.busy());
  // what the CPU's settle did with the veil, not the failed simulation's shift along z
  EXPECT_LT(lowestOf(v.scene.meshes[1].geo->position), lowestOf(before));
}

TEST(Dforce, aGpuSettleOnAQueueOfItsOwnRunsOnThePoolAndAnEditDropsIt)
{
  // the thread that draws never waits on it: pump() returns at once while it settles, the settle runs on
  // another thread, and its drape is written when it lands. An edit meanwhile makes it out of date: it
  // stops, and the settle the edit asks for is the one written
  VeilScene                  v;
  morph::MorphSet            morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth             d(v.scene, morphs, 0, v.rootNode);
  std::vector<std::shared_ptr<PooledSim>> made;
  d.makeGpuSim = [&](std::vector<physics::cloth::Surface> meshes, const physics::cloth::Options& opts) {
    made.push_back(std::make_shared<PooledSim>(std::move(meshes), opts, false));
    return made.back();
  };
  d.resimulate();
  EXPECT_FALSE(d.settlingOnGpu());
  ASSERT_FALSE(d.pump());
  ASSERT_EQ(made.size(), 1u);
  EXPECT_TRUE(d.settlingOnGpu()) << "the still waits for it";
  for(int i = 0; i < 20; i++)
  {
    const auto start = std::chrono::steady_clock::now();
    EXPECT_FALSE(d.pump());
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(20)) << "pump waited on the settle";
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_TRUE(d.busy());
  // an edit: the first settle is dropped, a new one made once it has gone
  d.resimulate();
  for(int i = 0; i < 2000 && made.size() < 2; i++)
  {
    d.pump();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_EQ(made.size(), 2u);
  EXPECT_TRUE(made[0]->done.load());
  EXPECT_TRUE(made[0]->sawCancel.load());
  EXPECT_NE(made[0]->ranOn, std::this_thread::get_id());
  made[1]->release = true;
  const auto before = v.scene.meshes[1].geo->position;
  ASSERT_TRUE(pumpUntilWritten(d));
  EXPECT_FALSE(d.busy());
  EXPECT_FALSE(d.settlingOnGpu());
  EXPECT_NE(made[1]->ranOn, std::this_thread::get_id());
  // the solver's drape, its one shift of every vertex, not the CPU's
  const auto& after = v.scene.meshes[1].geo->position;
  ASSERT_EQ(after.size(), before.size());
  float shift[3] = {after[0] - before[0], after[1] - before[1], after[2] - before[2]};
  EXPECT_GT(std::sqrt(shift[0] * shift[0] + shift[1] * shift[1] + shift[2] * shift[2]), 0.5f);
  float worst = 0;
  for(size_t k = 0; k < after.size(); k++)
    worst = std::max(worst, std::fabs(after[k] - before[k] - shift[k % 3]));
  EXPECT_LT(worst, 1e-3f) << "every vertex moved alike";
}

TEST(Dforce, aGpuSettleOnThePoolThatFailsGoesToTheCpuInTheSameJob)
{
  VeilScene       v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  d.makeGpuSim = [&](std::vector<physics::cloth::Surface> meshes, const physics::cloth::Options& opts) {
    auto s     = std::make_shared<PooledSim>(std::move(meshes), opts, true);
    s->release = true;
    return s;
  };
  const auto before = v.scene.meshes[1].geo->position;
  d.resimulate();
  ASSERT_TRUE(pumpUntilWritten(d));
  EXPECT_FALSE(d.busy());
  EXPECT_LT(lowestOf(v.scene.meshes[1].geo->position), lowestOf(before)) << "what the CPU's settle did with the veil";
}

TEST(Dforce, gravityFollowsAllThePlacementHas)
{
  // what hangs plumb as drawn: under a scale that isn't uniform the direction isn't a rotation's
  VeilScene       v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  std::shared_ptr<RestlessSim> sim;
  d.makeGpuSim = [&](std::vector<physics::cloth::Surface> meshes, const physics::cloth::Options&) {
    sim = std::make_shared<RestlessSim>(std::move(meshes));
    return sim;
  };
  auto now = std::chrono::steady_clock::now();
  d.clock  = [&] { return now; };
  d.setMode(physics::ClothMode::eLiveGpu);
  ASSERT_TRUE(pumpUntilWritten(d));
  const double half = 45.0 * 0.5 * 3.14159265358979 / 180.0;
  // a 45 degree tilt about z over a scale of 2 along x, and the same mirrored
  for(const double sx : {2.0, -1.0})
  {
    const fv::Mat4 placed = fv::compose({}, fv::Quat{0, 0, std::sin(half), std::cos(half)}, {sx, 1, 1});
    d.setPlacement(placed);
    now += std::chrono::milliseconds(20);
    d.pump();
    ASSERT_FALSE(sim->gravity.empty());
    const std::array<float, 3> g = sim->gravity.back();
    EXPECT_NEAR(std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]), 980.f, 0.5f);
    // drawn through the placement it points straight down
    const double wx = placed.e[0] * g[0] + placed.e[4] * g[1] + placed.e[8] * g[2];
    const double wy = placed.e[1] * g[0] + placed.e[5] * g[1] + placed.e[9] * g[2];
    const double wz = placed.e[2] * g[0] + placed.e[6] * g[1] + placed.e[10] * g[2];
    EXPECT_NEAR(wx / wy, 0.0, 1e-4) << sx;
    EXPECT_NEAR(wz / wy, 0.0, 1e-4) << sx;
    EXPECT_LT(wy, 0.0) << sx;
  }
}

TEST(Dforce, aLiveSimulationAtRestFallsTheNewWayWhenTheFigureIsTurned)
{
  VeilScene       v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  d.setMode(physics::ClothMode::eLive);
  ASSERT_TRUE(pumpUntilWritten(d));
  const auto& pos = v.scene.meshes[1].geo->position;
  ASSERT_LT(lowestOf(pos), 1.f);
  // left to come to rest
  for(int i = 0; i < 300; i++)
  {
    d.pump();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  const float rested = lowestOf(pos);
  d.setPlacement(kUpsideDown);
  // no new build: the same simulation is told
  EXPECT_FALSE(d.busy());
  for(int i = 0; i < 3000 && lowestOf(pos) < rested + 2.f; i++)
  {
    d.pump();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_GE(lowestOf(pos), rested + 2.f);
}

TEST(Dforce, aStillPoseSleepsThoughTheClothNeverRestsAndATurnWakesIt)
{
  VeilScene       v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  std::shared_ptr<RestlessSim> sim;
  d.makeGpuSim = [&](std::vector<physics::cloth::Surface> meshes, const physics::cloth::Options&) {
    sim = std::make_shared<RestlessSim>(std::move(meshes));
    return sim;
  };
  auto       now = std::chrono::steady_clock::now();
  d.clock        = [&] { return now; };
  const auto frames = [&](int count) {
    for(int i = 0; i < count; i++)
    {
      now += std::chrono::milliseconds(20);
      d.pump();
    }
  };
  d.setMode(physics::ClothMode::eLiveGpu);
  ASSERT_TRUE(pumpUntilWritten(d));
  ASSERT_TRUE(sim);
  // the settle has held this pose already: after a step to land it, nothing more
  frames(20);
  EXPECT_LE(sim->seconds.size(), 1u);
  EXPECT_TRUE(sim->gravity.empty());

  // turned over: told once, and held for live's 3 s, then asleep again
  const size_t before = sim->seconds.size();
  d.setPlacement(kUpsideDown);
  const float held = 3.f;
  frames(400);
  ASSERT_EQ(sim->gravity.size(), 1u);
  EXPECT_NEAR(sim->gravity[0][1], 980.f, 1e-2f);
  float simulated = 0;
  for(size_t i = before; i < sim->seconds.size(); i++)
    simulated += sim->seconds[i];
  EXPECT_GE(simulated, held);
  EXPECT_LT(simulated, held + 0.1f);
  const size_t asleep = sim->seconds.size();
  frames(20);
  EXPECT_EQ(sim->seconds.size(), asleep);
}

TEST(Dforce, aStillPoseLetsTheClothMoveBeforeItCalmsIt)
{
  VeilScene       v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  std::shared_ptr<RestlessSim> sim;
  d.makeGpuSim = [&](std::vector<physics::cloth::Surface> meshes, const physics::cloth::Options&) {
    sim = std::make_shared<RestlessSim>(std::move(meshes));
    return sim;
  };
  auto now = std::chrono::steady_clock::now();
  d.clock  = [&] { return now; };
  d.setMode(physics::ClothMode::eLiveGpu);
  ASSERT_TRUE(pumpUntilWritten(d));
  d.setPlacement(kUpsideDown);
  float simulated = 0;
  for(int i = 0; i < 200; i++)
  {
    const size_t before = sim->seconds.size();
    now += std::chrono::milliseconds(20);
    d.pump();
    if(sim->seconds.size() == before)
      continue;
    simulated += sim->seconds.back();
    if(simulated < 0.9f)
      EXPECT_EQ(sim->damping.back(), 0.f) << simulated;
    if(simulated > 2.1f)
      EXPECT_EQ(sim->damping.back(), 6.f) << simulated;
  }
  EXPECT_GT(simulated, 2.5f);
}

TEST(Dforce, aLiveStepKeepsTheClockAtAnyFrameRate)
{
  VeilScene       v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  std::shared_ptr<RestlessSim> sim;
  d.makeGpuSim = [&](std::vector<physics::cloth::Surface> meshes, const physics::cloth::Options&) {
    sim = std::make_shared<RestlessSim>(std::move(meshes));
    return sim;
  };
  auto now = std::chrono::steady_clock::now();
  d.clock  = [&] { return now; };
  d.setMode(physics::ClothMode::eLiveGpu);
  ASSERT_TRUE(pumpUntilWritten(d));
  d.setPlacement(kUpsideDown);
  const auto after = [&](int ms) {
    now += std::chrono::milliseconds(ms);
    d.pump();
  };
  after(20);
  // a frame of 30 ms
  after(30);
  EXPECT_NEAR(sim->seconds.back(), 0.03f, 1e-3f);
  // a very slow one slows the cloth (the GPU's is carried through the rest, aLateLiveStepCarries...)
  after(200);
  EXPECT_FLOAT_EQ(sim->seconds.back(), 1.f / 30.f);
  // at 360 fps the frames add up to a step, and in all of them the time simulated is the time gone by
  const size_t steps = sim->seconds.size();
  float        simulated = 0;
  for(int i = 0; i < 360; i++)
    after(3);
  for(size_t i = steps; i < sim->seconds.size(); i++)
    simulated += sim->seconds[i];
  EXPECT_NEAR(simulated, 360 * 0.003f, 0.03f);
  EXPECT_LE(sim->seconds.size() - steps, 60u + 1u);
}

namespace {

// A live solver on a queue of its own (any thread steps it): each step lifts the cloth a centimetre, and
// holds until it is let go, as a step beside the path tracer takes frames. `open` lets every step through.
class SteppingSim final : public physics::cloth::Backend
{
public:
  explicit SteppingSim(std::vector<physics::cloth::Surface> meshes)
      : m_meshes(std::move(meshes))
  {
  }
  void frame(float, float, float, float) override
  {
    // never for good, should a test end with a step held
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while(!open.load() && !go.load() && std::chrono::steady_clock::now() < until)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    go   = false;
    lift = lift.load() + 1.f;
    steps++;
  }
  void  setTarget(size_t, const std::vector<fv::Mat4>&) override {}
  void  setGravity(const std::array<float, 3>&) override {}
  void  settle() override {}
  float lastMove() const override { return 1.f; }
  bool  ownerThreadOnly() const override { return false; }
  std::vector<std::vector<float>> positions() const override
  {
    std::vector<std::vector<float>> out;
    for(const physics::cloth::Surface& m : m_meshes)
    {
      out.push_back(m.rest);
      for(size_t v = 0; v < out.back().size() / 3; v++)
        out.back()[v * 3 + 1] += lift.load();
    }
    return out;
  }
  std::atomic<bool>  go{false}, open{false};
  std::atomic<float> lift{0};
  std::atomic<int>   steps{0};

private:
  std::vector<physics::cloth::Surface> m_meshes;
};

}  // namespace

TEST(Dforce, aLiveStepIsEasedInOverAsLongAsItTookNotAtOnce)
{
  // Beside the path tracer a live step lands every two to four frames, and its drape written at once,
  // the cloth jumped as often (15 to 20 times a second at 52 fps, the Charming Witch outfit walking). Now
  // a step's drape is eased in from what was shown, over as long as the step took, so the next lands as
  // it is in
  VeilScene       v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  std::shared_ptr<SteppingSim> sim;
  d.makeGpuSim = [&](std::vector<physics::cloth::Surface> meshes, const physics::cloth::Options&) {
    sim = std::make_shared<SteppingSim>(std::move(meshes));
    return sim;
  };
  auto now = std::chrono::steady_clock::now();
  d.clock  = [&] { return now; };
  d.setMode(physics::ClothMode::eLiveGpu);
  // the settle that begins live is written at once; the figure turned over, the cloth steps on
  ASSERT_TRUE(pumpUntilWritten(d));
  ASSERT_TRUE(sim);
  d.setPlacement(kUpsideDown);
  struct Open
  {
    std::shared_ptr<SteppingSim>& sim;
    ~Open() { sim->open = true; }
  } open{sim};
  morphs.flush();
  const auto& geo     = *v.scene.meshes[1].geo;
  const float settled = geo.position[1];
  const auto  lifted  = [&] {
    morphs.flush();
    return geo.position[1] - settled;
  };
  const auto frame = [&] {
    now += std::chrono::milliseconds(20);
    d.pump();
  };
  // a step let go and done on the pool: it lands at the next frame
  const auto letGo = [&](int step) {
    sim->go = true;
    for(int i = 0; i < 5000 && sim->steps.load() < step; i++)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    ASSERT_EQ(sim->steps.load(), step);
    // its drape's deltas, after the step on the same thread
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  };

  // the first step begins, and runs through two more frames: 60 ms
  frame();
  frame();
  frame();
  EXPECT_NEAR(lifted(), 0.f, 1e-4f);
  letGo(1);
  frame();
  EXPECT_NEAR(lifted(), 0.f, 1e-4f) << "the step's drape written at once";
  // eased in over the 60 ms it took, a third a frame, and then held
  frame();
  EXPECT_NEAR(lifted(), 1.f / 3.f, 1e-3f);
  frame();
  EXPECT_NEAR(lifted(), 2.f / 3.f, 1e-3f);
  frame();
  EXPECT_NEAR(lifted(), 1.f, 1e-4f);
  frame();
  EXPECT_NEAR(lifted(), 1.f, 1e-4f);

  // the second began as the first landed and took 100 ms, as long as is eased; a fifth of it a frame
  letGo(2);
  frame();
  frame();
  EXPECT_NEAR(lifted(), 1.2f, 1e-3f);
  // the third lands two frames in, after 40 ms: from where the cloth is then, without a jump, and in
  // over the 40 ms it took
  letGo(3);
  frame();
  EXPECT_NEAR(lifted(), 1.4f, 1e-3f) << "the cloth jumped as the third step landed";
  frame();
  EXPECT_NEAR(lifted(), 2.2f, 1e-3f);
  frame();
  EXPECT_NEAR(lifted(), 3.f, 1e-4f);
  frame();
  EXPECT_NEAR(lifted(), 3.f, 1e-4f);
}

namespace {

// A body on one bone and a veil 1 cm over it on another that never moves: the veil's own skin doesn't
// follow the body, as a dress's weights, spread over both thighs and the hip, don't follow a thigh.
struct TwoBoneVeil
{
  fv::SceneGraph scene;
  int            rootNode = -1, bodyBone = -1, veilBone = -1;
  TwoBoneVeil()
  {
    rootNode = scene.add(fv::Node{});
    fv::Node boneNode;
    boneNode.kind = fv::NodeKind::eBone;
    bodyBone      = scene.add(boneNode, rootNode);
    veilBone      = scene.add(boneNode, rootNode);
    const auto skinned = [&](fv::Mesh m, int bone) {
      const size_t n = m.geo->cagePositions.size() / 3;
      m.bones        = {bone};
      m.boneInverses = {fv::Mat4{}};
      for(size_t v = 0; v <= n; v++)
        m.cageSkin.start.push_back(int32_t(v));
      m.cageSkin.bone.assign(n, 0);
      m.cageSkin.weight.assign(n, 1.f);
      return m;
    };
    scene.meshes.push_back(skinned(sceneMesh(grid(8, 0), false), bodyBone));
    scene.meshes.push_back(skinned(sceneMesh(grid(4, 1), true), veilBone));
    scene.materials.push_back({});
    for(int i = 0; i < 2; i++)
    {
      fv::Node n;
      n.kind = fv::NodeKind::eMesh;
      n.mesh = i;
      scene.add(n, rootNode);
    }
  }
};

// A live simulation that keeps the cloth as far over the body as it was made, wherever the body's target
// takes it: each step's drape is right for the pose it met, so what shows between steps is how it rides.
// A step waits to be let go, as SteppingSim's.
class RidingSim final : public physics::cloth::Backend
{
public:
  explicit RidingSim(std::vector<physics::cloth::Surface> meshes)
      : m_meshes(std::move(meshes))
      , m_bones(m_meshes.size())
  {
  }
  void frame(float, float, float, float) override
  {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while(!open.load() && !go.load() && std::chrono::steady_clock::now() < until)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    go = false;
    steps++;
  }
  void setTarget(size_t slot, const std::vector<fv::Mat4>& bones) override
  {
    if(slot < m_bones.size())
      m_bones[slot] = bones;
  }
  void  setGravity(const std::array<float, 3>&) override {}
  void  settle() override {}
  float lastMove() const override { return 1.f; }
  bool  ownerThreadOnly() const override { return false; }
  size_t tie(std::vector<physics::cloth::Tie> ties) override
  {
    tied = std::move(ties);
    return tied.size();
  }
  std::vector<std::vector<float>> positions() const override
  {
    // the body (slot 0) where its target puts it, and the cloth raised by as much (or left where it was)
    std::vector<std::vector<float>> out;
    float                           lift = 0;
    for(size_t k = 0; k < m_meshes.size(); k++)
    {
      const physics::cloth::Surface& m  = m_meshes[k];
      std::vector<float>             at = m.posed;
      if(k == 0 && !m_bones[k].empty())
      {
        physics::cloth::skin(m, m_bones[k], at.data());
        lift = follows ? at[1] - m.posed[1] : 0.f;
      }
      out.push_back(std::move(at));
    }
    for(size_t k = 1; k < out.size(); k++)
      if(m_meshes[k].kind != physics::cloth::Surface::Kind::eCollider)
        for(size_t v = 0; v < out[k].size() / 3; v++)
          out[k][v * 3 + 1] += lift;
    return out;
  }
  std::atomic<bool> go{false}, open{false};
  std::atomic<int>  steps{0};
  // false: the cloth stays where it was made as the body moves (a step that leaves it inside)
  bool                             follows = true;
  // what the settle that began live tied to the body
  std::vector<physics::cloth::Tie> tied;

private:
  std::vector<physics::cloth::Surface> m_meshes;
  std::vector<std::vector<fv::Mat4>>   m_bones;
};

}  // namespace

TEST(Dforce, aLiveDrapeNearTheBodyRidesItUntilTheNextStepLands)
{
  // A live step's drape is drawn for a few frames after the pose it was simulated at, and it was drawn
  // by the garment's own skin: where that doesn't follow the body (a dress over a thigh swinging
  // forward), the body came through it until the next step landed. In 10TEST's walk the Charming Witch
  // Dress, settled and drawn 50 ms on, had 800 of its vertices inside the body, against 36 settled. Now
  // what lies near the body rides it, from the pose its step met to the one shown, and from where it was
  // shown when the step landed through the ease
  TwoBoneVeil     v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  std::shared_ptr<RidingSim> sim;
  d.makeGpuSim = [&](std::vector<physics::cloth::Surface> meshes, const physics::cloth::Options&) {
    sim = std::make_shared<RidingSim>(std::move(meshes));
    return sim;
  };
  auto now = std::chrono::steady_clock::now();
  d.clock  = [&] { return now; };
  d.setMode(physics::ClothMode::eLiveGpu);
  ASSERT_TRUE(pumpUntilWritten(d));
  ASSERT_TRUE(sim);
  struct Open
  {
    std::shared_ptr<RidingSim>& sim;
    ~Open() { sim->open = true; }
  } open{sim};
  // the veil's bone stays where it is, so the veil is drawn where its cage is
  float      body    = 0;
  const auto overBody = [&] {
    morphs.flush();
    return lowestOf(v.scene.meshes[1].geo->position) - body;
  };
  ASSERT_NEAR(overBody(), 1.f, 1e-4f);
  const auto frame = [&](float rise) {
    body += rise;
    v.scene.nodes[size_t(v.bodyBone)].position.y = body;
    now += std::chrono::milliseconds(20);
    d.pump();
  };
  const auto letGo = [&](int step) {
    sim->go = true;
    for(int i = 0; i < 5000 && sim->steps.load() < step; i++)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    ASSERT_EQ(sim->steps.load(), step);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  };

  // the body rises half a centimetre a frame, while the step that set out for the first of those is held
  for(int i = 0; i < 4; i++)
  {
    frame(0.5f);
    EXPECT_NEAR(overBody(), 1.f, 1e-3f) << "the body came through the veil before the next step landed, frame " << i;
  }
  // that step lands: simulated with the body half a centimetre up, carried with it to where it is now, as
  // the next one sets out from here
  letGo(1);
  for(int i = 0; i < 6; i++)
  {
    frame(0.f);
    EXPECT_NEAR(overBody(), 1.f, 1e-3f) << "after the step landed, frame " << i;
  }
  // the next, from the body as it is: the veil where the step put it
  letGo(2);
  for(int i = 0; i < 6; i++)
  {
    frame(0.f);
    EXPECT_NEAR(overBody(), 1.f, 1e-3f) << "after the second step landed, frame " << i;
  }
}

TEST(Dforce, whatIsDrawnIsHeldOutOfTheBodyWhereAStepLeftItInside)
{
  // Live begins with a settle, and the settled drape is tied to the body (physics/cloth/leash.hpp): the
  // simulation is given the ties before its first step, and what is drawn between steps is held to them
  // too. A step that leaves the cloth inside the body (one that set out from inside a thigh: a late step
  // carried the dress there by its own skin) is drawn back out of it by its gap, not ridden in
  TwoBoneVeil     v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  std::shared_ptr<RidingSim> sim;
  d.makeGpuSim = [&](std::vector<physics::cloth::Surface> meshes, const physics::cloth::Options&) {
    sim          = std::make_shared<RidingSim>(std::move(meshes));
    sim->follows = false;
    return sim;
  };
  auto now = std::chrono::steady_clock::now();
  d.clock  = [&] { return now; };
  d.setMode(physics::ClothMode::eLiveGpu);
  ASSERT_TRUE(pumpUntilWritten(d));
  ASSERT_TRUE(sim);
  struct Open
  {
    std::shared_ptr<RidingSim>& sim;
    ~Open() { sim->open = true; }
  } open{sim};
  // every vertex of the veil, each on a face of the body, numbered after the body's as the model has them
  const size_t bodyVerts = v.scene.meshes[0].geo->cagePositions.size() / 3, veilVerts = v.scene.meshes[1].geo->cagePositions.size() / 3;
  ASSERT_EQ(sim->tied.size(), veilVerts);
  for(const physics::cloth::Tie& t : sim->tied)
  {
    EXPECT_GE(t.vertex, int(bodyVerts));
    EXPECT_LT(t.vertex, int(bodyVerts + veilVerts));
    for(int c : t.corner)
      EXPECT_LT(c, int(bodyVerts));
    EXPECT_GT(t.gap, 0.f);
  }
  float      body     = 0;
  const auto overBody = [&] {
    morphs.flush();
    return lowestOf(v.scene.meshes[1].geo->position) - body;
  };
  ASSERT_NEAR(overBody(), 1.f, 1e-4f);
  const auto frame = [&](float rise) {
    body += rise;
    v.scene.nodes[size_t(v.bodyBone)].position.y = body;
    now += std::chrono::milliseconds(20);
    d.pump();
  };
  // the body rises 2 cm, and the step that sets out for it lands with the veil where it was: 1 cm inside
  frame(2.f);
  EXPECT_NEAR(overBody(), 1.f, 1e-3f) << "riding the body before the step lands";
  sim->go = true;
  for(int i = 0; i < 5000 && sim->steps.load() < 1; i++)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  ASSERT_EQ(sim->steps.load(), 1);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const float gap = sim->tied.front().gap;
  for(int i = 0; i < 10; i++)
  {
    frame(0.f);
    EXPECT_GE(overBody(), gap - 1e-3f) << "drawn inside the body as the step eased in, frame " << i;
  }
  EXPECT_NEAR(overBody(), gap, 1e-3f) << "held out by its gap once the step is in";
}

TEST(Dforce, aLiveStepBeginsWhileTheLastOnesDrapesAreMade)
{
  // A light copy's drapes are made from it on the pool in about as long as its step takes on the GPU
  // (10 ms each, the Charming Witch Dress walking in 10TEST), and the next step waited for them, so it
  // stepped every other frame. Now the next begins once the simulation is free, while the last one's
  // drapes are made, two in flight at most, and they land in their order. A rest the pose's correctives
  // move meanwhile (under a clip, every frame) shifts the drapes in flight by as much: the cloth is drawn
  // where it was simulated
  SkinnedVeil     v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  std::shared_ptr<SteppingSim> sim;
  d.makeGpuSim = [&](std::vector<physics::cloth::Surface> meshes, const physics::cloth::Options&) {
    sim = std::make_shared<SteppingSim>(std::move(meshes));
    return sim;
  };
  auto now = std::chrono::steady_clock::now();
  d.clock  = [&] { return now; };
  d.setMode(physics::ClothMode::eLiveGpu);
  ASSERT_TRUE(pumpUntilWritten(d));
  ASSERT_TRUE(sim);
  morphs.flush();
  const auto& geo     = *v.scene.meshes[1].geo;
  const float settled = geo.position[1];
  const auto  lifted  = [&] {
    morphs.flush();
    return geo.position[1] - settled;
  };
  // every step's drapes held until let go
  std::atomic<bool> hold{true};
  std::atomic<int>  making{0};
  d.beforeLiveDrapes = [&] {
    making++;
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while(hold.load() && std::chrono::steady_clock::now() < until)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
  };
  struct Free
  {
    std::atomic<bool>&            hold;
    std::shared_ptr<SteppingSim>& sim;
    ~Free()
    {
      hold      = false;
      sim->open = true;
    }
  } free{hold, sim};
  const auto frame = [&] {
    now += std::chrono::milliseconds(20);
    d.pump();
  };
  const auto waitFor = [](const auto& done) {
    for(int i = 0; i < 5000 && !done(); i++)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return done();
  };
  sim->open = true;
  d.setPlacement(kUpsideDown);
  frame();
  ASSERT_TRUE(waitFor([&] { return making.load() == 1; }));
  EXPECT_EQ(sim->steps.load(), 1);
  // the next frame the simulation is free: the second step begins, the first's drapes still being made
  frame();
  ASSERT_TRUE(waitFor([&] { return making.load() == 2; })) << "the next step waited for the last one's drapes";
  EXPECT_EQ(sim->steps.load(), 2);
  EXPECT_NEAR(lifted(), 0.f, 1e-4f);
  // two in flight: no third
  frame();
  frame();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(sim->steps.load(), 2) << "a third began with two in flight";

  // the veil's rest raised a centimetre by a corrective, reported with the bones, while both are in flight
  {
    mesh::CageDeltas up;
    const auto&      cage = v.scene.meshes[1].geo->cagePositions;
    for(size_t i = 0; i < cage.size() / 3; i++)
    {
      up.verts.push_back(int32_t(i));
      up.deltas.insert(up.deltas.end(), {0.f, 1.f, 0.f});
    }
    morph::ChannelOptions opts;
    opts.hidden = true;
    opts.value  = 1.0;
    morphs.addTarget("corrective", 1, std::make_shared<const mesh::RenderTarget>(mesh::target(*v.scene.meshes[1].geo, up)), opts);
  }
  morphs.flush();
  d.changed({1}, true);
  frame();
  EXPECT_FALSE(d.busy()) << "the veil's corrective built the simulation again";
  // let go, the next step held: both land in their order, the second's eased in, and the veil is where the
  // second step left it (2 cm up), not a centimetre higher for the corrective under it
  sim->open = false;
  hold      = false;
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  for(int i = 0; i < 8; i++)
    frame();
  EXPECT_NEAR(lifted(), 2.f, 1e-3f);
  EXPECT_EQ(sim->steps.load(), 2);
}

TEST(Dforce, aTurnOnAFrameTooShortToStepIsStillTaken)
{
  VeilScene       v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  std::shared_ptr<RestlessSim> sim;
  d.makeGpuSim = [&](std::vector<physics::cloth::Surface> meshes, const physics::cloth::Options&) {
    sim = std::make_shared<RestlessSim>(std::move(meshes));
    return sim;
  };
  auto now = std::chrono::steady_clock::now();
  d.clock  = [&] { return now; };
  d.setMode(physics::ClothMode::eLiveGpu);
  ASSERT_TRUE(pumpUntilWritten(d));
  for(int i = 0; i < 5; i++)
  {
    now += std::chrono::milliseconds(20);
    d.pump();
  }
  const size_t asleep = sim->seconds.size();
  d.setPlacement(kUpsideDown);
  d.pump();
  EXPECT_EQ(sim->seconds.size(), asleep);
  EXPECT_TRUE(sim->gravity.empty());
  now += std::chrono::milliseconds(20);
  d.pump();
  EXPECT_EQ(sim->seconds.size(), asleep + 1);
  EXPECT_EQ(sim->gravity.size(), 1u);
}

TEST(Dforce, anEditToADrapedMeshSettlesAgain)
{
  // the host reports a frame's edits before the drape is written, so a mesh just draped that an edit
  // also moved is a reason to settle again, not an echo to ignore
  fv::SceneGraph scene;
  const int      rootNode = scene.add(fv::Node{});
  const Grid     body = grid(8, 0), veil = grid(4, 3);
  scene.meshes.push_back(sceneMesh(body, false));
  scene.meshes.push_back(sceneMesh(veil, true));
  scene.materials.push_back({});
  for(int i = 0; i < 2; i++)
  {
    fv::Node n;
    n.kind = fv::NodeKind::eMesh;
    n.mesh = i;
    scene.add(n, rootNode);
  }
  morph::MorphSet morphs([&](int m) { return scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(scene, morphs, 0, rootNode);
  d.resimulate();
  bool wrote = false;
  for(int i = 0; i < 6000 && !wrote; i++)
  {
    wrote = d.pump();
    if(!wrote)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_TRUE(wrote);
  EXPECT_FALSE(d.busy());
  d.changed({1}, false);
  EXPECT_TRUE(d.busy());
}

namespace {

// Strands side by side along +x from `root`, a point every `step` cm, at the file's usual settings
// without its pull back to the authored shape.
physics::hair::StrandSet strandsAlongX(fv::Vec3 root, int count, int points, float step, float offset = 0.2f)
{
  physics::hair::StrandSet s;
  s.start = {0};
  for(int c = 0; c < count; c++)
  {
    for(int p = 0; p < points; p++)
    {
      s.verts.push_back(int32_t(s.posed.size() / 3));
      s.posed.insert(s.posed.end(), {float(root.x) + float(p) * step, float(root.y), float(root.z) + float(c)});
    }
    s.start.push_back(int32_t(s.verts.size()));
    s.strength.push_back(1.f);
    s.offset.push_back(offset);
    s.friction.push_back(0.4f);
    s.shapeRoot.push_back(0.f);
    s.shapeTip.push_back(0.f);
    s.collide.push_back(1);
  }
  return s;
}

fv::Vec3 pointOf(const std::vector<float>& a, int v)
{
  return {a[size_t(v) * 3], a[size_t(v) * 3 + 1], a[size_t(v) * 3 + 2]};
}

float lengthOf(const std::vector<float>& a, const physics::hair::StrandSet& s, size_t strand)
{
  float length = 0;
  for(int k = s.start[strand]; k + 1 < s.start[strand + 1]; k++)
  {
    const fv::Vec3 p = pointOf(a, s.verts[k]), q = pointOf(a, s.verts[k + 1]);
    length += float(std::sqrt((p.x - q.x) * (p.x - q.x) + (p.y - q.y) * (p.y - q.y) + (p.z - q.z) * (p.z - q.z)));
  }
  return length;
}

// A hair's file settings, standing out so that it falls by itself.
std::shared_ptr<const dson::DforceData> hairSettingsForVolume()
{
  auto d          = std::make_shared<dson::DforceData>();
  d->strandStart  = {0, 3};
  d->strandVerts  = {0, 1, 2};
  d->strandStrength = {1.f};
  d->strandsOn    = true;
  return d;
}

// A closed sphere about the origin, faces out.
physics::cloth::Surface sphere(float radius, int rings, int segments)
{
  std::vector<float>    pos;
  std::vector<uint32_t> tris;
  const float           pi = 3.14159265f;
  for(int r = 0; r <= rings; r++)
    for(int s = 0; s < segments; s++)
    {
      const float polar = pi * float(r) / float(rings), around = 2 * pi * float(s) / float(segments);
      pos.insert(pos.end(), {radius * std::sin(polar) * std::cos(around), radius * std::cos(polar), radius * std::sin(polar) * std::sin(around)});
    }
  const auto at = [&](int r, int s) { return uint32_t(r * segments + (s % segments)); };
  for(int r = 0; r < rings; r++)
    for(int s = 0; s < segments; s++)
      tris.insert(tris.end(), {at(r, s), at(r, s + 1), at(r + 1, s), at(r, s + 1), at(r + 1, s + 1), at(r + 1, s)});
  return physics::cloth::Surface::collider(pos, pos, tris, physics::cloth::kBodyLayer, 0.2f, 0.4f);
}

}  // namespace

TEST(DforceStrands, aStrandStandingOutFallsToHangFromItsRootAtItsLength)
{
  const auto s   = strandsAlongX({0, 100, 0}, 1, 31, 1);
  const auto out = physics::hair::settle(s, {});
  ASSERT_EQ(out.size(), s.posed.size());
  EXPECT_EQ(pointOf(out, 0).x, 0);
  EXPECT_EQ(pointOf(out, 0).y, 100);
  const fv::Vec3 tip = pointOf(out, 30);
  EXPECT_NEAR(tip.y, 70, 1.5);
  EXPECT_NEAR(tip.x, 0, 2);
  EXPECT_NEAR(lengthOf(out, s, 0), 30, 0.6);
}

TEST(DforceStrands, aStrandRestsOnAColliderByItsOffset)
{
  const Grid floor = grid(80, 0);
  const auto s     = strandsAlongX({-20, 10, 0}, 1, 41, 1, 1.f);
  const auto out   = physics::hair::settle(s, {physics::cloth::Surface::collider(floor.pos, floor.pos, floor.tris, physics::cloth::kBodyLayer, 0.2f, 0.4f)});
  float      lowest = INFINITY;
  for(int v = 0; v < 41; v++)
    lowest = std::min(lowest, float(pointOf(out, v).y));
  EXPECT_GT(lowest, 0.7f);
  EXPECT_LT(lowest, 1.3f);
}

TEST(DforceStrands, aStrandDrapesOverARoundColliderWithoutEnteringIt)
{
  // the signs and slopes of the distance grid over a curve, from above and past its equator
  const float radius = 10, offset = 1;
  const auto  s      = strandsAlongX({0, radius + offset + 0.2f, 0}, 1, 41, 1, offset);
  const auto  out    = physics::hair::settle(s, {sphere(radius, 48, 48)});
  for(int v = 0; v < 41; v++)
  {
    const fv::Vec3 p = pointOf(out, v);
    EXPECT_GT(std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z), radius + offset - 0.4) << v;
  }
  EXPECT_LT(pointOf(out, 40).y, 0);
}

TEST(DforceStrands, volumeStandsTheRootsOffAColliderAtTheStrandsLength)
{
  const float radius = 10, offset = 0.5f;
  auto        s      = strandsAlongX({0, radius + offset + 0.2f, 0}, 1, 41, 1, offset);
  const auto  flat   = physics::hair::settle(s, {sphere(radius, 48, 48)});
  s.volume           = 1;
  const auto full    = physics::hair::settle(s, {sphere(radius, 48, 48)});
  const auto off     = [&](const std::vector<float>& a, int v) {
    const fv::Vec3 p = pointOf(a, v);
    return std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - radius;
  };
  // the hair rides further out over the top of the head, near its roots (kLiftReach)
  EXPECT_GT(off(full, 4), off(flat, 4) + 1.5);
  for(int v = 3; v < 41; v++)
    EXPECT_GT(off(full, v), offset - 0.4) << v;
  // no longer for it, and from the same root
  EXPECT_NEAR(lengthOf(full, s, 0), lengthOf(flat, s, 0), 0.01);
  EXPECT_EQ(pointOf(full, 0).y, pointOf(s.posed, 0).y);
}

TEST(DforceStrands, volumeLiftsTheRootsAndTheRestLiesAtTheFilesOffset)
{
  // lying along a floor: lifted near the root, and from a third of the way on down to its offset, as long
  // hair over a shoulder (lifted all the way, it hung 2-3 cm off it: an invisible shell)
  const Grid floor = grid(80, 0);
  auto       s     = strandsAlongX({-20, 10, 0}, 1, 41, 1, 1.f);
  s.volume         = 1;
  const auto out   = physics::hair::settle(s, {physics::cloth::Surface::collider(floor.pos, floor.pos, floor.tris, physics::cloth::kBodyLayer, 0.2f, 0.4f)});
  const float tip  = float(pointOf(out, 40).y);
  EXPECT_LT(tip, 1.5f);
  EXPECT_GT(tip, 0.7f);
  EXPECT_GT(pointOf(out, 4).y, tip + 1);
  EXPECT_NEAR(pointOf(out, 21).y, tip, 0.4);
}

TEST(DforceStrands, volumeHoldsAStrandTheWayItGrowsNearItsRoot)
{
  // nothing to rest on: only the hold keeps the first of it out against gravity
  auto       s    = strandsAlongX({0, 100, 0}, 1, 41, 1);
  const auto flat = physics::hair::settle(s, {});
  s.volume        = 1;
  const auto full = physics::hair::settle(s, {});
  EXPECT_GT(pointOf(full, 9).x, pointOf(flat, 9).x + 1);
  // and past that it hangs
  const fv::Vec3 a = pointOf(full, 30), b = pointOf(full, 40);
  EXPECT_LT(std::fabs(a.x - b.x), 2);
}

TEST(DforceStrands, theClothSwitchCarriesAHairsVolume)
{
  fv::mesh::BuiltMesh geo;
  const auto          fan = hairSettingsForVolume();
  const auto          set = clothSettings(geo, fan, std::nullopt, 1.f, 0, 0.8f);
  ASSERT_TRUE(set);
  EXPECT_NE(set, fan);
  EXPECT_NEAR(set->strandVolume, 0.8f, 1e-6);
  EXPECT_NEAR(fan->strandVolume, dson::kStrandVolume, 1e-6);
  EXPECT_TRUE(set->simulated());
  // left at its default, the file's own settings stand
  EXPECT_EQ(clothSettings(geo, fan, std::nullopt, 1.f), fan);
}

TEST(DforceStrands, aPointThatStartsInsideAColliderIsBroughtOut)
{
  const float radius = 10;
  auto        s      = strandsAlongX({0, radius + 1, 0}, 1, 11, 1, 0.5f);
  // a span's worth under the surface, within the reach it can be brought back from
  for(int v = 1; v < 11; v++)
    s.posed[size_t(v) * 3 + 1] = float(radius - 1);
  // every point simulated: a point between two follows its span, in or out
  physics::hair::StrandOptions opts;
  opts.spacing   = 0.5f;
  const auto out = physics::hair::settle(s, {sphere(radius, 48, 48)}, opts);
  for(int v = 0; v < 11; v++)
  {
    const fv::Vec3 p = pointOf(out, v);
    EXPECT_GT(std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z), radius) << v;
  }
}

TEST(DforceStrands, wavesShorterThanASpanStayOnAHangingStrand)
{
  auto s = strandsAlongX({0, 100, 0}, 1, 121, 0.25f);
  for(int v = 0; v < 121; v++)
    s.posed[size_t(v) * 3 + 2] = 0.3f * std::sin(float(v) * 0.5f);
  const float before = lengthOf(s.posed, s, 0);
  const auto  out    = physics::hair::settle(s, {});
  EXPECT_NEAR(lengthOf(out, s, 0), before, before * 0.05f);
  float widest = 0;
  for(int v = 0; v < 121; v++)
    widest = std::max(widest, std::fabs(float(pointOf(out, v).z)));
  EXPECT_GT(widest, 0.2f);
  EXPECT_LT(pointOf(out, 120).y, 75);
}

TEST(DforceStrands, strengthRunsFromThePoseToTheFall)
{
  auto       s    = strandsAlongX({0, 100, 0}, 1, 21, 1);
  const auto full = physics::hair::settle(s, {});
  s.strength      = {0.f};
  EXPECT_EQ(physics::hair::settle(s, {}), s.posed);
  s.strength     = {0.5f};
  const auto mid = physics::hair::settle(s, {});
  EXPECT_NEAR(pointOf(mid, 20).y, (pointOf(s.posed, 20).y + pointOf(full, 20).y) / 2, 1e-3);
}

TEST(DforceStrands, aStrandAsStiffAsItCanBeHoldsItsShape)
{
  auto s      = strandsAlongX({0, 100, 0}, 1, 21, 1);
  s.shapeRoot = {4.f};
  s.shapeTip  = {4.f};
  const auto out = physics::hair::settle(s, {});
  EXPECT_NEAR(pointOf(out, 20).x, 20, 0.2);
  EXPECT_NEAR(pointOf(out, 20).y, 100, 0.2);
}

TEST(DforceStrands, theSettleEndsOnceTheStrandsAreStill)
{
  // already hanging: nothing to wait for, whatever the longest it may take
  auto s = strandsAlongX({0, 100, 0}, 8, 21, 1);
  for(size_t v = 0; v < s.posed.size() / 3; v++)
  {
    s.posed[v * 3 + 1] = 100 - s.posed[v * 3];
    s.posed[v * 3]     = 0;
  }
  int                   frames = 0;
  physics::hair::StrandOptions opts;
  opts.cancelled = [&] { frames++; return false; };
  physics::hair::settle(s, {}, opts);
  EXPECT_LT(frames, opts.maxFrames / 2);
}

TEST(DforceStrands, anEditEndsTheSettleWithinAFrame)
{
  const auto            s = strandsAlongX({0, 100, 0}, 1, 21, 1);
  physics::hair::StrandOptions opts;
  opts.cancelled = [] { return true; };
  const auto out = physics::hair::settle(s, {}, opts);
  EXPECT_NEAR(pointOf(out, 20).y, 100, 1e-3);
}

TEST(DforceStrands, aCollideOffSurfacePassesThrough)
{
  const Grid floor = grid(80, 0);
  auto       s     = strandsAlongX({-20, 10, 0}, 1, 41, 1);
  s.collide        = {0};
  const auto out   = physics::hair::settle(s, {physics::cloth::Surface::collider(floor.pos, floor.pos, floor.tris, physics::cloth::kBodyLayer, 0.2f, 0.4f)});
  EXPECT_LT(pointOf(out, 40).y, -20);
}

// Toyen's dForce Long Hair stands straight out; hair styled up or hanging is left as it is.
TEST(DforceStrands, onlyLongStrandsThatDontHangAreUnsettled)
{
  const auto of = [](float length, float dx, float dy) {
    std::vector<float>   pos;
    std::vector<int32_t> start{0}, verts;
    for(int c = 0; c < 4; c++)
    {
      for(int p = 0; p <= 10; p++)
      {
        verts.push_back(int32_t(pos.size() / 3));
        const float t = float(p) / 10 * length;
        pos.insert(pos.end(), {dx * t, 150 + dy * t, float(c)});
      }
      start.push_back(int32_t(verts.size()));
    }
    return dson::strandsUnsettled(pos, start, verts);
  };
  EXPECT_TRUE(of(58, 1, 0));
  EXPECT_FALSE(of(58, 0, -1));
  EXPECT_FALSE(of(8, 1, 0));
  EXPECT_FALSE(of(18, 1, 0));
  EXPECT_FALSE(dson::strandsUnsettled({}, {}, {}));
}

namespace {

// A hair of two strands on a node with a simulation modifier, one on each of two surfaces, standing
// straight out (`dy` 0) or hanging (`dy` -1).
std::shared_ptr<dson::DforceData> hairSettings(float dy)
{
  const auto scene = dson::parseDoc(R"({
    "scene": {"modifiers": [
      {"id": "sim", "url": "#dyn", "parent": "#Hair", "extra": [{"type": "studio/modifier/dynamic_simulation"}]},
      {"id": "long", "url": "#set", "parent": "#Hair-1", "groups": ["Long"], "extra": [{"type": "studio/simulation_settings/dynamic_simulation"}],
       "channel": {"id": "Collision Offset", "current_value": 2.4}},
      {"id": "short", "url": "#set", "parent": "#Hair-1", "groups": ["Short"], "extra": [{"type": "studio/simulation_settings/dynamic_simulation"}],
       "channel": {"id": "Collision Offset", "current_value": 0.2}}
    ]},
    "modifier_library": [
      {"id": "dyn", "extra": [{"type": "studio/modifier/dynamic_simulation", "channels": [
        {"channel": {"id": "Simulation Object Type", "current_value": 1}}]}]},
      {"id": "set", "extra": [{"type": "studio/simulation_settings/dynamic_simulation", "channels": [
        {"channel": {"id": "Friction", "current_value": 0.3}},
        {"channel": {"id": "Local Shape Constraint Stiffness", "current_value": 0.01}},
        {"channel": {"id": "Local Shape Constraint Tip Stiffness", "current_value": 0.05}}]}]}
    ]
  })");
  // two strands of 40 cm over three points, on the two groups
  const std::string y = std::to_string(100 + 20 * dy), tip = std::to_string(100 + 40 * dy);
  const std::string x1 = dy < 0 ? "0" : "20", x2 = dy < 0 ? "0" : "40";
  const auto geo = dson::parseDoc(R"({
    "vertices": {"count": 6, "values": [[0,100,0],[)" + x1 + "," + y + R"(,0],[)" + x2 + "," + tip + R"(,0],[0,100,1],[)" + x1 + "," + y + R"(,1],[)" + x2 + "," + tip + R"(,1]]},
    "polylist": {"count": 0, "values": []},
    "polyline_list": {"count": 2, "values": [[0, 0, 0, 1, 2], [0, 1, 3, 4, 5]]},
    "polygon_material_groups": {"count": 2, "values": ["Long", "Short"]}
  })");
  return dson::buildDforce(*scene, nullptr, "Hair", "Hair-1", *geo, geo->json, {});
}

}  // namespace

TEST(DforceStrands, readsEachStrandsSettingsFromItsSurface)
{
  const auto fan = hairSettings(0);
  ASSERT_TRUE(fan);
  EXPECT_FALSE(fan->hasPolygons());
  ASSERT_TRUE(fan->hasStrands());
  ASSERT_EQ(fan->strandStart, (std::vector<int32_t>{0, 3, 6}));
  EXPECT_EQ(fan->strandVerts, (std::vector<int32_t>{0, 1, 2, 3, 4, 5}));
  ASSERT_EQ(fan->strandOffset.size(), 2u);
  EXPECT_NEAR(fan->strandOffset[0], 2.4f, 1e-6);
  EXPECT_NEAR(fan->strandOffset[1], 0.2f, 1e-6);
  EXPECT_NEAR(fan->strandFriction[0], 0.3f, 1e-6);
  EXPECT_NEAR(fan->strandShapeRoot[1], 0.01f, 1e-6);
  EXPECT_NEAR(fan->strandShapeTip[1], 0.05f, 1e-6);
  // standing out: it falls by itself. Hanging already: its file's style stays.
  EXPECT_TRUE(fan->simulated());
  const auto hanging = hairSettings(-1);
  ASSERT_TRUE(hanging && hanging->hasStrands());
  EXPECT_FALSE(hanging->simulated());
}

TEST(DforceStrands, theClothSwitchLetsStrandsFallOrHoldsThem)
{
  fv::mesh::BuiltMesh geo;
  const auto          hanging = hairSettings(-1);
  EXPECT_EQ(clothSettings(geo, hanging, std::nullopt, 1.f), hanging);
  const auto on = clothSettings(geo, hanging, true, 0.5f);
  ASSERT_TRUE(on);
  EXPECT_TRUE(on->simulated());
  EXPECT_NEAR(on->strandStrength[0], hanging->strandStrength[0] * 0.5f, 1e-6);

  const auto fan = hairSettings(0);
  EXPECT_EQ(clothSettings(geo, fan, true, 1.f), fan);
  const auto off = clothSettings(geo, fan, false, 1.f);
  ASSERT_TRUE(off);
  EXPECT_FALSE(off->simulated());
}

TEST(DforceStrands, aHairInTheSceneComesDownAsItsDrape)
{
  // through the whole job: picked out of the scene, solved on the pool, landed as the mesh's morph
  fv::SceneGraph scene;
  const int      rootNode = scene.add(fv::Node{});
  const Grid     body     = grid(8, 0);
  scene.meshes.push_back(sceneMesh(body, false));

  const auto            s = strandsAlongX({-4, 30, 0}, 2, 11, 2);
  fv::mesh::MeshInput   in;
  in.positions = s.posed;
  fv::mesh::Lines lines;
  lines.start    = s.start;
  lines.verts    = s.verts;
  lines.material = {0, 0};
  in.lines       = std::move(lines);
  fv::Mesh hair;
  hair.geo            = std::make_shared<fv::mesh::BuiltMesh>(fv::mesh::build(in));
  hair.materialGroups = {"Default"};
  hair.materials      = {0};
  auto data           = std::make_shared<dson::DforceData>();
  data->strandStart     = s.start;
  data->strandVerts     = s.verts;
  data->strandStrength  = s.strength;
  data->strandOffset    = s.offset;
  data->strandFriction  = s.friction;
  data->strandShapeRoot = s.shapeRoot;
  data->strandShapeTip  = s.shapeTip;
  data->strandCollide   = s.collide;
  data->strandsOn       = true;
  hair.dforce           = data;
  scene.meshes.push_back(std::move(hair));
  scene.materials.push_back({});
  for(int i = 0; i < 2; i++)
  {
    fv::Node n;
    n.kind = fv::NodeKind::eMesh;
    n.mesh = i;
    scene.add(n, rootNode);
  }
  morph::MorphSet morphs([&](int m) { return scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(scene, morphs, 0, rootNode);
  ASSERT_TRUE(d.active());
  d.resimulate();
  ASSERT_TRUE(pumpUntilWritten(d));
  EXPECT_EQ(d.draped(), 1);
  // 20 cm of strand from a root at 30, so its tip is down about 10
  EXPECT_LT(lowestOf(scene.meshes[1].geo->position), 12.f);

  // its switch off: no settle will come, as nothing else drapes, and it goes back as it was
  auto held       = std::make_shared<dson::DforceData>(*data);
  held->strandsOn = false;
  scene.meshes[1].dforce = held;
  ASSERT_FALSE(d.active());
  d.changed({1}, false);
  EXPECT_EQ(d.draped(), 0);
  EXPECT_GT(lowestOf(scene.meshes[1].geo->position), 29.f);
}

namespace {

// A strand along +x with waves up and down of `amplitude` cm every 12 cm, longer than a span.
physics::hair::StrandSet wavyStrand(float amplitude)
{
  auto s = strandsAlongX({0, 100, 0}, 1, 41, 1);
  for(int v = 0; v < 41; v++)
    s.posed[size_t(v) * 3 + 1] = 100 + amplitude * std::sin(float(v) * 2 * 3.14159265f / 12);
  return s;
}

float meanMove(const std::vector<float>& a, const std::vector<float>& b)
{
  float sum = 0;
  for(size_t v = 0; v < a.size() / 3; v++)
    sum += std::sqrt((a[v * 3] - b[v * 3]) * (a[v * 3] - b[v * 3]) + (a[v * 3 + 1] - b[v * 3 + 1]) * (a[v * 3 + 1] - b[v * 3 + 1]) + (a[v * 3 + 2] - b[v * 3 + 2]) * (a[v * 3 + 2] - b[v * 3 + 2]));
  return sum / float(a.size() / 3);
}

// How much a strand still turns from span to span, radians over its length: its curls.
float curling(const std::vector<float>& a, int from, int to, int stride)
{
  float turned = 0;
  for(int v = from; v + 2 * stride <= to; v += stride)
  {
    const fv::Vec3 p = pointOf(a, v), q = pointOf(a, v + stride), r = pointOf(a, v + 2 * stride);
    const double   ax = q.x - p.x, ay = q.y - p.y, az = q.z - p.z, bx = r.x - q.x, by = r.y - q.y, bz = r.z - q.z;
    const double   c  = (ax * bx + ay * by + az * bz) / std::sqrt((ax * ax + ay * ay + az * az) * (bx * bx + by * by + bz * bz));
    turned += float(std::acos(std::clamp(c, -1.0, 1.0)));
  }
  return turned;
}

}  // namespace

TEST(DforceStrands, styledHairKeepsItsCurlsWhereUnsettledHairHangsStraight)
{
  auto       s      = wavyStrand(1.5f);
  const float before = curling(s.posed, 0, 40, 3);
  ASSERT_GT(before, 3.f);
  const auto fallen = physics::hair::settle(s, {});
  EXPECT_LT(curling(fallen, 0, 40, 3), before * 0.5f);
  s.styled       = true;
  s.volume       = 0.5f;
  const auto kept = physics::hair::settle(s, {});
  EXPECT_GT(curling(kept, 0, 40, 3), before * 0.7f);
}

TEST(DforceStrands, onStyledHairMoreVolumeMeansCloserToTheStyle)
{
  auto s   = wavyStrand(1.5f);
  s.styled = true;
  float last = INFINITY;
  for(const float volume : {0.f, 0.5f, 1.f})
  {
    s.volume         = volume;
    const float move = meanMove(physics::hair::settle(s, {}), s.posed);
    EXPECT_LT(move, last) << volume;
    last = move;
  }
  // at full it has barely drooped for a strand held straight out, but at none it has come down a long way
  EXPECT_LT(last, 3.f);
  s.volume = 0;
  EXPECT_GT(meanMove(physics::hair::settle(s, {}), s.posed), 5.f);
  // and it keeps its length whatever the Volume
  s.volume = 0.5f;
  const auto out = physics::hair::settle(s, {});
  EXPECT_NEAR(lengthOf(out, s, 0), lengthOf(s.posed, s, 0), lengthOf(s.posed, s, 0) * 0.01f);
}

TEST(DforceStrands, aHairStandingOutIsNotStyledAndOneThatHangsIs)
{
  const auto fan = hairSettings(0), hanging = hairSettings(-1);
  ASSERT_TRUE(fan && hanging);
  EXPECT_FALSE(fan->strandStyled);
  EXPECT_TRUE(hanging->strandStyled);
}

TEST(Dforce, theGpuSolverIsKeptBetweenSettlesAndGoesWhenDforceIsTurnedOff)
{
  // a figure's second settle runs on the solver the first ran on (cloth::Backend::restart): for the same
  // garments it keeps its model and buffers, and the drape begins at once. Turned off, it goes
  VeilScene                               v;
  morph::MorphSet                         morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth                          d(v.scene, morphs, 0, v.rootNode);
  std::vector<std::shared_ptr<PooledSim>> made;
  d.makeGpuSim = [&](std::vector<physics::cloth::Surface> meshes, const physics::cloth::Options& opts) {
    made.push_back(std::make_shared<PooledSim>(std::move(meshes), opts, false));
    made.back()->restartable = true;
    made.back()->release     = true;
    return made.back();
  };
  d.resimulate();
  ASSERT_TRUE(pumpUntilWritten(d));
  ASSERT_EQ(made.size(), 1u);
  for(int edit = 0; edit < 2; edit++)
  {
    d.resimulate();
    ASSERT_TRUE(pumpUntilWritten(d));
  }
  EXPECT_EQ(made.size(), 1u) << "no new solver for the same garments";
  EXPECT_EQ(made[0]->restarts.load(), 2);
  EXPECT_FALSE(d.busy());
  // one that can't start again (another shape, as the GPU solver's own check would say) is replaced
  made[0]->restartable = false;
  d.resimulate();
  ASSERT_TRUE(pumpUntilWritten(d));
  ASSERT_EQ(made.size(), 2u);
  EXPECT_EQ(made[0].use_count(), 1) << "the old one let go";
  // turned off: the kept one goes, its device memory with it
  d.setEnabled(false);
  EXPECT_EQ(made[1].use_count(), 1);
}

TEST(Dforce, aLateLiveStepCarriesTheClothThroughWhatItCannotSimulate)
{
  // A step that comes later than a step may simulate (1/30 s): the settle that began live, or a slow
  // frame. The pose has gone on meanwhile; a sweep through all of it in one frame was dearer the later it
  // came, so the next came later still. Now the cloth is carried with the pose through the time it
  // can't simulate and the frame sweeps the last thirtieth of a second
  SkinnedVeil     v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  std::shared_ptr<LateSim> sim;
  d.makeGpuSim = [&](std::vector<physics::cloth::Surface> meshes, const physics::cloth::Options&) {
    sim = std::make_shared<LateSim>(std::move(meshes));
    return sim;
  };
  auto now = std::chrono::steady_clock::now();
  d.clock  = [&] { return now; };
  d.setMode(physics::ClothMode::eLiveGpu);
  ASSERT_TRUE(pumpUntilWritten(d));
  ASSERT_TRUE(sim);
  const auto after = [&](int ms) {
    now += std::chrono::milliseconds(ms);
    v.scene.nodes[size_t(v.bone)].position.x += 0.1;
    d.pump();
  };
  // in time: swept from where it was, nothing carried
  after(20);
  ASSERT_FALSE(sim->starts.empty());
  EXPECT_EQ(sim->starts.back(), 0.f);
  EXPECT_NEAR(sim->seconds.back(), 0.02f, 1e-3f);
  EXPECT_TRUE(sim->carried.empty());
  // a second late: carried 30/31 of the way, the rest swept in a thirtieth of a second
  after(1000);
  ASSERT_EQ(sim->carried.size(), 1u);
  EXPECT_NEAR(sim->carried.back(), 1.f - 1.f / 30.f, 1e-3f);
  EXPECT_NEAR(sim->starts.back(), 1.f - 1.f / 30.f, 1e-3f);
  EXPECT_FLOAT_EQ(sim->seconds.back(), 1.f / 30.f);
  // and in time again after it
  after(17);
  EXPECT_EQ(sim->carried.size(), 1u);
  EXPECT_EQ(sim->starts.back(), 0.f);
}

namespace {

// A belt of 3,200 faces (a 6 cm square in quads of 0.15 cm, at y 1.5) between a body (mesh 0) and a veil
// of 1 cm quads (mesh 2), all skinned to one bone: the belt (mesh 1) is met as a coarse copy. `rigid`: the
// belt has no skin and hangs from the bone, as a prop does
struct BeltScene
{
  fv::SceneGraph scene;
  int            rootNode = -1, bone = -1;
  explicit BeltScene(bool rigid = false)
  {
    rootNode = scene.add(fv::Node{});
    fv::Node boneNode;
    boneNode.kind = fv::NodeKind::eBone;
    bone          = scene.add(boneNode, rootNode);
    Grid belt     = grid(40, 1.5f);
    for(size_t v = 0; v < belt.pos.size() / 3; v++)
    {
      belt.pos[v * 3] *= 0.15f;
      belt.pos[v * 3 + 2] *= 0.15f;
    }
    const auto skinned = [&](fv::Mesh m) {
      const size_t n = m.geo->cagePositions.size() / 3;
      m.bones        = {bone};
      m.boneInverses = {fv::Mat4{}};
      for(size_t v = 0; v <= n; v++)
        m.cageSkin.start.push_back(int32_t(v));
      m.cageSkin.bone.assign(n, 0);
      m.cageSkin.weight.assign(n, 1.f);
      return m;
    };
    scene.meshes.push_back(skinned(sceneMesh(grid(8, 0), false)));
    scene.meshes.push_back(rigid ? sceneMesh(belt, false) : skinned(sceneMesh(belt, false)));
    scene.meshes.push_back(skinned(sceneMesh(grid(4, 3), true)));
    scene.materials.push_back({});
    for(int i = 0; i < 3; i++)
    {
      fv::Node n;
      n.kind = fv::NodeKind::eMesh;
      n.mesh = i;
      scene.add(n, rigid && i == 1 ? bone : rootNode);
    }
  }
};

// A target moving every vertex of a mesh `up` cm, a dial (or, hidden, a corrective the pose drives).
void addLift(morph::MorphSet& morphs, const fv::SceneGraph& scene, const std::string& name, int mesh, float up, bool hidden)
{
  mesh::CageDeltas lift;
  const auto&      cage = scene.meshes[size_t(mesh)].geo->cagePositions;
  for(size_t v = 0; v < cage.size() / 3; v++)
  {
    lift.verts.push_back(int32_t(v));
    lift.deltas.insert(lift.deltas.end(), {0.f, up, 0.f});
  }
  morph::ChannelOptions opts;
  opts.hidden = hidden;
  opts.value  = 0.0;
  morphs.addTarget(name, mesh, std::make_shared<const mesh::RenderTarget>(mesh::target(*scene.meshes[size_t(mesh)].geo, lift)), opts);
}

}  // namespace

TEST(Dforce, aWornItemMuchFinerThanTheClothIsMetAsACoarseCopyThatLiveReshapesInPlace)
{
  // A belt of 3,200 faces (a 6 cm square in quads of 0.15 cm) between a body and a veil of 1 cm quads,
  // all skinned to one bone. The veil meets a coarse copy of the belt; in live mode the belt's
  // corrective (1 cm up) reaches the veil through the copy without a rebuild, as through the belt
  BeltScene       b;
  fv::SceneGraph& scene    = b.scene;
  const int       rootNode = b.rootNode, bone = b.bone;
  morph::MorphSet morphs([&](int m) { return scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(scene, morphs, 0, rootNode);

  // the copy, and the belt as it is for an A/B
  const auto beltFaces = [&] {
    const auto p = d.prepared();
    for(size_t slot = 0; p && slot < p->slotMesh.size(); slot++)
      if(p->slotMesh[slot] == 1)
        return p->bodies[slot].tris.size() / 3;
    return size_t(0);
  };
  const size_t coarse = beltFaces();
  d.coarseColliders   = false;
  EXPECT_EQ(beltFaces(), 3200u);
  d.coarseColliders = true;
  EXPECT_GT(coarse, 0u);
  EXPECT_LT(coarse, 400u);

  auto now = std::chrono::steady_clock::now();
  d.clock  = [&] { return now; };
  d.setMode(physics::ClothMode::eLive);
  int        frame     = 0;
  const auto clipFrame = [&] {
    scene.nodes[size_t(bone)].position.x = 0.02 * std::sin(0.1 * frame++);
    now += std::chrono::microseconds(16667);
    morphs.flush();
    d.changed({0, 1, 2}, true);
    const bool wrote = d.pump();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return wrote;
  };
  bool wrote = false;
  for(int i = 0; i < 6000 && !wrote; i++)
    wrote = clipFrame();
  ASSERT_TRUE(wrote) << "live never began";
  for(int i = 0; i < 200; i++)
    clipFrame();
  const auto lowest = [&] {
    morphs.flush();
    const auto& pos = scene.meshes[2].geo->position;
    float       y   = 1e9f;
    for(size_t v = 0; v < pos.size() / 3; v++)
      y = std::min(y, pos[v * 3 + 1]);
    return y;
  };
  const float before = lowest();
  EXPECT_GT(before, 1.5f) << "the veil lies on the belt";
  EXPECT_LT(before, 2.2f) << "the veil lies on the belt";

  // the belt's corrective, 1 cm up over a hundred frames
  addLift(morphs, scene, "corrective", 1, 1.f, true);
  int busy = 0;
  for(int i = 1; i <= 100; i++)
  {
    morphs.set("corrective", i / 100.0);
    clipFrame();
    busy += d.busy() ? 1 : 0;
  }
  for(int i = 0; i < 300; i++)
  {
    clipFrame();
    busy += d.busy() ? 1 : 0;
  }
  EXPECT_EQ(busy, 0) << "the simulation was built again";
  EXPECT_NEAR(lowest() - before, 1.f, 0.3f) << "the veil rose with the belt's copy";
}

TEST(Dforce, aCollidersCopyIsMadeOnceForEveryPoseAndAgainForADial)
{
  // A settle at each new pose simplified the belt again, on the app thread (about 0.2 s a settle in the
  // app): its copy was kept by its rest shape, which the pose's correctives move. Now by what it's made
  // from short of where its vertices stand, and the dials' generation: the pose's corrective takes the
  // copy there is, of the belt as it is now, and a dial makes a fresh one
  BeltScene       b;
  morph::MorphSet morphs([&](int m) { return b.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(b.scene, morphs, 0, b.rootNode);
  std::mutex      mutex;
  int             made = 0;
  fv::timing::setSink([&](const std::string& line) {
    std::lock_guard lock(mutex);
    if(line.find(" collides as ") != std::string::npos)
      made++;
  });
  const auto belt = [&]() -> std::optional<physics::cloth::Surface> {
    morphs.flush();
    const auto p = d.prepared();
    for(size_t slot = 0; p && slot < p->slotMesh.size(); slot++)
      if(p->slotMesh[slot] == 1)
        return p->bodies[slot];
    return std::nullopt;
  };
  const auto first = belt();
  ASSERT_TRUE(first);
  EXPECT_LT(first->tris.size() / 3, 400u);
  EXPECT_EQ(made, 1);

  // the pose's corrective lifts it 1 cm: the same copy, lifted
  addLift(morphs, b.scene, "corrective", 1, 1.f, true);
  morphs.set("corrective", 1.0);
  const auto posed = belt();
  ASSERT_TRUE(posed);
  EXPECT_EQ(made, 1) << "simplified again for a new pose";
  EXPECT_EQ(posed->tris, first->tris);
  ASSERT_EQ(posed->rest.size(), first->rest.size());
  for(size_t v = 0; v < posed->rest.size() / 3; v++)
    EXPECT_NEAR(posed->rest[v * 3 + 1], first->rest[v * 3 + 1] + 1.f, 1e-4f) << v;

  // a dial lifts it another half: a fresh copy
  addLift(morphs, b.scene, "Lift", 1, 0.5f, false);
  morphs.set("Lift", 1.0);
  const auto dialled = belt();
  ASSERT_TRUE(dialled);
  EXPECT_EQ(made, 2);
  EXPECT_NEAR(dialled->rest[1], first->rest[1] + 1.5f, 1e-4f);
  fv::timing::setSink({});
}

TEST(Dforce, aPropsCopyIsKeptAsTheBoneItHangsFromTurns)
{
  // A collider with no skin, hung from a bone, stands elsewhere in the cloth's space at every pose: its
  // copy was kept by that rest shape too, so it was made again at each (the Charming Witch's hat on the
  // head, 21-24 ms a settle in the headless renderer). It is kept by its mesh, as a skinned one is
  BeltScene       b(true);
  morph::MorphSet morphs([&](int m) { return b.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(b.scene, morphs, 0, b.rootNode);
  std::mutex      mutex;
  int             made = 0;
  fv::timing::setSink([&](const std::string& line) {
    std::lock_guard lock(mutex);
    if(line.find(" collides as ") != std::string::npos)
      made++;
  });
  // the belt's slot: the collider with no skin to read
  const auto belt = [&]() -> std::optional<physics::cloth::Surface> {
    const auto p = d.prepared();
    for(size_t slot = 0; p && slot < p->slotMesh.size(); slot++)
      if(p->slotMesh[slot] < 0 && p->bodies[slot].kind == physics::cloth::Surface::Kind::eCollider)
        return p->bodies[slot];
    return std::nullopt;
  };
  const auto first = belt();
  ASSERT_TRUE(first);
  EXPECT_LT(first->tris.size() / 3, 400u);
  EXPECT_EQ(made, 1);
  // the bone it hangs from lifts it 2 cm: the same copy, where the belt is now
  b.scene.nodes[size_t(b.bone)].position.y += 2;
  const auto lifted = belt();
  ASSERT_TRUE(lifted);
  EXPECT_EQ(made, 1) << "simplified again where the bone took it";
  EXPECT_EQ(lifted->tris, first->tris);
  ASSERT_EQ(lifted->rest.size(), first->rest.size());
  for(size_t v = 0; v < lifted->rest.size() / 3; v++)
    EXPECT_NEAR(lifted->rest[v * 3 + 1], first->rest[v * 3 + 1] + 2.f, 1e-4f) << v;
  fv::timing::setSink({});
}

namespace {

// A body as a closed tube along y, 32 cm long and 6 cm round, its sides in quads, which a capsule floor
// fits inside (as test_cloth's tube does).
Grid tubeGrid()
{
  Grid         g;
  const int    rings = 16, segments = 24;
  const double pi    = 3.14159265358979323846;
  for(int i = 0; i <= rings; i++)
    for(int j = 0; j < segments; j++)
    {
      const double phi = 2 * pi * j / segments;
      g.pos.insert(g.pos.end(), {float(6 * std::cos(phi)), 32.f * float(i) / float(rings), float(6 * std::sin(phi))});
    }
  const int32_t bottom = int32_t(g.pos.size() / 3);
  g.pos.insert(g.pos.end(), {0.f, 0.f, 0.f});
  const int32_t top = int32_t(g.pos.size() / 3);
  g.pos.insert(g.pos.end(), {0.f, 32.f, 0.f});
  const auto at = [&](int i, int j) { return int32_t(i * segments + (j % segments)); };
  const auto face = [&](std::initializer_list<int32_t> verts) {
    g.polyVerts.insert(g.polyVerts.end(), verts);
    g.polyStart.push_back(int32_t(g.polyVerts.size()));
  };
  for(int i = 0; i < rings; i++)
    for(int j = 0; j < segments; j++)
      face({at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)});
  for(int j = 0; j < segments; j++)
  {
    face({bottom, at(0, j), at(0, j + 1)});
    face({top, at(rings, j + 1), at(rings, j)});
  }
  return g;
}

// A simulation that does nothing, run where asked: on the thread that made it (a GPU with one queue) or
// on the pool.
class QueueSim final : public physics::cloth::Backend
{
public:
  QueueSim(std::vector<physics::cloth::Surface> meshes, bool here)
      : m_meshes(std::move(meshes))
      , m_here(here)
  {
  }
  void  frame(float, float, float, float) override {}
  void  setTarget(size_t, const std::vector<fv::Mat4>&) override { targetSet(); }
  void  setGravity(const std::array<float, 3>&) override {}
  void  settle() override {}
  float lastMove() const override { return 0.f; }
  bool  ownerThreadOnly() const override { return m_here; }
  std::vector<std::vector<float>> positions() const override
  {
    std::vector<std::vector<float>> out;
    for(const physics::cloth::Surface& m : m_meshes)
      out.push_back(m.rest);
    return out;
  }

private:
  std::vector<physics::cloth::Surface> m_meshes;
  bool                                 m_here;
};

}  // namespace

TEST(Dforce, liveOnAGpuWithOneQueueMeetsTheBodyAsItself)
{
  // Live's proxy (an A/B, FV_DFORCE_PROXY_LIVE) takes the body's faces out of the simulation and holds what
  // is drawn out of them, on the pool's path. A GPU solver driven on this thread (one queue) writes each
  // step as it is, so nothing held the cloth out of the body there. Now Live meets the body as itself on
  // it: made again once it finds out, and from the start after
  for(const bool here : {false, true})
  {
    fv::SceneGraph scene;
    const int      rootNode = scene.add(fv::Node{});
    fv::Node       boneNode;
    boneNode.kind  = fv::NodeKind::eBone;
    const int bone = scene.add(boneNode, rootNode);
    const auto skinned = [&](fv::Mesh m) {
      const size_t n = m.geo->cagePositions.size() / 3;
      m.bones        = {bone};
      m.boneInverses = {fv::Mat4{}};
      for(size_t v = 0; v <= n; v++)
        m.cageSkin.start.push_back(int32_t(v));
      m.cageSkin.bone.assign(n, 0);
      m.cageSkin.weight.assign(n, 1.f);
      return m;
    };
    scene.meshes.push_back(skinned(sceneMesh(tubeGrid(), false)));
    scene.meshes.push_back(skinned(sceneMesh(grid(4, 34), true)));
    scene.materials.push_back({});
    for(int i = 0; i < 2; i++)
    {
      fv::Node n;
      n.kind = fv::NodeKind::eMesh;
      n.mesh = i;
      scene.add(n, rootNode);
    }
    morph::MorphSet   morphs([&](int m) { return scene.meshes[size_t(m)].geo.get(); });
    physics::Cloth    d(scene, morphs, 0, rootNode);
    std::vector<bool> faces;  // per simulation made: whether the body's faces are in it
    d.liveProxy  = true;
    d.makeGpuSim = [&](std::vector<physics::cloth::Surface> meshes, const physics::cloth::Options&) {
      faces.push_back(std::any_of(meshes[0].collide.begin(), meshes[0].collide.end(), [](uint8_t c) { return c != 0; }));
      return std::make_shared<QueueSim>(std::move(meshes), here);
    };
    d.setMode(physics::ClothMode::eLiveGpu);
    ASSERT_TRUE(pumpUntilWritten(d)) << here;
    if(!here)
    {
      // the pool's: the proxy, which takes the body's faces out
      EXPECT_EQ(faces, std::vector<bool>{false});
      continue;
    }
    EXPECT_EQ(faces, (std::vector<bool>{false, true})) << "made again with the body's faces";
    // built again: with them from the start
    d.resimulate();
    ASSERT_TRUE(pumpUntilWritten(d));
    EXPECT_EQ(faces, (std::vector<bool>{false, true, true}));
  }
}

TEST(Dforce, theLightClothSwitchDrapesAgainTheOtherWayAndOnlyWhenItChanges)
{
  // The Wardrobe tab's Light cloth (dforce.light): what is draped was made the other way, so it is made
  // again, as a mode switch makes it; the same again changes nothing; with dForce off it waits for it
  VeilScene       v;
  morph::MorphSet morphs([&](int m) { return v.scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(v.scene, morphs, 0, v.rootNode);
  d.resimulate();
  ASSERT_TRUE(pumpUntilWritten(d));
  EXPECT_FALSE(d.light());
  int was = d.version();
  d.setLight(true);
  EXPECT_TRUE(d.light());
  EXPECT_TRUE(d.busy()) << "draped again";
  EXPECT_GT(d.version(), was);
  ASSERT_TRUE(pumpUntilWritten(d));
  EXPECT_FALSE(d.busy());
  was = d.version();
  d.setLight(true);
  EXPECT_FALSE(d.busy());
  EXPECT_EQ(d.version(), was);
  d.setEnabled(false);
  d.setLight(false);
  EXPECT_FALSE(d.light());
  EXPECT_FALSE(d.busy()) << "nothing drapes while dForce is off";
}

TEST(Dforce, aLightClothSettlesAndGoesLiveWithItsOwnVerticesRidingOnIt)
{
  // A veil 6 cm square in quads of 0.1 cm (7,200 faces) over a body, both skinned to one bone, simulated
  // as a light copy with faces a centimetre wide: it settles onto the body with every one of its own
  // vertices, and in live mode the body's corrective (1 cm up) lifts it without a rebuild
  fv::SceneGraph scene;
  const int      rootNode = scene.add(fv::Node{});
  fv::Node       boneNode;
  boneNode.kind  = fv::NodeKind::eBone;
  const int bone = scene.add(boneNode, rootNode);
  Grid      veil = grid(60, 3);
  for(size_t v = 0; v < veil.pos.size() / 3; v++)
  {
    veil.pos[v * 3] *= 0.1f;
    veil.pos[v * 3 + 2] *= 0.1f;
  }
  const auto skinned = [&](fv::Mesh m) {
    const size_t n = m.geo->cagePositions.size() / 3;
    m.bones        = {bone};
    m.boneInverses = {fv::Mat4{}};
    for(size_t v = 0; v <= n; v++)
      m.cageSkin.start.push_back(int32_t(v));
    m.cageSkin.bone.assign(n, 0);
    m.cageSkin.weight.assign(n, 1.f);
    return m;
  };
  scene.meshes.push_back(skinned(sceneMesh(grid(8, 0), false)));
  scene.meshes.push_back(skinned(sceneMesh(veil, true)));
  scene.materials.push_back({});
  for(int i = 0; i < 2; i++)
  {
    fv::Node n;
    n.kind = fv::NodeKind::eMesh;
    n.mesh = i;
    scene.add(n, rootNode);
  }
  morph::MorphSet morphs([&](int m) { return scene.meshes[size_t(m)].geo.get(); });
  physics::Cloth  d(scene, morphs, 0, rootNode);
  d.lightCloth     = true;
  d.lightClothEdge = 1.f;
  {
    // the veil's place in the job is its copy, and all of its own vertices ride on it
    const auto p = d.prepared();
    ASSERT_TRUE(p);
    ASSERT_EQ(p->drapes.size(), 1u);
    ASSERT_EQ(p->light.size(), 1u);
    ASSERT_TRUE(p->light[0]);
    EXPECT_LT(p->bodies[size_t(p->drapes[0].second)].vertexCount(), size_t(61 * 61 / 10));
    EXPECT_EQ(p->light[0]->riding.face.size(), size_t(61 * 61));
  }
  const auto lowestHighest = [&] {
    morphs.flush();
    const auto& pos = scene.meshes[1].geo->position;
    float       lo = 1e9f, hi = -1e9f;
    for(size_t v = 0; v < pos.size() / 3; v++)
    {
      lo = std::min(lo, pos[v * 3 + 1]);
      hi = std::max(hi, pos[v * 3 + 1]);
    }
    return std::pair{lo, hi};
  };
  // settled: from 3 cm down to just above the body, all of it
  d.resimulate();
  bool wrote = false;
  for(int i = 0; i < 6000 && !wrote; i++)
  {
    wrote = d.pump();
    if(!wrote)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_TRUE(wrote);
  {
    const auto [lo, hi] = lowestHighest();
    EXPECT_GT(lo, 0.f);
    EXPECT_LT(hi, 1.f);
  }

  // live, under a clip's frames
  auto now = std::chrono::steady_clock::now();
  d.clock  = [&] { return now; };
  d.setMode(physics::ClothMode::eLive);
  int        frame     = 0;
  const auto clipFrame = [&] {
    scene.nodes[size_t(bone)].position.x = 0.02 * std::sin(0.1 * frame++);
    now += std::chrono::microseconds(16667);
    morphs.flush();
    d.changed({0, 1}, true);
    const bool w = d.pump();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return w;
  };
  wrote = false;
  for(int i = 0; i < 6000 && !wrote; i++)
    wrote = clipFrame();
  ASSERT_TRUE(wrote) << "live never began";
  for(int i = 0; i < 200; i++)
    clipFrame();
  const float before = lowestHighest().first;
  EXPECT_GT(before, 0.f);
  EXPECT_LT(before, 1.f);
  {
    mesh::CageDeltas up;
    const auto&      cage = scene.meshes[0].geo->cagePositions;
    for(size_t v = 0; v < cage.size() / 3; v++)
    {
      up.verts.push_back(int32_t(v));
      up.deltas.insert(up.deltas.end(), {0.f, 1.f, 0.f});
    }
    morph::ChannelOptions opts;
    opts.hidden = true;
    opts.value  = 0.0;
    morphs.addTarget("corrective", 0, std::make_shared<const mesh::RenderTarget>(mesh::target(*scene.meshes[0].geo, up)), opts);
  }
  int busy = 0;
  for(int i = 1; i <= 100; i++)
  {
    morphs.set("corrective", i / 100.0);
    clipFrame();
    busy += d.busy() ? 1 : 0;
  }
  for(int i = 0; i < 300; i++)
  {
    clipFrame();
    busy += d.busy() ? 1 : 0;
  }
  EXPECT_EQ(busy, 0) << "the simulation was built again";
  const auto [lo, hi] = lowestHighest();
  EXPECT_NEAR(lo - before, 1.f, 0.3f) << "the veil rose with the body";
  EXPECT_LT(hi - lo, 1.f) << "all of it, not only its copy's vertices";
}

// A cage skinned on the pool (wardrobe plan 0m: the collider skins the body and every garment it pushes as
// a pass begins, on the thread that owns the figure) is the one thread's, bit for bit; a vertex nothing
// weighs stays where it is, and the span form skins the vertices it names
TEST(Dforce, aCageSkinnedOnThePoolIsTheOneThreadsBitForBit)
{
  const size_t       n = 20000;
  std::vector<float> rest(n * 3);
  physics::CageSkin  skin;
  skin.index.assign(n * 4, 0);
  skin.weight.assign(n * 4, 0.f);
  for(size_t v = 0; v < n; v++)
  {
    rest[v * 3]     = float(std::sin(double(v)));
    rest[v * 3 + 1] = float(v) * 0.001f;
    rest[v * 3 + 2] = float(std::cos(double(v)));
    if(v % 1000 == 0)
      continue;
    const float w       = float(v % 7) / 6.f;
    skin.index[v * 4 + 1] = 1;
    skin.weight[v * 4]     = w;
    skin.weight[v * 4 + 1] = 1 - w;
  }
  physics::SkinPose pose;
  pose.bones = {compose({1, 2, 3}, quatFromEuler(0.3, 0, 0, "XYZ"), {1, 1, 1}), compose({-1, 0, 0}, quatFromEuler(0, 0.7, 0.2, "XYZ"), {1, 1, 1})};
  const auto         pooled = physics::skinLocal(rest, skin, pose);
  std::vector<float> alone;
  {
    const jobs::Serial serial;
    alone = physics::skinLocal(rest, skin, pose);
  }
  EXPECT_TRUE(pooled == alone);
  for(int c = 0; c < 3; c++)
    EXPECT_EQ(pooled[size_t(1000 * 3 + c)], rest[size_t(1000 * 3 + c)]);
  EXPECT_NE(pooled[3], rest[3]);
  const std::vector<uint32_t> some{0, 999, 1000, 19999, 25000};
  const auto                  part = physics::skinLocal(std::span<const float>(rest), skin, pose, some);
  ASSERT_EQ(part.size(), some.size() * 3);
  for(size_t k = 0; k + 1 < some.size(); k++)
    for(size_t c = 0; c < 3; c++)
      EXPECT_EQ(part[k * 3 + c], pooled[size_t(some[k]) * 3 + c]) << some[k];
  // one the cage hasn't: nothing
  EXPECT_EQ(part[12], 0.f);
}
