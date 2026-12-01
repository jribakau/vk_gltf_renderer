#include <figure/physics/hair/dynamic.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>

#include <figure/jobs/pool.hpp>
#include <figure/physics/collide/distance_field.hpp>
#include <figure/physics/particles/particles.hpp>

namespace fv::physics::hair {

namespace {

// Speed loss is given per this many seconds' share (DynamicOptions::damping)
constexpr float kDampingRate = 60.f;

P3 at(std::span<const float> a, size_t i)
{
  return {a[i * 3], a[i * 3 + 1], a[i * 3 + 2]};
}

P3 moved(const Mat4& m, P3 p)
{
  const Vec3 v = m.transformPoint({p.x, p.y, p.z});
  return {float(v.x), float(v.y), float(v.z)};
}

}  // namespace

float shapePull(bool first, float shape, float stiffness)
{
  return first ? std::min(1.f, kRootShape * shape) : std::min(1.f, shape * std::clamp(stiffness, 0.f, 1.f));
}

float dynamicPull(float t, float stiffness, float h)
{
  const float c = kComplianceRoot * std::pow(kComplianceTip / kComplianceRoot, std::clamp(t, 0.f, 1.f));
  const float k = std::max(stiffness, 0.f) * h * h;
  return k / (k + c);
}

Dynamic::Dynamic(const StrandSet& s, float spacing, const Dynamic* from, size_t mostStrands)
{
  const size_t strands = s.start.empty() ? 0 : s.start.size() - 1;
  m_strandStart        = s.start;
  m_strandVerts        = s.verts;
  m_chainStart.reserve(strands + 1);
  m_chainStart.push_back(0);
  m_strength.resize(strands);
  m_offset.resize(strands);
  m_lift.resize(strands);
  m_friction.resize(strands);
  m_shapeRoot.resize(strands);
  m_shapeTip.resize(strands);
  m_collide.resize(strands);
  m_lead.assign(strands, -1);
  m_leads.assign(strands, {-1, -1, -1});
  m_leadWeight.assign(strands, {0.f, 0.f, 0.f});
  // each strand point's place along its strand, 0 at the root and 1 at the tip, on the shape given
  m_along.assign(s.verts.size(), 0.f);
  const auto point  = [&](size_t i, int k) { return pointAt(s.posed, s.verts[size_t(s.start[i] + k)]); };
  const auto usable = [&](size_t i) { return s.start[i + 1] - s.start[i] >= 2 && s.strength[i] > 0; };
  jobs::parallelFor(strands, 256, [&](size_t begin, size_t end) {
    for(size_t i = begin; i < end; i++)
    {
      const int n   = s.start[i + 1] - s.start[i];
      float     run = 0;
      for(int k = 1; k < n; k++)
      {
        run += len(point(i, k) - point(i, k - 1));
        m_along[size_t(s.start[i] + k)] = run;
      }
      for(int k = 1; k < n && run > 0; k++)
        m_along[size_t(s.start[i] + k)] /= run;
    }
  });
  // The strands simulated: all of them, or `mostStrands` spread through the file's order (which runs
  // over the scalp, so every so many of it covers the scalp)
  std::vector<uint8_t> simulates(strands, 0);
  size_t               usableCount = 0;
  for(size_t i = 0; i < strands; i++)
    usableCount += usable(i) ? 1 : 0;
  if(usableCount <= std::max<size_t>(1, mostStrands))
    for(size_t i = 0; i < strands; i++)
      simulates[i] = usable(i) ? 1 : 0;
  else
  {
    const double every = double(usableCount) / double(mostStrands);
    size_t       seen = 0, next = 0, taken = 0;
    for(size_t i = 0; i < strands && taken < mostStrands; i++)
      if(usable(i) && seen++ >= next)
      {
        simulates[i] = 1;
        taken++;
        next = size_t(std::ceil(double(taken) * every));
      }
  }
  // The simulated points of each strand simulated, as the settle picks them (chainOf): its root, then a
  // point once `spacing` has been run along it, and its tip.
  for(size_t i = 0; i < strands; i++)
  {
    const int begin = s.start[i], n = s.start[i + 1] - begin;
    if(simulates[i])
    {
      m_lead[i]       = int32_t(i);
      m_leads[i]      = {int32_t(i), -1, -1};
      m_leadWeight[i] = {1.f, 0.f, 0.f};
      m_at.push_back(0);
      m_vertex.push_back(s.verts[size_t(begin)]);
      float run = 0;
      for(int k = 1; k < n; k++)
      {
        run += len(point(i, k) - point(i, k - 1));
        if(run >= spacing || k == n - 1)
        {
          m_at.push_back(k);
          m_vertex.push_back(s.verts[size_t(begin + k)]);
          run = 0;
        }
      }
    }
    m_chainStart.push_back(uint32_t(m_vertex.size()));
    m_strength[i]  = std::min(1.f, s.strength[i]);
    m_offset[i]    = s.offset[i];
    m_lift[i]      = collisionLift(s, i);
    m_friction[i]  = std::clamp(s.friction[i], 0.f, 1.f);
    m_shapeRoot[i] = s.shapeRoot[i] * kShapeScale;
    m_shapeTip[i]  = s.shapeTip[i] * kShapeScale;
    m_collide[i]   = s.collide[i];
  }
  // Every other strand that moves follows the simulated strand whose root is nearest its own: a grid of
  // the simulated roots, about one a cell, searched ring by ring outward from the strand's own cell
  std::vector<size_t> leads;
  for(size_t i = 0; i < strands; i++)
    if(simulates[i])
      leads.push_back(i);
  m_simulatedStrands = leads.size();
  if(!leads.empty() && leads.size() < usableCount)
  {
    P3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
    for(const size_t i : leads)
    {
      const P3 r = point(i, 0);
      lo         = {std::min(lo.x, r.x), std::min(lo.y, r.y), std::min(lo.z, r.z)};
      hi         = {std::max(hi.x, r.x), std::max(hi.y, r.y), std::max(hi.z, r.z)};
    }
    const P3    size   = hi - lo;
    const float volume = std::max(size.x, 1e-2f) * std::max(size.y, 1e-2f) * std::max(size.z, 1e-2f);
    const float cell   = std::max(1e-2f, std::cbrt(volume / float(leads.size())));
    const int   nx = int(size.x / cell) + 1, ny = int(size.y / cell) + 1, nz = int(size.z / cell) + 1;
    const auto  cellOf = [&](P3 p, int& x, int& y, int& z) {
      x = std::clamp(int((p.x - lo.x) / cell), 0, nx - 1);
      y = std::clamp(int((p.y - lo.y) / cell), 0, ny - 1);
      z = std::clamp(int((p.z - lo.z) / cell), 0, nz - 1);
    };
    const auto at3 = [&](int x, int y, int z) { return (size_t(z) * size_t(ny) + size_t(y)) * size_t(nx) + size_t(x); };
    std::vector<std::vector<uint32_t>> grid(size_t(nx) * size_t(ny) * size_t(nz));
    for(const size_t i : leads)
    {
      int x, y, z;
      cellOf(point(i, 0), x, y, z);
      grid[at3(x, y, z)].push_back(uint32_t(i));
    }
    const int rings = std::max({nx, ny, nz});
    jobs::parallelFor(strands, 256, [&](size_t begin, size_t end) {
      for(size_t i = begin; i < end; i++)
      {
        if(simulates[i] || !usable(i))
          continue;
        const P3 r = point(i, 0);
        int      cx, cy, cz;
        cellOf(r, cx, cy, cz);
        // the kLeads nearest, nearest first
        std::array<float, kLeads>   best;
        std::array<int32_t, kLeads> found;
        best.fill(1e30f);
        found.fill(-1);
        // until as many are found and the next ring can't hold a nearer one
        for(int ring = 0; ring <= rings; ring++)
        {
          if(best.back() < 1e30f && float(ring - 1) * cell > std::sqrt(best.back()))
            break;
          for(int z = std::max(0, cz - ring); z <= std::min(nz - 1, cz + ring); z++)
            for(int y = std::max(0, cy - ring); y <= std::min(ny - 1, cy + ring); y++)
              for(int x = std::max(0, cx - ring); x <= std::min(nx - 1, cx + ring); x++)
              {
                if(std::max({std::abs(x - cx), std::abs(y - cy), std::abs(z - cz)}) != ring)
                  continue;
                for(const uint32_t l : grid[at3(x, y, z)])
                {
                  const P3 d  = point(l, 0) - r;
                  float    dd = dot(d, d);
                  int32_t  id = int32_t(l);
                  for(size_t k = 0; k < kLeads; k++)
                    if(dd < best[k])
                    {
                      std::swap(dd, best[k]);
                      std::swap(id, found[k]);
                    }
                }
              }
        }
        // each a share by how near it is (inverse square, past a few millimetres), so a strand between
        // simulated ones moves as they do between them, and neighbours following different ones don't part
        m_lead[i]  = found[0];
        float sum  = 0;
        auto& w    = m_leadWeight[i];
        for(size_t k = 0; k < kLeads; k++)
        {
          m_leads[i][k] = found[k];
          w[k]          = found[k] >= 0 ? 1.f / (best[k] + kLeadNear * kLeadNear) : 0.f;
          sum += w[k];
        }
        for(float& x : w)
          x = sum > 0 ? x / sum : 0.f;
      }
    });
  }
  m_target.resize(m_vertex.size());
  for(size_t p = 0; p < m_vertex.size(); p++)
    m_target[p] = pointAt(s.posed, m_vertex[p]);
  m_targetWas = m_target;
  // each span's length is its chord on the targets, as the waves between hold the rest of its length
  m_length.assign(m_vertex.size(), 0.f);
  for(size_t i = 0; i < strands; i++)
    for(uint32_t p = m_chainStart[i] + 1; p < m_chainStart[i + 1]; p++)
      m_length[p] = len(m_target[p] - m_target[p - 1]);
  if(from && sameStrands(*from))
  {
    m_x    = from->m_x;
    m_prev = from->m_prev;
    // eased from where the last targets were, as a step would have
    m_targetWas = from->m_target;
  }
  else
  {
    m_x    = m_target;
    m_prev = m_target;
  }
}


bool Dynamic::sameStrands(const Dynamic& other) const
{
  return m_chainStart == other.m_chainStart && m_vertex == other.m_vertex && m_leads == other.m_leads;
}

void Dynamic::setTargets(std::span<const float> targets)
{
  if(targets.size() != m_target.size() * 3)
    return;
  m_targetWas = m_target;
  for(size_t p = 0; p < m_target.size(); p++)
    m_target[p] = at(targets, p);
}

void Dynamic::restOnTargets()
{
  m_x         = m_target;
  m_prev      = m_target;
  m_targetWas = m_target;
}

void Dynamic::carry(const Mat4& m)
{
  jobs::parallelFor(m_x.size(), 4096, [&](size_t begin, size_t end) {
    for(size_t p = begin; p < end; p++)
    {
      m_x[p]         = moved(m, m_x[p]);
      m_prev[p]      = moved(m, m_prev[p]);
      m_targetWas[p] = moved(m, m_targetWas[p]);
    }
  });
}

float Dynamic::step(float seconds, const DistanceField* field, const std::array<float, 3>& gravity, const DynamicOptions& options)
{
  const size_t strands = this->strands();
  if(!strands || seconds <= 0)
  {
    m_targetWas = m_target;
    return 0;
  }
  const int   n    = std::clamp(int(std::ceil(seconds / std::max(1e-4f, options.substep))), 1, std::max(1, options.mostSubsteps));
  const float h    = std::min(seconds, options.substep * float(std::max(1, options.mostSubsteps))) / float(n);
  const float keep = std::pow(1.f - std::clamp(options.damping, 0.f, 1.f), h * kDampingRate);
  const P3    fall{gravity[0] * h * h, gravity[1] * h * h, gravity[2] * h * h};
  const P3    up = unit(P3{-gravity[0], -gravity[1], -gravity[2]}, P3{0, 1, 0});
  const float most = kMostSpeed * h;

  std::atomic<float>  furthest{0.f};
  std::atomic<size_t> moving{0};
  jobs::parallelFor(strands, 64, [&](size_t begin, size_t end) {
    thread_local std::vector<P3> pred, was, correction, shaped, aims;
    float                        local = 0;
    size_t                       movingHere = 0;
    for(size_t strand = begin; strand < end; strand++)
    {
      const uint32_t first = m_chainStart[strand], count = m_chainStart[strand + 1] - first;
      if(count < 2)
        continue;
      P3* x    = &m_x[first];
      P3* prev = &m_prev[first];
      const P3* target = &m_target[first];
      const P3* from   = &m_targetWas[first];
      const float* length = &m_length[first];
      // a root that jumped: the strand put on its targets, still
      if(len(target[0] - from[0]) > kJump || len(target[0] - x[0]) > kJump)
      {
        for(uint32_t j = 0; j < count; j++)
          x[j] = prev[j] = target[j];
        continue;
      }
      was.assign(x, x + count);
      pred.resize(count);
      correction.resize(count);
      shaped.resize(count);
      aims.resize(count);
      const float lift     = m_lift[strand];
      const bool  collide  = m_collide[strand] != 0 && field;
      const float friction = m_friction[strand];
      for(int k = 0; k < n; k++)
      {
        const float ease = float(k + 1) / float(n);
        // the targets eased across the frame, each over a shoulder or the like let down onto it (clingAim)
        for(uint32_t j = 0; j < count; j++)
        {
          aims[j] = from[j] + (target[j] - from[j]) * ease;
          float clingDist = 0;
          P3    clingOut;
          if(j > 0 && collide && options.cling > 0 && field->sample(aims[j], clingDist, clingOut))
          {
            const float along = float(j - 1) / float(std::max<uint32_t>(1, count - 2));
            aims[j]           = aims[j] - clingOut * clingAim(clingDist - collisionGap(m_offset[strand], lift, along), dot(clingOut, up), options.cling);
          }
        }
        const auto aim = [&](uint32_t j) { return aims[j]; };
        // the root on its target; the rest go on as they were going, damped, clamped, down, and toward
        // their targets by the spring
        pred[0]    = aim(0);
        shaped[0]  = {};
        for(uint32_t j = 1; j < count; j++)
        {
          P3 v = (x[j] - prev[j]) * keep;
          if(const float l = len(v); l > most)
            v = v * (most / l);
          P3 to   = x[j] + v + fall;
          to      = to + (aim(j) - to) * dynamicPull(float(j) / float(count - 1), options.stiffness, h);
          pred[j] = to;
        }
        // root to tip: each span leaning toward its direction on the targets, back to its length from the
        // point above, and off the colliders
        for(uint32_t j = 1; j < count; j++)
        {
          const P3 before = pred[j];
          // toward the span's own direction on the targets: the shape at the pose, not as the span above
          // has turned, which the settle leans to. With the spring that turn pumped a curl swinging for good
          const P3    authored = unit(aim(j) - aim(j - 1));
          const float along    = float(j - 1) / float(std::max<uint32_t>(1, count - 2));
          const float pull     = shapePull(j == 1, mix(m_shapeRoot[strand], m_shapeTip[strand], along), options.stiffness);
          const P3    now      = unit(pred[j] - pred[j - 1], authored);
          const P3    dir      = unit(now * (1 - pull) + authored * pull, now);
          // the lean alone, without the length: what keeping the shape moves, which adds no speed
          shaped[j] = (pred[j - 1] + dir * length[j]) - (pred[j - 1] + now * length[j]);
          particles::projectLeader(pred[j - 1], pred[j], dir, length[j]);
          // the length's correction alone, without the lean (in the parent's speed it fed back on itself
          // and set a stiff strand shaking) or a contact's
          correction[j] = pred[j] - before - shaped[j];
          // drawn toward what it hangs near, at its length from the point above, into its speed: kept out
          // of it, gravity's swing back to plumb built up against it every step and won. The contact takes
          // the speed into the surface out as it lands, so it rests there rather than bouncing
          float clingDist = 0;
          P3    clingOut;
          if(collide && options.cling > 0 && field->sample(pred[j], clingDist, clingOut))
            if(const float move = clingMove(clingDist - collisionGap(m_offset[strand], lift, along), dot(clingOut, up), options.cling); move > 0)
              pred[j] = pred[j - 1] + unit(pred[j] - clingOut * move - pred[j - 1], dir) * length[j];
          P3 normal;
          if(collide && field->pushOut(pred[j], collisionGap(m_offset[strand], lift, along), normal))
          {
            // loses motion along what it rests on, and stays its length from the point above
            const P3 move    = pred[j] - x[j];
            const P3 tangent = move - normal * dot(move, normal);
            pred[j]          = pred[j] - tangent * friction;
            particles::projectLeader(pred[j - 1], pred[j], unit(pred[j] - pred[j - 1], dir), length[j]);
            // and doesn't bounce: the speed the push gave it away from the surface is taken out, as the
            // spring that pulls it back in would otherwise have it bounce on the skin for good
            if(const float away = dot(pred[j] - x[j] - shaped[j], normal); away > 0)
              shaped[j] = shaped[j] + normal * away;
          }
        }
        // the speed next time: a point's own move, without most of what holding the next point to its
        // length asked of it (Mueller's correction) and without its lean
        prev[0] = pred[0];
        x[0]    = pred[0];
        for(uint32_t j = 1; j < count; j++)
        {
          prev[j] = (j + 1 < count ? x[j] + correction[j + 1] * kFollowDamping : x[j]) + shaped[j];
          x[j]    = pred[j];
        }
      }
      float went = 0;
      for(uint32_t j = 0; j < count; j++)
        went = std::max(went, len(x[j] - was[j]));
      local = std::max(local, went);
      movingHere += went >= kStillMove ? 1 : 0;
    }
    moving += movingHere;
    float seen = furthest.load();
    while(local > seen && !furthest.compare_exchange_weak(seen, local))
    {
    }
  });
  m_targetWas = m_target;
  m_moving     = moving.load();
  return furthest.load();
}

GpuTables Dynamic::gpuTables(size_t cageVertices) const
{
  GpuTables    out;
  const size_t strands = this->strands();
  out.strands.resize(strands);
  out.points.resize(m_vertex.size());
  out.cageStrand.assign(cageVertices, GpuTables::kNone);
  out.cageAt.assign(cageVertices, 0u);
  out.cageAlong.assign(cageVertices, 0.f);
  out.cageLead.assign(cageVertices, {GpuTables::kNone, GpuTables::kNone, GpuTables::kNone, GpuTables::kNone});
  out.cageShare.assign(cageVertices, {0.f, 0.f, 0.f, 0.f});
  for(size_t i = 0; i < strands; i++)
  {
    GpuTables::Strand& g = out.strands[i];
    g.first              = m_chainStart[i];
    g.count              = m_chainStart[i + 1] - m_chainStart[i];
    g.collide            = m_collide[i];
    for(size_t k = 0; k < kLeads; k++)
    {
      g.leads[k]   = m_leads[i][k];
      g.weights[k] = m_leadWeight[i][k];
    }
    g.strength  = m_strength[i];
    g.offset    = m_offset[i];
    g.lift      = m_lift[i];
    g.friction  = m_friction[i];
    g.shapeRoot = m_shapeRoot[i];
    g.shapeTip  = m_shapeTip[i];
    for(int k = m_strandStart[i]; k < m_strandStart[i + 1]; k++)
      if(const int32_t v = m_strandVerts[size_t(k)]; v >= 0 && size_t(v) < cageVertices)
      {
        out.cageStrand[size_t(v)] = uint32_t(i);
        out.cageAt[size_t(v)]     = uint32_t(k - m_strandStart[i]);
        out.cageAlong[size_t(v)]  = m_along[size_t(k)];
        // its span among its own simulated points, as follow() walks them
        const uint32_t c0 = m_chainStart[i], c1 = m_chainStart[i + 1];
        if(c1 - c0 >= 2)
        {
          uint32_t c = c0;
          while(c + 2 < c1 && m_at[c + 1] < k - m_strandStart[i])
            c++;
          out.cageLead[size_t(v)][3] = c;
          continue;
        }
        // and on each lead's, by its place along the strand
        const float t = m_along[size_t(k)];
        for(size_t l = 0; l < kLeads; l++)
        {
          const int32_t lead = m_leads[i][l];
          if(lead < 0 || m_leadWeight[i][l] <= 0)
            continue;
          const uint32_t a0 = m_chainStart[size_t(lead)], a1 = m_chainStart[size_t(lead) + 1];
          if(a1 < a0 + 2)
            continue;
          const int  leadFirst = m_strandStart[size_t(lead)];
          const auto alongAt   = [&](uint32_t c) { return m_along[size_t(leadFirst + m_at[c])]; };
          uint32_t   c         = a0;
          while(c + 2 < a1 && alongAt(c + 1) < t)
            c++;
          const float ta = alongAt(c), tb = alongAt(c + 1);
          out.cageLead[size_t(v)][l]  = c;
          out.cageShare[size_t(v)][l] = tb > ta ? std::clamp((t - ta) / (tb - ta), 0.f, 1.f) : 0.f;
        }
      }
  }
  for(size_t p = 0; p < m_vertex.size(); p++)
  {
    out.points[p].vertex = uint32_t(m_vertex[p]);
    out.points[p].at     = uint32_t(m_at[p]);
    out.points[p].length = m_length[p];
  }
  // each simulated point's place along its strand, and its strand
  for(size_t i = 0; i < strands; i++)
    for(uint32_t p = m_chainStart[i]; p < m_chainStart[i + 1]; p++)
    {
      out.points[p].along  = m_along[size_t(m_strandStart[i] + m_at[p])];
      out.points[p].strand = uint32_t(i);
    }
  return out;
}

std::vector<float> Dynamic::points() const
{
  std::vector<float> out(m_x.size() * 3);
  for(size_t p = 0; p < m_x.size(); p++)
  {
    out[p * 3]     = m_x[p].x;
    out[p * 3 + 1] = m_x[p].y;
    out[p * 3 + 2] = m_x[p].z;
  }
  return out;
}

void Dynamic::follow(std::span<const float> movedPoints, std::span<const float> target, std::span<float> out, std::span<const float> minus) const
{
  const size_t strands = this->strands();
  if(movedPoints.size() != m_vertex.size() * 3 || out.size() != target.size() || (!minus.empty() && minus.size() != target.size()))
    return;
  const auto put = [&](int v, P3 p) {
    const size_t k = size_t(v) * 3;
    if(!minus.empty())
      p = p - P3{minus[k], minus[k + 1], minus[k + 2]};
    out[k]     = p.x;
    out[k + 1] = p.y;
    out[k + 2] = p.z;
  };
  jobs::parallelFor(strands, 64, [&](size_t begin, size_t end) {
    for(size_t i = begin; i < end; i++)
    {
      const int     first = m_strandStart[i], last = m_strandStart[i + 1];
      const int32_t lead     = m_lead[i];
      const auto    targetOf = [&](int k) { return at(target, size_t(m_strandVerts[size_t(k)])); };
      if(lead < 0)
      {
        // nothing moves it: on its targets
        for(int k = first; k < last; k++)
          put(m_strandVerts[size_t(k)], targetOf(k));
        continue;
      }
      const float    strength = m_strength[i];
      const uint32_t c0 = m_chainStart[size_t(lead)], c1 = m_chainStart[size_t(lead) + 1];
      if(size_t(lead) != i)
      {
        // one that follows: each of its points moved as far off its target as its leads' points as far
        // along them are, blended by how near each lead's root is, between each lead's simulated points
        struct Walk
        {
          int      first = 0;
          uint32_t c = 0, end = 0;
          float    weight = 0;
        };
        std::array<Walk, kLeads> walks{};
        for(size_t k = 0; k < kLeads; k++)
          if(const int32_t l = m_leads[i][k]; l >= 0 && m_leadWeight[i][k] > 0)
            walks[k] = {m_strandStart[size_t(l)], m_chainStart[size_t(l)], m_chainStart[size_t(l) + 1], m_leadWeight[i][k]};
        for(int k = first; k < last; k++)
        {
          const float t = m_along[size_t(k)];
          P3          d{};
          for(Walk& w : walks)
          {
            if(w.weight <= 0 || w.end < w.c + 2)
              continue;
            const auto moveAt  = [&](uint32_t c) { return at(movedPoints, c) - targetOf(w.first + m_at[c]); };
            const auto alongAt = [&](uint32_t c) { return m_along[size_t(w.first + m_at[c])]; };
            while(w.c + 2 < w.end && alongAt(w.c + 1) < t)
              w.c++;
            const float ta = alongAt(w.c), tb = alongAt(w.c + 1);
            const float u  = tb > ta ? std::clamp((t - ta) / (tb - ta), 0.f, 1.f) : 0.f;
            d              = d + (moveAt(w.c) + (moveAt(w.c + 1) - moveAt(w.c)) * u) * w.weight;
          }
          put(m_strandVerts[size_t(k)], targetOf(k) + d * strength);
        }
        continue;
      }
      for(uint32_t span = c0; span + 1 < c1; span++)
      {
        const int   a = first + m_at[span], b = first + m_at[span + 1];
        const P3    ta = targetOf(a), tb = targetOf(b);
        const P3    shape = tb - ta;
        const P3    ma = at(movedPoints, span), mb = at(movedPoints, span + 1);
        const P3    from = unit(shape), to = unit(mb - ma, from);
        const float l    = std::max(1e-5f, len(shape));
        // a span's last point is the next one's first: written by both, the same
        for(int k = a; k <= b; k++)
        {
          const P3    was    = targetOf(k);
          const float t      = dot(was - ta, from) / l;
          const P3    onSpan = ta + shape * t;
          const P3    now    = ma + (mb - ma) * t + turned(was - onSpan, from, to);
          put(m_strandVerts[size_t(k)], was + (now - was) * strength);
        }
      }
    }
  });
}

}  // namespace fv::physics::hair
