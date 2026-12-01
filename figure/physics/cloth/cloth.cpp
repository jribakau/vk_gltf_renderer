#include <figure/physics/cloth/cloth.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>

#include <figure/physics/skin.hpp>
#include <figure/physics/cloth/backend.hpp>
#include <figure/io/timing.hpp>
#include <figure/jobs/pool.hpp>
#include <figure/physics/cloth/capsules.hpp>
#include <figure/physics/cloth/coarse.hpp>
#include <figure/physics/cloth/proxy.hpp>
#include <figure/physics/collide/distance_field.hpp>

namespace fv::physics {

namespace {

using namespace std::chrono_literals;

constexpr auto  kDebounce = 400ms;
constexpr float kAir      = 0.15f;
// Velocity decay per second a live step adds once the pose has stood still for a while, so the cloth
// comes to rest; until then it falls and swings freely. Seconds: free for this long, then this long
// to reach it, within the hold.
constexpr float kLiveRestDamping = 6.f;
constexpr float kLiveFree = 1.f, kLiveCalming = 1.f, kLiveHold = 3.f;
// How much of a frame a settle on the GPU may take, seconds: the app stays usable while it runs.
constexpr double kSettleSlice = 0.05;
// A live step is as long as the time since the last one, within these, seconds: a slow frame doesn't
// make slow motion, and frames faster than the shortest wait for each other. Longer than the longest,
// the GPU's simulation is carried with the pose through the rest (cloth::Backend::carry), the CPU's slows.
// A step's collision passes grow with its length, and so does each one's grid: past about 45 ms a step
// on the GPU beside the path tracer took longer than it simulated, so the next was longer still (a walk
// held at the 1/20 s this was, half its steps late); below it they shorten, to a frame or two.
constexpr float kLiveMinStep = 1.f / 60.f, kLiveMaxStep = 1.f / 30.f;
// A landed step's drape is eased in over as long as the step took, but no longer than this: a step
// that came late (a rebuild, a slow frame) would leave the cloth that far behind
constexpr float kLiveEaseMost = 0.1f;
// Live: a step's drapes are bound to the body afresh every this many steps (about four times a second
// walking), and between, each vertex is found again on the face it had (physics/cloth/ride.hpp)
constexpr int kLiveRebind = 8;
// How far gravity must turn to matter, cm/s^2 on any axis: about a twentieth of a degree.
constexpr float kGravityChange = 1.f;
// A collider much finer than the cloth meets it as a coarse copy (physics/cloth/coarse.hpp), with
// faces about as wide as the cloth's and at most this share of their width off its surface, but of no
// more than this width (cm): the cloth lies that much further off, and a light copy's faces are wide
constexpr float kCoarseError = 0.25f, kCoarseErrorWidth = 1.f;
// Dynamic hair: a frame steps as long as the time since the last, within these, seconds (a slow frame
// doesn't make a jump, and a paused app comes back in one frame's step)
constexpr float kHairMinStep = 1.f / 240.f, kHairMaxStep = 1.f / 20.f;
// It rests once no more than this share of its simulated strands has moved (hair::kStillMove) a step for
// this long, seconds, with nothing moving it: it is drawn as it stands and the still begins. A share, not
// none: a strand caught against a collider can tremble by a millimetre or two for good (on Lena Festival's
// long curls, 25 to 70 of the 4096 simulated do, and up to 200 now and then, by how the hair came to lie),
// while a swing moves most. Once that still, only a step moving more than the second share stirs it again
constexpr float kHairAwakeShare = 0.03f, kHairStirShare = 0.1f, kHairRestSeconds = 2.f;
// Dynamic hair on the GPU: the colliders' grid is baked again at most this long after the last one landed
// while the bones keep moving (a bake is 70 to 90 ms of the whole pool: back to back they held the CPU at
// about 60% for as long as a figure moved), and once more as soon as they stop. Between bakes the grid
// rides the bone that carries the hair (Cloth::GpuHair::fieldFrom), so the head is met where it is now
// and only what moves against the head (the shoulders as it turns) is met up to this late.
constexpr float kHairBakeGap = 0.5f;
// Matrices this close, in every element, are the same place
constexpr double kSamePlace = 1e-6;

// A job's collider `s` as hair meets it: with `shape` (Cloth::drapedShapes, empty: none) its drape drawn
// on it, skinned at `bones` when given (else at the job's pose)
cloth::Surface shownAt(cloth::Surface s, const std::vector<float>& shape, const std::vector<Mat4>* bones)
{
  bool skin = bones && !bones->empty() && s.skinned();
  if(!shape.empty() && s.skinned() && shape.size() == s.restLocal.size())
  {
    s.restLocal = shape;
    skin        = s.skinned();
  }
  else if(!shape.empty() && !s.skinned() && shape.size() == s.posed.size())
    s.posed = shape;
  if(skin)
    cloth::skin(s, bones && !bones->empty() ? *bones : s.bones, s.posed.data());
  return s;
}

bool samePlace(const Mat4& a, const Mat4& b)
{
  for(size_t c = 0; c < 16; c++)
    if(std::fabs(a.e[c] - b.e[c]) > kSamePlace)
      return false;
  return true;
}

// Whether the node of every mesh is shown: not taken off, not hidden, nor anything above it.
std::vector<bool> shownNodes(const SceneGraph& scene)
{
  std::vector<bool> shown(scene.nodes.size(), true);
  // parents are added before children
  for(size_t i = 0; i < scene.nodes.size(); i++)
  {
    const Node& n = scene.nodes[i];
    shown[i]      = n.visible && !n.removed && (n.parent < 0 || shown[size_t(n.parent)]);
  }
  return shown;
}

bool sameGravity(const std::array<float, 3>& a, const std::array<float, 3>& b)
{
  for(int k = 0; k < 3; k++)
    if(std::fabs(a[size_t(k)] - b[size_t(k)]) > kGravityChange)
      return false;
  return true;
}

// What a coarse copy is made from, short of where its vertices stand: its mesh, its vertices and faces and
// which collide, its strength and what is in the simulation, the dials' generation, and `edge` (FNV-1a over
// their bytes). The pose's correctives move a rest shape a little at every new pose, and a copy kept is
// taken of the shape as it is now (sameCopy, sameCloth); a dial makes a fresh one. A slot with no mesh
// to know it by is known by its rest shape as well
uint64_t shapeKey(const cloth::Surface& s, int mesh, int dials, float edge)
{
  uint64_t   h   = 1469598103934665603ull;
  const auto mix = [&](const void* data, size_t bytes) {
    const auto* b = static_cast<const unsigned char*>(data);
    for(size_t i = 0; i < bytes; i++)
    {
      h ^= b[i];
      h *= 1099511628211ull;
    }
  };
  const uint64_t vertices = s.vertexCount();
  mix(&mesh, sizeof mesh);
  mix(&vertices, sizeof vertices);
  if(mesh < 0)
    mix(s.rest.data(), s.rest.size() * sizeof(float));
  mix(s.tris.data(), s.tris.size() * sizeof(uint32_t));
  mix(s.collide.data(), s.collide.size());
  mix(s.strength.data(), s.strength.size() * sizeof(float));
  mix(s.visible.data(), s.visible.size());
  mix(&dials, sizeof dials);
  mix(&edge, sizeof edge);
  return h;
}

// A collider's copy is made for the cloth's mean edge, which the pose's correctives move a little too: one
// made for an edge this near it serves
constexpr float kCopyEdgeShare = 0.05f;

bool samePose(const std::vector<Mat4>& a, const std::vector<Mat4>& b)
{
  if(a.size() != b.size())
    return false;
  for(size_t k = 0; k < a.size(); k++)
    for(size_t c = 0; c < 16; c++)
      if(std::fabs(a[k].e[c] - b[k].e[c]) > 1e-6)
        return false;
  return true;
}

}  // namespace

std::string clothChannel(int mesh)
{
  return "dforce:" + std::to_string(mesh);
}

// What a settle needs and where each result goes, taken on the application thread.
struct Cloth::Job
{
  std::vector<cloth::Surface> bodies;
  // the mesh each body is, for reading its bones again; -1 when it has no skin
  std::vector<int> slotMesh;
  // the mesh each body was made from, skinned or not: what its coarse copy is kept by (shapeKey)
  std::vector<int> slotSource;
  // every mesh it was made from, skinned or not, its strand hairs too: what changes the simulation
  std::set<int> from;
  // a coarse copy's vertices of its mesh's cage, per slot (physics/cloth/coarse.hpp); empty: all of them
  std::vector<std::vector<uint32_t>> slotKeep;
  // the body's slot, what a light copy's cloth is kept out of; SIZE_MAX: none
  size_t bodySlot = SIZE_MAX;
  // Live's: the body met as its capsule floor (physics/cloth/proxy.hpp), so nothing is tied to its faces and
  // what is drawn is held out of them
  bool proxy = false;
  struct Drape
  {
    int                mesh = -1;
    size_t             slot = 0;  // into bodies and the settle's result
    std::vector<float> rest;
    CageSkin           skin;
    // the pose the positions are read back through: the job's, or the live step's
    SkinPose pose;
    Mat4     back;  // job space -> mesh-local
    // its light copy, simulated in its place in `bodies` (null: the cloth itself)
    std::shared_ptr<const physics::cloth::CoarseCloth> light;
  };
  std::vector<Drape> drapes;
  // strand hair that falls, which collides with `bodies` and is no part of their settle
  struct Hair
  {
    int                mesh = -1;
    // whether the settle lets it fall (its Gravity on); one only dynamic hair moves doesn't settle
    bool               settles = true;
    hair::StrandSet          strands;
    std::vector<float> rest;
    CageSkin           skin;
    SkinPose           pose;
    Mat4               back;  // job space -> mesh-local
  };
  std::vector<Hair> hairs;
};

// Dynamic hair's simulation (physics/hair/dynamic.hpp) and what its steps read: each hair's strands and
// shapes, the colliders and their distance field. The owner's thread builds it and launches each step; a
// step runs on the pool, touching only `hairs` (and each one's simulation) until its future is ready.
struct Cloth::LiveHair
{
  struct Hair
  {
    int                            mesh = -1;
    std::shared_ptr<hair::Dynamic> sim;
    // mesh-local: its rest cage (its morphs, not its drape), and what it is drawn toward at rest, that
    // and its target's drape (its settle's; none: the style), skinned each step for the targets
    std::vector<float> rest, target;
    CageSkin           skin;
    // the cage vertices simulated, and every strand's: what its drape moves
    std::vector<uint32_t> simulated, drawn;
    // the pose its last step was launched at, and the mesh's place in the job's space then
    SkinPose pose;
    Mat4     to;
    // every strand point's delta as the step leaves it (scratch, of the cage's size; empty when every cage
    // vertex is a strand's, whose deltas are made in place)
    std::vector<float> followed;
    // on the GPU: its tables, and the grid in its mesh's space
    std::shared_ptr<const hair::GpuTables> gpuTables;
    std::shared_ptr<const hair::GpuField>  gpuField;
  };
  std::vector<Hair> hairs;
  // what it was made from (its hairs, the colliders): a shape of one changed builds it again
  std::set<int> from;
  // the colliders, the bones of their slots it was made at, and the field's box and offset
  std::shared_ptr<const Job> job;
  P3                         lo, hi;
  float                      offset = 0;
  // the field the steps meet, the one being made on the pool, and the bones each was made at
  std::shared_ptr<const DistanceField>                   field;
  std::future<std::shared_ptr<const DistanceField>>      baking;
  std::vector<std::vector<Mat4>>                         fieldBones, bakingBones;
  // and the drapes drawn on the garments when each was asked (drapeKey): one draped, let go or stepped
  // since bakes again, the garments met where they are drawn (drapedShapes)
  std::vector<std::pair<const void*, double>>            fieldDrapes, bakingDrapes;
  // on the GPU: the colliders' bones last frame (still from one frame to the next: bake now), when the last
  // bake landed (kHairBakeGap), the bone of the first hair's skin the grid rides (-2: not looked for yet,
  // -1: none, the mesh's own place carries it) and its skin matrix when each grid was asked
  std::vector<std::vector<Mat4>>        lastBones;
  std::chrono::steady_clock::time_point bakedAt;
  int                                   followBone = -2;
  Mat4                                  fieldFollow, bakingFollow;
  // the step in flight: each hair's drape (cage deltas as a morph target) and how far its points went
  struct Stepped
  {
    std::vector<std::shared_ptr<const mesh::RenderTarget>> drapes;
    // the strands simulated and how many of them moved
    size_t simulated = 0, moving = 0;
    float  seconds   = 0;
  };
  std::future<Stepped> stepping;
  // the job's space in the world as of the last step, its gravity, and when it was launched
  Mat4                                  placed;
  std::array<float, 3>                  gravity{0, 0, 0};
  std::chrono::steady_clock::time_point last;
  // moving, and since when it has been still (kHairRestSeconds, on the clock, not the steps' seconds: a
  // slow frame's step is cut short)
  bool                                  awake = true;
  std::chrono::steady_clock::time_point stillSince;
  // its strands have come still enough to be counted toward rest (kHairAwakeShare, kHairStirShare)
  bool settling = false;
};

Cloth::Cloth(SceneGraph& scene, morph::MorphSet& morphs, int bodyMesh, int root)
    : m_scene(scene)
    , m_morphs(morphs)
    , m_bodyMesh(bodyMesh)
    , m_root(root)
{
  m_settleGravity = currentGravity();
}

Cloth::~Cloth()
{
  // the pool keeps the snapshot it was given; only wait so a late result cannot outlive the owner. Out
  // of date first, so it ends within a frame: a GPU settle on the pool mustn't run on past its device
  if(m_jobStale)
    m_jobStale->store(true);
  if(m_job.valid())
    m_job.wait();
  for(LiveRun& run : m_liveRuns)
    if(run.drapes.valid())
      run.drapes.wait();
  if(m_hairStale)
    m_hairStale->store(true);
  if(m_hairJob.valid())
    m_hairJob.wait();
  if(m_liveHair && m_liveHair->stepping.valid())
    m_liveHair->stepping.wait();
  if(m_liveHair && m_liveHair->baking.valid())
    m_liveHair->baking.wait();
}

bool Cloth::settlingOnGpu() const
{
  return m_settling || (m_jobOnGpu && m_job.valid());
}

std::vector<int> Cloth::dynamics() const
{
  std::vector<int> out;
  const auto       shown = shownNodes(m_scene);
  for(size_t n = 0; n < m_scene.nodes.size(); n++)
  {
    const Node& node = m_scene.nodes[n];
    if(node.kind != NodeKind::eMesh || node.mesh < 0 || !shown[n])
      continue;
    const Mesh& m = m_scene.meshes[size_t(node.mesh)];
    // once, though DAZ Studio instances may draw it from more nodes
    if(m.dforce && m.dforce->simulated() && node.mesh != m_bodyMesh && std::find(out.begin(), out.end(), node.mesh) == out.end())
      out.push_back(node.mesh);
  }
  return out;
}

bool Cloth::active() const
{
  return !dynamics().empty();
}

bool Cloth::busy() const
{
  return m_scheduled || m_job.valid() || m_hairJob.valid() || m_hairWaiting || m_settling || m_liveSettling;
}

// What has stopped simulating (its switch off, frozen, hidden) goes back to the shape it conforms to:
// no settle will come for it, and with nothing else draping none comes at all.
void Cloth::dropStale()
{
  const std::vector<int>                      live = dynamics();
  std::vector<std::pair<std::string, double>> names;
  for(auto it = m_draped.begin(); it != m_draped.end();)
  {
    // dynamic hair's are its own, the cloth's switch or not
    if(std::find(live.begin(), live.end(), *it) != live.end() || hairOwns(*it))
    {
      ++it;
      continue;
    }
    if(m_morphs.has(clothChannel(*it)))
      names.emplace_back(clothChannel(*it), 0.0);
    it = m_draped.erase(it);
    m_version++;
  }
  if(!names.empty())
    m_morphs.setMany(names);
}

void Cloth::poke()
{
  dropStale();
  if(!m_enabled || !active())
    return;
  if(m_mode == ClothMode::eSettle && playing && playing())
  {
    m_skippedPlaying = true;
    return;
  }
  m_gen++;
  if(m_jobStale)
    m_jobStale->store(true);
  if(m_hairStale)
    m_hairStale->store(true);
  m_scheduled = true;
  m_due       = std::chrono::steady_clock::now() + kDebounce;
  m_version++;
}

void Cloth::changed(const std::vector<int>& meshes, bool nodesMoved)
{
  // dynamic hair takes a pose every frame; a hair's or a collider's own shape changed (a dial, a fit) is
  // made again once it stops, its state carried
  if(m_liveHair && !nodesMoved)
    for(int mesh : meshes)
      if(m_liveHair->from.count(mesh))
      {
        m_hairBuildDue = true;
        m_hairDue      = hairNow() + kDebounce;
        break;
      }
  if(m_mode != ClothMode::eSettle)
  {
    // Bones are read again next frame. A mesh changed with them is the pose's correctives (under a clip,
    // every frame), and a collider's change is its pose too (a dent, a dial on the body): the next step
    // skins from the new rest shape in place. A cloth's own shape changed with nothing moving is a dial:
    // the simulation is built again once it stops. The pose never puts off a build that is due (it
    // reads the shapes as they are then), so one starts while a clip plays. A mesh it wasn't made from
    // (lashes, a card hair's dial) changes nothing in it; a strand hair it lets fall settles again
    bool rebuild = false;
    for(int mesh : meshes)
    {
      const bool running = m_live && m_liveJob;
      const bool slot    = running && mesh >= 0
                        && std::find(m_liveJob->slotMesh.begin(), m_liveJob->slotMesh.end(), mesh) != m_liveJob->slotMesh.end();
      const bool drape = slot && std::any_of(m_liveJob->drapes.begin(), m_liveJob->drapes.end(), [&](const Job::Drape& d) { return d.mesh == mesh; });
      if(slot && (nodesMoved || !drape))
        m_liveReshaped.insert(mesh);
      else if(!nodesMoved && (!running || m_liveJob->from.count(mesh)))
        rebuild = true;
    }
    if(rebuild)
      poke();
    return;
  }
  if(nodesMoved || !meshes.empty())
    poke();
}

void Cloth::setPlacement(const Mat4& placed)
{
  m_placed = placed;
  if(m_skippedPlaying && !(playing && playing()))
  {
    // what changed while a clip played: the drape catches up now it has stopped
    m_skippedPlaying = false;
    if(m_mode == ClothMode::eSettle)
      poke();
  }
  // live reads it next frame. Against what the last settle was asked for, so a slow turn adds up; a
  // turn while a clip plays waits for it to stop, as the drape does
  if(m_mode != ClothMode::eSettle || (playing && playing()))
    return;
  const std::array<float, 3> now = currentGravity();
  if(!sameGravity(now, m_settleGravity))
  {
    m_settleGravity = now;
    poke();
  }
}

void Cloth::resimulate()
{
  m_enabled   = true;
  m_scheduled = true;
  m_due       = std::chrono::steady_clock::now();
  m_gen++;
  if(m_jobStale)
    m_jobStale->store(true);
  if(m_hairStale)
    m_hairStale->store(true);
  m_version++;
}

void Cloth::cancel()
{
  m_gen++;
  if(m_jobStale)
    m_jobStale->store(true);
  if(m_hairStale)
    m_hairStale->store(true);
  if(m_scheduled || m_job.valid() || m_hairJob.valid() || m_hairWaiting || m_settling || m_live)
    m_version++;
  m_scheduled   = false;
  m_hairWaiting = false;
  m_settling.reset();
  // a settle on the pool keeps its own hold on it, and lets it go when it ends
  m_gpuSim.reset();
  // a live step in flight is dropped when it lands; the simulation goes
  m_live.reset();
  m_liveJob.reset();
  m_liveSettling = false;
  forgetShown();
}

void Cloth::setEnabled(bool on)
{
  m_enabled = on;
  std::vector<std::pair<std::string, double>> names;
  for(auto it = m_draped.begin(); it != m_draped.end();)
  {
    // dynamic hair's drape is its own: the cloth's switch leaves it as it is
    if(hairOwns(*it))
    {
      ++it;
      continue;
    }
    if(!m_morphs.has(clothChannel(*it)))
    {
      it = m_draped.erase(it);
      continue;
    }
    names.emplace_back(clothChannel(*it), on ? 1.0 : 0.0);
    ++it;
  }
  if(!names.empty())
    m_morphs.setMany(names);
  if(on)
    poke();
  else
    cancel();
  m_version++;
}

void Cloth::setMode(ClothMode mode)
{
  if(mode == m_mode)
    return;
  m_mode = mode;
  cancel();
  m_version++;
  if(m_enabled)
    resimulate();
}

void Cloth::setLight(bool on)
{
  if(on == lightCloth)
    return;
  lightCloth = on;
  // what is draped was made the other way: made again, as a mode switch makes it
  cancel();
  m_version++;
  if(m_enabled)
    resimulate();
}

std::shared_ptr<Cloth::Job> Cloth::prepare(uint64_t, bool live) const
{
  if(dynamics().empty() && !(m_hairDynamic && hasStrandHair()))
    return nullptr;
  auto       job    = std::make_shared<Job>();
  const auto worlds = m_scene.worlds();
  const auto nodeOf = nodeOfMesh(m_scene);

  struct Skinned
  {
    std::vector<float> rest, posed;
    CageSkin           skin;
    SkinPose           pose;
    bool               skinned = false;
  };
  // The skin as the solver takes it, so the pose transition turns the mesh's bones rather than
  // sliding its vertices along chords: the bones' skin matrices in the mesh's space, the rest cage
  // there, and the matrix into the job's space. With the drawn skin's eight influences and dual
  // quaternion share, so the body the cloth meets through a step is the body drawn (a bent hip,
  // knee or elbow keeps the volume linear blending loses there).
  const auto attachSkin = [](cloth::Surface& out, const Skinned& s, const Mat4& to) {
    if(!s.skinned)
      return;
    out.skinIndex     = s.skin.index;
    out.skinWeight    = s.skin.weight;
    out.skinIndex8    = s.skin.index8;
    out.skinWeight8   = s.skin.weight8;
    out.dualQuat      = s.skin.dualQuat;
    out.dualQuatShare = s.skin.dualQuatShare;
    out.bones         = skinMatrices(s.pose);
    out.restLocal     = s.rest;
    out.toSpace       = to;
  };
  // The cage's rest shape and its skinned pose, both in the mesh's local centimetres.
  const auto skinCage = [&](int mesh, const mesh::RenderTarget* except) -> std::optional<Skinned> {
    const Mesh& m = m_scene.meshes[size_t(mesh)];
    if(!m.geo || m.geo->cagePositions.empty())
      return std::nullopt;
    Skinned s;
    s.rest = m_morphs.morphedCage(mesh, except);
    if(!m.skinned() || m.cageSkin.start.size() != s.rest.size() / 3 + 1)
    {
      const size_t n = s.rest.size() / 3;
      s.skin.index.assign(n * 4, 0);
      s.skin.weight.assign(n * 4, 0.f);
      for(size_t v = 0; v < n; v++)
        s.skin.weight[v * 4] = 1;
      s.pose.bones = {Mat4{}};
      s.posed      = s.rest;
      return s;
    }
    s.skinned = true;
    s.skin    = cageSkin(m.cageSkin);
    s.pose    = currentSkin(m_scene, worlds, nodeOf, mesh);
    s.posed   = skinLocal(s.rest, s.skin, s.pose);
    return s;
  };
  // The job's space is the figure root's, in centimetres as the solver's constants are, whatever
  // scale and placement the root has in the world (the host draws in metres).
  const Mat4 rootWorld = m_root >= 0 && size_t(m_root) < worlds.size() ? worlds[size_t(m_root)] : Mat4{};
  const Mat4 fromWorld = inverse(rootWorld);
  const auto toSpace   = [&](int mesh) { return fromWorld * (nodeOf[size_t(mesh)] >= 0 ? worlds[size_t(nodeOf[size_t(mesh)])] : Mat4{}); };

  const std::array<float, 3> gravity = currentGravity();

  // the body is always a collider, in the same space as the cloth, and under every cloth layer
  size_t bodySlot = SIZE_MAX;
  if(m_bodyMesh >= 0 && size_t(m_bodyMesh) < m_scene.meshes.size())
    if(auto body = skinCage(m_bodyMesh, nullptr))
    {
      bodySlot      = job->bodies.size();
      const Mat4 to = toSpace(m_bodyMesh);
      cloth::Surface collider = cloth::Surface::collider(transformPoints(to, body->rest), transformPoints(to, body->posed),
                                                 m_scene.meshes[size_t(m_bodyMesh)].geo->dsonTris, cloth::kBodyLayer, 0.2f, 0.4f);
      attachSkin(collider, *body, to);
      job->bodies.push_back(std::move(collider));
      job->slotMesh.push_back(body->skinned ? m_bodyMesh : -1);
      // and its capsule floor (physics/cloth/capsules.hpp): a collider of its own, posed with the body's
      // bones through the body's slot mesh, that no cloth vertex is left inside whichever side it came from
      if(capsuleFloor && body->skinned)
      {
        timing::Scope tf("dforce: the body's capsule floor");
        if(auto floor = physics::cloth::capsuleFloor(job->bodies[bodySlot]))
        {
          if(timing::enabled())
            timing::line("dforce: the body's capsule floor: " + std::to_string(floor->capsules.size()) + " capsules");
          job->bodies.push_back(std::move(*floor));
          job->slotMesh.push_back(m_bodyMesh);
        }
      }
    }

  const auto shown = shownNodes(m_scene);
  const auto consider = [&](int mesh) {
    const Mesh& m = m_scene.meshes[size_t(mesh)];
    if(mesh == m_bodyMesh || !m.geo || nodeOf[size_t(mesh)] < 0 || !shown[size_t(nodeOf[size_t(mesh)])])
      return;
    if(m.dforce && m.dforce->hasStrands() && ((m.dforce->simulatesStrands() && m.dforce->simulated()) || movesAsHair(*m.dforce)))
    {
      const dson::DforceData& data = *m.dforce;
      const auto own     = m_morphs.cpuTarget(clothChannel(mesh), mesh);
      auto       skinned = skinCage(mesh, own.get());
      if(!skinned)
        return;
      const Mat4 to = toSpace(mesh);
      Job::Hair  h;
      h.mesh               = mesh;
      h.settles            = m.dforce->simulatesStrands() && m.dforce->simulated();
      h.strands.posed      = transformPoints(to, skinned->posed);
      h.strands.start      = data.strandStart;
      h.strands.verts      = data.strandVerts;
      h.strands.strength   = data.strandStrength;
      h.strands.offset     = data.strandOffset;
      h.strands.friction   = data.strandFriction;
      h.strands.shapeRoot  = data.strandShapeRoot;
      h.strands.shapeTip   = data.strandShapeTip;
      h.strands.collide    = data.strandCollide;
      h.strands.volume     = data.strandVolume;
      h.strands.styled     = data.strandStyled;
      h.strands.gravity    = gravity;
      h.rest               = std::move(skinned->rest);
      h.skin               = std::move(skinned->skin);
      h.pose               = std::move(skinned->pose);
      h.back               = inverse(to);
      job->hairs.push_back(std::move(h));
      return;
    }
    if(!m.dforce || !m.dforce->hasPolygons())
    {
      // no simulation settings of its own (a belt, a bra, shoes): a collider at the surface
      // default layer, as DAZ collides with every visible object, when the host says it is one
      if(collidesWith && !collidesWith(mesh))
        return;
      if(m.geo->cagePositions.empty() || m.geo->dsonTris.empty())
        return;
      auto skinned = skinCage(mesh, nullptr);
      if(!skinned)
        return;
      const Mat4 to       = toSpace(mesh);
      cloth::Surface collider = cloth::Surface::collider(transformPoints(to, skinned->rest), transformPoints(to, skinned->posed), m.geo->dsonTris,
                                                 cloth::kPlainLayer, 0.2f, 0.4f);
      attachSkin(collider, *skinned, to);
      job->bodies.push_back(std::move(collider));
      job->slotMesh.push_back(skinned->skinned ? mesh : -1);
      return;
    }
    const dson::DforceData& data = *m.dforce;
    if(data.strength.size() * 3 != m.geo->cagePositions.size())
      return;
    const auto own      = m_morphs.cpuTarget(clothChannel(mesh), mesh);
    auto       skinned  = skinCage(mesh, data.simulated() ? own.get() : nullptr);
    if(!skinned)
      return;
    const Mat4 to   = toSpace(mesh);
    auto       rest = transformPoints(to, skinned->rest);
    auto       posed = transformPoints(to, skinned->posed);
    if(data.simulated())
    {
      cloth::Surface s;
      s.rest   = std::move(rest);
      s.posed  = std::move(posed);
      s.tris   = m.geo->dsonTris;
      s.polyStart = data.polyStart;
      s.polyVerts = data.polyVerts;
      s.kind   = data.kind == dson::DforceKind::eAddon ? cloth::Surface::Kind::eAddon : cloth::Surface::Kind::eDynamic;
      s.strength = data.strength;
      s.stretch = data.stretch;
      s.shear = data.shear;
      s.bend = data.bend;
      s.buckling = data.buckling;
      s.bucklingRatio = data.bucklingRatio;
      s.density = data.density;
      s.contraction = data.contraction;
      s.damping = data.damping;
      s.friction = data.friction;
      s.offset = data.offset;
      s.layer = data.layer;
      s.selfCollide = data.selfCollide;
      s.collide = data.surfaceCollide;
      s.visible = data.surfaceVisible;
      s.gravity = gravity;
      attachSkin(s, *skinned, to);
      Job::Drape d;
      d.mesh = mesh;
      d.slot = job->bodies.size();
      d.rest = std::move(skinned->rest);
      d.skin = std::move(skinned->skin);
      d.pose = std::move(skinned->pose);
      d.back = inverse(to);
      job->bodies.push_back(std::move(s));
      job->slotMesh.push_back(skinned->skinned ? mesh : -1);
      job->drapes.push_back(std::move(d));
    }
    else if(data.visible)
    {
      cloth::Surface collider = cloth::Surface::collider(std::move(rest), std::move(posed),
                                                 data.kind == dson::DforceKind::eAddon ? std::vector<uint32_t>{} : m.geo->dsonTris,
                                                 data.layer.empty() ? 0 : data.layer[0], data.offset.empty() ? 0.2f : data.offset[0],
                                                 data.friction.empty() ? 0.4f : data.friction[0], data.surfaceCollide);
      attachSkin(collider, *skinned, to);
      job->bodies.push_back(std::move(collider));
      job->slotMesh.push_back(skinned->skinned ? mesh : -1);
    }
  };
  // the body and its floor are the first slots
  job->slotSource.assign(job->bodies.size(), m_bodyMesh);
  for(int mesh = 0; mesh < int(m_scene.meshes.size()); mesh++)
  {
    const size_t bodies = job->bodies.size(), hairs = job->hairs.size();
    consider(mesh);
    job->slotSource.resize(job->bodies.size(), mesh);
    if(job->bodies.size() != bodies || job->hairs.size() != hairs)
      job->from.insert(mesh);
  }
  if(bodySlot != SIZE_MAX)
    job->from.insert(m_bodyMesh);
  if(job->drapes.empty() && job->hairs.empty())
    return nullptr;

  job->slotKeep.resize(job->bodies.size());
  job->bodySlot = bodySlot;
  // Live meets the body as its floor, and what lies on the skin follows it (physics/cloth/proxy.hpp): before
  // the light copies, which take the cloth's strengths, and the coarse colliders, which copy what collides
  // (not on a GPU solver driven on this thread, which writes each step as it is: m_gpuOnThisThread)
  const bool gpuHere = m_mode == ClothMode::eLiveGpu && makeGpuSim && m_gpuOnThisThread;
  if(live && liveProxy && !gpuHere && bodySlot != SIZE_MAX && !job->drapes.empty())
  {
    timing::Scope       tp("dforce: Live's proxy of the body");
    std::vector<size_t> slots;
    for(const Job::Drape& d : job->drapes)
      slots.push_back(d.slot);
    const physics::cloth::Proxied p = physics::cloth::proxyLive(job->bodies, bodySlot, slots);
    job->proxy                      = p.on;
    if(timing::enabled())
      timing::line("dforce: Live meets the body as its floor" + std::string(job->proxy ? "" : " (none: no floor)") + "; " + std::to_string(p.held)
                   + " cloth vertices held to the skin, " + std::to_string(p.eased) + " eased, " + std::to_string(p.folded)
                   + " worn vertices taken as skin");
  }
  // The copies below are kept by what they're made from short of where the vertices stand, and the dials'
  // generation (shapeKey); none is kept while a dial's shape is still on its way to the meshes
  const bool keepCopies = !m_morphs.landing();
  const int  dials      = m_morphs.dialVersion();
  // Light cloth: a cloth much finer than the faces asked for simulates as a coarse copy of itself, and
  // its own vertices ride on it. Before the colliders, which are then copied as fine as the copy
  std::map<uint64_t, std::shared_ptr<const physics::cloth::CoarseCloth>> lights;
  if(lightCloth && lightClothEdge > 0)
  {
    timing::Scope t("dforce: light cloth", 1);
    for(Job::Drape& d : job->drapes)
    {
      cloth::Surface&                                    s    = job->bodies[d.slot];
      const uint64_t                                     key  = shapeKey(s, d.mesh, dials, lightClothEdge);
      const auto                                         made = keepCopies ? m_light.find(key) : m_light.end();
      std::shared_ptr<const physics::cloth::CoarseCloth> c;
      if(made != m_light.end())
      {
        // made for this shape before: the same copy, of the cloth as it is posed now
        if(made->second)
          if(auto same = physics::cloth::sameCloth(s, *made->second))
            c = std::make_shared<const physics::cloth::CoarseCloth>(std::move(*same));
        lights[key] = made->second;
      }
      else
      {
        const size_t had = s.vertexCount();
        if(auto fresh = physics::cloth::coarseCloth(s, lightClothEdge))
          c = std::make_shared<const physics::cloth::CoarseCloth>(std::move(*fresh));
        if(keepCopies)
          lights[key] = c;
        if(c && timing::enabled())
          timing::line("dforce: " + m_scene.meshes[size_t(d.mesh)].name + " simulates as a light copy of " + std::to_string(c->keep.size())
                       + " of its " + std::to_string(had) + " vertices, faces " + std::to_string(lightClothEdge) + " cm wide");
      }
      if(!c)
        continue;
      s                     = c->surface;
      job->slotKeep[d.slot] = c->keep;
      d.light               = std::move(c);
    }
  }
  m_light = std::move(lights);

  // What's worn much finer than the cloth (a necklace's 150k triangles of chain under a neckline, lace)
  // is met as a coarse copy, as fine as the cloth; not the body, the cage already, where a gap shows most
  std::map<uint64_t, MadeCopy> copies;
  if(coarseColliders && !job->drapes.empty())
  {
    timing::Scope t("dforce: coarse colliders", 1);
    double        sum = 0;
    size_t        faces = 0;
    for(const Job::Drape& d : job->drapes)
    {
      const cloth::Surface& s = job->bodies[d.slot];
      sum += double(physics::cloth::meanEdge(s)) * double(s.tris.size() / 3);
      faces += s.tris.size() / 3;
    }
    const float edge = faces ? float(sum / double(faces)) : 0.f;
    for(size_t slot = 0; slot < job->bodies.size(); slot++)
    {
      if(slot == bodySlot || job->bodies[slot].tris.empty())
        continue;
      const size_t   had  = job->bodies[slot].tris.size() / 3;
      const float    err  = kCoarseError * std::min(edge, kCoarseErrorWidth);
      // by the mesh it was made from: a prop that isn't skinned, hung from a bone, stands elsewhere in
      // the job's space at every pose (the Charming Witch's hat, made again at each: 21-24 ms a settle)
      const uint64_t key  = shapeKey(job->bodies[slot], job->slotSource[slot], dials, 0);
      const auto     made = keepCopies ? m_coarse.find(key) : m_coarse.end();
      std::optional<physics::cloth::Coarse> c;
      if(made != m_coarse.end() && std::fabs(made->second.edge - edge) <= kCopyEdgeShare * edge)
      {
        // made for this shape before, for a cloth as fine: the same copy, of the collider as it is posed now
        if(made->second.copy)
          c = physics::cloth::sameCopy(job->bodies[slot], *made->second.copy);
        copies[key] = made->second;
        if(!c)
          continue;
      }
      else
      {
        c = physics::cloth::coarsen(job->bodies[slot], edge, err);
        if(keepCopies)
          copies[key] = {edge, c};
        if(!c)
          continue;
        if(timing::enabled())
        {
          const int   mesh = job->slotMesh[slot];
          std::string name = mesh >= 0 ? m_scene.meshes[size_t(mesh)].name : std::to_string(slot);
          timing::line("dforce: " + name + " collides as " + std::to_string(c->surface.tris.size() / 3) + " of its "
                       + std::to_string(had) + " faces, " + std::to_string(c->error) + " cm off (the cloth's edges "
                       + std::to_string(edge) + " cm)");
        }
      }
      job->bodies[slot]   = std::move(c->surface);
      job->slotKeep[slot] = std::move(c->keep);
    }
  }
  // only what this job has is kept: a shape changed or taken off goes
  m_coarse = std::move(copies);
  return job;
}

std::optional<Cloth::Prepared> Cloth::prepared(bool live) const
{
  const auto job = prepare(m_gen, live);
  if(!job)
    return std::nullopt;
  Prepared p;
  p.bodies   = job->bodies;
  p.slotMesh = job->slotMesh;
  for(const Job::Drape& d : job->drapes)
  {
    p.drapes.emplace_back(d.mesh, int(d.slot));
    p.light.push_back(d.light);
  }
  for(const Job::Hair& h : job->hairs)
    p.hairs.emplace_back(h.mesh, h.strands);
  return p;
}

std::array<float, 3> Cloth::currentGravity() const
{
  const auto worlds    = m_scene.worlds();
  const Mat4 rootWorld = m_root >= 0 && size_t(m_root) < worlds.size() ? worlds[size_t(m_root)] : Mat4{};
  // world down in the job's space, through all the placement has: what hangs plumb as drawn under a
  // scale that isn't uniform, or a mirror, is not what a rotation alone gives
  const Mat4   fromWorld = inverse(m_placed * rootWorld);
  const double x = -fromWorld.e[4], y = -fromWorld.e[5], z = -fromWorld.e[6];
  const double scale = 980.0 / std::max(1e-12, std::sqrt(x * x + y * y + z * z));
  return {float(x * scale), float(y * scale), float(z * scale)};
}

std::vector<std::vector<Mat4>> Cloth::currentBones(const Job& job) const
{
  std::vector<std::vector<Mat4>> out(job.slotMesh.size());
  const auto                     worlds = m_scene.worlds();
  const auto                     nodeOf = nodeOfMesh(m_scene);
  for(size_t slot = 0; slot < job.slotMesh.size(); slot++)
  {
    const int mesh = job.slotMesh[slot];
    if(mesh < 0 || size_t(mesh) >= m_scene.meshes.size() || !m_scene.meshes[size_t(mesh)].skinned())
      continue;
    out[slot] = skinMatrices(currentSkin(m_scene, worlds, nodeOf, mesh));
  }
  return out;
}

bool Cloth::pump()
{
  const bool hairWrote = pumpHair();
  if(m_mode != ClothMode::eSettle)
    return pumpLive() || hairWrote;
  bool wrote = hairWrote;
  if(m_job.valid() && m_job.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
  {
    std::vector<std::vector<float>> positions;
    try
    {
      positions = m_job.get();
    }
    catch(const std::exception&)
    {
      positions.clear();
    }
    const uint64_t gen = m_jobGen;
    auto           job = std::move(m_snapshot);
    m_version++;
    // one that failed isn't kept: the next settle makes another
    if(m_gpuSim && m_gpuSim->failed())
      m_gpuSim.reset();
    if(gen == m_gen && m_enabled && job && !positions.empty())
      wrote = apply(*job, positions);
  }
  if(m_hairJob.valid() && m_hairJob.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
  {
    std::vector<std::vector<float>> positions;
    try
    {
      positions = m_hairJob.get();
    }
    catch(const std::exception&)
    {
      positions.clear();
    }
    const auto job = std::move(m_hairSnapshot);
    m_hairSnapshot.reset();
    m_version++;
    if(m_hairGen == m_gen && m_enabled && job && positions.size() == job->hairs.size())
    {
      timing::Scope t("dforce: hair lands");
      // an item taken off while this ran is not draped
      const std::vector<int> live = dynamics();
      for(size_t i = 0; i < positions.size(); i++)
      {
        const Job::Hair& h = job->hairs[i];
        if(positions[i].empty() || std::find(live.begin(), live.end(), h.mesh) == live.end())
          continue;
        auto delta = drapeDelta(h.rest, transformPoints(h.back, positions[i]), h.skin, h.pose);
        if(hairOwns(h.mesh) && hairOnGpu)
        {
          // the GPU's target is the skinned cage: the drape goes on it as ever, the hair's state carried on
          wrote = writeDrape(h.mesh, delta) || wrote;
          continue;
        }
        if(hairOwns(h.mesh))
        {
          // dynamic hair draws it: the shape it is drawn toward from now on, its state carried
          m_hairTargets[h.mesh] = std::make_shared<const std::vector<float>>(std::move(delta));
          m_hairBuildDue        = true;
          m_hairDue             = hairNow();
          continue;
        }
        wrote = writeDrape(h.mesh, delta) || wrote;
      }
    }
  }
  // A settle on the pool: on `sim` when there is one (the GPU solver on a queue of its own), else on the
  // CPU, which also takes over when `sim` fails. An edit since it began ends it within a frame (`stale`):
  // the new settle needn't wait for what would be dropped
  const auto onThePool = [this](std::shared_ptr<Job> job, std::shared_ptr<std::atomic<bool>> stale, std::shared_ptr<cloth::Backend> sim) {
    m_jobStale = stale;
    m_jobOnGpu = sim != nullptr;
    m_job      = jobs::pool().submit([job, stale, sim]() mutable {
      if(sim)
      {
        sim->settle();
        const bool                      landed = !stale->load() && !sim->failed();
        std::vector<std::vector<float>> out;
        if(landed)
          out = sim->positions();
        // the driver keeps it for the next settle; if it has let it go meanwhile (dForce turned off), its
        // device memory goes here, before the result is seen: whoever waits for it may then take the
        // device down
        sim.reset();
        if(landed || stale->load())
          return out;
      }
      cloth::Options opts;
      opts.air       = kAir;
      opts.cancelled = [stale] { return stale->load(); };
      return cloth::settle(job->bodies, opts);
    });
  };
  if(m_settling)
  {
    // an edit since it began: what it has is of the old pose, and the new settle needn't wait for it
    if(m_jobGen != m_gen || !m_enabled)
    {
      m_settling.reset();
      m_snapshot.reset();
      m_version++;
    }
    else if(m_settling->settleSome(kSettleSlice))
    {
      const auto sim = std::move(m_settling);
      m_settling.reset();
      m_version++;
      if(sim->failed())
        onThePool(m_snapshot, std::make_shared<std::atomic<bool>>(false), nullptr);
      else
      {
        wrote = apply(*m_snapshot, sim->positions()) || wrote;
        m_snapshot.reset();
      }
    }
  }
  // the cloth's settle landed (or was dropped): the hair's that waited for it
  if(m_hairWaiting && !m_job.valid() && !m_settling)
    startHairSettle();
  if(m_scheduled && !m_job.valid() && !m_hairJob.valid() && !m_hairWaiting && !m_settling && std::chrono::steady_clock::now() >= m_due && !(waitWhile && waitWhile()))
  {
    m_scheduled = false;
    if(m_enabled && active())
    {
      std::shared_ptr<Job> job;
      {
        timing::Scope t("dforce: prepare");
        job = prepare(m_gen, false);
      }
      if(job)
      {
        m_settleGravity = currentGravity();
        if(job->drapes.empty())
          m_gpuSim.reset();
        if(!job->drapes.empty())
        {
          m_snapshot = job;
          m_jobGen   = m_gen;
          // the GPU solver when there is one: in slices here when it must run on this thread, else on the
          // pool as the CPU's settle runs, and this thread never waits on it
          auto          stale = std::make_shared<std::atomic<bool>>(false);
          cloth::Options opts;
          opts.air       = kAir;
          opts.cancelled = [stale] { return stale->load(); };
          if(makeGpuSim)
          {
            // the one the last settle ran on, for the same garments and shapes, keeps its model and buffers
            if(!m_gpuSim || !m_gpuSim->restart(job->bodies, opts))
              m_gpuSim = makeGpuSim(job->bodies, opts);
            m_settling = m_gpuSim;
            if(m_settling && m_settling->ownerThreadOnly())
              m_gpuOnThisThread = true;
          }
          if(!m_settling || !m_settling->ownerThreadOnly())
            onThePool(job, stale, std::exchange(m_settling, nullptr));
        }
        if(std::any_of(job->hairs.begin(), job->hairs.end(), [](const Job::Hair& h) { return h.settles; }))
        {
          // after the cloth's, when there is one: hair falls onto the garments as they drape, not as modelled
          m_hairSnapshot = job;
          m_hairGen      = m_gen;
          m_hairWaiting  = true;
          if(!m_job.valid() && !m_settling)
            startHairSettle();
        }
        m_version++;
      }
    }
  }
  // a newer edit that arrives while one runs on the pool waits for it: that result is dropped above, then this starts
  return wrote;
}

// Live: the runs whose drapes are made are written, or eased in, in the order they began; then, once the
// simulation is free (the drapes of the last step may still be on their way), unless it is to be built
// again or nothing has moved, the figure's bones go to it and it steps once more.
bool Cloth::pumpLive()
{
  const auto frameAt = clock ? clock() : std::chrono::steady_clock::now();
  // the last step's drapes a frame further in, every frame, whether or not the next has landed
  bool       wrote   = easeLive(frameAt);
  // the simulation is free: nothing is stepping (the drapes of the last step may still be on their way)
  const bool free = m_liveRuns.empty() || m_liveRuns.back().stepped.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
  // Rest shapes the pose or a dent moved since the last step, read as the figure's pump left them, while
  // the simulation is between steps: what it skins from next, and what a drape's deltas are taken
  // against (a run in flight took its own as it began, and is shifted by the change when it lands)
  if(free && m_live && m_liveJob && !m_liveReshaped.empty())
  {
    timing::Accum t("dforce: live, the rest shapes read");
    for(size_t slot = 0; slot < m_liveJob->slotMesh.size(); slot++)
    {
      const int mesh = m_liveJob->slotMesh[slot];
      if(mesh < 0 || !m_liveReshaped.count(mesh))
        continue;
      const auto         drape = std::find_if(m_liveJob->drapes.begin(), m_liveJob->drapes.end(), [&](const Job::Drape& d) { return d.slot == slot; });
      std::vector<float> whole = liveRest(mesh, drape != m_liveJob->drapes.end());
      // a coarse copy skins only what it kept; a drape's own deltas are of all of it
      std::vector<float> rest = whole;
      if(const auto& keep = m_liveJob->slotKeep[slot]; !keep.empty() && whole.size() > size_t(keep.back()) * 3 + 2)
        rest = physics::cloth::keepOf(whole, keep, 3);
      if(rest.size() != m_liveJob->bodies[slot].restLocal.size())
        continue;
      if(drape != m_liveJob->drapes.end())
        drape->rest = std::move(whole);
      m_liveJob->bodies[slot].restLocal = rest;
      m_liveRestMoved = m_live->setRest(slot, std::move(rest)) || m_liveRestMoved;
    }
    m_liveReshaped.clear();
  }
  while(!m_liveRuns.empty() && m_liveRuns.front().drapes.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
  {
    LiveRun    run = std::move(m_liveRuns.front());
    LiveDrapes landed;
    m_liveRuns.pop_front();
    try
    {
      landed = run.drapes.get();
    }
    catch(const std::exception&)
    {
      landed = {};
    }
    std::vector<std::vector<float>>& deltas = landed.deltas;
    // one of a simulation since made again, or let go: dropped
    if(!m_liveJob || run.job != m_liveJob)
      continue;
    if(run.settle && m_liveSettling)
    {
      m_liveSettling = false;
      m_version++;
    }
    if(m_liveGen != m_gen || !m_enabled || !m_live || deltas.size() != m_liveJob->drapes.size())
      continue;
    // its deltas were taken against the rest shapes as it began: the drapes are drawn from them as they
    // are now, so by as much as those moved since (the pose's correctives, under a clip, every frame)
    for(size_t k = 0; k < deltas.size() && k < run.rests->size(); k++)
    {
      const std::vector<float>& then = (*run.rests)[k];
      const std::vector<float>& now  = m_liveJob->drapes[k].rest;
      if(then.size() == now.size() && deltas[k].size() == now.size())
        for(size_t i = 0; i < now.size(); i++)
          deltas[k][i] += then[i] - now[i];
    }
    // what lies near the body rides it from here until the next lands, from the pose this one met
    m_rides     = std::make_shared<const std::vector<cloth::Ride>>(std::move(landed.rides));
    m_rideBones = run.bodyBones;
    m_leashes = std::make_shared<const std::vector<cloth::Leashes>>(std::move(landed.leashes));
    if(run.settle || m_shown.size() != deltas.size())
    {
      // the settle that began live, at once, as a settle's drape is (and as it was simulated: the next
      // frame carries what rides from the pose it met to the one shown), held out of the body as drawn
      if(m_liveJob->proxy)
        if(const auto bones = liveBodyBones(); !bones.empty())
          holdLive(deltas, bones);
      timing::Accum t("dforce: live, the drape written");
      wrote        = writeDeltas(*m_liveJob, deltas) || wrote;
      m_easeFrom   = deltas;
      m_easeTo     = deltas;
      m_shown      = std::move(deltas);
      m_easeFor    = 0;
      m_rideFrom.clear();
      m_rideLanded = m_rideWritten = run.bodyBones;
    }
    else
    {
      // eased in from what is shown, over as long as since the last landed (or since it began, if it came
      // after): the next one lands about as long after. Where it rides, it sets out from where it is shown
      m_easeFrom  = m_shown;
      m_easeTo    = std::move(deltas);
      m_easeStart = frameAt;
      m_easeFor   = std::clamp(std::chrono::duration<float>(frameAt - std::max(run.began, m_liveLanded)).count(), kLiveMinStep, kLiveEaseMost);
      if(!m_rides->empty())
      {
        m_rideLanded = liveBodyBones();
        rideFrom(m_easeFrom, m_rideLanded);
      }
    }
    m_liveLanded = frameAt;
  }
  // a frame the simulation is still stepping through: counted, so a slow step shows as frames without cloth
  if(!free)
  {
    timing::accumulate("dforce: live, a frame its step was still running", 0);
    return wrote;
  }
  if(!m_enabled)
    return wrote;
  // a rebuild that is due: a dial changed a rest shape, something was worn, or live was just turned on
  if(m_scheduled && std::chrono::steady_clock::now() >= m_due)
  {
    m_scheduled = false;
    m_live.reset();
    m_liveJob.reset();
    forgetShown();
    // the new job reads every shape as it is now
    m_liveReshaped.clear();
    m_liveRestMoved = false;
    if(!active())
      return wrote;
    m_liveJob = prepare(m_gen, true);
    // strand hair settles only: it has no live simulation
    if(m_liveJob && m_liveJob->drapes.empty())
      m_liveJob.reset();
    if(!m_liveJob)
      return wrote;
    cloth::Options opts;
    opts.air = kAir;
    if(m_mode == ClothMode::eLiveGpu && makeGpuSim)
    {
      m_live = makeGpuSim(m_liveJob->bodies, opts);
      // Driven on this thread (a GPU with one queue), its steps are written as they are. Live's proxy is
      // made for the pool's, which hold the drawn cloth out of the body's faces and bind it afresh every
      // step, so a job made with it is made again without it (and from now on, from the start)
      if(m_live && m_live->ownerThreadOnly() && !m_gpuOnThisThread)
      {
        m_gpuOnThisThread = true;
        if(m_liveJob->proxy)
        {
          m_live.reset();
          m_liveJob = prepare(m_gen, true);
          if(!m_liveJob || m_liveJob->drapes.empty())
          {
            m_liveJob.reset();
            return wrote;
          }
          m_live = makeGpuSim(m_liveJob->bodies, opts);
        }
      }
    }
    if(!m_live)
      m_live = std::make_shared<cloth::CpuBackend>(m_liveJob->bodies, opts);
    m_liveBones    = currentBones(*m_liveJob);
    m_tieRides     = std::make_shared<std::vector<cloth::Ride>>();
    m_liveGravity  = currentGravity();
    m_liveGen      = m_gen;
    m_liveSettling = true;
    m_liveMoving   = true;
    // the settle holds the pose for as long as a still pose is ever held
    m_liveStill    = kLiveHold;
    m_liveLast     = clock ? clock() : std::chrono::steady_clock::now();
    m_version++;
    auto sim = m_live;
    if(sim->ownerThreadOnly())
    {
      // a GPU simulation runs here, on the thread that owns its queue: the settle blocks this frame
      sim->settle();
      m_liveSettling = false;
      const auto positions = sim->positions();
      tieLive(*m_liveJob, *sim, positions, *m_tieRides, true);
      wrote = apply(*m_liveJob, positions) || wrote;
      return wrote;
    }
    launchLive(sim, [](cloth::Backend& s) { s.settle(); }, true);
    return wrote;
  }
  if(!m_live || m_scheduled)
    return wrote;
  // one stepping and one making its drapes at most: the next waits for the older's drapes, and its time
  // carries over
  if(m_liveRuns.size() >= 2)
    return wrote;
  // the pose now, and which way is down; a pose that stands still needs no step once the cloth is at
  // rest, or has had as long as a settle gives it: a few vertices caught in a fold may never be
  std::optional<timing::Accum> posing(std::in_place, "dforce: live, the pose read");
  auto bones = currentBones(*m_liveJob);
  // a rest shape moved (a dent, the correctives) wakes it as a bone does
  bool moved = m_liveRestMoved;
  for(size_t slot = 0; slot < bones.size(); slot++)
    moved = moved || !samePose(bones[slot], m_liveBones[slot]);
  const std::array<float, 3> gravity = currentGravity();
  const bool                 turned  = !sameGravity(gravity, m_liveGravity);
  if(moved || turned)
    m_liveStill = 0;
  const auto now = clock ? clock() : std::chrono::steady_clock::now();
  if(!moved && !turned && !m_liveMoving && (m_live->lastMove() < 0.01f || m_liveStill >= kLiveHold))
  {
    m_liveLast = now;
    return wrote;
  }
  // shorter than the shortest step: the time carries over, and what woke it is still there to see
  const float elapsed = std::chrono::duration<float>(now - m_liveLast).count();
  if(elapsed < kLiveMinStep)
    return wrote;
  const float seconds = std::min(elapsed, kLiveMaxStep);
  // Longer than a step may simulate (a slow frame, or the settle that began it): the pose has gone on
  // meanwhile. The cloth is carried with it through the time it can't simulate, where the simulation
  // can (the GPU's), and sweeps only the last step's worth: a sweep through all of it was dearer, so the
  // next step came later still (a walk once live had settled: steps of 0.4 to 1.2 s)
  const float late = elapsed > kLiveMaxStep ? 1.f - kLiveMaxStep / elapsed : 0.f;
  m_liveLast          = now;
  for(size_t slot = 0; slot < bones.size(); slot++)
    if(!samePose(bones[slot], m_liveBones[slot]))
      m_live->setTarget(slot, bones[slot]);
  if(turned)
  {
    m_liveGravity = gravity;
    m_live->setGravity(gravity);
  }
  if(!moved)
    m_liveStill += seconds;
  // the drape of this step is read back through the pose it was stepped to
  const auto worlds = m_scene.worlds();
  const auto nodeOf = nodeOfMesh(m_scene);
  for(Job::Drape& d : m_liveJob->drapes)
    if(m_liveJob->slotMesh[d.slot] >= 0)
      d.pose = currentSkin(m_scene, worlds, nodeOf, d.mesh);
  posing.reset();
  m_liveBones  = std::move(bones);
  m_liveMoving = moved || turned;
  m_liveRestMoved = false;
  auto        sim     = m_live;
  const float damping = moved ? 0.f : kLiveRestDamping * std::clamp((m_liveStill - kLiveFree) / kLiveCalming, 0.f, 1.f);
  if(sim->ownerThreadOnly())
  {
    {
      timing::Accum t("dforce: live, the step");
      sim->step(damping, seconds, late);
    }
    const auto positions = sim->positions();
    tieLive(*m_liveJob, *sim, positions, *m_tieRides, m_liveBinds++ % kLiveRebind == 0);
    timing::Accum t("dforce: live, the drape written");
    return apply(*m_liveJob, positions) || wrote;
  }
  launchLive(
      sim,
      [damping, seconds, late](cloth::Backend& s) {
        timing::Accum t("dforce: live, the step");
        s.step(damping, seconds, late);
      },
      false);
  return wrote;
}

void Cloth::launchLive(std::shared_ptr<cloth::Backend> sim, std::function<void(cloth::Backend&)> advance, bool settle)
{
  LiveRun run;
  run.job    = m_liveJob;
  run.settle = settle;
  run.began  = clock ? clock() : std::chrono::steady_clock::now();
  // what the drapes are taken against and read back through as this step begins: the job's change with
  // the next step's, which may begin while this one's drapes are made
  auto rests = std::make_shared<std::vector<std::vector<float>>>();
  auto poses = std::make_shared<std::vector<SkinPose>>();
  rests->reserve(m_liveJob->drapes.size());
  poses->reserve(m_liveJob->drapes.size());
  for(const Job::Drape& d : m_liveJob->drapes)
  {
    rests->push_back(d.rest);
    poses->push_back(d.pose);
  }
  run.rests = rests;
  if(m_liveJob->bodySlot < m_liveBones.size())
    run.bodyBones = m_liveBones[m_liveJob->bodySlot];
  // where its drapes ride the body: each vertex found again on the face it had, but afresh every
  // kLiveRebind-th step, the settle's, and when nothing rides yet. Over Live's proxy, every step: nothing
  // keeps the cloth near the faces it had, and a step's skirt slid 10 cm over a striding thigh or onto the
  // other leg (10TEST's walk at 4K: the Witch Dress drawn inside by the thousand four steps on, against
  // about a hundred bound afresh, for a bind 1 to 3 ms longer)
  std::shared_ptr<const std::vector<cloth::Ride>> hints;
  if(!settle && !m_liveJob->proxy && m_rides && m_rides->size() == m_liveJob->drapes.size() && m_liveBinds % kLiveRebind != 0)
    hints = m_rides;
  m_liveBinds++;
  auto stepped = std::make_shared<std::promise<void>>();
  run.stepped  = stepped->get_future();
  // the cloth tied to the body where this run leaves it, for the next step, found afresh when the rides are
  if(!m_tieRides)
    m_tieRides = std::make_shared<std::vector<cloth::Ride>>();
  const bool fresh = !hints;
  run.drapes       = jobs::pool().submit([sim = std::move(sim), advance = std::move(advance), stepped, job = m_liveJob, rests, poses, hints, fresh,
                                    tieRides = m_tieRides, hook = beforeLiveDrapes] {
    std::vector<std::vector<float>> positions;
    try
    {
      advance(*sim);
      positions = sim->positions();
      if(!positions.empty())
        tieLive(*job, *sim, positions, *tieRides, fresh);
    }
    catch(...)
    {
      stepped->set_value();
      throw;
    }
    // the simulation is free for the next step from here: only what it gave is read below
    stepped->set_value();
    if(hook)
      hook();
    LiveDrapes out;
    if(positions.empty())
      return out;
    out.deltas = deltasOf(*job, positions, rests.get(), poses.get(), &out.rides, hints.get(), &out.leashes);
    return out;
  });
  m_liveRuns.push_back(std::move(run));
}

bool Cloth::easeLive(std::chrono::steady_clock::time_point now)
{
  const bool tied = (m_rides && !m_rides->empty()) || (m_leashes && !m_leashes->empty());
  if(m_easeFor <= 0 && !tied)
    return false;
  if(!m_liveJob || m_liveGen != m_gen || !m_enabled)
  {
    m_easeFor = 0;
    return false;
  }
  const float a      = m_easeFor > 0 ? std::clamp(std::chrono::duration<float>(now - m_easeStart).count() / m_easeFor, 0.f, 1.f) : 1.f;
  const bool  easing = m_easeFor > 0 && a > 0;
  // The body as it is now. What rides it is carried from the pose its step met, and from where it was
  // shown as that step landed, to this one; when the body is where both were, it is where the ease has
  // it. Nothing to write when there is no ease and the body is as it was last written
  std::vector<Mat4> bones;
  if(tied)
    bones = liveBodyBones();
  const bool moved = !bones.empty() && !samePose(bones, m_rideWritten);
  if(!easing && !moved)
    return false;
  std::vector<std::vector<float>> eased(m_easeTo.size());
  for(size_t k = 0; k < m_easeTo.size(); k++)
  {
    const std::vector<float>& to   = m_easeTo[k];
    const std::vector<float>& from = k < m_easeFrom.size() ? m_easeFrom[k] : to;
    std::vector<float>&       at   = eased[k];
    if(from.size() != to.size() || a >= 1)
    {
      at = to;
      continue;
    }
    at.resize(to.size());
    for(size_t i = 0; i < to.size(); i++)
      at[i] = from[i] + (to[i] - from[i]) * a;
  }
  if(!bones.empty() && m_rides && !m_rides->empty() && !(samePose(bones, m_rideBones) && samePose(bones, m_rideLanded)))
    eased = rideLive(eased, a, bones);
  if(!bones.empty())
    holdLive(eased, bones);
  m_shown = std::move(eased);
  if(!bones.empty())
    m_rideWritten = std::move(bones);
  if(a >= 1)
    m_easeFor = 0;
  timing::Accum t("dforce: live, the drape eased");
  return writeDeltas(*m_liveJob, m_shown);
}

void Cloth::forgetShown()
{
  m_easeFor = 0;
  m_easeTo.clear();
  m_easeFrom.clear();
  m_shown.clear();
  m_rides.reset();
  m_leashes.reset();
  m_tieRides.reset();
  m_bodyAcross.reset();
  m_bodyAcrossOf = nullptr;
  m_liveBinds = 0;
  m_rideFrom.clear();
  m_rideBones.clear();
  m_rideLanded.clear();
  m_rideWritten.clear();
}

std::vector<Mat4> Cloth::liveBodyBones() const
{
  if(!m_liveJob || m_liveJob->bodySlot >= m_liveJob->slotMesh.size())
    return {};
  const int mesh = m_liveJob->slotMesh[m_liveJob->bodySlot];
  if(mesh < 0 || size_t(mesh) >= m_scene.meshes.size() || !m_scene.meshes[size_t(mesh)].skinned())
    return {};
  // as currentBones has a slot's
  return skinMatrices(currentSkin(m_scene, m_scene.worlds(), nodeOfMesh(m_scene), mesh));
}

std::vector<std::vector<float>> Cloth::rideLive(const std::vector<std::vector<float>>& eased, float a, const std::vector<Mat4>& bones) const
{
  std::vector<std::vector<float>> out = eased;
  const Job&                      job = *m_liveJob;
  if(job.bodySlot >= job.bodies.size())
    return out;
  timing::Accum            t("dforce: live, the drape rode the body");
  const cloth::SurfaceSkin body(job.bodies[job.bodySlot], bones);
  const auto               worlds = m_scene.worlds();
  const auto               nodeOf = nodeOfMesh(m_scene);
  for(size_t k = 0; m_rides && k < job.drapes.size() && k < m_rides->size() && k < out.size(); k++)
  {
    const cloth::Ride& ride = (*m_rides)[k];
    const Job::Drape&  d    = job.drapes[k];
    if(ride.empty() || d.mesh < 0 || out[k].size() != d.rest.size())
      continue;
    // where its faces carry it now, as far from where it was shown as the step landed to where the step
    // has it as the ease is
    const std::vector<float> corners = cloth::rideCorners(ride, body);
    std::vector<float>       at      = cloth::rideAt(ride, corners, ride.local);
    if(a < 1 && k < m_rideFrom.size() && m_rideFrom[k].size() == at.size())
    {
      const std::vector<float> from = cloth::rideAt(ride, corners, m_rideFrom[k]);
      for(size_t i = 0; i < at.size(); i++)
        at[i] = from[i] + (at[i] - from[i]) * a;
    }
    // back through its skin as it is drawn now, and as much as each rides
    for(size_t i = 0; i < ride.vertices.size(); i++)
    {
      const Vec3 p  = d.back.transformPoint({at[i * 3], at[i * 3 + 1], at[i * 3 + 2]});
      at[i * 3]     = float(p.x);
      at[i * 3 + 1] = float(p.y);
      at[i * 3 + 2] = float(p.z);
    }
    const std::vector<float> rode = drapeDelta(d.rest, at, d.skin, currentSkin(m_scene, worlds, nodeOf, d.mesh), ride.vertices);
    std::vector<float>&      delta = out[k];
    for(size_t i = 0; i < ride.vertices.size(); i++)
    {
      const size_t v = ride.vertices[i];
      const float  w = ride.weight[i];
      for(size_t c = 0; c < 3; c++)
        delta[v * 3 + c] += (rode[i * 3 + c] - delta[v * 3 + c]) * w;
    }
  }
  return out;
}

void Cloth::rideFrom(const std::vector<std::vector<float>>& shown, const std::vector<Mat4>& bones)
{
  m_rideFrom.assign(m_rides ? m_rides->size() : 0, {});
  const Job& job = *m_liveJob;
  if(bones.empty() || job.bodySlot >= job.bodies.size())
    return;
  const cloth::SurfaceSkin body(job.bodies[job.bodySlot], bones);
  const auto               worlds = m_scene.worlds();
  const auto               nodeOf = nodeOfMesh(m_scene);
  for(size_t k = 0; m_rides && k < job.drapes.size() && k < m_rides->size(); k++)
  {
    const cloth::Ride& ride = (*m_rides)[k];
    const Job::Drape&  d    = job.drapes[k];
    if(ride.empty() || d.mesh < 0 || k >= shown.size() || shown[k].size() != d.rest.size())
      continue;
    // where it is drawn now: its rest with what is shown, through its skin as drawn now, in the job's space
    std::vector<float> cage = d.rest;
    for(size_t i = 0; i < cage.size(); i++)
      cage[i] += shown[k][i];
    std::vector<float> at = skinLocal(cage, d.skin, currentSkin(m_scene, worlds, nodeOf, d.mesh), ride.vertices);
    const Mat4         to = inverse(d.back);
    for(size_t i = 0; i < ride.vertices.size(); i++)
    {
      const Vec3 p  = to.transformPoint({at[i * 3], at[i * 3 + 1], at[i * 3 + 2]});
      at[i * 3]     = float(p.x);
      at[i * 3 + 1] = float(p.y);
      at[i * 3 + 2] = float(p.z);
    }
    m_rideFrom[k] = cloth::rideLocal(ride, cloth::rideCorners(ride, body), at);
  }
}

void Cloth::holdLive(std::vector<std::vector<float>>& shown, const std::vector<Mat4>& bones) const
{
  const Job& job = *m_liveJob;
  if(!m_leashes || job.bodySlot >= job.bodies.size())
    return;
  timing::Accum         t("dforce: live, the drape held to the body");
  const cloth::Surface& body = job.bodies[job.bodySlot];
  if(m_bodyAcrossOf != &job || !m_bodyAcross)
  {
    m_bodyAcross   = std::make_shared<const std::vector<int>>(cloth::facesAcross(body.tris));
    m_bodyAcrossOf = &job;
  }
  // the body as it is drawn now
  std::vector<float> bodyAt(body.vertexCount() * 3);
  cloth::skin(body, bones, bodyAt.data());
  const auto worlds = m_scene.worlds();
  const auto nodeOf = nodeOfMesh(m_scene);
  for(size_t k = 0; k < job.drapes.size() && k < m_leashes->size() && k < shown.size(); k++)
  {
    const cloth::Leashes& l = (*m_leashes)[k];
    const Job::Drape&     d = job.drapes[k];
    if(l.empty() || d.mesh < 0 || shown[k].size() != d.rest.size())
      continue;
    // where it is drawn: its rest with what is shown, through its skin as drawn now, in the job's space
    const SkinPose     pose = currentSkin(m_scene, worlds, nodeOf, d.mesh);
    std::vector<float> cage = d.rest;
    for(size_t i = 0; i < cage.size(); i++)
      cage[i] += shown[k][i];
    std::vector<float> at = skinLocal(cage, d.skin, pose, l.ride.vertices);
    const Mat4         to = inverse(d.back);
    for(size_t i = 0; i < l.ride.vertices.size(); i++)
    {
      const Vec3 p  = to.transformPoint({at[i * 3], at[i * 3 + 1], at[i * 3 + 2]});
      at[i * 3]     = float(p.x);
      at[i * 3 + 1] = float(p.y);
      at[i * 3 + 2] = float(p.z);
    }
    std::vector<uint8_t> moved;
    if(cloth::holdLeashes(l, bodyAt, body.tris, *m_bodyAcross, at, &moved) == 0)
      continue;
    // what the hold moved, back through its skin
    std::vector<uint32_t> verts;
    std::vector<float>    pts;
    for(size_t i = 0; i < moved.size(); i++)
    {
      if(!moved[i])
        continue;
      const Vec3 p = d.back.transformPoint({at[i * 3], at[i * 3 + 1], at[i * 3 + 2]});
      verts.push_back(l.ride.vertices[i]);
      pts.insert(pts.end(), {float(p.x), float(p.y), float(p.z)});
    }
    const std::vector<float> held = drapeDelta(d.rest, pts, d.skin, pose, verts);
    for(size_t i = 0; i < verts.size(); i++)
      for(size_t c = 0; c < 3; c++)
        shown[k][size_t(verts[i]) * 3 + c] = held[i * 3 + c];
  }
}

std::vector<float> Cloth::liveRest(int mesh, bool drape) const
{
  // the morph set's kept cage, and a drape's own target taken back out of it (as prepare's skinCage
  // leaves it out), rather than every target summed again
  std::vector<float> rest = m_morphs.morphedCage(mesh);
  if(!drape)
    return rest;
  const auto   own = m_morphs.cpuTarget(clothChannel(mesh), mesh);
  const double w   = own ? m_morphs.weightOf(clothChannel(mesh)) : 0.0;
  if(own && w != 0)
    for(size_t i = 0; i < own->cageIndices.size(); i++)
    {
      const size_t v = own->cageIndices[i];
      if(v * 3 + 2 >= rest.size())
        continue;
      for(size_t c = 0; c < 3; c++)
        rest[v * 3 + c] -= float(own->cageDeltas[i * 3 + c] * w);
    }
  return rest;
}

bool Cloth::writeDrape(int mesh, const std::vector<float>& delta)
{
  const Mesh& m = m_scene.meshes[size_t(mesh)];
  if(!m.geo)
    return false;
  mesh::CageDeltas cage;
  for(size_t v = 0; v * 3 + 2 < delta.size(); v++)
  {
    const float x = delta[v * 3], y = delta[v * 3 + 1], z = delta[v * 3 + 2];
    if(std::fabs(x) + std::fabs(y) + std::fabs(z) <= 1e-4f)
      continue;
    cage.verts.push_back(int32_t(v));
    cage.deltas.insert(cage.deltas.end(), {x, y, z});
  }
  return writeTarget(mesh, std::make_shared<const mesh::RenderTarget>(cage.verts.empty() ? mesh::RenderTarget{} : mesh::target(*m.geo, cage)));
}

bool Cloth::writeTarget(int mesh, std::shared_ptr<const mesh::RenderTarget> target)
{
  if(!m_scene.meshes[size_t(mesh)].geo)
    return false;
  morph::ChannelOptions opts;
  opts.hidden = true;
  opts.label  = "dForce";
  opts.value  = 1.0;
  opts.min    = 0.0;
  opts.max    = 1.0;
  // a target only goes on at a weight: one left at 0 would have this settle run for nothing
  if(m_morphs.has(clothChannel(mesh)))
    m_morphs.setMany({{clothChannel(mesh), 1.0}});
  m_morphs.replaceCpuTarget(clothChannel(mesh), mesh, std::move(target), opts);
  if(m_draped.insert(mesh).second)
    m_version++;
  return true;
}

std::vector<std::vector<float>> Cloth::deltasOf(const Job& job, const std::vector<std::vector<float>>& positions,
                                                 const std::vector<std::vector<float>>* rests, const std::vector<SkinPose>* poses,
                                                 std::vector<cloth::Ride>* rides, const std::vector<cloth::Ride>* hints,
                                                 std::vector<cloth::Leashes>* leashes)
{
  timing::Accum                   t("dforce: the drapes' deltas");
  std::vector<std::vector<float>> out(job.drapes.size());
  if(rides)
    rides->assign(job.drapes.size(), {});
  if(leashes)
    leashes->assign(job.drapes.size(), {});
  const bool bodied = job.bodySlot < positions.size() && job.bodySlot < job.bodies.size();
  // where a drape lies, on the body where the job left it
  const auto bind = [&](size_t k, const std::vector<float>& at, const std::vector<uint8_t>& held) {
    if(!rides || !bodied)
      return;
    const cloth::Ride* hint = hints && k < hints->size() ? &(*hints)[k] : nullptr;
    timing::Accum      bound(hint ? "dforce: a live drape found again on the body it rides" : "dforce: a live drape bound to the body it rides");
    if(job.proxy)
    {
      // Live's proxy: all of it near the body is held out of it as drawn, what is held to its skin too (the
      // wardrobe's collider leaves a draped mesh alone); that rides none of the way, keeping its skin
      (*rides)[k] = cloth::bindRide(job.bodies[job.bodySlot], positions[job.bodySlot], at, std::vector<uint8_t>(held.size(), 0), hint);
      cloth::Ride& ride = (*rides)[k];
      for(size_t i = 0; i < ride.vertices.size(); i++)
        if(ride.vertices[i] < held.size() && held[ride.vertices[i]])
          ride.weight[i] = 0;
      if(leashes)
        (*leashes)[k] = cloth::leashAll(ride, job.drapes[k].light ? nullptr : &job.bodies[job.drapes[k].slot], job.bodies[job.bodySlot]);
      return;
    }
    (*rides)[k] = cloth::bindRide(job.bodies[job.bodySlot], positions[job.bodySlot], at, held, hint);
    // a light copy's cloth has the gaps of its copy's surface, not its own vertices'
    if(leashes)
      (*leashes)[k] = cloth::leash((*rides)[k], job.drapes[k].light ? nullptr : &job.bodies[job.drapes[k].slot], job.bodies[job.bodySlot]);
  };
  for(size_t k = 0; k < job.drapes.size(); k++)
  {
    const Job::Drape&         d    = job.drapes[k];
    const std::vector<float>& rest = rests && k < rests->size() ? (*rests)[k] : d.rest;
    const SkinPose&           pose = poses && k < poses->size() ? (*poses)[k] : d.pose;
    if(d.slot >= positions.size())
      continue;
    if(!d.light)
    {
      out[k] = drapeDelta(rest, transformPoints(d.back, positions[d.slot]), d.skin, pose);
      if(rides && d.slot < job.bodies.size())
      {
        // held to its skin: no strength, or left out of the simulation (as the model has it)
        bind(k, positions[d.slot], cloth::heldOf(job.bodies[d.slot]));
      }
      continue;
    }
    // a light copy's cloth rides on it, out of the body where the copy's faces cross a curve of it, and
    // where it is held to its skin it stays, as the cloth would
    std::vector<float> at;
    {
      timing::Accum ridden("dforce: a light drape ridden on its copy");
      at = physics::cloth::ride(*d.light, positions[d.slot]);
    }
    if(job.bodySlot < positions.size() && job.bodySlot < job.bodies.size())
    {
      timing::Accum kept("dforce: a light drape kept out of the body");
      physics::cloth::keepOut(at, d.light->riding.held, job.bodies[job.bodySlot], positions[job.bodySlot], 2.f, d.light.get(), &positions[d.slot]);
    }
    {
      timing::Accum skinned("dforce: a light drape's inverse skin");
      out[k] = drapeDelta(rest, transformPoints(d.back, at), d.skin, pose);
    }
    const auto& held = d.light->riding.held;
    for(size_t v = 0; v < held.size() && v * 3 + 2 < out[k].size(); v++)
      if(held[v])
        out[k][v * 3] = out[k][v * 3 + 1] = out[k][v * 3 + 2] = 0.f;
    bind(k, at, held);
  }
  return out;
}

size_t Cloth::tieLive(const Job& job, cloth::Backend& sim, const std::vector<std::vector<float>>& positions, std::vector<cloth::Ride>& rides, bool fresh)
{
  // a body met as its floor has no faces in the simulation to tie to
  if(job.proxy || job.bodySlot >= positions.size() || job.bodySlot >= job.bodies.size())
    return 0;
  timing::Accum t(fresh ? "dforce: live, the cloth tied to the body" : "dforce: live, the cloth tied again to the body");
  // what is simulated of each drape: itself, or its light copy
  std::vector<size_t> slots;
  for(const Job::Drape& d : job.drapes)
    slots.push_back(d.slot);
  return sim.tie(cloth::tieTo(job.bodies, job.bodySlot, slots, positions, rides, fresh));
}

bool Cloth::writeDeltas(const Job& job, const std::vector<std::vector<float>>& deltas)
{
  bool wrote = false;
  // an item taken off while this ran is not draped
  const std::vector<int> live = dynamics();
  for(size_t k = 0; k < job.drapes.size() && k < deltas.size(); k++)
  {
    const Job::Drape& d = job.drapes[k];
    if(deltas[k].empty() || d.mesh < 0 || size_t(d.mesh) >= m_scene.meshes.size()
       || std::find(live.begin(), live.end(), d.mesh) == live.end() || !m_scene.meshes[size_t(d.mesh)].geo)
      continue;
    timing::Accum t(m_mode == ClothMode::eSettle ? "dforce: a drape's morph" : "dforce: live, a drape's morph");
    wrote = writeDrape(d.mesh, deltas[k]) || wrote;
  }
  if(wrote && m_mode == ClothMode::eSettle)
    m_version++;
  return wrote;
}

bool Cloth::apply(const Job& job, const std::vector<std::vector<float>>& positions)
{
  return writeDeltas(job, deltasOf(job, positions));
}

//--------------------------------------------------------------------------------------------------
// Dynamic hair

std::chrono::steady_clock::time_point Cloth::hairNow() const
{
  return clock ? clock() : std::chrono::steady_clock::now();
}

bool Cloth::movesAsHair(const dson::DforceData& data) const
{
  return m_hairDynamic && data.hasStrands() && data.visible && !data.freeze && (data.kind == dson::DforceKind::eDynamic || data.kind == dson::DforceKind::eAddon);
}

std::vector<int> Cloth::dynamicHairs() const
{
  std::vector<int> out;
  if(!m_hairDynamic)
    return out;
  const auto shown = shownNodes(m_scene);
  for(size_t n = 0; n < m_scene.nodes.size(); n++)
  {
    const Node& node = m_scene.nodes[n];
    if(node.kind != NodeKind::eMesh || node.mesh < 0 || !shown[n] || node.mesh == m_bodyMesh)
      continue;
    const Mesh& m = m_scene.meshes[size_t(node.mesh)];
    if(m.dforce && movesAsHair(*m.dforce) && std::find(out.begin(), out.end(), node.mesh) == out.end())
      out.push_back(node.mesh);
  }
  return out;
}

bool Cloth::hairOwns(int mesh) const
{
  if(!m_hairDynamic || mesh < 0 || size_t(mesh) >= m_scene.meshes.size())
    return false;
  const Mesh& m = m_scene.meshes[size_t(mesh)];
  return m.dforce && movesAsHair(*m.dforce);
}

bool Cloth::hasStrandHair() const
{
  const auto shown = shownNodes(m_scene);
  for(size_t n = 0; n < m_scene.nodes.size(); n++)
  {
    const Node& node = m_scene.nodes[n];
    if(node.kind != NodeKind::eMesh || node.mesh < 0 || !shown[n] || node.mesh == m_bodyMesh)
      continue;
    const Mesh& m = m_scene.meshes[size_t(node.mesh)];
    if(m.dforce && m.dforce->hasStrands() && m.dforce->visible && !m.dforce->freeze
       && (m.dforce->kind == dson::DforceKind::eDynamic || m.dforce->kind == dson::DforceKind::eAddon))
      return true;
  }
  return false;
}

bool Cloth::hairAwake() const
{
  return m_liveHair && m_liveHair->awake;
}

void Cloth::setHairDynamic(bool on)
{
  if(on == m_hairDynamic)
    return;
  if(!on)
  {
    dropHair();
    m_hairDynamic = false;
    m_version++;
    return;
  }
  m_hairDynamic = true;
  // what a settle left on a hair is the shape it is drawn toward until the next lands
  m_hairTargets.clear();
  for(const int mesh : m_draped)
  {
    const Mesh& m = m_scene.meshes[size_t(mesh)];
    if(!m.geo || !m.dforce || !m.dforce->hasStrands())
      continue;
    if(const auto own = m_morphs.cpuTarget(clothChannel(mesh), mesh))
    {
      auto delta = std::make_shared<std::vector<float>>(m.geo->cagePositions.size(), 0.f);
      for(size_t i = 0; i < own->cageIndices.size(); i++)
        if(const size_t v = own->cageIndices[i]; v * 3 + 2 < delta->size())
          for(size_t c = 0; c < 3; c++)
            (*delta)[v * 3 + c] = own->cageDeltas[i * 3 + c];
      m_hairTargets[mesh] = std::move(delta);
    }
  }
  m_hairBuildDue = true;
  m_hairDue      = hairNow();
  m_version++;
}

void Cloth::setHairCling(float cling)
{
  const float to = std::clamp(std::isfinite(cling) ? cling : hair::DynamicOptions{}.cling, 0.f, 1.f);
  if(to == m_hairOptions.cling)
    return;
  m_hairOptions.cling = to;
  if(m_liveHair)
  {
    m_liveHair->awake      = true;
    m_liveHair->stillSince = hairNow();
  }
  m_version++;
}

void Cloth::setHairMotion(float stiffness, float damping)
{
  m_hairOptions.stiffness = std::clamp(std::isfinite(stiffness) ? stiffness : 1.f, 0.f, kMostHairStiffness);
  m_hairOptions.damping   = std::clamp(std::isfinite(damping) ? damping : 0.03f, 0.f, 1.f);
  // it moves as told from the next step
  if(m_liveHair)
  {
    m_liveHair->awake      = true;
    m_liveHair->stillSince = hairNow();
  }
  m_version++;
}

void Cloth::setHairStrands(size_t most)
{
  most = std::clamp(most, hair::kFewestSimulated, hair::kMostSimulatedAsked);
  if(most == m_hairStrands)
    return;
  m_hairStrands = most;
  if(m_liveHair)
  {
    m_hairBuildDue = true;
    m_hairDue      = hairNow();
  }
  m_version++;
}

void Cloth::dropHair()
{
  if(m_liveHair)
  {
    if(m_liveHair->stepping.valid())
      m_liveHair->stepping.wait();
    // each hair back to its settle's drape, or to its style; a hair that falls and has none settles again.
    // On the GPU its morph is that drape already
    bool                                        resettle = false;
    std::vector<std::pair<std::string, double>> off;
    for(const LiveHair::Hair& h : m_liveHair->hairs)
    {
      if(hairOnGpu)
        continue;
      const Mesh& m = m_scene.meshes[size_t(h.mesh)];
      // back to the settle's drape while dForce drapes; with it off, to its style
      if(const auto t = m_hairTargets.find(h.mesh); m_enabled && t != m_hairTargets.end() && t->second)
      {
        writeDrape(h.mesh, *t->second);
        continue;
      }
      if(m_morphs.has(clothChannel(h.mesh)))
        off.emplace_back(clothChannel(h.mesh), 0.0);
      if(m_draped.erase(h.mesh))
        m_version++;
      resettle = resettle || (m.dforce && m.dforce->simulatesStrands() && m.dforce->simulated());
    }
    if(!off.empty())
      m_morphs.setMany(off);
    m_liveHair.reset();
    m_gpuHairs.clear();
    // poke() settles only while dForce is on
    if(resettle)
      poke();
  }
  m_hairTargets.clear();
  m_hairBuildDue = false;
}

void Cloth::buildHair()
{
  timing::Scope t("dforce: dynamic hair built");
  // the last one's step lands first: its state is what this one carries on from
  std::shared_ptr<LiveHair> last = std::move(m_liveHair);
  m_liveHair.reset();
  if(last && last->stepping.valid())
    last->stepping.wait();
  const auto job = prepare(m_gen, false);
  if(!job || job->hairs.empty())
  {
    m_hairTargets.clear();
    return;
  }
  auto live  = std::make_shared<LiveHair>();
  live->job  = job;
  live->from = job->from;
  // a target only lives as long as its hair does
  std::map<int, std::shared_ptr<const std::vector<float>>> targets;
  float                                                    longest = 0;
  P3                                                       lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
  for(const Job::Hair& jh : job->hairs)
  {
    LiveHair::Hair h;
    h.mesh   = jh.mesh;
    h.rest   = jh.rest;
    h.target = jh.rest;
    h.skin   = jh.skin;
    h.pose   = jh.pose;
    h.to     = inverse(jh.back);
    if(const auto t = m_hairTargets.find(jh.mesh); t != m_hairTargets.end() && t->second && t->second->size() == h.target.size())
    {
      for(size_t i = 0; i < h.target.size(); i++)
        h.target[i] += (*t->second)[i];
      targets.insert(*t);
    }
    const LiveHair::Hair* was = nullptr;
    if(last)
      for(const LiveHair::Hair& o : last->hairs)
        if(o.mesh == jh.mesh && o.sim)
          was = &o;
    // its points picked on its style as a settle picks them, its targets its shape at the pose, and its
    // state the last one's where that simulated the same points
    h.sim              = std::make_shared<hair::Dynamic>(jh.strands, hair::StrandOptions{}.spacing, was ? was->sim.get() : nullptr, m_hairStrands);
    const bool carried = was && h.sim->sameStrands(*was->sim);
    for(const int32_t v : h.sim->simulated())
      h.simulated.push_back(uint32_t(v));
    h.drawn.assign(jh.strands.verts.begin(), jh.strands.verts.end());
    std::sort(h.drawn.begin(), h.drawn.end());
    h.drawn.erase(std::unique(h.drawn.begin(), h.drawn.end()), h.drawn.end());
    h.sim->setTargets(transformPoints(h.to, skinLocal(h.target, h.skin, h.pose, h.simulated)));
    if(!carried)
      h.sim->restOnTargets();
    // the GPU's tables: the same object while the strands are, so its state goes on
    if(hairOnGpu)
      h.gpuTables = carried && was->gpuTables ? was->gpuTables
                                              : std::make_shared<const hair::GpuTables>(h.sim->gpuTables(h.rest.size() / 3));
    // the field needs only what the hair can reach: its roots, out to its longest strand
    const hair::StrandSet& s = jh.strands;
    for(size_t i = 0; i + 1 < s.start.size(); i++)
    {
      if(s.start[i + 1] - s.start[i] < 2 || !s.collide[i])
        continue;
      float length = 0;
      for(int k = s.start[i] + 1; k < s.start[i + 1]; k++)
        length += len(pointAt(s.posed, s.verts[size_t(k)]) - pointAt(s.posed, s.verts[size_t(k - 1)]));
      longest      = std::max(longest, length);
      live->offset = std::max(live->offset, s.offset[i] + hair::collisionLift(s, i));
      const P3 r   = pointAt(s.posed, s.verts[size_t(s.start[i])]);
      lo           = {std::min(lo.x, r.x), std::min(lo.y, r.y), std::min(lo.z, r.z)};
      hi           = {std::max(hi.x, r.x), std::max(hi.y, r.y), std::max(hi.z, r.z)};
    }
    if(h.drawn.size() * 3 != h.rest.size())
      h.followed.assign(h.rest.size(), 0.f);
    live->hairs.push_back(std::move(h));
  }
  m_hairTargets = std::move(targets);
  if(longest > 0)
  {
    live->lo = lo - P3{longest, longest, longest};
    live->hi = hi + P3{longest, longest, longest};
  }
  // the field it had serves until one at this pose is made
  if(last)
    live->field = last->field;
  const auto worlds    = m_scene.worlds();
  const Mat4 rootWorld = m_root >= 0 && size_t(m_root) < worlds.size() ? worlds[size_t(m_root)] : Mat4{};
  live->placed         = m_placed * rootWorld;
  live->gravity        = currentGravity();
  live->last           = hairNow();
  live->stillSince     = live->last;
  m_liveHair           = std::move(live);
  m_version++;
}

void Cloth::launchHair(std::chrono::steady_clock::time_point now)
{
  LiveHair&  L         = *m_liveHair;
  const auto worlds    = m_scene.worlds();
  const auto nodeOf    = nodeOfMesh(m_scene);
  const Mat4 rootWorld = m_root >= 0 && size_t(m_root) < worlds.size() ? worlds[size_t(m_root)] : Mat4{};
  const Mat4 fromRoot  = inverse(rootWorld);
  const Mat4 placed    = m_placed * rootWorld;
  const auto gravity   = currentGravity();

  // what moves it: a bone under a hair, the hair's place, the figure in the world, which way is down
  bool                  moved = !samePlace(placed, L.placed) || !sameGravity(gravity, L.gravity);
  std::vector<SkinPose> poses;
  std::vector<Mat4>     tos;
  for(LiveHair::Hair& h : L.hairs)
  {
    SkinPose   pose = m_scene.meshes[size_t(h.mesh)].skinned() ? currentSkin(m_scene, worlds, nodeOf, h.mesh) : h.pose;
    const Mat4 to   = fromRoot * (nodeOf[size_t(h.mesh)] >= 0 ? worlds[size_t(nodeOf[size_t(h.mesh)])] : Mat4{});
    moved           = moved || !samePose(pose.bones, h.pose.bones) || !samePlace(to, h.to);
    poses.push_back(std::move(pose));
    tos.push_back(to);
  }
  // a garment draped, let go or stepped since the field was baked: the hair meets another shape, so it moves
  if(L.job && L.field && drapeKey(*L.job) != L.fieldDrapes)
    moved = true;
  if(moved)
  {
    L.stillSince = now;
    L.settling   = false;
    if(!L.awake)
    {
      L.awake = true;
      m_version++;
    }
  }
  if(!L.awake)
  {
    // a still hair's clock stands still with it: the next step is a frame's
    L.last = now;
    return;
  }

  // the colliders' field made again at a new pose of theirs, on the pool, while the steps meet the last
  if(L.baking.valid() && L.baking.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
  {
    try
    {
      L.field = L.baking.get();
    }
    catch(const std::exception&)
    {
    }
    L.fieldBones  = std::move(L.bakingBones);
    L.fieldDrapes = std::move(L.bakingDrapes);
  }
  if(!L.baking.valid() && L.job && L.hi.x > L.lo.x)
  {
    std::vector<std::vector<Mat4>> bones  = currentBones(*L.job);
    auto                           drapes = drapeKey(*L.job);
    bool                           same   = L.field && bones.size() == L.fieldBones.size() && drapes == L.fieldDrapes;
    for(size_t k = 0; same && k < bones.size(); k++)
      same = samePose(bones[k], L.fieldBones[k]);
    if(!same)
    {
      L.bakingBones  = bones;
      L.bakingDrapes = std::move(drapes);
      L.baking       = jobs::pool().submit([job = L.job, bones = std::move(bones), offset = L.offset, lo = L.lo, hi = L.hi,
                                      shapes = drapedShapes(*L.job)] {
        timing::Accum               t("dforce: dynamic hair, the colliders' field");
        std::vector<cloth::Surface> at;
        at.reserve(job->bodies.size());
        for(size_t slot = 0; slot < job->bodies.size(); slot++)
          at.push_back(shownAt(job->bodies[slot], slot < shapes.size() ? shapes[slot] : std::vector<float>{},
                               slot < bones.size() ? &bones[slot] : nullptr));
        return std::make_shared<const DistanceField>(at, offset, lo, hi);
      });
    }
  }

  const float seconds = std::clamp(std::chrono::duration<float>(now - L.last).count(), kHairMinStep, kHairMaxStep);
  // the job's space moved in the world (the figure placed elsewhere): what stood still stands still
  const Mat4 carry   = inverse(placed) * L.placed;
  const bool carries = !samePlace(carry, Mat4{});
  L.placed           = placed;
  L.gravity          = gravity;
  L.last             = now;
  for(size_t k = 0; k < L.hairs.size(); k++)
  {
    L.hairs[k].pose = std::move(poses[k]);
    L.hairs[k].to   = tos[k];
  }
  // the hairs are the step's alone until it is ready: it reads their shapes and poses, and moves their points
  L.stepping = jobs::pool().submit([live = m_liveHair, field = L.field, carry, carries, gravity, seconds, options = m_hairOptions] {
    timing::Accum     t("dforce: dynamic hair, a step");
    LiveHair::Stepped out;
    out.seconds = seconds;
    for(LiveHair::Hair& h : live->hairs)
    {
      // its targets: its shape skinned at the pose, in the job's space
      std::vector<float> targets;
      {
        timing::Accum tt("dforce: dynamic hair, the targets skinned");
        targets = transformPoints(h.to, skinLocal(h.target, h.skin, h.pose, h.simulated));
      }
      if(carries)
        h.sim->carry(carry);
      h.sim->setTargets(targets);
      {
        timing::Accum ts("dforce: dynamic hair, the strands stepped");
        h.sim->step(seconds, field.get(), gravity, options);
        out.simulated += h.sim->simulatedStrands();
        out.moving += h.sim->moving();
      }
      // back in the rest's space, every strand point following its simulated one, as cage deltas
      timing::Accum      td("dforce: dynamic hair, the drape made");
      const auto         local = transformPoints(inverse(h.to), h.sim->points());
      std::vector<float> moved = drapeDelta(h.rest, local, h.skin, h.pose, h.simulated);
      for(size_t i = 0; i < h.simulated.size(); i++)
        for(size_t c = 0; c < 3; c++)
          moved[i * 3 + c] += h.rest[size_t(h.simulated[i]) * 3 + c];
      mesh::RenderTarget drape;
      drape.cageIndices = h.drawn;
      if(h.drawn.size() * 3 == h.rest.size())
      {
        // every cage vertex a strand's, in order (a strand hair's cage): its deltas made in place
        drape.cageDeltas.resize(h.rest.size());
        h.sim->follow(moved, h.target, drape.cageDeltas, h.rest);
      }
      else
      {
        h.sim->follow(moved, h.target, h.followed, h.rest);
        drape.cageDeltas.resize(h.drawn.size() * 3);
        jobs::parallelFor(h.drawn.size(), 16384, [&](size_t begin, size_t end) {
          for(size_t i = begin; i < end; i++)
            for(size_t c = 0; c < 3; c++)
              drape.cageDeltas[i * 3 + c] = h.followed[size_t(h.drawn[i]) * 3 + c];
        });
      }
      out.drapes.push_back(std::make_shared<const mesh::RenderTarget>(std::move(drape)));
    }
    return out;
  });
}

bool Cloth::pumpHair()
{
  // its own switch only: it steps with the cloth off as on, and the cloth's settles and toggles leave it be;
  // nothing while the figure is hidden
  if(!m_hairDynamic || !m_hairShown)
    return false;
  const auto now   = hairNow();
  bool       wrote = false;
  if(m_liveHair && m_liveHair->stepping.valid())
  {
    // a step still running: the frame goes on without it
    if(m_liveHair->stepping.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
      return false;
    LiveHair::Stepped landed;
    try
    {
      landed = m_liveHair->stepping.get();
    }
    catch(const std::exception&)
    {
      landed = {};
    }
    // written, but not on a hair taken off or hidden meanwhile
    const std::vector<int> live = dynamicHairs();
    for(size_t k = 0; k < landed.drapes.size() && k < m_liveHair->hairs.size(); k++)
    {
      const int mesh = m_liveHair->hairs[k].mesh;
      if(std::find(live.begin(), live.end(), mesh) == live.end())
        continue;
      timing::Accum t("dforce: dynamic hair, a drape's morph");
      wrote = writeTarget(mesh, landed.drapes[k]) || wrote;
    }
    // still once no more than kHairAwakeShare of its strands move, and from then on until more than
    // kHairStirShare do: the few caught on a collider tremble about the first share for good
    const float share = landed.simulated ? float(landed.moving) / float(landed.simulated) : 0.f;
    if(share > (m_liveHair->settling ? kHairStirShare : kHairAwakeShare))
    {
      m_liveHair->stillSince = now;
      m_liveHair->settling   = false;
    }
    else
      m_liveHair->settling = true;
    if(std::chrono::duration<float>(now - m_liveHair->stillSince).count() >= kHairRestSeconds && m_liveHair->awake)
    {
      m_liveHair->awake = false;
      m_version++;
    }
    // the diagnostic every few seconds it steps: undamped hair can tremble on and never rest
    static std::map<const void*, std::chrono::steady_clock::time_point> dumped;
    if(std::chrono::duration<float>(now - dumped[this]).count() >= 3.f)
    {
      dumped[this] = now;
      dumpHair();
    }
  }
  // built again for the strands shown now (worn, taken off, shown, hidden), or for a shape changed
  std::vector<int> hairs = dynamicHairs();
  std::vector<int> built;
  if(m_liveHair)
    for(const LiveHair::Hair& h : m_liveHair->hairs)
      built.push_back(h.mesh);
  std::sort(hairs.begin(), hairs.end());
  std::sort(built.begin(), built.end());
  if(hairs != built && !m_hairBuildDue)
  {
    m_hairBuildDue = true;
    m_hairDue      = now + kDebounce;
  }
  if(m_hairBuildDue && now >= m_hairDue && !(waitWhile && waitWhile()))
  {
    m_hairBuildDue = false;
    if(hairs.empty())
      dropHair();
    else
      buildHair();
  }
  if(m_liveHair)
  {
    if(hairOnGpu)
      askHairGpu(now);
    else
      launchHair(now);
  }
  else
    m_gpuHairs.clear();
  return wrote;
}

std::vector<std::pair<const void*, double>> Cloth::drapeKey(const Job& job) const
{
  std::vector<std::pair<const void*, double>> out(job.drapes.size(), {nullptr, 0.0});
  for(size_t k = 0; k < job.drapes.size(); k++)
  {
    const int mesh = job.drapes[k].mesh;
    if(!m_draped.count(mesh))
      continue;
    const dson::TargetPtr drape = m_morphs.cpuTarget(clothChannel(mesh), mesh);
    if(!drape)
      continue;
    for(const auto& [target, weight] : m_morphs.activeTargets(mesh))
      if(target.get() == drape.get() && weight != 0)
        out[k] = {target.get(), weight};
  }
  return out;
}

std::vector<std::vector<float>> Cloth::drapedShapes(const Job& job) const
{
  std::vector<std::vector<float>> out(job.bodies.size());
  const auto                      key = drapeKey(job);
  for(size_t k = 0; k < job.drapes.size(); k++)
  {
    const Job::Drape& d = job.drapes[k];
    if(!key[k].first || d.slot >= job.bodies.size())
      continue;
    const cloth::Surface& s    = job.bodies[d.slot];
    std::vector<float>    rest = m_morphs.morphedCage(d.mesh);
    if(s.skinned() && rest.size() == s.restLocal.size())
      out[d.slot] = std::move(rest);
    else if(!s.skinned() && rest.size() == s.posed.size())
      out[d.slot] = transformPoints(inverse(d.back), rest);
  }
  return out;
}

// FV_HAIR_DUMP=<dir> (a diagnostic, with FV_HAIR_CPU=1): every few seconds dynamic hair steps, its
// simulated points and each collider as its field met it, in the job's space, as .obj files there
void Cloth::dumpHair() const
{
#pragma warning(suppress : 4996)  // getenv: a diagnostic
  const char* dir = std::getenv("FV_HAIR_DUMP");
  if(!dir || !*dir || !m_liveHair || !m_liveHair->job
     || std::none_of(m_liveHair->hairs.begin(), m_liveHair->hairs.end(), [](const LiveHair::Hair& h) { return h.sim != nullptr; }))
    return;
  const LiveHair& L = *m_liveHair;
  const Job&      job = *L.job;
  // a folder a figure (its scene's names and node numbers can be another's)
  const std::filesystem::path out = std::filesystem::path(dir) / ("cloth_" + std::to_string(reinterpret_cast<uintptr_t>(this)));
  std::error_code             ec;
  std::filesystem::create_directories(out, ec);
  {
    std::ofstream f(out / "hair.obj");
    f << "# offset " << L.offset << "\n";
    // the simulated points alone, root first a strand at a time
    for(const LiveHair::Hair& h : L.hairs)
    {
      if(!h.sim)
        continue;
      const std::vector<float> p = h.sim->points();
      for(size_t i = 0; i + 2 < p.size(); i += 3)
        f << "v " << p[i] << ' ' << p[i + 1] << ' ' << p[i + 2] << "\n";
    }
  }
  {
    // the field's distance at each point, as the steps met it, and its hair's name
    std::ofstream f(out / "hair_field.txt");
    for(const LiveHair::Hair& h : L.hairs)
    {
      if(!h.sim)
        continue;
      f << "# hair " << m_scene.meshes[size_t(h.mesh)].name << " points " << h.sim->simulated().size() << "\n";
      const std::vector<float> p = h.sim->points();
      for(size_t i = 0; i + 2 < p.size(); i += 3)
        f << (L.field ? L.field->distanceAt({p[i], p[i + 1], p[i + 2]}) : DistanceField::kUnset) << "\n";
    }
  }
  const auto bones  = currentBones(job);
  const auto shapes = drapedShapes(job);
  for(size_t slot = 0; slot < job.bodies.size(); slot++)
  {
    const cloth::Surface s = shownAt(job.bodies[slot], slot < shapes.size() ? shapes[slot] : std::vector<float>{},
                                     slot < bones.size() ? &bones[slot] : nullptr);
    const int   mesh = slot < job.slotMesh.size() ? job.slotMesh[slot] : -1;
    std::string name = mesh >= 0 && size_t(mesh) < m_scene.meshes.size() ? m_scene.meshes[size_t(mesh)].name : "unskinned";
    for(char& c : name)
      if(!std::isalnum(static_cast<unsigned char>(c)))
        c = '_';
    std::ofstream f(out / ("collider_" + std::to_string(slot) + "_" + name + (slot < shapes.size() && !shapes[slot].empty() ? "_draped" : "") + ".obj"));
    f << "# layer " << (s.layer.empty() ? -1 : int(s.layer[0])) << " tris " << s.tris.size() / 3 << " capsules " << s.capsules.size() << "\n";
    for(size_t i = 0; i + 2 < s.posed.size(); i += 3)
      f << "v " << s.posed[i] << ' ' << s.posed[i + 1] << ' ' << s.posed[i + 2] << "\n";
    for(size_t t = 0; t + 2 < s.tris.size(); t += 3)
      if(s.collide.empty() || (s.collide[s.tris[t]] && s.collide[s.tris[t + 1]] && s.collide[s.tris[t + 2]]))
        f << "f " << s.tris[t] + 1 << ' ' << s.tris[t + 1] + 1 << ' ' << s.tris[t + 2] + 1 << "\n";
  }
}

void Cloth::startHairSettle()
{
  m_hairWaiting = false;
  if(m_hairGen != m_gen || !m_enabled || !m_hairSnapshot)
  {
    m_hairSnapshot.reset();
    return;
  }
  const std::shared_ptr<Job> job    = m_hairSnapshot;
  const auto                 shapes = drapedShapes(*job);
  std::vector<cloth::Surface> bodies;
  bodies.reserve(job->bodies.size());
  for(size_t slot = 0; slot < job->bodies.size(); slot++)
    bodies.push_back(slot < shapes.size() && !shapes[slot].empty() ? shownAt(job->bodies[slot], shapes[slot], nullptr) : job->bodies[slot]);
  m_hairStale = std::make_shared<std::atomic<bool>>(false);
  m_hairJob   = jobs::pool().submit([job, bodies = std::move(bodies), stale = m_hairStale] {
    timing::Scope       t("dforce: hair settle");
    hair::StrandOptions opts;
    opts.cancelled = [stale] { return stale->load(); };
    std::vector<std::vector<float>> out;
    // one only dynamic hair moves has no settle: an empty place
    for(const Job::Hair& h : job->hairs)
      out.push_back(h.settles ? hair::settle(h.strands, bodies, opts) : std::vector<float>{});
    return out;
  });
  m_version++;
}

void Cloth::askHairGpu(std::chrono::steady_clock::time_point now)
{
  LiveHair&  L         = *m_liveHair;
  const auto worlds    = m_scene.worlds();
  const auto nodeOf    = nodeOfMesh(m_scene);
  const Mat4 rootWorld = m_root >= 0 && size_t(m_root) < worlds.size() ? worlds[size_t(m_root)] : Mat4{};
  const Mat4 fromRoot  = inverse(rootWorld);
  const Mat4 placed    = m_placed * rootWorld;
  const auto gravity   = currentGravity();
  // what moves it: a bone under a hair, the hair's place, the figure in the world, which way is down
  bool                  moved = !samePlace(placed, L.placed) || !sameGravity(gravity, L.gravity);
  std::vector<SkinPose> poses;
  std::vector<Mat4>     tos;
  for(LiveHair::Hair& h : L.hairs)
  {
    SkinPose   pose = m_scene.meshes[size_t(h.mesh)].skinned() ? currentSkin(m_scene, worlds, nodeOf, h.mesh) : h.pose;
    const Mat4 to   = fromRoot * (nodeOf[size_t(h.mesh)] >= 0 ? worlds[size_t(nodeOf[size_t(h.mesh)])] : Mat4{});
    moved           = moved || !samePose(pose.bones, h.pose.bones) || !samePlace(to, h.to);
    poses.push_back(std::move(pose));
    tos.push_back(to);
  }
  // a garment draped, let go or stepped since the grid was baked: the hair meets another shape, so it moves
  if(L.job && L.field && drapeKey(*L.job) != L.fieldDrapes)
    moved = true;
  // At rest once nothing has moved it for as long as its swing takes to die down at its damping (its speed
  // to a hundredth), and a second: the GPU's points aren't read back to count them still
  const float damping = std::clamp(m_hairOptions.damping, 0.001f, 1.f);
  const float settles = std::clamp(std::log(0.01f) / (60.f * std::log(1.f - std::min(damping, 0.999f))), 1.f, 8.f) + 1.f;
  if(moved)
  {
    L.stillSince = now;
    if(!L.awake)
    {
      L.awake = true;
      m_version++;
    }
  }
  const bool wasAwake = L.awake;
  if(L.awake && std::chrono::duration<float>(now - L.stillSince).count() >= settles)
  {
    L.awake = false;
    m_version++;
  }
  // the bone the grid rides: the one that carries most of the first hair (its head), found once
  if(L.followBone == -2 && !L.hairs.empty())
  {
    L.followBone         = -1;
    const CageSkin& skin = L.hairs.front().skin;
    std::vector<double> held;
    for(size_t k = 0; k < skin.index.size() && k < skin.weight.size(); k++)
    {
      if(skin.index[k] >= held.size())
        held.resize(size_t(skin.index[k]) + 1, 0.0);
      held[skin.index[k]] += skin.weight[k];
    }
    double most = 0;
    for(size_t b = 0; b < held.size(); b++)
      if(held[b] > most)
      {
        most         = held[b];
        L.followBone = int(b);
      }
  }
  // that bone's skin matrix now (rest to the mesh's space as posed), the identity for a hair the mesh's
  // own place carries
  Mat4 follow;
  if(L.followBone >= 0 && !poses.empty() && size_t(L.followBone) < poses.front().bones.size())
  {
    const std::vector<Mat4> S = skinMatrices(poses.front());
    if(size_t(L.followBone) < S.size())
      follow = S[size_t(L.followBone)];
  }
  // the colliders' grid made again at a new pose of theirs, on the pool, in the hairs' mesh's space
  if(L.baking.valid() && L.baking.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
  {
    try
    {
      L.field = L.baking.get();
    }
    catch(const std::exception&)
    {
    }
    L.fieldBones  = std::move(L.bakingBones);
    L.fieldDrapes = std::move(L.bakingDrapes);
    L.fieldFollow = L.bakingFollow;
    L.bakedAt     = now;
    if(L.field)
    {
      auto g      = std::make_shared<hair::GpuField>();
      g->distance = L.field->grid();
      g->origin   = {L.field->origin().x, L.field->origin().y, L.field->origin().z};
      g->cell     = L.field->cell();
      g->size     = L.field->size();
      for(LiveHair::Hair& h : L.hairs)
        h.gpuField = g;
    }
  }
  if(L.awake && L.job && L.hi.x > L.lo.x && !L.hairs.empty())
  {
    std::vector<std::vector<Mat4>> bones = currentBones(*L.job);
    auto                           drapes = drapeKey(*L.job);
    bool                           same   = L.field && bones.size() == L.fieldBones.size() && drapes == L.fieldDrapes;
    for(size_t k = 0; same && k < bones.size(); k++)
      same = samePose(bones[k], L.fieldBones[k]);
    // the bones held still since last frame: the last grid for this pose, at once
    bool still = bones.size() == L.lastBones.size();
    for(size_t k = 0; still && k < bones.size(); k++)
      still = samePose(bones[k], L.lastBones[k]);
    L.lastBones    = bones;
    const bool due = !L.field || still || std::chrono::duration<float>(now - L.bakedAt).count() >= kHairBakeGap;
    if(!same && due && !L.baking.valid())
    {
      // in the first hair's mesh's space (a figure's hairs hang from its root: they share it)
      const Mat4 back = inverse(tos[0]);
      L.bakingBones   = bones;
      L.bakingFollow  = follow;
      L.bakingDrapes  = std::move(drapes);
      L.baking        = jobs::pool().submit([job = L.job, bones = std::move(bones), offset = L.offset, lo = L.lo, hi = L.hi, back,
                                      shapes = drapedShapes(*L.job)] {
        timing::Accum               t("dforce: dynamic hair, the colliders' grid for the GPU");
        std::vector<cloth::Surface> at;
        at.reserve(job->bodies.size());
        for(size_t slot = 0; slot < job->bodies.size(); slot++)
        {
          cloth::Surface s = shownAt(job->bodies[slot], slot < shapes.size() ? shapes[slot] : std::vector<float>{},
                                     slot < bones.size() ? &bones[slot] : nullptr);
          s.posed          = transformPoints(back, s.posed);
          at.push_back(std::move(s));
        }
        P3 a{1e30f, 1e30f, 1e30f}, b{-1e30f, -1e30f, -1e30f};
        for(int c = 0; c < 8; c++)
        {
          const Vec3 corner = back.transformPoint({c & 1 ? hi.x : lo.x, c & 2 ? hi.y : lo.y, c & 4 ? hi.z : lo.z});
          a = {std::min(a.x, float(corner.x)), std::min(a.y, float(corner.y)), std::min(a.z, float(corner.z))};
          b = {std::max(b.x, float(corner.x)), std::max(b.y, float(corner.y)), std::max(b.z, float(corner.z))};
        }
        return std::make_shared<const DistanceField>(at, offset, a, b);
      });
    }
  }
  const float seconds = std::clamp(std::chrono::duration<float>(now - L.last).count(), 0.f, kHairMaxStep);
  const Mat4  carry   = inverse(placed) * L.placed;
  m_gpuHairs.clear();
  for(size_t k = 0; k < L.hairs.size(); k++)
  {
    LiveHair::Hair& h = L.hairs[k];
    GpuHair         g;
    g.mesh      = h.mesh;
    g.tables    = h.gpuTables;
    g.field     = h.gpuField;
    g.seconds   = seconds;
    g.stiffness = m_hairOptions.stiffness;
    g.damping   = m_hairOptions.damping;
    g.cling     = m_hairOptions.cling;
    g.awake     = L.awake;
    // the grid as baked, carried since by the bone the hair rides: a point now is where it was then
    // relative to that bone (the bone's skin then, after its inverse now)
    g.fieldFrom = h.gpuField ? L.fieldFollow * inverse(follow) : Mat4{};
    // the carry and gravity in the mesh's space: what stood still in the world, there
    const Mat4 back = inverse(tos[k]);
    g.carry         = back * carry * h.to;
    const Vec3 down = Vec3{back.e[0] * gravity[0] + back.e[4] * gravity[1] + back.e[8] * gravity[2],
                           back.e[1] * gravity[0] + back.e[5] * gravity[1] + back.e[9] * gravity[2],
                           back.e[2] * gravity[0] + back.e[6] * gravity[1] + back.e[10] * gravity[2]};
    g.gravity       = {float(down.x), float(down.y), float(down.z)};
    m_gpuHairs.push_back(std::move(g));
    h.pose = std::move(poses[k]);
    h.to   = tos[k];
  }
  // a step asked whenever it moves, and once as it comes to rest
  if(L.awake || wasAwake)
    m_gpuSerial++;
  for(GpuHair& g : m_gpuHairs)
    g.serial = m_gpuSerial;
  L.placed  = placed;
  L.gravity = gravity;
  L.last    = now;
}

}  // namespace fv::physics
