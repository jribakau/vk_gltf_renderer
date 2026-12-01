/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

//
// FvHost: imported models, clips, GLB export, and the scene file (scene.state, scene.restore).
//

#include "fv_host_impl.hpp"

//--------------------------------------------------------------------------------------------------
// Imported models and animation

Json FvHost::Impl::importModel(const std::string& path, std::function<void(std::shared_ptr<Prop>)> then, std::string id, Json place)
{
  const uint64_t    jobId      = ++jobs;
  const uint64_t    generation = loadGeneration;
  const std::string label      = "Loading " + utf8Of(pathOf(path).filename());
  job(jobId, {{"label", label}, {"state", "running"}});
  loaders.spawn([this, path, jobId, label, generation, then = std::move(then), id = std::move(id), place = std::move(place)] {
    auto        model = std::make_shared<tinygltf::Model>();
    std::string error;
    if(!fv::composer::readModelFile(pathOf(path), *model, error))
    {
      job(jobId, {{"label", label}, {"state", "failed"}, {"error", error}});
      notice("Could not open " + utf8Of(pathOf(path).filename()) + ": " + error, "error");
      return;
    }
    post([this, model, path, jobId, label, generation, then, id, place] {
      if(generation != loadGeneration)
      {
        job(jobId, {{"label", label}, {"state", "done"}});
        return;
      }
      {
        const uint64_t    bytes     = geometryBytes(*model, *renderer);
        const std::string shortfall = renderer->geometryShortfall(bytes);
        renderer->admitGeometry(bytes);
        if(!shortfall.empty())
          notice(utf8Of(pathOf(path).filename()) + " came in past GPU memory: " + shortfall);
      }
      std::string ext = pathOf(path).extension().string();
      std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::toupper(c)); });
      auto p    = addProp(PropKind::eModel, utf8Of(pathOf(path).stem()), id);
      p->model  = model;
      p->path   = path;
      p->format = ext == ".OBJ" ? "OBJ" : "glTF";
      placeProp(*p, place);
      requestCompose("Adding " + p->name, [this, p, jobId, label, then, restored = !id.empty()] {
        if(!findProp(p->id))
        {
          job(jobId, {{"label", label}, {"state", "done"}});
          return;
        }
        job(jobId, {{"label", label}, {"state", "done"}, {"prop", p->id}, {"figure", p->id}});
        selectProp(p->id);
        if(then)
          then(p);
        else if(!restored)
          recordAdded(p, "Add " + p->name);
      });
    });
  });
  return {{"job", jobId}};
}

int FvHost::Impl::clipNumber(const std::string& prop, int index)
{
  const auto [it, added] = clipNumbers.try_emplace({prop, index}, nextClip);
  if(added)
    nextClip++;
  return it->second;
}

rs::ClipId FvHost::Impl::clipOf(int number) const
{
  for(const auto& [key, n] : clipNumbers)
    if(n == number)
      if(const auto p = findProp(key.first); p && key.second >= 0 && key.second < int(p->imported.clips.size()))
        return p->imported.clips[size_t(key.second)];
  return {};
}

Loaded* FvHost::Impl::figureClipOf(int number) const
{
  if(number < 0)
    return nullptr;
  for(const auto& p : props)
    if(p->figure && p->figure->animation && p->figure->animation->number == number)
      return p->figure.get();
  return nullptr;
}

std::vector<int> FvHost::Impl::clipOrder() const
{
  std::vector<int> out;
  for(const auto& p : props)
  {
    for(int i = 0; i < int(p->imported.clips.size()); i++)
      if(!p->imported.clips[size_t(i)].isNone())
        if(const auto it = clipNumbers.find({p->id, i}); it != clipNumbers.end())
          out.push_back(it->second);
    if(p->figure && p->figure->animation)
      out.push_back(p->figure->animation->number);
  }
  return out;
}

// The clips in the scene by their numbers, which stay theirs while their prop is here (D4), each with
// the prop it came with, in display order, a model's own (`kind` "clip") or a DAZ animation opened onto
// a figure ("figure"); and where playback is (`current` null without clips).
Json FvHost::Impl::animationTopic()
{
  Json                    clips = Json::object();
  const AnimationControl& ctrl  = renderer->editAnimationControl();
  Json                    out   = {{"clips", clips}, {"current", nullptr},  {"playing", false},
                                   {"time", 0.0},    {"speed", ctrl.speed}, {"loop", ctrl.loop}};
  if(!renderer->feedsHostScene())
    return out;
  const rs::RetainedScene& scene = renderer->hostScene();
  int                      order = 0;
  for(const auto& p : props)
  {
    for(int i = 0; i < int(p->imported.clips.size()); i++)
    {
      const rs::ClipRecord* clip = scene.clip(p->imported.clips[size_t(i)]);
      if(!clip)
        continue;
      const std::array<float, 2> range  = clip->range();
      const int                  number = clipNumber(p->id, i);
      clips[std::to_string(number)] = {{"name", clip->name.empty() ? "Clip " + std::to_string(order + 1) : clip->name},
                                       {"duration", std::max(0.f, range[1] - range[0])},
                                       {"order", order++},
                                       {"prop", p->id},
                                       {"kind", "clip"}};
    }
    if(p->figure && p->figure->animation)
    {
      const FigureAnimation& a = *p->figure->animation;
      clips[std::to_string(a.number)] = {{"name", a.name}, {"duration", a.clip.duration}, {"order", order++}, {"prop", p->id}, {"kind", "figure"}};
      if(a.vam)
      {
        Json others = Json::array();
        for(const fv::physics::vam::Clip& c : a.vam->person().clips)
          others.push_back({{"name", c.name}, {"duration", c.length}});
        Json vam                                 = a.source;
        vam["clips"]                             = std::move(others);
        clips[std::to_string(a.number)]["vam"] = std::move(vam);
      }
    }
  }
  out["clips"] = clips;
  if(currentClip >= 0 && clips.contains(std::to_string(currentClip)))
  {
    const Loaded* figure = figureClipOf(currentClip);
    out["current"]       = currentClip;
    out["playing"]       = ctrl.play;
    out["time"]          = std::round((figure ? figure->animation->time : renderer->hostClipTime()) * 1000.f) / 1000.0;
  }
  return out;
}

void FvHost::Impl::publishAnimation(bool force)
{
  const auto now = std::chrono::steady_clock::now();
  if(!force && now - animationAt < 100ms)
    return;
  animationAt = now;
  Json topic  = animationTopic();
  if(!force && topic == lastAnimation)
    return;
  lastAnimation = topic;
  protocol->events().snapshot("animation", std::move(topic));
}

Json FvHost::Impl::animationCommand(const std::string& cmd, const Json& args)
{
  AnimationControl&      ctrl  = renderer->editAnimationControl();
  const std::vector<int> order = clipOrder();
  if(order.empty())
    throw std::runtime_error("nothing in the scene has animations");
  // the clip a command acts on: the current one, else the first; the figure it is the animation of
  const auto current = [&] {
    if(!clipExists(currentClip))
    {
      currentClip = order.front();
      renderer->setHostClip(clipOf(currentClip));
    }
    return figureClipOf(currentClip);
  };
  // a figure's animation, sampled again and sent whole at the next frame
  const auto again = [](Loaded* f) {
    if(!f)
      return;
    f->animation->dirty = true;
    std::fill(f->animation->applied.begin(), f->animation->applied.end(), std::numeric_limits<double>::quiet_NaN());
  };
  if(cmd == "select")
  {
    const int clip = args.at("clip").get<int>();
    if(!clipExists(clip))
      throw std::runtime_error("no such clip");
    currentClip = clip;
    // none for a figure's animation, which plays on its own: no model's clip under it
    renderer->setHostClip(clipOf(clip));
    ctrl.play = args.value("play", true);
    if(Loaded* f = figureClipOf(clip))
    {
      f->animation->time      = 0;
      f->animation->vamBegins = true;
      again(f);
    }
    else
    {
      ctrl.reset   = true;
      ctrl.runOnce = !ctrl.play;
    }
  }
  else if(cmd == "play")
  {
    // playing from the end starts over
    if(Loaded* f = current())
    {
      if(f->animation->time >= f->animation->clip.duration - 1e-3f && !ctrl.loop)
      {
        f->animation->time      = 0;
        f->animation->vamBegins = true;
      }
      again(f);
    }
    else if(renderer->hostClipTime() >= renderer->hostClipDuration() - 1e-3f && !ctrl.loop)
      ctrl.reset = true;
    ctrl.play = true;
  }
  else if(cmd == "pause")
  {
    ctrl.play = false;
    again(figureClipOf(currentClip));
  }
  else if(cmd == "stop")
  {
    ctrl.play = false;
    // a figure goes back to the pose its animation found; a model's clip to its start
    if(Loaded* f = figureClipOf(currentClip))
    {
      f->animation->time = 0;
      restoreBeforeAnimation(*f);
    }
    else
      ctrl.reset = true;
  }
  else if(cmd == "seek")
  {
    if(Loaded* f = current())
    {
      f->animation->time      = std::clamp(args.at("time").get<float>(), 0.f, f->animation->clip.duration);
      f->animation->vamBegins = false;
      if(f->animation->vam)
        f->animation->vam->jump();
      ctrl.play = false;
      again(f);
    }
    else
      renderer->seekHostClip(args.at("time").get<float>());
  }
  else if(cmd == "remove")
  {
    Loaded* f = figureClipOf(args.at("clip").get<int>());
    if(!f)
      throw std::runtime_error("only an animation opened onto a figure can be removed");
    dropAnimation(*f);
  }
  else if(cmd == "speed")
    ctrl.speed = std::clamp(args.at("speed").get<float>(), 0.f, 100.f);
  else if(cmd == "loop")
    ctrl.loop = args.at("loop").get<bool>();
  publishAnimation(true);
  return {{"ok", true}};
}

void FvHost::Impl::holdAnimation(Prop& prop, fv::pose::PoseClip clip, const std::string& rel, bool play, Json source,
                                 std::shared_ptr<fv::physics::vam::Player> vam)
{
  Loaded& f = *prop.figure;
  if(clip.channels.empty() && !vam)
    throw std::runtime_error(fileStem(rel) + ": nothing in this animation matches " + prop.name + ".");
  if(f.animation)
    dropAnimation(f);
  FigureAnimation a;
  a.number = nextClip++;
  a.name   = fileStem(rel);
  a.rel    = rel;
  a.source = std::move(source);
  a.clip   = std::move(clip);
  a.vam    = std::move(vam);
  a.time   = play ? 0.f : a.clip.duration;
  // what each channel is now, to go back to
  for(const fv::pose::PoseClip::Channel& c : a.clip.channels)
  {
    const fv::pose::PoseBone* pb = c.target.kind == fv::pose::PresetTarget::Kind::eBone ? f.fig->pose->get(c.target.bone) : nullptr;
    a.before.push_back(pb                ? pb->posed(c.target.channel, fv::pose::axisIndex(c.target.axis)) :
                       f.fig->morphs ? f.fig->morphs->get(c.target.name) :
                                       0.0);
  }
  a.applied.assign(a.clip.channels.size(), std::numeric_limits<double>::quiet_NaN());
  f.animation = std::move(a);
  currentClip = f.animation->number;
  renderer->setHostClip({});
  renderer->editAnimationControl().play = play;
  publishAnimation(true);
  // no step of the history, but the scene the crash copy keeps
  noteRecovery();
}

Json FvHost::Impl::holdGait(Prop& prop, fv::pose::Gait gait, Json resume)
{
  if(!prop.figure || !prop.figure->fig->pose)
    throw std::runtime_error("a gait is for a DAZ figure: select one first");
  const std::optional<fv::pose::GaitRig> rig = fv::pose::GaitRig::of(*prop.figure->fig->pose);
  if(!rig)
    throw std::runtime_error(prop.name + " has no hip, thighs, shins and feet to walk on");
  // a key a frame at 30 frames a second, as DAZ Studio keys an animation
  constexpr double kGaitFps = 30.0;
  const std::string id(fv::pose::gaitId(gait));
  holdAnimation(prop, rig->clip(gait, kGaitFps), "fv:gait/" + id, resume.is_object() ? resume.value("playing", false) : true, {{"gait", id}});
  FigureAnimation& a = *prop.figure->animation;
  a.name             = std::string(fv::pose::gaitLabel(gait));
  if(resume.is_object())
    resumeAnimation(a, resume);
  else
  {
    // a loop: it plays round until paused
    renderer->editAnimationControl().loop = true;
    publishAnimation(true);
  }
  return {{"ok", true}, {"clip", a.number}, {"duration", a.clip.duration}};
}

void FvHost::Impl::resumeAnimation(FigureAnimation& a, const Json& resume)
{
  // as the scene file has it: where it was, and the pose it found where that isn't the one the figure
  // came back in
  a.time            = std::clamp(resume.value("time", a.time), 0.f, a.clip.duration);
  a.dirty           = true;
  const Json before = resume.value("before", Json::object());
  const Json bones = before.value("bones", Json::object()), dials = before.value("dials", Json::object());
  for(size_t i = 0; i < a.clip.channels.size(); i++)
  {
    const fv::pose::PresetTarget& t    = a.clip.channels[i].target;
    const Json&                   from = t.kind == fv::pose::PresetTarget::Kind::eBone ? bones : dials;
    if(const auto it = from.find(animationKey(t)); it != from.end() && it->is_number())
      a.before[i] = it->get<double>();
  }
  publishAnimation(true);
}

std::string FvHost::Impl::animationKey(const fv::pose::PresetTarget& t)
{
  return t.kind == fv::pose::PresetTarget::Kind::eBone ? t.bone + "/" + fv::pose::kindName(t.channel) + "/" + t.axis : t.name;
}

// The file it came from, where it is, whether it plays, and the pose it found (what Stop and Remove
// put back) where that isn't what the figure shows: the scene file's pose is the one shown, which is
// where a figure comes back before its animation is on it again.
Json FvHost::Impl::animationState(const Loaded& f)
{
  const FigureAnimation& a     = *f.animation;
  Json                   out   = a.source;
  Json                   bones = Json::object(), dials = Json::object();
  for(size_t i = 0; i < a.clip.channels.size(); i++)
  {
    const fv::pose::PresetTarget& t = a.clip.channels[i].target;
    if(t.kind == fv::pose::PresetTarget::Kind::eBone)
    {
      if(const fv::pose::PoseBone* pb = f.fig->pose ? f.fig->pose->get(t.bone) : nullptr;
         pb && std::abs(a.before[i] - pb->posed(t.channel, fv::pose::axisIndex(t.axis))) > 1e-6)
        bones[animationKey(t)] = std::round(a.before[i] * 1e5) / 1e5;
    }
    else if(f.fig->morphs && std::abs(a.before[i] - f.fig->morphs->get(t.name)) > 1e-6)
      dials[t.name] = std::round(a.before[i] * 1e5) / 1e5;
  }
  out["time"]    = std::round(a.time * 1e3) / 1e3;
  out["playing"] = currentClip == a.number && renderer->editAnimationControl().play;
  out["before"]  = {{"bones", bones}, {"dials", dials}};
  return out;
}

void FvHost::Impl::restoreBeforeAnimation(Loaded& f)
{
  if(!f.animation || !f.fig->pose)
    return;
  FigureAnimation&                            a = *f.animation;
  if(a.vam && f.physics)
  {
    f.physics->drive({});
    a.vamBegins = true;
  }
  std::vector<fv::pose::ChannelValue>         bones;
  std::vector<std::pair<std::string, double>> dials;
  for(size_t i = 0; i < a.clip.channels.size(); i++)
  {
    const fv::pose::PresetTarget& t = a.clip.channels[i].target;
    if(t.kind == fv::pose::PresetTarget::Kind::eBone)
      bones.push_back({t.bone, t.channel, t.axis, a.before[i]});
    else
      dials.emplace_back(t.name, a.before[i]);
  }
  f.fig->pose->setMany(bones);
  if(f.fig->morphs && !dials.empty())
    f.fig->morphs->setMany(dials);
  std::fill(a.applied.begin(), a.applied.end(), std::numeric_limits<double>::quiet_NaN());
  a.dirty = false;
  protocol->events().snapshot("pose/" + f.id, poseSnapshot(f));
}

void FvHost::Impl::dropAnimation(Loaded& f)
{
  if(!f.animation)
    return;
  restoreBeforeAnimation(f);
  const int number = f.animation->number;
  f.animation.reset();
  noteRecovery();
  if(currentClip == number)
  {
    const std::vector<int> order = clipOrder();
    currentClip                  = order.empty() ? -1 : order.front();
    renderer->setHostClip(clipOf(currentClip));
    if(Loaded* next = figureClipOf(currentClip))
      next->animation->dirty = true;
    renderer->editAnimationControl().play = false;
  }
  publishAnimation(true);
}

void FvHost::Impl::applyFigureAnimation()
{
  const auto now = std::chrono::steady_clock::now();
  // the time since the last frame, at most a quarter of a second: a frame that stalled doesn't jump
  const float dt       = std::min(0.25f, std::chrono::duration<float>(now - figureAnimationFrame).count());
  figureAnimationFrame = now;
  Loaded* f            = figureClipOf(currentClip);
  if(!f || !f->fig->pose)
    return;
  FigureAnimation&  a    = *f->animation;
  AnimationControl& ctrl = renderer->editAnimationControl();
  if(ctrl.play)
  {
    // in Physics mode, by the time the ragdoll simulates: a slow frame slows both alike, or the clip
    // would run ahead of the body
    const bool  ragdoll = f->physics && f->physics->settings().on;
    const float step    = ragdoll ? std::min(dt, float(f->physics->maxFrame())) : dt;
    a.time += step * ctrl.speed;
    const float end = a.clip.duration;
    if(a.time >= end)
    {
      if(ctrl.loop && end > 0)
        a.time = std::fmod(a.time, end);
      else
      {
        a.time    = end;
        ctrl.play = false;
      }
    }
    a.dirty = true;
  }
  if(!a.dirty)
    return;
  a.dirty = false;
  std::vector<fv::pose::ChannelValue>         bones;
  std::vector<std::pair<std::string, double>> dials;
  for(size_t i = 0; i < a.clip.channels.size(); i++)
  {
    const fv::pose::PoseClip::Channel& c     = a.clip.channels[i];
    const double                       value = fv::pose::sample(c, a.time);
    if(value == a.applied[i])
      continue;
    a.applied[i] = value;
    if(c.target.kind == fv::pose::PresetTarget::Kind::eBone)
      bones.push_back({c.target.bone, c.target.channel, c.target.axis, value});
    else
      dials.emplace_back(c.target.name, value);
  }
  // as a pose preset sets them: the bones, then the dials; the figure's pump this frame takes it on
  if(!bones.empty())
    f->fig->pose->setMany(bones);
  if(f->fig->morphs && !dials.empty())
    f->fig->morphs->setMany(dials);
  if(a.vam)
    driveVam(*f);
  // the Pose tab's sliders: ten times a second while it plays, and where it stopped
  if(!ctrl.play || now - a.posePublished >= std::chrono::milliseconds(100))
  {
    a.posePublished = now;
    protocol->events().snapshot("pose/" + f->id, poseSnapshot(*f));
  }
}

// A prop as a GLB for other tools, as it stands. A figure: pose, dials, worn items and material
// edits; the glTF is built here (the scene belongs to this thread), composing the textures, which
// takes the time, and writing the file run on a worker. A model: its file's contents with its
// material edits. {scene: true}: everything in the scene, as the renderer has it, but the sun.
// The file's model with its material edits laid over its own materials, as FvMaterials::writeModel
// lays them over the scene's: its textures stay the file's own.
tinygltf::Model FvHost::Impl::editedModel(const Prop& p) const
{
  tinygltf::Model copy = *p.model;
  for(size_t i = 0; p.materials && i < copy.materials.size(); i++)
    if(const fv::mat::Edits* edits = p.materials->modelEdits(int(i)))
      copy.materials[i] = fv::model::editedMaterial(copy.materials[i], *edits);
  for(const char* ext : fv::model::kEditedExtensions)
    if(std::any_of(copy.materials.begin(), copy.materials.end(), [&](const tinygltf::Material& m) { return m.extensions.count(ext) > 0; })
       && std::find(copy.extensionsUsed.begin(), copy.extensionsUsed.end(), ext) == copy.extensionsUsed.end())
      copy.extensionsUsed.push_back(ext);
  return copy;
}

// The scene as a file (D21: what the renderer draws, FV extensions and all), built fresh from the
// props rather than copied from the renderer's scene: figures built again with the live options (so
// their dialled vertices and binds agree, and what was taken off is not there, while a hidden item
// stays, marked hidden); models with their material edits; cameras at their current lens; lights
// at their own intensity, a hidden one's root marked hidden; no sun of the host's; the sky. What the
// composer can't carry over is stripped, with a notice. The figures are built here, on the app
// thread: a worker would race the dials, which change their meshes in place on this thread.
// glTF skins linearly with four influences a vertex, after subdividing: an export of a figure whose file
// asks for more says its posed joints will not look as they do here
void FvHost::Impl::noticeLinearExport(const Loaded& f)
{
  for(const fv::Mesh& m : f.fig->loaded.scene.meshes)
    if(m.skinned() && (m.skin.dualQuat > 0 || !m.skin.dualQuatShare.empty() || !m.skin.skinIndex8.empty()))
    {
      notice("Export: glTF skins linearly with four influences a vertex, after subdividing, so posed shoulders, elbows and "
             "twisted forearms won't look as they do here");
      return;
    }
}

// A figure's drawn vertices as its morphs have them: the GPU makes those of the meshes it refines
// from their cages, and the CPU's stay as loaded until something reads them (MorphSet::cageOnly)
void FvHost::Impl::catchUpDrawn(Loaded& f)
{
  if(f.fig->morphs)
    f.fig->morphs->catchUp();
}

Json FvHost::Impl::exportScene(const std::string& path)
{
  if(props.empty())
    throw std::runtime_error("The scene is empty: there is nothing to export.");
  fv::timing::Scope                                  timeExport("export scene");
  std::vector<std::optional<fv::build::BuildResult>> builds(props.size());
  std::vector<std::optional<tinygltf::Model>>        models(props.size());
  std::vector<fv::composer::Part>                    parts(props.size());
  for(size_t i = 0; i < props.size(); i++)
  {
    const Prop&              p     = *props[i];
    const tinygltf::Model*   model = nullptr;
    if(Loaded* f = p.figure.get())
    {
      noticeLinearExport(*f);
      catchUpDrawn(*f);
      builds[i] = fv::build::buildGltf(f->fig->loaded.scene, f->fig->loaded.root, buildOptionsOf(*f, skinMode.load(), solidGlass.load()));
      model     = &builds[i]->model;
    }
    else if(p.model)
      model = &models[i].emplace(editedModel(p));
    parts[i] = partOf(i, model, true);
  }
  std::vector<fv::composer::Placed> placed;
  tinygltf::Model                   scene = fv::composer::compose(parts, placed);
  for(const std::string& stripped : fv::composer::stripForFile(scene))
    notice("Export: " + stripped, "warning");
  renderer->writeEnvironmentSky(scene, pathOf(path));
  // tinygltf writes extensionsUsed as it is: what the sky added, and nothing stripped
  tinygltf::utils::syncExtensionsUsed(scene);
  std::string error;
  if(!fv::composer::packForGlb(scene, error))
    throw std::runtime_error(error);
  tinygltf::TinyGLTF writer;
  if(!writer.WriteGltfSceneToFile(&scene, utf8Of(pathOf(path)), false, true, false, true))
    throw std::runtime_error("could not write " + path);
  notice("Exported " + utf8Of(pathOf(path).filename()), "info");
  return {{"ok", true}};
}

Json FvHost::Impl::exportGlb(const Json& args)
{
  const std::string path = args.at("path").get<std::string>();
  if(args.value("scene", false))
    return exportScene(path);
  const auto prop = propArg(args);
  if(!prop || (!prop->figure && !prop->model))
    throw std::runtime_error("Select a figure or a model to export.");
  if(prop->model)
  {
    tinygltf::Model copy = editedModel(*prop);
    std::string     error;
    if(!fv::composer::packForGlb(copy, error))
      throw std::runtime_error(error);
    tinygltf::TinyGLTF writer;
    if(!writer.WriteGltfSceneToFile(&copy, utf8Of(pathOf(path)), false, true, false, true))
      throw std::runtime_error("could not write " + path);
    notice("Exported " + utf8Of(pathOf(path).filename()), "info");
    return {{"ok", true}};
  }
  const auto&                        figure = prop->figure;
  noticeLinearExport(*figure);
  catchUpDrawn(*figure);
  std::shared_ptr<fv::dson::Library> lib;
  {
    std::lock_guard lock(settingsMutex);
    lib = figure->lib;
  }
  auto              prepared = std::make_shared<fv::build::GlbExport>(fv::build::prepareGlb(figure->fig->loaded.scene, figure->fig->loaded.root));
  const uint64_t    jobId    = ++jobs;
  const std::string label    = "Exporting " + utf8Of(pathOf(path).filename());
  job(jobId, {{"label", label}, {"state", "running"}});
  loaders.spawn([this, prepared, lib, path, jobId, label] {
    try
    {
      fv::build::ExportOptions options;
      options.find = [lib](const std::string& rel) -> std::optional<std::filesystem::path> {
        if(!lib)
          return std::nullopt;
        std::string r = fv::dson::decodeUri(rel);
        std::replace(r.begin(), r.end(), '\\', '/');
        const size_t at = r.find_first_not_of('/');
        return lib->find(at == std::string::npos ? std::string() : r.substr(at));
      };
      const auto notes = fv::build::finishGlb(*prepared, pathOf(path), options);
      for(size_t i = 0; i < notes.size() && i < 5; i++)
        notice("Export: " + notes[i]);
      if(notes.size() > 5)
        notice("Export: " + std::to_string(notes.size() - 5) + " more textures could not be made");
      job(jobId, {{"label", label}, {"state", "done"}});
      notice("Exported " + utf8Of(pathOf(path).filename()) + (notes.empty() ? "" : " with " + std::to_string(notes.size()) + " textures replaced by neutral ones"), "info");
    }
    catch(const std::exception& e)
    {
      job(jobId, {{"label", label}, {"state", "failed"}, {"error", e.what()}});
      notice(std::string("Export failed: ") + e.what(), "error");
    }
  });
  return {{"job", jobId}};
}

//--------------------------------------------------------------------------------------------------
// Scene state

// What the host owns of a prop in a scene file: how a figure was opened, what it wears, its dials,
// its pose where it differs from how it loaded, and the edits of its materials; for a model, its
// file and material edits. The app adds the prop's place, cameras, lights and lighting from the
// scene topic and its own settings.
Json FvHost::Impl::sceneState(const Json& args)
{
  const auto prop = propArg(args);
  if(!prop)
    throw std::runtime_error("no such prop");
  if(prop->model)
  {
    Json state = {{"source", {{"path", utf8Of(pathOf(prop->path))}}},
                  {"worn", Json::array()},
                  {"morphs", Json::object()},
                  {"pose", Json::array()},
                  {"materials", prop->materials ? prop->materials->editState() : Json::object()}};
    // the nodes inside it hidden or moved; none when none are
    if(Json nodes = nodeEditsJson(*prop); !nodes.empty())
      state["nodes"] = std::move(nodes);
    return state;
  }
  if(!prop->figure)
    return Json::object();
  fv::Figure& fig  = *prop->figure->fig;
  Json        worn = Json::array();
  for(const fv::WornItem& w : fig.items)
    if(!w.rel.empty())
    {
      Json entry = {{"rel", w.rel}, {"visible", w.visible}, {"label", w.label}, {"id", w.id}, {"key", w.key}};
      // dForce on the item as the user set it, when they did
      if(w.cloth.on || w.cloth.strength != 1.f || w.cloth.volume != fv::dson::kStrandVolume)
      {
        entry["cloth"] = {{"on", w.cloth.on ? Json(*w.cloth.on) : Json(nullptr)}, {"strength", std::round(w.cloth.strength * 1e3) / 1e3}};
        if(w.cloth.volume != fv::dson::kStrandVolume)
          entry["cloth"]["volume"] = std::round(w.cloth.volume * 1e3) / 1e3;
      }
      if(w.tight != 0)
        entry["tight"] = std::round(w.tight * 1e3) / 1e3;
      if(w.keepFull)
        entry["keepFull"] = true;
      if(w.commonFit)
        entry["fit"] = "common";
      // the colour chosen for it, null for its own
      if(const auto c = prop->figure->colors.find(w.id); c != prop->figure->colors.end())
        entry["color"] = c->second.rel.empty() ? Json(nullptr) : Json(c->second.rel);
      worn.push_back(std::move(entry));
    }
  Json morphs = Json::object();
  for(const fv::morph::Channel& c : fig.morphs->channels())
    if(!c.hidden && c.value != c.loaded)
      morphs[c.name] = std::round(c.value * 1e5) / 1e5;
  Json pose = Json::array();
  if(fig.pose)
    for(const auto& pb : fig.pose->bones())
      for(const auto& a : pb.axes)
        if(a.value != a.initial)
          pose.push_back({{"bone", pb.id}, {"kind", fv::pose::kindName(a.kind)}, {"axis", a.axis}, {"value", std::round(a.value * 1e5) / 1e5}});
  Json state = {{"source", prop->figure->source},
                {"kind", kindName(prop->kind)},
                {"worn", worn},
                {"morphs", morphs},
                {"pose", pose},
                {"materialPresets", prop->figure->materialPresets},
                {"materials", prop->materials ? prop->materials->editState() : Json::object()}};
  // the nodes inside it hidden or moved; none when none are
  if(Json nodes = nodeEditsJson(*prop); !nodes.empty())
    state["nodes"] = std::move(nodes);
  // the shader presets chosen for surfaces; none when none are
  if(Json shaders = prop->materials ? prop->materials->shaderState() : Json::object(); !shaders.empty())
    state["shaders"] = std::move(shaders);
  // the presets laid over the skin and eyes chosen; none when none are
  if(!prop->figure->presetsOver.empty())
  {
    Json over = Json::array();
    for(const Loaded::PresetOver& o : prop->figure->presetsOver)
      over.push_back(o.rel);
    state["materialPresetsOver"] = std::move(over);
  }
  // the eyes chosen, null for the character's own; none when nothing was chosen
  if(prop->figure->eyes)
    state["eyes"] = prop->figure->eyes->empty() ? Json(nullptr) : Json(*prop->figure->eyes);
  // the same for the skin and the makeup
  if(prop->figure->skin)
    state["skin"] = prop->figure->skin->empty() ? Json(nullptr) : Json(*prop->figure->skin);
  if(prop->figure->makeup)
    state["makeup"] = prop->figure->makeup->empty() ? Json(nullptr) : Json(*prop->figure->makeup);
  // the tattoos, bottom up; none when none are on
  if(!prop->figure->tattoos.empty())
  {
    Json tattoos = Json::array();
    for(const Loaded::Tattoo& t : prop->figure->tattoos)
      tattoos.push_back({{"rel", t.rel}, {"on", t.on}, {"opacity", t.opacity}});
    state["tattoos"] = std::move(tattoos);
  }
  if(prop->figure->collider)
    state["collision"] = prop->figure->collider->enabled();
  if(prop->figure->contact)
    state["contact"] = contactState(*prop->figure);
  if(prop->figure->rain)
    state["rain"] = rainState(*prop->figure);
  if(prop->figure->physics)
    state["physics"] = physicsState(*prop->figure);
  if(prop->figure->secondary)
    state["secondary"] = secondaryState(*prop->figure);
  if(prop->figure->flesh)
    state["soft"] = softState(*prop->figure);
  // a VaM clip isn't kept with the scene yet (docs/physics-plan.md step 16)
  if(prop->figure->animation && !prop->figure->animation->vam)
    state["animation"] = animationState(*prop->figure);
  if(prop->figure->dforce)
  {
    state["dforce"]     = prop->figure->dforce->enabled();
    state["dforceMode"] = prop->figure->dforce->mode() == fv::physics::ClothMode::eLive    ? "live" :
                          prop->figure->dforce->mode() == fv::physics::ClothMode::eLiveGpu ? "gpu" :
                                                                                       "settle";
    state["dforceLight"] = prop->figure->dforce->light();
    // only once it has been on or set: a file from before it, or with it never touched, has none
    const fv::physics::Cloth& d = *prop->figure->dforce;
    if(d.hairDynamic() || d.hairStiffness() != fv::physics::hair::DynamicOptions{}.stiffness || d.hairDamping() != fv::physics::hair::DynamicOptions{}.damping
       || d.hairCling() != fv::physics::hair::DynamicOptions{}.cling
       || prop->figure->hairDensity != kHairDensity || d.hairStrands() != fv::physics::hair::kMostSimulated)
    {
      Json hair = dforceHairState(d, true, prop->figure->hairDensity);
      hair.erase("available");
      hair.erase("awake");
      state["dforceHair"] = std::move(hair);
    }
  }
  return state;
}

// Puts a scene file's state on a prop: for a figure, what it wears first (items before dials, since
// an item brings dials of its own), then dials, pose, material presets and material edits, and
// dForce last, so it drapes the finished figure. The figure's own add-ons are already going on
// with their presets; they are waited for, not worn again.
Json FvHost::Impl::sceneRestore(const Json& args)
{
  const auto prop = propArg(args);
  if(!prop)
    throw std::runtime_error("no such prop");
  // a model takes back its material edits; it has no wardrobe, dials or pose
  if(!prop->figure)
  {
    std::vector<std::string> problems;
    if(prop->materials && args.contains("materials") && args["materials"].is_object())
      problems = prop->materials->restoreEdits(args["materials"]);
    restoreNodeEdits(*prop, args.value("nodes", Json::object()));
    for(size_t i = 0; i < problems.size() && i < 5; i++)
      notice(problems[i]);
    return {{"ok", true}, {"problems", problems}};
  }
  // the kind the user treated it as, before what it wears goes on (a body's collider fits it)
  if(const auto kind = kindOf(args.value("kind", "")); kind && dazKind(*kind) && *kind != prop->kind)
    setKind(*prop, *kind);
  // the nodes inside it hidden or moved
  restoreNodeEdits(*prop, args.value("nodes", Json::object()));
  std::shared_ptr<Loaded> target = prop->figure;
  const uint64_t          jobId  = ++jobs;
  job(jobId, {{"label", "Restoring " + prop->name}, {"state", "running"}});
  const Json worn  = args.value("worn", Json::array());
  // the worn files start reading now: they are put on only after the figure's add-ons
  {
    std::set<std::string> started;
    for(const Json& w : worn)
      if(w.is_object() && w.contains("rel") && w["rel"].is_string() && started.insert(relKey(w["rel"].get<std::string>())).second)
        target->fig->prefetchWear(w["rel"].get<std::string>());
  }
  // What the file sets on the figure, in three steps: its dials and pose, its surfaces (presets,
  // skin, eyes, makeup, colours, edits) and dForce, and the end, which reports what could not be
  // put back. A restore that wears something does the first two before its composition, so the
  // figure is built once as the file has it (wears.looks); one that wears nothing does all three now.
  auto problemList = std::make_shared<std::vector<std::string>>();
  auto wearProblems = std::make_shared<std::vector<std::string>>();  // noticed where they happened
  auto shape       = [this, target, args, problemList] {
    const auto prop = findProp(target->id);
    if(!prop || prop->figure != target)
      return;
    std::vector<std::string>& problems = *problemList;
    fv::Figure&               fig      = *target->fig;
    if(args.contains("morphs") && args["morphs"].is_object())
    {
      std::vector<std::pair<std::string, double>> dials;
      int                                         missing = 0;
      // A file from before items kept their keys names a worn item's dial by the key it had that
      // session: the one item with that dial is meant, whatever its key is now. Of several with it,
      // the key is all there is to go by.
      const auto channelOf = [&fig](const std::string& name) {
        const size_t at = name.rfind('@');
        if(at != std::string::npos)
        {
          std::vector<std::string> holders;
          for(const fv::WornItem& i : fig.items)
            if(const std::string held = name.substr(0, at) + "@" + i.key; fig.morphs->channel(held))
              holders.push_back(held);
          if(holders.size() == 1)
            return holders[0];
        }
        return fig.morphs->channel(name) ? name : std::string();
      };
      for(auto it = args["morphs"].begin(); it != args["morphs"].end(); ++it)
        if(const std::string name = channelOf(it.key()); it.value().is_number() && !name.empty())
          dials.emplace_back(name, it.value().get<double>());
        else
          missing++;
      if(!dials.empty())
        fig.morphs->setMany(dials);
      if(missing)
        problems.push_back(std::to_string(missing) + (missing == 1 ? " morph dial" : " morph dials") + " not found");
    }
    if(args.contains("pose") && args["pose"].is_array() && !args["pose"].empty())
    {
      if(!fig.pose)
        problems.push_back("the pose was skipped: this figure has no skeleton");
      else
      {
        std::vector<fv::pose::ChannelValue> values;
        for(const Json& c : args["pose"])
        {
          fv::pose::ChannelKind kind;
          if(fv::pose::parseKind(c.value("kind", ""), kind))
            values.push_back({c.value("bone", ""), kind, c.value("axis", ""), c.value("value", 0.0)});
        }
        fig.pose->setMany(values);
        protocol->events().snapshot("pose/" + target->id, poseSnapshot(*target));
      }
    }
    // the animation on it, read again once the pose is back (it keeps the pose it finds) and put
    // back where it was
    if(const Json anim = args.value("animation", Json()); anim.is_object() && fig.pose && anim.contains("gait"))
    {
      // a gait is made again from the figure's skeleton
      const auto gait = fv::pose::gaitOf(anim.value("gait", std::string()));
      if(const auto prop = findProp(target->id); gait && prop)
        try
        {
          holdGait(*prop, *gait, anim);
        }
        catch(const std::exception& e)
        {
          problems.push_back(problemOf(e));
        }
    }
    else if(anim.is_object() && fig.pose)
    {
      HostSettings s;
      {
        std::lock_guard lock(settingsMutex);
        s = settings;
      }
      std::optional<std::pair<std::vector<std::filesystem::path>, std::string>> library;
      Json                                                                      source;
      if(anim.contains("rel") && anim["rel"].is_string())
      {
        library = std::make_pair(s.roots, anim["rel"].get<std::string>());
        source  = {{"rel", anim["rel"]}};
      }
      else if(anim.contains("path") && anim["path"].is_string())
      {
        library = libraryFor(s, pathOf(anim["path"].get<std::string>()));
        source  = {{"path", anim["path"]}};
        if(!library)
          problems.push_back("the animation " + fileStem(anim["path"].get<std::string>()) + " is no longer in a DAZ content library");
      }
      if(library)
        loadAnimation(library->first, library->second, target->id, std::move(source), anim);
    }
  };
  auto surfaces = [this, target, args, problemList] {
    const auto prop = findProp(target->id);
    if(!prop || prop->figure != target)
      return;
    std::vector<std::string>& problems = *problemList;
    fv::Figure&               fig      = *target->fig;
    // each step that costs something is timed
    std::optional<fv::timing::Scope> step;
    step.emplace("restore: material presets", 5);
    if(args.contains("materialPresets") && args["materialPresets"].is_array())
      for(const Json& p : args["materialPresets"])
      {
        const std::string rel = p.is_string() ? p.get<std::string>() : "";
        if(rel.empty())
          continue;
        try
        {
          auto doc = fig.store().load(rel);
          if(!doc)
          {
            problems.push_back("material preset " + fileStem(rel) + " isn't in the content library");
            continue;
          }
          // eyes replace the eyes before them instead of stacking on them (older files list each one tried)
          if(fv::dson::isEyePreset(doc->json, fig.loaded.scene))
          {
            applyEyes(*prop, rel, &doc->json, true);
            continue;
          }
          // a file from before the list of tattoos has them among its presets: they join it, to go
          // on at the end, over what the file sets next
          if(const auto info = fv::dson::describePreset(doc->json); info && info->kind == "layered image preset" && reachesSkin(*target, doc->json))
          {
            target->tattoos.push_back({.rel = rel, .layered = true, .doc = std::shared_ptr<const fv::dson::Json>(doc, &doc->json)});
            continue;
          }
          const fv::dson::MaterialPresetResult r = fv::dson::applyMaterialPreset(doc->json, fig.loaded.scene, nullptr, fv::dson::definitionsIn(doc->json, fig.store()));
          if(prop->materials)
            prop->materials->surfacesChanged(r.changed);
          if(!r.changed.empty())
          {
            target->materialPresets.push_back(rel);
            presetChangedEyes(*prop, rel, r.changed);
          }
        }
        catch(const std::exception& e)
        {
          problems.push_back("material preset " + fileStem(rel) + ": " + e.what());
        }
      }
    // the skin, eyes and makeup chosen, over the presets and under the edits (a tone, an iris colour
    // and a lipstick's are edits); the skin first, as it takes the makeup off
    const auto restoreChoice = [&](const char* key, const char* what, auto apply) {
      if(!args.contains(key) || !(args[key].is_string() || args[key].is_null()))
        return;
      const std::string rel = args[key].is_string() ? args[key].get<std::string>() : std::string();
      try
      {
        std::shared_ptr<const fv::dson::Doc> doc;
        if(!rel.empty() && !(doc = fig.store().load(rel)))
          problems.push_back(std::string(what) + " " + fileStem(rel) + " isn't in the content library");
        else
          (this->*apply)(*prop, rel, doc ? &doc->json : nullptr, true);
      }
      catch(const std::exception& e)
      {
        problems.push_back(std::string(key) + ": " + e.what());
      }
    };
    step.reset();
    step.emplace("restore: skin", 5);
    restoreChoice("skin", "the skin", &Impl::applySkin);
    step.reset();
    step.emplace("restore: eyes", 5);
    // the eyes chosen, over the presets and under the edits (an iris colour is an edit)
    if(args.contains("eyes") && (args["eyes"].is_string() || args["eyes"].is_null()))
    {
      const std::string rel = args["eyes"].is_string() ? args["eyes"].get<std::string>() : std::string();
      try
      {
        std::shared_ptr<const fv::dson::Doc> doc;
        if(!rel.empty() && !(doc = fig.store().load(rel)))
          problems.push_back("the eyes " + fileStem(rel) + " aren't in the content library");
        else
          applyEyes(*prop, rel, doc ? &doc->json : nullptr, true);
      }
      catch(const std::exception& e)
      {
        problems.push_back(std::string("eyes: ") + e.what());
      }
    }
    step.reset();
    step.emplace("restore: makeup", 5);
    restoreChoice("makeup", "the makeup", &Impl::applyMakeup);
    step.reset();
    step.emplace("restore: presets over them", 5);
    if(args.contains("materialPresetsOver") && args["materialPresetsOver"].is_array())
      for(const Json& p : args["materialPresetsOver"])
      {
        const std::string rel = p.is_string() ? p.get<std::string>() : "";
        if(rel.empty())
          continue;
        try
        {
          auto doc = fig.store().load(rel);
          if(!doc)
          {
            problems.push_back("material preset " + fileStem(rel) + " isn't in the content library");
            continue;
          }
          const fv::dson::MaterialPresetResult r = fv::dson::applyMaterialPreset(doc->json, fig.loaded.scene, nullptr, fv::dson::definitionsIn(doc->json, fig.store()));
          if(prop->materials)
            prop->materials->surfacesChanged(r.changed);
          if(!r.changed.empty())
          {
            target->materialPresets.push_back(rel);
            presetChangedEyes(*prop, rel, r.changed);
          }
        }
        catch(const std::exception& e)
        {
          problems.push_back("material preset " + fileStem(rel) + ": " + e.what());
        }
      }
    step.reset();
    step.emplace("restore: tattoos", 5);
    // over all of that, each as it was
    if(args.contains("tattoos") && args["tattoos"].is_array())
      for(const Json& t : args["tattoos"])
      {
        const std::string rel = t.is_object() ? t.value("rel", std::string()) : std::string();
        if(rel.empty())
          continue;
        try
        {
          auto doc = fig.store().load(rel);
          if(!doc)
          {
            problems.push_back("the tattoo " + fileStem(rel) + " isn't in the content library");
            continue;
          }
          const auto info = fv::dson::describePreset(doc->json);
          std::erase_if(target->tattoos, [&](const Loaded::Tattoo& had) { return had.rel == rel; });
          target->tattoos.push_back({.rel     = rel,
                                     .on      = t.value("on", true),
                                     .opacity = std::clamp(t.value("opacity", 1.f), 0.f, 1.f),
                                     .layered = info && info->kind == "layered image preset",
                                     .doc     = std::shared_ptr<const fv::dson::Json>(doc, &doc->json)});
        }
        catch(const std::exception& e)
        {
          problems.push_back("the tattoo " + fileStem(rel) + ": " + e.what());
        }
      }
    if(!target->tattoos.empty())
    {
      const std::set<int> laid = layTattoos(*target);
      if(prop->materials)
        prop->materials->surfacesChanged(laid);
      publishSkin(*prop);
    }
    step.reset();
    step.emplace("restore: item colours", 5);
    // each worn item's colour, over the presets and under the edits (a hair's recolour is an edit)
    for(const Json& w : args.value("worn", Json::array()))
    {
      if(!w.is_object() || !w.contains("color") || !(w["color"].is_string() || w["color"].is_null()))
        continue;
      const std::string rel = w["color"].is_string() ? w["color"].get<std::string>() : std::string();
      for(const fv::WornItem& i : fig.items)
        if(relKey(i.rel) == relKey(w.value("rel", "")) && (w.value("label", "").empty() || i.label == w.value("label", "")))
          try
          {
            std::shared_ptr<const fv::dson::Doc> doc;
            if(!rel.empty() && !(doc = fig.store().load(rel)))
              problems.push_back("the colour " + fileStem(rel) + " of " + i.label + " isn't in the content library");
            else
              applyItemColor(*prop, {i.id}, rel, doc ? &doc->json : nullptr, true);
          }
          catch(const std::exception& e)
          {
            problems.push_back(i.label + ": " + e.what());
          }
    }
    step.reset();
    step.emplace("restore: shaders", 5);
    // the shader presets chosen for surfaces, over those colours and under the edits
    if(prop->materials && args.contains("shaders") && args["shaders"].is_object())
      for(const auto& [key, chosen] : args["shaders"].items())
      {
        const int surface = prop->materials->indexOfKey(key);
        if(surface < 0)
        {
          problems.push_back("material " + key + " not found");
          continue;
        }
        std::vector<std::string> rels;
        if(const std::string rel = chosen.value("rel", std::string()); !rel.empty())
          rels.push_back(rel);
        for(const Json& o : chosen.value("options", Json::array()))
          if(o.is_string())
            rels.push_back(o.get<std::string>());
        for(const std::string& rel : rels)
          try
          {
            if(const auto doc = fig.store().load(rel))
              applyShader(*prop, {surface}, rel, &doc->json, true);
            else
              problems.push_back("the shader " + fileStem(rel) + " isn't in the content library");
          }
          catch(const std::exception& e)
          {
            problems.push_back(key + ": " + e.what());
          }
      }
    step.reset();
    step.emplace("restore: edits", 5);
    if(prop->materials && args.contains("materials") && args["materials"].is_object())
      for(const std::string& p : prop->materials->restoreEdits(args["materials"]))
        problems.push_back(p);
    step.reset();
    step.emplace("restore: cloth", 5);
    // dForce on each item as the file set it; the items are worn by now
    bool clothChanged = false;
    for(const Json& w : args.value("worn", Json::array()))
    {
      if(w.is_object() && w.value("keepFull", false))
      {
        for(const fv::WornItem& i : fig.items)
          if(relKey(i.rel) == relKey(w.value("rel", "")) && (w.value("label", "").empty() || i.label == w.value("label", "")))
            fig.setItemKeepFull(i.id, true);
        if(target->feed)
          target->feed->syncKeepFull(fig.loaded.scene);
        publishWardrobe(*target);
      }
      if(w.is_object() && w.contains("tight") && w["tight"].is_number())
      {
        for(const fv::WornItem& i : fig.items)
          if(relKey(i.rel) == relKey(w.value("rel", "")) && (w.value("label", "").empty() || i.label == w.value("label", "")))
            fig.setItemTight(i.id, w["tight"].get<float>());
        if(target->collider)
          target->collider->poke();
        publishWardrobe(*target);
      }
      if(!w.is_object() || !w.contains("cloth") || !w["cloth"].is_object())
        continue;
      const Json&         c = w["cloth"];
      std::optional<bool> on;
      if(c.contains("on") && c["on"].is_boolean())
        on = c["on"].get<bool>();
      for(const fv::WornItem& i : fig.items)
        if(relKey(i.rel) == relKey(w.value("rel", "")) && (w.value("label", "").empty() || i.label == w.value("label", "")))
          if(!fig.setItemCloth(i.id, on, c.value("strength", 1.f), c.value("volume", fv::dson::kStrandVolume)).empty())
            clothChanged = true;
    }
    if(clothChanged)
    {
      if(target->dforce)
        target->dforce->poke();
      publishWardrobe(*target);
    }
    if(target->collider && args.contains("collision") && args["collision"].is_boolean())
      target->collider->setEnabled(args["collision"].get<bool>());
    // Physics mode after the pose (the channels are its targets), before the dents and the drapes; a
    // file without the block is in Skeletal mode
    if(target->physics)
    {
      Json physics = args.value("physics", Json());
      if(!physics.is_object())
        physics = {{"on", false}};
      physics["prop"] = target->id;
      physicsRestore(physics);
    }
    // the chest's soft bones: a file without the block has them off
    if(target->secondary)
    {
      Json soft = args.value("secondary", Json());
      if(!soft.is_object())
        soft = {{"on", false}};
      soft["prop"] = target->id;
      physicsSecondary(soft);
    }
    // the soft flesh: a file without the block has it off
    if(target->flesh)
    {
      Json soft = args.value("soft", Json());
      if(!soft.is_object())
        soft = {{"on", false}};
      soft["prop"] = target->id;
      physicsSoft(soft);
    }
    // a file from before body contact has no block, and opens as it was saved: without dents; one
    // from before self-contact, without its parts pressing on one another
    if(target->contact)
    {
      Json contact = args.value("contact", Json());
      if(!contact.is_object())
        contact = {{"on", false}};
      if(!contact.contains("self"))
        contact["self"] = false;
      contact["prop"] = target->id;
      figureContact(contact);
    }
    // a file from before rain has no block: dry
    if(target->rain)
    {
      Json rain = args.value("rain", Json());
      if(!rain.is_object())
        rain = {{"on", false}};
      rain["prop"] = target->id;
      figureRain(rain);
    }
    if(target->dforce && args.contains("dforceMode") && args["dforceMode"].is_string())
    {
      // a mode this build lacks (the GPU solver) falls back to live on the CPU, and the job still ends
      try
      {
        target->dforce->setMode(dforceMode(args["dforceMode"].get<std::string>()));
      }
      catch(const std::exception& e)
      {
        target->dforce->setMode(fv::physics::ClothMode::eLive);
        problems.push_back(std::string("dForce: ") + e.what() + "; simulating live on the CPU");
      }
    }
    // before dForce goes on, so the drape it makes is the one kept
    if(target->dforce && args.contains("dforceLight") && args["dforceLight"].is_boolean())
      target->dforce->setLight(args["dforceLight"].get<bool>());
    if(target->dforce && args.contains("dforce") && args["dforce"].is_boolean())
    {
      target->dforce->setEnabled(args["dforce"].get<bool>());
      if(target->collider)
        target->collider->poke();
    }
    // dynamic hair after dForce, which it moves under; a file without it has it off
    if(target->dforce)
    {
      const Json hair = args.value("dforceHair", Json());
      if(hair.is_object())
      {
        target->dforce->setHairMotion(hair.value("stiffness", fv::physics::hair::DynamicOptions{}.stiffness),
                                      hair.value("damping", fv::physics::hair::DynamicOptions{}.damping));
        target->dforce->setHairCling(hair.value("cling", fv::physics::hair::DynamicOptions{}.cling));
        target->dforce->setHairStrands(size_t(std::max(0.0, hair.value("strands", double(fv::physics::hair::kMostSimulated)))));
        target->hairDensity        = std::clamp(hair.value("density", kHairDensity), kLeastHairDensity, 1.f);
        target->hairDensityPending = true;
      }
      target->dforce->setHairDynamic(hair.is_object() && hair.value("on", false));
    }
  };
  auto finish = [this, target, jobId, problemList, wearProblems] {
    const auto prop = findProp(target->id);
    if(!prop || prop->figure != target)
    {
      job(jobId, {{"state", "failed"}, {"error", "the figure left the scene"}});
      return;
    }
    const std::vector<std::string>& problems = *problemList;
    for(size_t i = 0; i < problems.size() && i < 5; i++)
      notice(prop->name + ": " + problems[i]);
    if(problems.size() > 5)
      notice(std::to_string(problems.size() - 5) + " more problems restoring " + prop->name);
    // the app keeps a scene that didn't come back whole from its file (a save would lose the rest)
    Json all = Json::array();
    for(const std::vector<std::string>* list : {wearProblems.get(), problemList.get()})
      for(const std::string& p : *list)
        all.push_back(p);
    job(jobId, {{"state", "done"}, {"problems", all}});
  };
  auto apply = [shape, surfaces, finish] {
    shape();
    surfaces();
    finish();
  };
  // one file can put on several items (an outfit's "Full Load"): each is listed, the file is worn once;
  // the figure's add-ons are put on by its load
  std::vector<WearRequest> requests;
  {
    std::set<std::string> skip;
    for(const fv::dson::PostLoadAddon& a : target->fig->addons)
      skip.insert(relKey(a.file));
    if(worn.is_array())
      for(const Json& w : worn)
      {
        const std::string rel = w.value("rel", "");
        if(!rel.empty() && skip.insert(relKey(rel)).second)
        {
          // its items under the ids they had, so what names them (the history) finds them again.
          // With their keys too, each at its place in the file, and a piece that was taken off stays
          // off; a file from before keys were saved has neither.
          WearRequest request{rel, "", {}};
          request.posesFeet = false;
          for(const Json& same : worn)
            if(relKey(same.value("rel", "")) == relKey(rel) && same.value("id", 0) > 0)
            {
              if(!same.contains("key") || !same["key"].is_string())
              {
                request.ids.push_back(same.value("id", 0));
                continue;
              }
              const std::string key = same["key"].get<std::string>();
              const size_t      at  = size_t(pieceOfKey(key));
              if(request.ids.size() <= at)
              {
                request.ids.resize(at + 1, 0);
                request.keys.resize(at + 1);
              }
              request.ids[at]  = same.value("id", 0);
              request.keys[at] = key;
              request.only     = true;
            }
          // a file is fitted one way: the common layer's when any of its items was saved so
          for(const Json& same : worn)
            if(relKey(same.value("rel", "")) == relKey(rel) && same.value("fit", std::string()) == "common")
              request.commonFit = true;
          requests.push_back(std::move(request));
        }
      }
  }
  auto wear = [this, target, worn, apply, shape, surfaces, finish, requests, wearProblems](std::shared_future<void> commitAfter) mutable {
    auto hidden = [target, worn] {
      std::vector<int> ids;
      for(const Json& w : worn)
        if(!w.value("visible", true))
          for(const fv::WornItem& i : target->fig->items)
            if(relKey(i.rel) == relKey(w.value("rel", "")) && (w.value("label", "").empty() || i.label == w.value("label", "")))
            {
              target->fig->setItemVisible(i.id, false);
              ids.push_back(i.id);
            }
      return ids;
    };
    auto hide = [hidden] { hidden(); };
    if(requests.empty())
    {
      // no composition follows: the renderer's scene hides them now, as wardrobe.visible does
      bool graft = false;
      for(int id : hidden())
        if(const fv::WornItem* item = wornItem(*target->fig, id))
        {
          if(!item->hiddenPolys.empty())
            graft = true;
          else
            showItem(*target, item->objects, false);
        }
      if(graft)
        requestCompose("Showing", {}, target.get());
      publishWardrobe(*target);
      apply();
      return;
    }
    startWear(target, std::move(requests), hide, finish, std::move(commitAfter), {surfaces, shape, wearProblems});
  };
  if(target->addonsPending && !requests.empty())
  {
    // the worn items are loaded and bound now, beside the add-ons, and put on after them: the
    // add-ons come first, so the keys are as before and the material steps find their surfaces
    auto addonsOn = std::make_shared<std::promise<void>>();
    target->afterAddons.push_back([addonsOn] { addonsOn->set_value(); });
    wear(addonsOn->get_future().share());
  }
  else if(target->addonsPending)
    target->afterAddons.push_back([wear]() mutable { wear({}); });
  else
    wear({});
  return {{"job", jobId}};
}
