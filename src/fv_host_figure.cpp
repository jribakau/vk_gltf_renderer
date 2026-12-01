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
// FvHost: loading a figure or a library prop, and installing it in the scene.
//

#include "fv_host_impl.hpp"

#include <figure/nif/nif_wear.hpp>
#include <figure/pose/retarget.hpp>

Json FvHost::Impl::load(const Json& args)
{
  // a VaM scene's clip, which isn't in a DAZ library
  if(args.value("as", "") == "vam")
    return loadVam(args);
  HostSettings s;
  {
    std::lock_guard lock(settingsMutex);
    s = settings;
  }
  if(args.contains("path"))
  {
    std::string ext = pathOf(args["path"].get<std::string>()).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if(ext == ".gltf" || ext == ".glb" || ext == ".obj")
      return importModel(args["path"].get<std::string>(), {}, {}, args.value("place", Json()));
    // a Skyrim outfit piece, which isn't in a DAZ library: worn by the figure named or selected
    if(ext == ".nif")
      return wear(args);
  }
  // an installed Skyrim mod's piece, from the Library: worn as one dropped is
  if(args.contains("rel") && fv::nif::isNif(args["rel"].get<std::string>()))
    return wear(args);
  // an absolute path, or a path in the content folders (a library item)
  std::optional<std::pair<std::vector<std::filesystem::path>, std::string>> library;
  std::string                                                              name;
  if(args.contains("rel"))
  {
    const std::string rel = args["rel"].get<std::string>();
    library               = std::make_pair(s.roots, rel);
    name                  = rel;
  }
  else
  {
    const std::string path = args.at("path").get<std::string>();
    library                = libraryFor(s, pathOf(path));
    if(!library)
      throw std::runtime_error(path + " is not in a DAZ content library (no data folder above it)");
    name = path;
  }
  // a pose file's keys, played on the figure named or selected; a scene file keeps it by its library
  // path where the content folders find it, else by where it is
  if(args.value("as", "") == "animation")
  {
    const bool inFolders = !library->first.empty() && std::find(s.roots.begin(), s.roots.end(), library->first.front()) != s.roots.end();
    Json       from      = args.contains("rel") || inFolders ? Json{{"rel", library->second}} : Json{{"path", args["path"]}};
    return loadAnimation(library->first, library->second, args.contains("prop") && args["prop"].is_string() ? args["prop"].get<std::string>() : "",
                         std::move(from));
  }
  // how it was opened, for a scene file
  const Json source = args.contains("rel") ? Json{{"rel", args["rel"]}} : Json{{"path", args["path"]}};
  // a wearable goes on the figure named or selected, unless it is to be a prop of its own
  const bool asProp = args.value("as", "") == "prop" || args.value("replace", false);
  std::string target = args.contains("prop") && args["prop"].is_string() ? args["prop"].get<std::string>() : "";
  std::vector<std::string> prefetch, iray;
  for(auto [key, into] : {std::pair{"prefetch", &prefetch}, std::pair{"iray", &iray}})
    if(args.contains(key) && args[key].is_array())
      for(const Json& r : args[key])
        if(r.is_string())
          into->push_back(r.get<std::string>());
  // what the app's library reads it as: a character, a set, a vehicle... (classifyDaz)
  KindInput kind;
  if(args.contains("kind") && args["kind"].is_string())
    if(const auto k = kindOf(args["kind"].get<std::string>()); k && dazKind(*k))
      kind.hint = k;
  return loadFigure(s, library->first, library->second, fileStem(name), source, target, asProp, {}, std::move(prefetch), std::move(iray), {},
                    args.value("place", Json()), kind);
}

Json FvHost::Impl::loadAnimation(std::vector<std::filesystem::path> roots, std::string rel, std::string target, Json source, Json resume)
{
  const uint64_t    jobId      = ++jobs;
  const uint64_t    generation = loadGeneration;
  const std::string label      = "Loading " + utf8Of(pathOf(rel).filename());
  job(jobId, {{"label", label}, {"state", "running"}});
  loaders.spawn([this, roots = std::move(roots), rel = std::move(rel), target = std::move(target), source = std::move(source), resume = std::move(resume), generation,
                 jobId, label] {
    const auto failed = [this, jobId, label](const std::string& problem) {
      job(jobId, {{"label", label}, {"state", "failed"}, {"error", problem}});
      notice(problem, "error");
    };
    try
    {
      auto       store  = std::make_shared<fv::dson::Store>(std::make_shared<fv::dson::Library>(roots));
      auto doc = store->load(rel);
      if(!doc)
        throw std::runtime_error("The animation " + fileStem(rel) + " isn't in the content library.");
      const auto preset = fv::dson::describePreset(doc->json);
      if(!preset || preset->kind != "pose preset")
        throw std::runtime_error(fileStem(rel) + " isn't a DAZ pose file, so it has no animation to play.");
      if(!fv::pose::isAnimated(doc->json))
        throw std::runtime_error(fileStem(rel) + " is a still pose, not an animation: open it from the Library or the Pose tab's Load.");
      post([this, body = doc->json, rel, target, source, resume, generation, jobId, label, failed] {
        // the scene it was for was replaced meanwhile
        if(generation != loadGeneration)
        {
          job(jobId, {{"label", label}, {"state", "done"}});
          return;
        }
        try
        {
          const auto prop = figureProp(target.empty() ? Json::object() : Json{{"prop", target}});
          if(!prop || !prop->figure->fig->pose)
            throw std::runtime_error(fileStem(rel) + " is an animation for a DAZ figure. Select one first, then open it.");
          std::string        madeFor;
          fv::pose::PoseClip clip    = prop->figure->fig->loadPoseClip(body, rel, &madeFor);
          const size_t       skipped = clip.skipped.size();
          holdAnimation(*prop, std::move(clip), rel, resume.is_object() ? resume.value("playing", false) : true, source);
          FigureAnimation& a = *prop->figure->animation;
          if(resume.is_object())
          {
            // as the scene file has it: where it was, and the pose it found where that isn't the one
            // the figure came back in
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
            job(jobId, {{"label", label}, {"state", "done"}});
            return;
          }
          char                   length[32];
          std::snprintf(length, sizeof(length), "%.1f s", a.clip.duration);
          notice("Playing " + a.name + " on " + prop->name + " (" + length + ")"
                     + (madeFor.empty() ? "" : ", fitted from the " + fv::pose::sourceFigureName(madeFor) + " it was made for")
                     + ". The Anim tab has its controls."
                     + (skipped ? " " + std::to_string(skipped) + " of its controls aren't on this figure and were skipped." : ""),
                 "info");
          job(jobId, {{"label", label}, {"state", "done"}});
        }
        catch(const std::exception& e)
        {
          failed(problemOf(e));
        }
      });
    }
    catch(const std::exception& e)
    {
      failed(problemOf(e));
    }
  });
  return {{"job", jobId}};
}

Json FvHost::Impl::loadFigure(const HostSettings& s, std::vector<std::filesystem::path> roots, std::string rel, const std::string& name, Json source,
                              std::string target, bool asProp, std::function<void(std::shared_ptr<Prop>)> then, std::vector<std::string> prefetch,
                              std::vector<std::string> iray, std::string id, Json place, KindInput kind)
{
  const uint64_t    jobId      = ++jobs;
  const uint64_t    generation = loadGeneration;
  const std::string label      = "Loading " + utf8Of(pathOf(rel).filename());
  job(jobId, {{"label", label}, {"state", "running"}});

  loaders.spawn([this, s, roots = std::move(roots), rel = std::move(rel), jobId, label, asProp, source = std::move(source), target = std::move(target),
                 generation, then = std::move(then), prefetch = std::move(prefetch), iray = std::move(iray), id = std::move(id), place = std::move(place),
                 kind = std::move(kind)]() mutable {
    try
    {
      auto lib   = std::make_shared<fv::dson::Library>(roots);
      auto store = std::make_shared<fv::dson::Store>(lib);
      // and their meshes built, at the level the wears will ask for
      for(const std::string& wear : prefetch)
        fv::dson::prefetchScene(store, wear, s.subdivision);
      // a preset is applied to a figure in the scene
      auto doc = store->load(rel);
      if(doc)
        if(auto preset = fv::dson::describePreset(doc->json))
        {
          // an environment preset's HDR, found through the preset's own library
          std::string envPath;
          if(preset->environment)
            if(auto found = lib->find(normRel(preset->environment->image)))
              envPath = utf8Of(*found);
          // a shader preset that sets values goes on surfaces as a material preset does
          const std::string kind = preset->setsMaterials ? "material preset" : preset->kind;
          post([this, body = doc->json, kind, jobId, rel, env = preset->environment, envPath, target] {
            applyPreset(body, kind, jobId, rel, env, envPath, target);
          });
          return;
        }
      // clothing, hair and anatomy go on a body in the scene (a character or a creature), as in DAZ
      // Studio; a wearable opened with none there becomes a prop of its own
      if(!asProp && doc && fv::dson::isWearable(doc->json))
      {
        const std::string wearer = onApp([this, target] {
          // the panels' figure may be a set or a chair: then the body selected, or the only one
          auto p = target.empty() ? nullptr : findProp(target);
          if(!(p && p->figure && bodyKind(p->kind)))
            p = bodyProp(Json::object(), "clothing");
          return p && p->figure->fig->pose ? p->id : std::string();
        });
        if(!wearer.empty())
        {
          // done once it is on: the app waits on this job to lay a colour preset over the piece,
          // which finds none of its surfaces while the wear is still loading
          const auto worn = onApp([this, wearer] { return figureArg(Json{{"prop", wearer}}); });
          WearRequest request{rel, "", {}, iray};
          request.step = true;
          startWear(worn, {std::move(request)}, {}, [this, jobId, label] { job(jobId, {{"label", label}, {"state", "done"}}); });
          return;
        }
        if(onApp([this] { return std::count_if(props.begin(), props.end(), [](const auto& p) { return p->figure && bodyKind(p->kind) && p->figure->fig->pose; }) > 1; }))
          throw std::runtime_error("Select the figure to put " + fileStem(rel) + " on.");
      }
      kind.rel = rel;
      if(doc)
        kind.assetType = fv::dson::getString(fv::dson::get(&doc->json, "asset_info"), "type");
      const auto t0 = std::chrono::steady_clock::now();
      auto       f = fv::Figure::load(store, rel, {.subdivision = s.subdivision, .cageMorphs = true}, [this, jobId, label](const std::string& step) {
        job(jobId, {{"label", label + ": " + step}, {"state", "running"}});
      });
      if(generation != loadGeneration)
      {
        renderer->dropDecodedAhead();
        job(jobId, {{"label", label}, {"state", "done"}});
        return;  // the scene was cleared meanwhile
      }
      for(const auto& w : f->takeWarnings())
        notice(w);
      // centimetres to metres, after the skins were bound (as loaders/index.ts scales). A later
      // rebind reads bone and mesh worlds that both carry this scale, so it cancels back out.
      auto& root = f->loaded.scene.nodes[f->loaded.root];
      root.scale = root.scale * kCentimetre;

      // textures: every one the build asks for, resolved in parallel. With the cooker the figure is
      // built for the cooked images: the ones the cache has, and until the rest are cooked their
      // fallbacks (cookInPlace swaps each in as it lands). Original textures, or no cooker, builds it
      // for the sources, cutouts composed here.
      const fv::mat::SkinMode skin = skinMode.load();
      job(jobId, {{"label", label + ": Textures"}, {"state", "running"}});
      const bool cooked = !s.texServer.empty() && !s.rootId.empty() && !s.originalTextures;
      std::unordered_map<std::string, std::optional<fv::build::TextureImage>> images;
      std::vector<fv::build::TextureRequest>                                  uncooked;
      {
        fv::timing::Scope timeTextures("textures");
        const auto        requests = fv::build::textureRequests(f->loaded.scene, skin);
        const auto        found    = resolveTextures(s, lib.get(), requests, cooked, uncooked);
        prefetchImages(requests, found);
        for(size_t i = 0; i < requests.size(); i++)
          images[fv::build::requestKey(requests[i])] = found[i];
      }
      // a strand hair's direction is measured here, as a wear measures its own, so the feed on the
      // application thread finds it (the feed reads the scene graph: no glTF is built)
      {
        fv::timing::Scope t("strand directions");
        fv::build::measureStrands(f->loaded.scene, cooked);
      }
      LOGI("[fv] %s loaded in %.2f s: %zu nodes, %zu meshes, %zu materials, %zu textures\n", rel.c_str(),
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), f->loaded.scene.nodes.size(),
           f->loaded.scene.meshes.size(), f->loaded.scene.materials.size(), images.size());
      auto       shared  = std::make_shared<std::unique_ptr<fv::Figure>>(std::move(f));
      const bool flipped = cooked;
      post([this, shared, generation, jobId, flipped, skin, lib, images = std::move(images), uncooked = std::move(uncooked), source, then,
            id, place, kind]() mutable {
        install(std::move(*shared), generation, jobId, flipped, skin, lib, std::move(images), std::move(uncooked), std::move(source), then, id, place,
                kind);
      });
    }
    catch(const std::exception& e)
    {
      job(jobId, {{"label", label}, {"state", "failed"}, {"error", problemOf(e)}});
      notice(problemOf(e), "error");
    }
  });
  return {{"job", jobId}};
}

void FvHost::Impl::cookInPlace(const std::shared_ptr<Loaded>& f, std::vector<fv::build::TextureRequest> requests)
{
  HostSettings s;
  {
    std::lock_guard lock(settingsMutex);
    s = settings;
  }
  const int count = int(requests.size());
  f->cooking += count;
  // a worker the detach joins: a cook it waits on is stopped then, and what lands after is dropped
  loaders.spawn([this, s, requests = std::move(requests), weak = std::weak_ptr<Loaded>(f), count]() mutable {
    std::atomic<int> posted{0};  // cooks land side by side
    cookAll(s, std::move(requests), [this, weak, &posted](const fv::build::TextureRequest& req, fv::build::TextureImage image) {
      const auto f = weak.lock();
      if(!f)
        return;
      {
        std::lock_guard lock(f->landedMutex);
        f->landed.emplace_back(req, std::move(image));
      }
      posted++;
      // several that land within a frame are taken by the first of these; each is one fewer cooking
      post([this, weak] {
        if(const auto f = weak.lock())
        {
          if(inScene(f))
            takeLanded(*f);
          f->cooking = std::max(0, f->cooking - 1);
        }
      });
    });
    // the rest won't land: a cook that failed, or stopped by a detach
    post([weak, rest = count - posted.load()] {
      if(const auto f = weak.lock())
        f->cooking = std::max(0, f->cooking - rest);
    });
  });
}

int FvHost::Impl::texturesCooking() const
{
  int n = 0;
  for(const auto& p : props)
    if(p->figure)
      n += p->figure->cooking;
  return n;
}

bool FvHost::Impl::drapingOnGpu() const
{
  for(const auto& p : props)
    if(p->figure && p->figure->dforce && p->figure->dforce->settlingOnGpu())
      return true;
  return false;
}

void FvHost::Impl::takeLanded(Loaded& f)
{
  std::vector<std::pair<fv::build::TextureRequest, fv::build::TextureImage>> landed;
  {
    std::lock_guard lock(f.landedMutex);
    landed.swap(f.landed);
  }
  if(landed.empty())
    return;
  fv::timing::Scope                      t("cooks landed");
  std::vector<fv::build::TextureRequest> requests;
  for(auto& [req, image] : landed)
  {
    f.images.insert_or_assign(fv::build::requestKey(req), std::move(image));
    requests.push_back(req);
  }
  // without a feed yet, the composition that makes it lowers with these; a request it never fed
  // (its fallback had nothing) comes with the lowering below
  if(!f.feed)
    return;
  f.feed->retexture(requests);
  const std::shared_ptr<Prop> p = findProp(f.id);
  if(p && p->materials)
    p->materials->rewrite();
  else
  {
    std::vector<int> all(f.fig->loaded.scene.materials.size());
    std::iota(all.begin(), all.end(), 0);
    if(!f.feed->syncMaterials(f.fig->loaded.scene, all))
      f.feed->sync(f.fig->loaded.scene, f.fig->loaded.root);
  }
}

void FvHost::Impl::install(std::unique_ptr<fv::Figure>                                             fig,
                           uint64_t                                                                generation,
                           uint64_t                                                                jobId,
                           bool                                                                    texturesFlipped,
                           fv::mat::SkinMode                                                       skin,
                           std::shared_ptr<fv::dson::Library>                                      lib,
                           std::unordered_map<std::string, std::optional<fv::build::TextureImage>> images,
                           std::vector<fv::build::TextureRequest>                                  uncooked,
                           Json                                                                    source,
                           std::function<void(std::shared_ptr<Prop>)>                              then,
                           std::string                                                             id,
                           Json                                                                    place,
                           KindInput                                                               kind)
{
  // the scene was cleared meanwhile: this one is dropped, and its job ends
  if(generation != loadGeneration)
  {
    job(jobId, {{"state", "done"}});
    return;
  }
  {
    const uint64_t    bytes     = geometryBytes(fig->loaded.scene, *renderer);
    const std::string shortfall = renderer->geometryShortfall(bytes);
    renderer->admitGeometry(bytes);
    if(!shortfall.empty())
      notice(fileStem(fig->loaded.name) + " came in past GPU memory: " + shortfall);
  }
  auto f             = std::make_shared<Loaded>();
  f->fig             = std::move(fig);
  f->images          = std::move(images);
  f->source          = std::move(source);
  f->texturesFlipped = texturesFlipped;
  f->lib             = std::move(lib);
  if(!uncooked.empty())
    cookInPlace(f, std::move(uncooked));
  // its add-ons go on once it is in the scene; until then the eyes it will have aren't there to choose
  f->addonsPending = !f->fig->addons.empty() && f->fig->pose;
  // "Mirel.duf" reads as "Mirel"
  // "Mirel.duf" reads as "Mirel"; a character, a set, a vehicle... (classifyDaz)
  auto p    = addProp(classifyDaz(*f, kind), fileStem(f->fig->loaded.name), id);
  f->id     = p->id;
  p->figure = f;
  // a body wears, collides with and drapes its clothes; a set, a vehicle or a prop builds none of it
  if(bodyKind(p->kind))
    buildBody(*p);
  {
    std::lock_guard lock(morphMutex);
    morphFigures.insert(p->id);
  }
  placeProp(*p, place);
  requestCompose("Adding " + p->name, [this, p, f, jobId, then, restored = !id.empty()] {
    if(!inScene(f))
    {
      job(jobId, {{"state", "done"}});
      return;
    }
    job(jobId, {{"state", "done"}, {"prop", p->id}, {"figure", p->id}});
    selectProp(p->id);
    // Genesis 9 leaves its eyes, mouth and lashes to add-ons the scene file lists
    if(!f->fig->addons.empty() && f->fig->pose)
    {
      std::vector<WearRequest> requests;
      for(const fv::dson::PostLoadAddon& a : f->fig->addons)
        requests.push_back({a.file, a.name, a.presets});
      f->addonsPending = true;
      startWear(f, std::move(requests), {}, [this, f] {
        f->addonsPending = false;
        if(const auto p = findProp(f->id); p && p->figure == f)
        {
          publishEyes(*p);
          publishSkin(*p);
        }
        for(const auto& after : std::exchange(f->afterAddons, {}))
          after();
      });
    }
    if(then)
      then(p);
    // a load is a step of the history; a duplicate's or a restore's `then` says what it is
    else if(!restored)
      recordAdded(p, "Add " + p->name);
  });
}

// What a body has: dForce over what it wears and the collider that keeps its clothes out of it, and
// for a character the dents where props press into it, its ragdoll (Physics mode), its chest's soft
// bones and its flesh. Built once the prop has its kind (install, setKind).
void FvHost::Impl::buildBody(Prop& p)
{
  const std::shared_ptr<Loaded>& f = p.figure;
  if(!f || f->collider)
    return;
  if(f->fig->morphs && !f->fig->loaded.morphs.mainMeshes.empty())
  {
    const int body = f->fig->loaded.morphs.meshes[f->fig->loaded.morphs.mainMeshes[0]].mesh;
    f->dforce      = std::make_unique<fv::physics::Cloth>(f->fig->loaded.scene, *f->fig->morphs, body, f->fig->loaded.root);
    f->dforce->playing = [this] { return renderer->editAnimationControl().play; };
#ifdef FV_PHYSICS_GPU
    // the GPU solver, for a settle and for mode "gpu": on a queue of its own it settles and steps on the
    // pool, else on the application thread
    f->dforce->makeGpuSim = [this](std::vector<fv::physics::cloth::Surface> meshes, const fv::physics::cloth::Options& opts)
        -> std::shared_ptr<fv::physics::cloth::Backend> {
      if(!app)
        return nullptr;
      auto sim = std::make_shared<ClothGpu>(renderer->deviceAllocator(), app, std::move(meshes), opts);
      if(!sim->valid())
      {
        notice("dForce: the GPU solver could not start; simulating on the CPU");
        return nullptr;
      }
      sim->onStartFailed = [this] { notice("dForce: the GPU solver could not start; simulating on the CPU"); };
      return sim;
    };
#endif
    // the figure's shown clothing collides in the simulation (a belt, a bra, shoes), and so does what it
    // wears as a prop (an outfit is a Prop once a hat or a necklace of it mounts on a bone, stockings and
    // shoes with it; DAZ collides with every visible object); its anatomy and hair do not
    f->dforce->collidesWith = [fig = f->fig.get()](int mesh) {
      for(const fv::WornItem& w : fig->items)
        if(w.visible && (w.kind == "Clothing" || w.kind == "Prop") && std::find(w.meshes.begin(), w.meshes.end(), mesh) != w.meshes.end())
          return true;
      return false;
    };
    // FV_DFORCE_NO_FLOOR=1 leaves the body's capsule floor out (physics/cloth/capsules.hpp), and with it Live's
    // proxy of the body; FV_DFORCE_PROXY_LIVE=1 has Live meet the body as that proxy (physics/cloth/proxy.hpp),
    // not its faces as a settle does: each for an A/B
#pragma warning(suppress : 4996)
    if(const char* env = std::getenv("FV_DFORCE_NO_FLOOR"); env && *env && std::atoi(env) != 0)
      f->dforce->capsuleFloor = false;
#pragma warning(suppress : 4996)
    if(const char* env = std::getenv("FV_DFORCE_PROXY_LIVE"); env && *env && std::atoi(env) != 0)
      f->dforce->liveProxy = true;
    // Light cloth (physics/cloth/coarse.hpp) is the Wardrobe tab's switch (dforce.light), off at first;
    // FV_DFORCE_LIGHT=<the copy's faces' width, cm> turns it on for every figure at that width, to try one
#pragma warning(suppress : 4996)  // getenv: read once a figure
    if(const char* env = std::getenv("FV_DFORCE_LIGHT"); env && *env && std::atof(env) > 0)
    {
      f->dforce->lightCloth     = true;
      f->dforce->lightClothEdge = float(std::atof(env));
    }
    // off until the Wardrobe toggle (or a scene file) turns it on: a settle costs seconds on a dressed figure
    f->dforce->setEnabled(false);
    // dynamic hair stepped on the GPU, in the deform chain, where the retained scene is the renderer's;
    // FV_HAIR_CPU=1 steps it on the CPU instead, the reference
#pragma warning(suppress : 4996)
    const char* hairCpu    = std::getenv("FV_HAIR_CPU");
    f->dforce->hairOnGpu = renderer->feedsHostScene() && !(hairCpu && *hairCpu && std::atoi(hairCpu) != 0);
    // on from the start: a pass is a fraction of a second on the pool, and it is what keeps a garment
    // fitted to another shape or generation out of the body
    f->collider = std::make_unique<fv::wardrobe::Collider>(f->fig->loaded.scene, *f->fig->morphs, body, f->fig->loaded.root);
    f->collider->settings = [fig = f->fig.get()] {
      std::map<int, fv::dson::Smoothing> all;
      for(const fv::WornItem& w : fig->items)
        if(w.visible)
          for(auto [mesh, smoothing] : w.collision)
          {
            smoothing.tight = w.tight;
            all.emplace(mesh, smoothing);
          }
      return all;
    };
    f->collider->wornOrder = [fig = f->fig.get()] {
      std::vector<int> order;
      for(const fv::WornItem& w : fig->items)
        order.insert(order.end(), w.meshes.begin(), w.meshes.end());
      return order;
    };
    f->collider->owned = [raw = f.get()](int mesh) {
      const fv::Mesh& m = raw->fig->loaded.scene.meshes[size_t(mesh)];
      return raw->dforce && raw->dforce->enabled() && m.dforce && m.dforce->simulated();
    };
    // a person's body dents where props press into it; a creature's or a rigged prop's (a posable
    // chair) doesn't
    if(p.kind == PropKind::eCharacter)
    {
      f->contact            = std::make_unique<fv::physics::Contact>(f->fig->loaded.scene, *f->fig->morphs, body, f->fig->loaded.root);
      f->contact->colliders = [this, raw = f.get()] { return contactColliders(*raw); };
      f->contact->driven    = [this, raw = f.get()] { return renderer->editAnimationControl().play || movesNear(*raw); };
      // rain on the skin, off until asked; while a clip plays its drops ride the skin
      f->rain         = std::make_unique<fv::physics::Rain>(f->fig->loaded.scene, *f->fig->morphs, body, f->fig->loaded.root);
      f->rain->driven = [this] { return renderer->editAnimationControl().play; };
      // and a ragdoll, for Physics mode, and the chest's soft bones, in either
      if(f->fig->pose)
      {
        f->secondary = std::make_unique<fv::physics::Secondary>(f->fig->loaded.scene, *f->fig->pose, f->fig->loaded.root);
        f->flesh     = std::make_unique<fv::physics::Flesh>(f->fig->loaded.scene, *f->fig->morphs, body, f->fig->loaded.root);
        f->physics            = std::make_unique<fv::physics::FigurePhysics>(f->fig->loaded.scene, *f->fig->pose, f->fig->morphs.get(), body, f->fig->loaded.root);
        f->physics->colliders = [this, raw = f.get()] { return contactColliders(*raw, true, true); };
        f->flesh->colliders   = [this, raw = f.get()] { return fleshColliders(*raw); };
      }
      // the clothes are fitted and draped over the body as it will be once dented
      f->collider->waitWhile = [raw = f.get()] { return raw->contact && raw->contact->busy(); };
      f->dforce->waitWhile   = [raw = f.get()] { return raw->contact && raw->contact->busy(); };
    }
  }
}

// A body's machinery goes (a character treated as a prop): what it wears stays on and follows its rig,
// no longer fitted or draped. Each part waits for its own work on the pool as it goes.
void FvHost::Impl::dropBody(Loaded& f)
{
  f.flesh.reset();
  f.secondary.reset();
  f.physics.reset();
  f.contact.reset();
  f.contactPlaced.reset();
  f.collider.reset();
  f.dforce.reset();
  f.dforceVersion = f.collisionVersion = f.contactVersion = f.physicsVersion = f.secondaryVersion = f.fleshVersion = -1;
  for(const char* topic : {"dforce/", "contact/", "physics/", "secondary/", "soft/"})
    protocol->events().drop(topic + f.id);
  // the wardrobe topic says what collides no more
  publishWardrobe(f);
}

namespace {

// The library path's first folder, lower case: "people", "vehicles", "environments"...
std::string topFolder(const std::string& rel)
{
  std::string at = rel;
  while(!at.empty() && (at.front() == '/' || at.front() == '\\'))
    at.erase(at.begin());
  const size_t end = at.find_first_of("/\\");
  std::string  top = end == std::string::npos ? std::string() : at.substr(0, end);
  std::transform(top.begin(), top.end(), top.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  return top;
}

}  // namespace

// A DAZ file's kind: a character when its bones say which Genesis it is or it is from People; else by
// its library folder (Animals, Vehicles, Environments and Scenes) and what the file says it is (a scene
// or a scene subset is a set); else a prop, which the app's reading of the library may make more exact.
PropKind FvHost::Impl::classifyDaz(const Loaded& f, const KindInput& in) const
{
  if(in.forced && dazKind(*in.forced))
    return *in.forced;
  const std::string top = topFolder(in.rel.empty() ? figureSource(f) : in.rel);
  if(top == "people" || !figureGeneration(f).empty())
    return PropKind::eCharacter;
  PropKind kind = PropKind::eProp;
  if(top == "animals")
    kind = PropKind::eCreature;
  else if(top == "vehicles")
    kind = PropKind::eVehicle;
  else if(top == "environments" || top == "scenes" || in.assetType == "scene" || in.assetType == "scene_subset")
    kind = PropKind::eSet;
  if(kind == PropKind::eProp && in.hint && dazKind(*in.hint))
    kind = *in.hint;
  return kind;
}

void FvHost::Impl::setKind(Prop& p, PropKind kind)
{
  if(!p.figure || !dazKind(p.kind))
    throw std::runtime_error(p.name + " is a " + kindName(p.kind) + ": only a DAZ object is treated as another kind");
  if(!dazKind(kind))
    throw std::runtime_error(std::string("a DAZ object can't be treated as a ") + kindName(kind));
  if(kind == p.kind)
    return;
  const bool wasBody = bodyKind(p.kind);
  // a character's contact and Physics mode come and go with the kind, so a creature made a character
  // builds the body again
  if(wasBody && (!bodyKind(kind) || (p.kind == PropKind::eCharacter) != (kind == PropKind::eCharacter)))
    dropBody(*p.figure);
  p.kind = kind;
  if(bodyKind(kind) && !p.figure->collider)
  {
    buildBody(p);
    publishFigure(p);
  }
}

// The library path the figure was opened from, a rel when it came from the library.
std::string figureSource(const Loaded& figure)
{
  if(!figure.source.is_object())
    return {};
  if(figure.source.contains("rel"))
    return figure.source.value("rel", "");
  if(figure.source.contains("path"))
    return figure.source.value("path", "");
  return {};
}

// "Genesis 9", plus " Female" or " Male" when the path says. Bones cover a file whose path never does.
std::string figureGeneration(const Loaded& figure)
{
  const std::string source = figureSource(figure);
  std::vector<std::string> bones;
  if(figure.fig && figure.fig->pose)
    for(const auto& pb : figure.fig->pose->bones())
      if(!pb.name.empty())
        bones.push_back(pb.name);
  const auto gen = fv::wardrobe::identifyGeneration(source, bones, {});
  if(!gen)
    return {};
  std::string label = fv::wardrobe::label(*gen);
  const std::string gender = fv::wardrobe::genderHint(source);
  if(!gender.empty())
  {
    label.push_back(' ');
    label.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(gender[0]))));
    label.append(gender, 1, std::string::npos);
  }
  return label;
}

// What the panels learn when a figure is composed into the scene: its pose and what it wears.
void FvHost::Impl::publishFigure(Prop& p)
{
  if(p.figure->fig->pose)
    protocol->events().snapshot("pose/" + p.id, poseSnapshot(*p.figure));
  publishWardrobe(*p.figure);
  publishDforce(*p.figure, true);
  publishContact(*p.figure);
  publishPhysics(*p.figure);
  publishSecondary(*p.figure);
  publishSoft(*p.figure);
}
