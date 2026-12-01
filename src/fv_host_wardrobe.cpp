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
// FvHost: what a figure wears (wear, wardrobe.*) and its dForce cloth.
//

#include "fv_host_impl.hpp"

#include <figure/nif/nif_wear.hpp>

//--------------------------------------------------------------------------------------------------
// Wardrobe

// Topic "wardrobe/<prop>": {figure, items, collision: {enabled, busy, corrected}}; `collision` is the
// collider's state (meshes it holds out of the body now), when the figure has one.
void FvHost::Impl::publishWardrobe(Loaded& f)
{
  Json items = Json::object();
  for(const fv::WornItem& w : f.fig->items)
  {
    const fv::ClothState cloth = f.fig->clothOf(w);
    items["i:" + std::to_string(w.id)] = {{"label", w.label},
                                          {"kind", w.kind},
                                          {"rel", w.rel},
                                          {"visible", w.visible},
                                          {"own", w.rel.empty()},
                                          {"channels", w.channels.size()},
                                          {"collision", !w.collision.empty()},
                                          {"tight", w.tight},
                                          // refitted from another generation: by which path, and whether there is a choice
                                          {"fit", {{"by", w.fitted}, {"able", w.fitAble}, {"common", w.commonFit}}},
                                          {"skinHidden", w.tightPolys.size()},
                                          {"reduced", w.reduced},
                                          {"keepFull", w.keepFull},
                                          {"cloth", {{"able", cloth.able}, {"native", cloth.native}, {"on", cloth.on}, {"strength", cloth.strength}, {"loosest", cloth.loosest}, {"strands", cloth.strands}, {"volume", cloth.volume}}}};
    // its scene meshes, as the materials topic's items list theirs: which surfaces are this item's
    items["i:" + std::to_string(w.id)]["meshes"] = w.meshes;
    // the colour preset on it, null for its own; absent, as it was worn
    if(const auto c = f.colors.find(w.id); c != f.colors.end())
    {
      items["i:" + std::to_string(w.id)]["color"] = c->second.rel.empty() ? Json(nullptr) : Json(c->second.rel);
      if(c->second.automatic)
        items["i:" + std::to_string(w.id)]["colorAuto"] = true;
    }
  }
  Json topic = {{"figure", f.id}, {"items", items}};
  if(f.collider)
  {
    f.collisionVersion = f.collider->version();
    topic["collision"] = {{"enabled", f.collider->enabled()}, {"busy", f.collider->busy()}, {"corrected", f.collider->corrected()}};
  }
  protocol->events().snapshot("wardrobe/" + f.id, topic);
}

// wardrobe.collision {prop, on}: the worn conforming meshes are pushed out of the posed body (true)
// or shown as they conform (false).
Json FvHost::Impl::wardrobeCollision(const Json& args)
{
  auto figure = bodyArg(args, "collision with its clothes");
  if(!figure || !figure->collider)
    throw std::runtime_error("no figure with a body is selected");
  figure->collider->setEnabled(args.value("on", true));
  publishWardrobe(*figure);
  return {{"ok", true}};
}

Json FvHost::Impl::wear(const Json& args)
{
  HostSettings s;
  {
    std::lock_guard lock(settingsMutex);
    s = settings;
  }
  std::string rel;
  if(args.contains("rel"))
    rel = args["rel"].get<std::string>();
  else if(const std::string path = args.at("path").get<std::string>(); fv::nif::isNif(path))
    // a Skyrim outfit piece is worn from where it is (figure/nif/nif_wear.hpp)
    rel = path;
  else
  {
    const auto lib = libraryFor(s, pathOf(path));
    if(!lib)
      throw std::runtime_error(path + " is not in a DAZ content library (no data folder above it)");
    rel = lib->second;
  }
  std::shared_ptr<Loaded> target = onApp([this, args] { return bodyArg(args, "clothing"); });
  if(!target || !target->fig->pose)
    throw std::runtime_error("Select a figure first: clothing and hair go on a figure with a skeleton.");
  WearRequest request{rel, "", {}};
  request.step = true;
  if(const auto it = args.find("iray"); it != args.end() && it->is_array())
    for(const Json& c : *it)
      if(c.is_string())
        request.iray.push_back(c.get<std::string>());
  return {{"job", startWear(target, {std::move(request)})}};
}

// Puts wearables on a figure: all of them are loaded and bound side by side on workers against one
// copy of the figure, then merged on the application thread in request order, and the renderer's
// scene is composed again once at the end. A prepare reads only that copy, so the order of the
// merges (and the keys they give) is the order of the requests.
uint64_t FvHost::Impl::startWear(std::shared_ptr<Loaded> target, std::vector<WearRequest> requests, std::function<void()> beforeBuild, std::function<void()> after,
                                 std::shared_future<void> commitAfter, WearLooks looks)
{
  HostSettings s;
  std::shared_ptr<fv::dson::Library> lib;
  {
    std::lock_guard lock(settingsMutex);
    s   = settings;
    lib = target->lib;
  }
  const uint64_t    jobId = ++jobs;
  const std::string label = "Wearing " + utf8Of(pathOf(requests.front().rel).stem());
  job(jobId, {{"label", label}, {"state", "running"}});
  const fv::mat::SkinMode skin = skinMode.load();
  // held by the worker and by what it posts last, whichever way the batch ends
  target->wearsRunning++;
  std::shared_ptr<void> running(nullptr, [target](void*) { target->wearsRunning--; });
  loaders.spawn([this, s, requests = std::move(requests), target, lib, jobId, label, skin, beforeBuild = std::move(beforeBuild), after = std::move(after),
                 commitAfter, looks = std::move(looks), running = std::move(running)] {
    // A batch that commits after something else (a restore after the figure's add-ons) prepares at
    // once and takes the wear lock only to commit; any other batch holds it throughout.
    std::unique_lock serial(target->wearMutex, std::defer_lock);
    if(!commitAfter.valid())
      serial.lock();
    bool any  = false;
    auto fail = [&](const std::string& what) {
      notice(what, "error");
      job(jobId, {{"label", label}, {"state", "failed"}, {"error", what}});
    };
    // A character lists material presets with its add-ons, but one preset often covers several (an
    // "all add-ons" preset on the eyebrows holds the eyes' and lashes' surfaces too), as DAZ applies
    // them to the whole figure: every add-on takes all of them, each surface where its node is.
    std::vector<std::string> addonPresets;
    for(const WearRequest& r : requests)
      if(!r.name.empty())
        for(const std::string& p : r.presets)
          if(std::find(addonPresets.begin(), addonPresets.end(), p) == addonPresets.end())
            addonPresets.push_back(p);
    std::mutex            presetMutex;  // the prepares run side by side
    std::set<std::string> presetMissing, presetMatched;
    auto applyPreset = [&](const std::string& presetRel, fv::SceneGraph& scene, bool report) {
      try
      {
        if(auto doc = target->fig->store().load(presetRel))
        {
          const fv::dson::MaterialPresetResult r = fv::dson::applyMaterialPreset(doc->json, scene, nullptr, fv::dson::definitionsIn(doc->json, target->fig->store()));
          if(report)
          {
            std::lock_guard lock(presetMutex);
            presetMissing.insert(r.missing.begin(), r.missing.end());
            presetMatched.insert(r.matched.begin(), r.matched.end());
          }
        }
      }
      catch(const std::exception& e)
      {
        notice(presetRel + ": " + e.what());
      }
    };
    using Clock          = std::chrono::steady_clock;
    const auto msSince   = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    // textures, the way the figure's were made: cooked where the cache has them (the rest cooked in
    // place once it is worn), or the sources; several at once
    const auto cook = [&](const std::vector<fv::build::TextureRequest>& requestsOf, std::vector<fv::build::TextureRequest>& uncooked) {
      auto found = resolveTextures(s, lib.get(), requestsOf, target->texturesFlipped, uncooked);
      prefetchImages(requestsOf, found);
      return found;
    };
    const auto tBatch    = Clock::now();
    // what is put on: an add-on whose node the figure already has is not put on twice
    // (by value: a timed-out onApp drops its task, but one already running finishes after this moves on)
    std::vector<const WearRequest*> todo;
    std::shared_ptr<fv::Figure::WearInputs> inputs;
    double                                  msBase = 0;
    try
    {
      std::vector<std::string> names;
      for(const WearRequest& r : requests)
        names.push_back(r.name);
      const auto worn = onApp([this, target, names] {
        std::vector<char> out(names.size(), 0);
        if(inScene(target))
          for(size_t i = 0; i < names.size(); i++)
            out[i] = !names[i].empty()
                     && std::any_of(target->fig->items.begin(), target->fig->items.end(),
                                    [&](const fv::WornItem& item) { return item.nodeNames.count(names[i]) > 0; });
        return out;
      });
      std::set<std::string> taken;
      for(size_t i = 0; i < requests.size(); i++)
        if(!worn[i] && (requests[i].name.empty() || taken.insert(requests[i].name).second))
          todo.push_back(&requests[i]);
      // the figure as it is now, copied on the application thread once for every prepare of the
      // batch: dials move its joint centres meanwhile, and commits grow it
      if(!todo.empty())
      {
        fv::timing::Scope t("wearBase (render thread)");
        const auto        tBase = Clock::now();
        inputs                  = std::make_shared<fv::Figure::WearInputs>(onApp([target] { return target->fig->wearInputs(); }));
        msBase                  = msSince(tBase);
      }
    }
    catch(const std::exception& e)
    {
      todo.clear();
      notice(e.what(), "error");
    }

    // every request prepared side by side, each on a thread of its own (a prepare waits on pool jobs,
    // so not on the pool): loaded, fitted and bound, its presets, strands and textures
    struct Slot
    {
      std::shared_ptr<fv::Figure::PreparedWear>                               prepared;
      std::unordered_map<std::string, std::optional<fv::build::TextureImage>> images;
      std::vector<fv::build::TextureRequest>                                  uncooked;  // shown with their fallbacks
      double                                                                  msPrep = 0, msStrands = 0, msWorker = 0;
      std::string                                                             error;
      // how much of its geometry it is built with: less each time GPU memory refuses it
      fv::WearQuality                                                         quality;
      // the Iray preset it took as it went on (WearRequest::iray), and its document
      std::string                                autoColor;
      std::shared_ptr<const fv::dson::Doc>       autoColorDoc;
    };
    std::vector<Slot> slots(todo.size());
    for(Slot& slot : slots)
      slot.quality.subdivision = s.subdivision;
    auto              prepare = [&](size_t i) {
      const WearRequest& request = *todo[i];
      Slot&              slot    = slots[i];
      const auto         tWear   = Clock::now();
      try
      {
        if(!accepting)
          return;
        job(jobId, {{"label", utf8Of(pathOf(request.rel).stem()) + ": loading"}, {"state", "running"}});
        const auto tPrep = Clock::now();
        fv::Figure::WearInputs own = *inputs;
        own.commonFit              = request.commonFit;
        slot.prepared              = target->fig->prepareWear(request.rel, slot.quality, own, target->texturesFlipped);
        slot.msPrep      = msSince(tPrep);
        // the material presets that go with it, applied to the wearable before its textures are looked up
        fv::SceneGraph& preparedScene = fv::Figure::preparedScene(*slot.prepared);
        {
          fv::timing::Scope t("material presets");
          if(const std::string brows = defaultBrowMaterial(preparedScene); !brows.empty())
            applyPreset(brows, preparedScene, false);
          for(const std::string& presetRel : request.name.empty() ? request.presets : addonPresets)
            applyPreset(presetRel, preparedScene, true);
          // as the character came: "Character's own" eyes are these (Genesis 9's are an add-on's)
          fv::dson::keepBaseline(preparedScene);
          // a 3Delight-era item takes the installed Iray preset that keeps its look, over its
          // baseline: its textures are cooked once, and its colour "own" takes it off again
          if(!request.iray.empty())
          {
            std::vector<std::shared_ptr<const fv::dson::Doc>> docs;
            std::vector<const fv::dson::Json*>                candidates;
            for(const std::string& c : request.iray)
            {
              std::shared_ptr<const fv::dson::Doc> doc;
              try
              {
                doc = target->fig->store().load(c);
              }
              catch(const std::exception&)
              {
              }
              docs.push_back(doc);
              candidates.push_back(doc ? &doc->json : nullptr);
            }
            if(const int k = fv::dson::chooseIrayPreset(preparedScene, candidates); k >= 0)
            {
              std::set<int> all;
              for(size_t m = 0; m < preparedScene.materials.size(); m++)
                all.insert(int(m));
              fv::dson::choosePreset(preparedScene, all, &docs[size_t(k)]->json, {},
                                     fv::dson::definitionsIn(docs[size_t(k)]->json, target->fig->store()));
              slot.autoColor    = request.iray[size_t(k)];
              slot.autoColorDoc = docs[size_t(k)];
            }
          }
        }
        // a strand hair's direction is measured here, so the composition on the render thread finds it
        const auto tStrands = Clock::now();
        {
          fv::timing::Scope t("strand directions");
          fv::build::measureStrands(preparedScene, target->texturesFlipped);
        }
        slot.msStrands = msSince(tStrands);
        // the wearable's textures
        job(jobId, {{"label", label + ": Textures"}, {"state", "running"}});
        fv::timing::Scope t("textures");
        const auto        requestsOf = fv::build::textureRequests(preparedScene, skin);
        const auto        found      = cook(requestsOf, slot.uncooked);
        for(size_t k = 0; k < requestsOf.size(); k++)
          slot.images[fv::build::requestKey(requestsOf[k])] = found[k];
      }
      catch(const std::exception& e)
      {
        slot.prepared.reset();
        slot.error = problemOf(e);
      }
      slot.msWorker = msSince(tWear);
    };
    {
      std::vector<std::thread> threads;
      for(size_t i = 1; i < todo.size(); i++)
        threads.emplace_back(prepare, i);
      if(!todo.empty())
        prepare(0);
      for(auto& t : threads)
        t.join();
    }

    // committed in request order, after what this batch waits for
    if(commitAfter.valid())
    {
      while(commitAfter.wait_for(100ms) != std::future_status::ready)
        if(!accepting)
          return;
      serial.lock();
    }
    for(size_t i = 0; i < todo.size(); i++)
    {
      const WearRequest& request = *todo[i];
      Slot&              slot    = slots[i];
      if(!accepting)
        return;
      // until it goes on: one GPU memory refuses is prepared again with less of its geometry
      while(true)
      {
        if(!slot.prepared)
        {
          if(!slot.error.empty())
          {
            const std::string problem = utf8Of(pathOf(request.rel).stem()) + ": " + slot.error;
            notice(problem, "error");
            if(looks.problems)
              post([problems = looks.problems, problem] { problems->push_back(problem); });
          }
          break;
        }
        auto done  = std::make_shared<std::promise<bool>>();
        auto ok    = done->get_future();
        auto again = std::make_shared<bool>(false);
        post([this, target, prepared = slot.prepared, rel = request.rel, ids = request.ids, keys = request.keys, only = request.only, step = request.step, feet = request.posesFeet, label,
              images = std::move(slot.images), uncooked = std::move(slot.uncooked), done, autoColor = slot.autoColor,
              autoColorDoc = slot.autoColorDoc, problems = looks.problems, quality = slot.quality, subdivision = s.subdivision, again]() mutable {
          if(!inScene(target))
          {
            done->set_value(false);
            return;
          }
          const fv::SceneGraph& preparedScene = fv::Figure::preparedScene(*prepared);
          const bool            smaller       = fv::wearCanShrink(preparedScene, quality);
          // the same garment again: what it replaces leaves as it comes
          uint64_t leaving = 0;
          for(int id : target->fig->itemsReplacedBy(*prepared, ids, only))
            if(const fv::WornItem* w = wornItem(*target->fig, id))
              leaving += geometryBytes(target->fig->loaded.scene, w->meshes, *renderer);
          const uint64_t bytes  = geometryBytes(preparedScene, *renderer);
          const uint64_t adding = bytes - std::min(bytes, leaving);
          // what doesn't fit comes in smaller while there is smaller to come; then all the same, said so
          const std::string shortfall = renderer->geometryShortfall(adding, smaller);
          if(!shortfall.empty() && smaller)
          {
            *again = true;
            done->set_value(false);
            return;
          }
          renderer->admitGeometry(adding);
          if(!shortfall.empty())
            notice(utf8Of(pathOf(rel).stem()) + " came in past GPU memory: " + shortfall);
          try
          {
            // what it may replace (the same garment again), as it was, for the step's undo
            std::map<int, Json> had;
            if(step)
              for(const fv::WornItem& w : target->fig->items)
                had[w.id] = itemRecord(*target, w);
            fv::WearResult r = target->fig->commitWear(prepared, rel, ids, keys, only, feet);
            if(only)
            {
              // one item of the file put back: the others are worn already, or were not
              std::vector<int> kept;
              for(int id : r.items)
                if(std::find(ids.begin(), ids.end(), id) != ids.end())
                  kept.push_back(id);
                else
                  target->fig->removeItem(id);
              r.items = std::move(kept);
            }
            std::string without;
            for(int id : r.items)
              for(fv::WornItem& w : target->fig->items)
                if(w.id == id)
                {
                  w.reduced = fv::wearShortfall(target->fig->loaded.scene, w.meshes, quality, subdivision);
                  if(without.empty())
                    without = w.reduced;
                }
            if(!without.empty())
              notice(utf8Of(pathOf(rel).stem()) + " came in with " + without + ", to fit GPU memory. The rest comes back by itself when there is room.");
            // hair left for a simulation to bring down (strandsUnsettled) comes down as it goes on,
            // though the figure's dForce is off until asked for; a scene file says for itself
            if(step && target->dforce && !target->dforce->enabled() && target->fig->fallsByItself(r.items))
            {
              target->dforce->setEnabled(true);
              publishDforce(*target, true);
            }
            if(step && !r.items.empty())
            {
              Json        undo = Json::array(), redo = Json::array();
              std::string what;
              for(int id : r.items)
                if(const fv::WornItem* w = wornItem(*target->fig, id))
                {
                  undo.push_back({{"cmd", "wardrobe.remove"}, {"args", {{"prop", target->id}, {"item", id}}}});
                  redo.push_back({{"cmd", "wardrobe.restore"}, {"args", {{"prop", target->id}, {"item", id}, {"record", itemRecord(*target, *w)}}}});
                  if(what.empty())
                    what = w->label.empty() ? utf8Of(pathOf(rel).stem()) : w->label;
                }
              for(int id : r.replaced)
                if(had.count(id))
                  undo.push_back({{"cmd", "wardrobe.restore"}, {"args", {{"prop", target->id}, {"item", id}, {"record", had[id]}}}});
              journal.record({.redo = redo, .undo = undo, .label = "Wear " + what, .at = std::chrono::steady_clock::now()});
              publishHistory();
            }
            for(auto& [key, image] : images)
              target->images.insert_or_assign(key, std::move(image));
            if(!uncooked.empty())
              cookInPlace(target, std::move(uncooked));
            // the Iray preset it took is its colour: undo, a scene file and "own" treat it as one
            if(!autoColor.empty() && autoColorDoc)
            {
              const fv::SceneGraph& scene   = target->fig->loaded.scene;
              const std::set<int>   targets = fv::dson::materialPresetTargets(autoColorDoc->json, scene);
              for(int id : r.items)
                for(const fv::WornItem& w : target->fig->items)
                  if(w.id == id)
                  {
                    std::set<int> owned;
                    for(int m : w.meshes)
                      if(m >= 0 && m < int(scene.meshes.size()))
                        for(int mi : scene.meshes[size_t(m)].materials)
                          if(targets.count(mi))
                            owned.insert(mi);
                    if(!owned.empty())
                      target->colors[id] = {autoColor, owned, true};
                  }
              publishWardrobe(*target);
              notice(utf8Of(pathOf(rel).stem()) + " is a 3Delight item: it took its installed Iray material, " + utf8Of(pathOf(autoColor).stem()) + ".", "info");
            }
            for(const std::string& w : r.warnings)
              notice(w);
            for(const std::string& n : r.notes)
              notice(n, "info");
            if(!r.missingBones.empty())
              notice(utf8Of(pathOf(rel).stem()) + ": this figure has no " + r.missingBones.front()
                     + (r.missingBones.size() > 1 ? " and " + std::to_string(r.missingBones.size() - 1) + " other bones" : "") + " to hang it from.");
            if(r.fit < 0.5)
              notice(utf8Of(pathOf(rel).stem())
                     + ": most of its bones found no match on this figure, so it was probably made for another figure and will not follow the pose.");
            done->set_value(true);
          }
          catch(const std::exception& e)
          {
            notice(utf8Of(pathOf(rel).stem()) + ": " + problemOf(e), "error");
            done->set_value(false);
          }
        });
        // the application thread merges it; a renderer that is closing never will
        const auto tCommit = Clock::now();
        {
          fv::timing::Scope timeCommit("commit (render thread)");
          while(ok.wait_for(100ms) != std::future_status::ready)
            if(!accepting)
              return;
        }
        any = ok.get() || any;
        if(fv::timing::enabled())
        {
          const double msCommit = msSince(tCommit);
          char         buf[256];
          std::snprintf(buf, sizeof buf, "wear summary: worker %.0f ms (prepare %.0f, strands %.0f), render thread %.0f ms (wearBase %.0f, commit %.0f)",
                        slot.msWorker, slot.msPrep, slot.msStrands, msBase + msCommit, msBase, msCommit);
          fv::timing::line(buf);
          fv::timing::report("wear " + utf8Of(pathOf(request.rel).stem()), msSince(tBatch));
        }
        if(!*again)
          break;
        const fv::WearQuality lower = fv::oneStepDown(slot.quality);
        slot                        = Slot{};
        slot.quality                = lower;
        prepare(i);
      }
    }
    // surfaces no worn item had; those of the figure itself took the character's preset at load
    for(const std::string& s : presetMatched)
      presetMissing.erase(s);
    if(!presetMissing.empty())
    {
      const auto unknown = onApp([target, names = presetMissing] {
        std::vector<std::string> out;
        for(const std::string& n : names)
          if(std::none_of(target->fig->loaded.scene.materials.begin(), target->fig->loaded.scene.materials.end(),
                          [&](const fv::Material& m) { return m.name == n; }))
            out.push_back(n);
        return out;
      });
      if(!unknown.empty())
      {
        std::string list;
        for(size_t i = 0; i < unknown.size() && i < 6; i++)
          list += (i ? ", " : "") + unknown[i];
        if(unknown.size() > 6)
          list += " and " + std::to_string(unknown.size() - 6) + " more";
        notice("Material presets name surfaces nothing worn has: " + list, "info");
      }
    }
    // `after` runs whatever happened, so a restore waiting on this wear still finishes
    if(!any)
    {
      fail("Nothing was put on.");
      post([looks, after] {
        if(looks.shape)
          looks.shape();
        if(looks.surfaces)
          looks.surfaces();
        if(after)
          after();
      });
      return;
    }
    // A restore's surfaces go on now, held from the scene that is about to go, and the textures
    // they ask for are made here; its dials and pose go on, settled, just before the build. The
    // composition then builds the figure as the file has it: nothing is lowered, uploaded or
    // imported again on the application thread after it.
    std::vector<fv::build::TextureRequest>              lookRequests;
    std::vector<std::optional<fv::build::TextureImage>> lookImages;
    if(looks.surfaces)
    {
      fv::timing::Scope t("restore surfaces and their textures");
      try
      {
        lookRequests = onApp([this, target, surfaces = looks.surfaces] {
          std::vector<fv::build::TextureRequest> missing;
          if(!inScene(target))
            return missing;
          if(const auto p = findProp(target->id); p && p->materials)
            p->materials->hold();
          surfaces();
          for(fv::build::TextureRequest& r : fv::build::textureRequests(target->fig->loaded.scene, skinMode.load()))
            if(!target->images.count(fv::build::requestKey(r)))
              missing.push_back(std::move(r));
          return missing;
        });
        // as the materials would have baked them, side by side
        lookImages.resize(lookRequests.size());
        sideBySide(lookRequests.size(), 8, [&](size_t k) { lookImages[k] = bakeTexture(lib, lookRequests[k], target->texturesFlipped); });
        prefetchImages(lookRequests, lookImages);
      }
      catch(const std::exception& e)
      {
        notice(problemOf(e), "error");
      }
    }
    post([this, target, jobId, label, beforeBuild, after, looks, lookRequests = std::move(lookRequests), lookImages = std::move(lookImages), running]() mutable {
      const auto releaseHeld = [&](bool refresh) {
        if(const auto p = findProp(target->id); p && p->figure == target && p->materials)
          p->materials->release(refresh);
      };
      if(!inScene(target))
      {
        job(jobId, {{"label", label}, {"state", "failed"}, {"error", "the figure left the scene"}});
        if(after)
          after();
        return;
      }
      for(size_t k = 0; k < lookRequests.size() && k < lookImages.size(); k++)
        target->images.insert_or_assign(fv::build::requestKey(lookRequests[k]), std::move(lookImages[k]));
      if(looks.shape)
      {
        fv::timing::Scope t("restore dials and pose, settled");
        {
          fv::timing::Scope ts("set", 5);
          looks.shape();
        }
        {
          fv::timing::Scope ts("settle (their files)", 5);
          target->fig->settle();
        }
        fv::timing::Scope tp("pump (into the meshes)", 5);
        target->fig->pump();  // into the meshes and binds the build reads; the composition drains the rest
      }
      // the composition's attach takes the surfaces from the build
      releaseHeld(false);
      if(beforeBuild)
        beforeBuild();
      requestCompose(label, [this, jobId, label, after] {
        job(jobId, {{"label", label}, {"state", "done"}});
        if(after)
          after();
      }, target.get());
    });
  });
  return jobId;
}

void FvHost::Impl::offerItemDetail()
{
  keepHairDensity();
  rs::ItemDetail detail;
  detail.making = detailMaking;
  detailItems.clear();
  if(!detailMaking && std::chrono::steady_clock::now() >= detailAgainAt)
  {
    int subdivision = 0;
    {
      std::lock_guard lock(settingsMutex);
      subdivision = settings.subdivision;
    }
    const std::shared_ptr<Prop> selected = view ? findProp(view->selectedProp()) : nullptr;
    for(const std::shared_ptr<Prop>& p : props)
    {
      if(!p->figure || !p->figure->feed || p->figure->wearsRunning > 0)
        continue;
      const fv::SceneGraph& scene = p->figure->fig->loaded.scene;
      for(const fv::WornItem& w : p->figure->fig->items)
      {
        if(!w.visible)
          continue;
        const fv::WearQuality now = fv::qualityOf(scene, w.meshes);
        DetailItem            item{p->figure, w.id, fv::oneStepDown(now), fv::oneStepUp(now, subdivision)};
        // a strand hair dynamic hair moves goes no finer than its density while it is on
        if(p->figure->dforce && p->figure->dforce->hairDynamic())
          item.higher.strandKeep = std::max(now.strandKeep, std::min(item.higher.strandKeep, p->figure->hairDensity));
        const uint64_t        key = ++detailKeys;
        rs::ItemDetail::Down  down{.item = key, .name = w.label, .selected = p == selected, .pinned = w.keepFull};
        uint64_t              upBytes = 0;
        for(int m : w.meshes)
          if(m >= 0 && m < int(scene.meshes.size()))
            for(int material : scene.meshes[size_t(m)].materials)
              if(const rs::MaterialId id = p->figure->feed->materialOf(material); !id.isNone())
                down.materials.push_back(id);
        for(int m : w.meshes)
        {
          if(m < 0 || m >= int(scene.meshes.size()))
            continue;
          const fv::Mesh& mesh = scene.meshes[size_t(m)];
          if(const float share = fv::shareAt(mesh, item.lower); share < 1)
            if(const rs::MeshId id = p->figure->feed->meshOf(m); !id.isNone())
              down.meshes.emplace_back(id, share);
          if(const float share = fv::shareAt(mesh, item.higher); share > 1)
            upBytes += uint64_t(double(geometryBytes(scene, std::vector<int>{m}, *renderer)) * (double(share) - 1));
        }
        if(upBytes > 0)
          detail.up.push_back({key, upBytes, down.materials});
        if(!down.meshes.empty())
          detail.down.push_back(std::move(down));
        detailItems.emplace(key, item);
      }
    }
  }
  renderer->setItemDetail(std::move(detail));
}

void FvHost::Impl::feedHairs(Loaded& f)
{
  if(!f.dforce || !f.feed || !renderer->feedsHostScene())
    return;
  rs::RetainedScene& scene  = renderer->hostScene();
  const auto         nodeOf = fv::physics::nodeOfMesh(f.fig->loaded.scene);
  std::set<int>      asked;
  for(const fv::physics::Cloth::GpuHair& g : f.dforce->gpuHairs())
  {
    if(!g.tables || g.mesh < 0 || size_t(g.mesh) >= nodeOf.size() || nodeOf[size_t(g.mesh)] < 0)
      continue;
    const rs::EntityId entity = f.feed->entityOf(nodeOf[size_t(g.mesh)]);
    const rs::MeshId   mesh   = f.feed->meshOf(g.mesh);
    if(entity.isNone() || mesh.isNone())
      continue;
    asked.insert(g.mesh);
    Loaded::FedHair& fed = f.fedHairs[g.mesh];
    // fed again as a new mesh or entity (a remake): the old one's dropped
    if((!fed.entity.isNone() && fed.entity != entity) || (!fed.mesh.isNone() && fed.mesh != mesh))
    {
      scene.setHairSim(fed.entity, fed.mesh, std::nullopt);
      fed = {};
    }
    const bool newTables = fed.tablesFrom != g.tables, newField = fed.fieldFrom != g.field;
    if(!newTables && !newField && fed.serial == g.serial && fed.entity == entity)
      continue;
    if(newTables)
    {
      auto t = std::make_shared<rs::HairTables>();
      t->strands.reserve(g.tables->strands.size());
      for(const fv::physics::hair::GpuTables::Strand& s : g.tables->strands)
      {
        shaderio::HairStrand o{};
        o.span    = {s.first, s.count, s.collide, 0u};
        o.leads   = {s.leads[0], s.leads[1], s.leads[2], 0};
        o.weights = {s.weights[0], s.weights[1], s.weights[2], s.strength};
        o.contact = {s.offset, s.lift, s.friction, s.shapeRoot};
        o.shape   = {s.shapeTip, 0.f, 0.f, 0.f};
        t->strands.push_back(o);
      }
      t->points.reserve(g.tables->points.size());
      for(const fv::physics::hair::GpuTables::Point& pt : g.tables->points)
        t->points.push_back({glm::uvec4(pt.vertex, pt.at, pt.strand, 0u), glm::vec4(pt.along, pt.length, 0.f, 0.f)});
      t->cageMap.resize(g.tables->cageStrand.size());
      for(size_t v = 0; v < t->cageMap.size(); v++)
        t->cageMap[v] = {g.tables->cageStrand[v], g.tables->cageAt[v]};
      t->cageAlong      = g.tables->cageAlong;
      t->cageLead.resize(g.tables->cageLead.size());
      t->cageShare.resize(g.tables->cageShare.size());
      for(size_t v = 0; v < t->cageLead.size(); v++)
      {
        const auto& l = g.tables->cageLead[v];
        const auto& u = g.tables->cageShare[v];
        t->cageLead[v]  = {l[0], l[1], l[2], l[3]};
        t->cageShare[v] = {u[0], u[1], u[2], u[3]};
      }
      fed.tables        = std::move(t);
      fed.tablesFrom    = g.tables;
    }
    if(newField)
    {
      if(g.field)
      {
        auto fl      = std::make_shared<rs::HairField>();
        fl->distance = g.field->distance;
        fl->origin   = {g.field->origin[0], g.field->origin[1], g.field->origin[2]};
        fl->cell     = g.field->cell;
        fl->size     = {uint32_t(std::max(0, g.field->size[0])), uint32_t(std::max(0, g.field->size[1])), uint32_t(std::max(0, g.field->size[2]))};
        fed.field    = std::move(fl);
      }
      else
        fed.field = nullptr;
      fed.fieldFrom = g.field;
    }
    rs::HairSim sim;
    sim.tables = fed.tables;
    sim.field  = fed.field;
    glm::mat4 carry(1.f), fieldFrom(1.f);
    for(int c = 0; c < 4; c++)
      for(int r = 0; r < 4; r++)
      {
        carry[c][r]     = float(g.carry.e[size_t(c * 4 + r)]);
        fieldFrom[c][r] = float(g.fieldFrom.e[size_t(c * 4 + r)]);
      }
    // a step the scene saw already is asked again only for its tables or grid: no time goes by
    sim.step     = {.seconds   = fed.serial == g.serial ? 0.0 : g.seconds,
                    .carry     = fed.serial == g.serial ? glm::mat4(1.f) : carry,
                    .gravity   = {g.gravity[0], g.gravity[1], g.gravity[2]},
                    .stiffness = g.stiffness,
                    .damping   = g.damping,
                    .cling     = g.cling,
                    .awake     = g.awake,
                    .serial    = g.serial,
                    .fieldFrom = fieldFrom};
    fed.serial   = g.serial;
    fed.entity   = entity;
    fed.mesh     = mesh;
    scene.setHairSim(entity, mesh, std::move(sim));
  }
  for(auto it = f.fedHairs.begin(); it != f.fedHairs.end();)
  {
    if(asked.count(it->first))
    {
      ++it;
      continue;
    }
    if(!it->second.entity.isNone())
      scene.setHairSim(it->second.entity, it->second.mesh, std::nullopt);
    it = f.fedHairs.erase(it);
  }
}

void FvHost::Impl::keepHairDensity()
{
  if(detailMaking)
    return;
  int subdivision = 0;
  {
    std::lock_guard lock(settingsMutex);
    subdivision = settings.subdivision;
  }
  for(const std::shared_ptr<Prop>& p : props)
  {
    const std::shared_ptr<Loaded>& f = p->figure;
    if(!f || !f->dforce || !f->feed || f->wearsRunning > 0)
      continue;
    // on: at its density; off, what it was made at for it comes back (all of it, as room allows)
    const bool  on   = f->dforce->hairDynamic();
    const float want = on ? f->hairDensity : 1.f;
    if(!f->hairDensityPending && !on)
      continue;
    const fv::SceneGraph& scene = f->fig->loaded.scene;
    for(const fv::WornItem& w : f->fig->items)
    {
      const bool strands = std::any_of(w.meshes.begin(), w.meshes.end(), [&](int m) {
        return m >= 0 && m < int(scene.meshes.size()) && scene.meshes[size_t(m)].geo && scene.meshes[size_t(m)].geo->ribbon;
      });
      if(!w.visible || !strands)
        continue;
      fv::WearQuality quality = fv::qualityOf(scene, w.meshes);
      // finer than it should be is made coarser whenever it is; coarser (memory ran short, or the density went
      // up) only when asked
      const bool down = quality.strandKeep > want + 1e-3f, up = quality.strandKeep < want - 1e-3f && f->hairDensityPending;
      if(!down && !up)
        continue;
      quality.strandKeep = want;
      auto remade        = f->fig->remakeInputs(w.id, quality);
      if(!remade)
        continue;
      detailMaking = true;
      loaders.spawn([this, weak = std::weak_ptr<Loaded>(f), remade, flipped = f->texturesFlipped, subdivision] {
        bool built = true;
        try
        {
          fv::timing::Scope t("dynamic hair: an item made at its density");
          fv::Figure::buildRemade(*remade);
          fv::build::measureStrands(remade->scene, flipped);
        }
        catch(const std::exception& e)
        {
          LOGW("[fv] dynamic hair's density: %s\n", e.what());
          built = false;
        }
        post([this, weak, remade, built, subdivision] {
          detailMaking                  = false;
          const std::shared_ptr<Loaded> f = weak.lock();
          if(!built || !f || !inScene(f) || !f->fig->commitRemade(*remade, subdivision))
            return;
          publishWardrobe(*f);
          if(f->feed)
            feedWhole(*f);
          // the next item, if any, from the next offer
        });
      });
      return;
    }
    // every strand hair at it
    f->hairDensityPending = false;
  }
}

void FvHost::Impl::stepItemDetail(uint64_t key, bool up)
{
  const auto found = detailItems.find(key);
  if(found == detailItems.end() || detailMaking)
    return;
  const std::shared_ptr<Loaded> f = found->second.figure.lock();
  if(!f || !inScene(f) || f->wearsRunning > 0)
    return;
  auto remade = f->fig->remakeInputs(found->second.item, up ? found->second.higher : found->second.lower);
  if(!remade)
    return;
  detailMaking = true;
  loaders.spawn([this, weak = std::weak_ptr<Loaded>(f), remade, up, flipped = f->texturesFlipped] {
    bool built = true;
    try
    {
      fv::timing::Scope t(up ? "an item made finer" : "an item made coarser");
      fv::Figure::buildRemade(*remade);
      // on this thread, or the first feed would measure them on the frame
      fv::build::measureStrands(remade->scene, flipped);
    }
    catch(const std::exception& e)
    {
      LOGW("[fv] an item's detail: %s\n", e.what());
      built = false;
    }
    post([this, weak, remade, up, built] {
      detailMaking = false;
      if(!built)
        detailAgainAt = std::chrono::steady_clock::now() + std::chrono::seconds(30);
      const std::shared_ptr<Loaded> f = weak.lock();
      if(!built || !f || !inScene(f))
        return;
      int subdivision = 0;
      {
        std::lock_guard lock(settingsMutex);
        subdivision = settings.subdivision;
      }
      if(!f->fig->commitRemade(*remade, subdivision))
        return;
      publishWardrobe(*f);
      if(f->feed)
        feedWhole(*f);
      if(const fv::WornItem* w = wornItem(*f->fig, remade->item); w && !up && !std::exchange(detailNoticed, true))
        notice("GPU memory is nearly full, so " + w->label + " is drawn with " + w->reduced + " for now. Items come back by themselves when there is room.", "info");
    });
  });
}

Json FvHost::Impl::itemRecord(const Loaded& f, const fv::WornItem& w) const
{
  Json rec = {{"rel", w.rel}, {"piece", pieceOfKey(w.key)}, {"key", w.key}, {"label", w.label}, {"visible", w.visible},
              {"cloth", {{"on", w.cloth.on ? Json(*w.cloth.on) : Json()}, {"strength", w.cloth.strength}, {"volume", w.cloth.volume}}}};
  if(w.tight != 0)
    rec["tight"] = w.tight;
  if(w.keepFull)
    rec["keepFull"] = true;
  if(w.commonFit)
    rec["fit"] = "common";
  // its dials as they are set: they leave with it
  Json dials = Json::object();
  for(const std::string& name : w.channels)
    if(const fv::morph::Channel* c = f.fig->morphs->channel(name); c && !c->hidden && c->value != c->loaded)
      dials[name] = c->value;
  if(!dials.empty())
    rec["dials"] = std::move(dials);
  if(const auto c = f.colors.find(w.id); c != f.colors.end())
    rec["color"] = c->second.rel.empty() ? Json() : Json(c->second.rel);
  // its surfaces' edits, in the order its meshes have them
  Json                  edits = Json::array();
  const auto            p     = findProp(f.id);
  const fv::SceneGraph& scene = f.fig->loaded.scene;
  std::set<int>         seen;
  for(int m : w.meshes)
    if(m >= 0 && m < int(scene.meshes.size()))
      for(int mi : scene.meshes[size_t(m)].materials)
        if(seen.insert(mi).second)
          edits.push_back(p && p->materials ? p->materials->editsOf(mi) : Json::object());
  rec["materials"] = edits;
  return rec;
}

Json FvHost::Impl::wardrobeRestore(const Json& args)
{
  const auto p = figureProp(args);
  if(!p || !p->figure->fig->pose)
    throw std::runtime_error("no such figure");
  std::shared_ptr<Loaded> target = p->figure;
  const int               id     = itemId(args);
  const Json&             rec    = args.at("record");
  if(wornItem(*target->fig, id))
    throw std::runtime_error("i:" + std::to_string(id) + " is worn already");
  WearRequest request{rec.at("rel").get<std::string>(), "", {}};
  request.ids.assign(size_t(std::max(rec.value("piece", 0), 0)) + 1, 0);
  request.ids.back() = id;
  request.keys.assign(request.ids.size(), "");
  request.keys.back() = rec.value("key", std::string());
  request.only        = true;
  request.commonFit   = rec.value("fit", std::string()) == "common";
  // as it was: shown or hidden and its cloth before the build, its colour and edits once its surfaces are in
  auto before = [this, target, id, rec] {
    if(!wornItem(*target->fig, id))
      return;
    target->fig->setItemVisible(id, rec.value("visible", true));
    const Json&         c = rec.value("cloth", Json::object());
    std::optional<bool> on;
    if(c.contains("on") && c["on"].is_boolean())
      on = c["on"].get<bool>();
    target->fig->setItemCloth(id, on, c.value("strength", 1.f), c.value("volume", fv::dson::kStrandVolume));
    target->fig->setItemTight(id, rec.value("tight", 0.f));
    target->fig->setItemKeepFull(id, rec.value("keepFull", false));
    std::vector<std::pair<std::string, double>> dials;
    const Json saved = rec.value("dials", Json::object());
    for(const auto& [name, value] : saved.items())
      if(target->fig->morphs->channel(name))
        dials.emplace_back(name, value.get<double>());
    if(!dials.empty())
      target->fig->morphs->setMany(dials);
  };
  auto after = [this, target, id, rec] {
    const auto q = findProp(target->id);
    const fv::WornItem* w = wornItem(*target->fig, id);
    if(!q || q->figure != target || !w)
      return;
    if(rec.contains("color") && (rec["color"].is_string() || rec["color"].is_null()))
    {
      const std::string rel = rec["color"].is_string() ? rec["color"].get<std::string>() : std::string();
      std::shared_ptr<const fv::dson::Doc> doc;
      if(rel.empty() || (doc = target->fig->store().load(rel)))
        applyItemColor(*q, {id}, rel, doc ? &doc->json : nullptr, true);
    }
    if(q->materials)
    {
      const fv::SceneGraph& scene = target->fig->loaded.scene;
      std::vector<int>      mats;
      std::set<int>         seen;
      for(int m : w->meshes)
        if(m >= 0 && m < int(scene.meshes.size()))
          for(int mi : scene.meshes[size_t(m)].materials)
            if(seen.insert(mi).second)
              mats.push_back(mi);
      const Json& edits = rec.value("materials", Json::array());
      for(size_t k = 0; k < mats.size() && k < edits.size(); k++)
        if(edits[k].is_object() && !edits[k].empty())
          q->materials->set({{"material", mats[k]}, {"values", edits[k]}});
    }
    publishWardrobe(*target);
  };
  return {{"job", startWear(target, {std::move(request)}, before, after)}, {"prop", target->id}};
}

// Taken off, an item is hidden in the renderer's scene and stays there, buffers and BLAS, until the
// next composition (a wear, a geograft shown or hidden, a prop added) leaves it out. A geograft gives
// the body its polygons back, which changes the body's indices: that still composes the scene again.
Json FvHost::Impl::wardrobeRemove(const Json& args)
{
  auto figure = figureArg(args);
  if(!figure)
    throw std::runtime_error("no such figure");
  const int           id   = itemId(args);
  const fv::WornItem* item = wornItem(*figure->fig, id);
  if(!item)
    throw std::runtime_error("no such item");
  const bool geograft = !item->hiddenPolys.empty();
  const auto objects  = item->objects;
  figure->fig->removeItem(id);
  // shoes give the feet their pose back
  if(figure->fig->pose)
    protocol->events().snapshot("pose/" + figure->id, poseSnapshot(*figure));
  if(geograft)
  {
    requestCompose("Taking off", {}, figure.get());
    return {{"ok", true}};
  }
  showItem(*figure, objects, false);
  // what it holds on the GPU goes now: taking something off is what a refused wear asks of the user,
  // and undo wears it again from its file whether it stayed or not
  if(figure->feed && renderer->feedsHostScene())
    feedWhole(*figure);
  if(figure->collider)
    figure->collider->poke();
  publishWardrobe(*figure);
  if(figure->dforce)
    figure->dforce->poke();
  return {{"ok", true}};
}

// wardrobe.cloth {prop, item, on?: bool | null, strength?, volume?}: dForce on one item (figure.hpp,
// clothSettings): true drapes it, at the defaults when its file has no simulation settings, false
// holds it, null leaves it to the file; `strength` scales the weights. Turning an item on turns the
// figure's dForce on, so the choice shows.
Json FvHost::Impl::wardrobeCloth(const Json& args)
{
  auto figure = figureArg(args);
  if(!figure)
    throw std::runtime_error("no such figure");
  const int           id   = itemId(args);
  const fv::WornItem* item = wornItem(*figure->fig, id);
  if(!item)
    throw std::runtime_error("no such item");
  std::optional<bool> on = item->cloth.on;
  if(args.contains("on"))
    on = args["on"].is_boolean() ? std::optional<bool>(args["on"].get<bool>()) : std::nullopt;
  const float strength = args.value("strength", item->cloth.strength);
  const auto  changed  = figure->fig->setItemCloth(id, on, strength, args.value("volume", item->cloth.volume));
  if(figure->dforce)
  {
    if(on && *on && !figure->dforce->enabled())
      figure->dforce->setEnabled(true);
    figure->dforce->changed(changed, false);
    figure->dforce->poke();
  }
  if(figure->collider)
    figure->collider->poke();
  publishWardrobe(*figure);
  if(figure->dforce)
    publishDforce(*figure, true);
  return {{"ok", true}};
}

// wardrobe.fit {prop, item, fit: "common" | "old"}: how an item made for another generation takes the
// figure's shape (wardrobe::FitPath). A fit is made as the item goes on, so it is taken off and put
// on again the other way, as it was: under its id, with its settings, dials, colour and surface edits.
Json FvHost::Impl::wardrobeFit(const Json& args)
{
  auto figure = figureArg(args);
  if(!figure)
    throw std::runtime_error("no such figure");
  const fv::WornItem* item = wornItem(*figure->fig, itemId(args));
  if(!item)
    throw std::runtime_error("no such item");
  if(item->rel.empty())
    throw std::runtime_error("an item that came with the scene file can't be fitted again");
  const bool common = args.at("fit").get<std::string>() == "common";
  if(item->commonFit == common)
    return {{"ok", true}};
  Json rec = itemRecord(*figure, *item);
  if(common)
    rec["fit"] = "common";
  else
    rec.erase("fit");
  wardrobeRemove(args);
  Json restore      = args;
  restore["record"] = std::move(rec);
  return wardrobeRestore(restore);
}

// wardrobe.tight {prop, item, amount}: how skin tight one item is, 0 as it was made to 1 on the skin
// (figure/wardrobe/collider.hpp). The collider applies it, so it needs collision on, and a mesh dForce
// drapes takes no notice.
Json FvHost::Impl::wardrobeTight(const Json& args)
{
  auto figure = figureArg(args);
  if(!figure)
    throw std::runtime_error("no such figure");
  if(!figure->fig->setItemTight(itemId(args), args.at("amount").get<float>()))
    throw std::runtime_error("no such item");
  if(figure->collider)
    figure->collider->pokeNow();
  publishWardrobe(*figure);
  return {{"ok", true}};
}

Json FvHost::Impl::wardrobeKeepFull(const Json& args)
{
  auto figure = figureArg(args);
  if(!figure)
    throw std::runtime_error("no such figure");
  const int id = itemId(args);
  if(!figure->fig->setItemKeepFull(id, args.value("on", false)))
    throw std::runtime_error("no such item");
  if(figure->feed)
    figure->feed->syncKeepFull(figure->fig->loaded.scene);
  publishWardrobe(*figure);
  return {{"ok", true}};
}

Json FvHost::Impl::wardrobeVisible(const Json& args)
{
  auto figure = figureArg(args);
  if(!figure)
    throw std::runtime_error("no such figure");
  const int           id      = itemId(args);
  const bool          visible = args.at("visible").get<bool>();
  const fv::WornItem* item    = wornItem(*figure->fig, id);
  if(!item)
    throw std::runtime_error("no such item");
  figure->fig->setItemVisible(id, visible);
  if(!item->hiddenPolys.empty())
  {
    requestCompose("Showing", {}, figure.get());
    return {{"ok", true}};
  }
  showItem(*figure, item->objects, visible);
  if(figure->collider)
    figure->collider->poke();
  publishWardrobe(*figure);
  if(figure->dforce)
    figure->dforce->poke();
  return {{"ok", true}};
}

// An item's nodes shown or hidden in the renderer's scene as they are, without composing it again
// (taken off, they go at the next composition's feed).
void FvHost::Impl::showItem(const Loaded& f, const std::vector<std::pair<int, std::string>>& objects, bool visible)
{
  if(!f.feed || !renderer->feedsHostScene())
    return;
  rs::RetainedScene& scene = renderer->hostScene();
  for(const auto& [node, bone] : objects)
    if(const rs::EntityId e = f.feed->entityOf(node); scene.entity(e))
      scene.setVisible(e, visible);
}

//--------------------------------------------------------------------------------------------------
// dForce

// Topic "dforce/<prop>": {figure, enabled, mode, light, active, busy, draped, hair}, when it changes. `hair`
// is dynamic hair's: whether there is a strand hair for it (available), on, moving (awake), its stiffness,
// damping and cling.
void FvHost::Impl::publishDforce(Loaded& f, bool force)
{
  if(!f.dforce)
    return;
  const fv::physics::Cloth& d       = *f.dforce;
  const bool                strands = d.hasStrandHair();
  if(!force && f.dforceVersion == d.version() && f.dforceStrands == strands)
    return;
  f.dforceVersion = d.version();
  f.dforceStrands = strands;
  protocol->events().snapshot("dforce/" + f.id, {{"figure", f.id},
                                                 {"enabled", d.enabled()},
                                                 {"mode", d.mode() == fv::physics::ClothMode::eLive ? "live" : d.mode() == fv::physics::ClothMode::eLiveGpu ? "gpu" : "settle"},
                                                 {"light", d.light()},
                                                 {"active", d.active()},
                                                 {"busy", d.busy()},
                                                 {"draped", d.draped()},
                                                 {"hair", dforceHairState(d, strands, f.hairDensity)}});
}

// dforce.enable {prop, on}: cloth drapes (true) or shows the conforming shape (false);
// dforce.mode {prop, mode}: "settle" (once the pose stops changing), "live" (every frame) or "gpu"
// (every frame, on the experimental GPU solver, in a build with FV_PHYSICS_GPU);
// dforce.light {prop, on}: the cloth simulates as a light copy of itself, its own vertices riding on it;
// dforce.hair {prop, on?, stiffness?, damping?, cling?, density?, strands?}: dynamic hair, its spring,
// damping and how much it clings to the body,
// the share of its strands drawn while it is on and how many are simulated, apart from the cloth (dForce
// stays on or off);
// dforce.resimulate {prop} settles the cloth now.
Json FvHost::Impl::dforceCommand(const std::string& cmd, const Json& args)
{
  auto figure = bodyArg(args, "dForce");
  if(!figure || !figure->dforce)
    throw std::runtime_error("no figure with dynamic clothing is selected");
  if(cmd == "enable")
  {
    figure->dforce->setEnabled(args.value("on", true));
    // a mesh the simulation takes over (or gives back) changes hands with the collider
    if(figure->collider)
      figure->collider->poke();
  }
  else if(cmd == "mode")
    figure->dforce->setMode(dforceMode(args.value("mode", "settle")));
  else if(cmd == "light")
    figure->dforce->setLight(args.value("on", true));
  else if(cmd == "hair")
  {
    fv::physics::Cloth& d = *figure->dforce;
    if(args.contains("stiffness") || args.contains("damping"))
      d.setHairMotion(args.value("stiffness", d.hairStiffness()), args.value("damping", d.hairDamping()));
    if(const auto c = args.find("cling"); c != args.end() && c->is_number())
      d.setHairCling(c->get<float>());
    if(const auto n = args.find("strands"); n != args.end() && n->is_number())
      d.setHairStrands(size_t(std::max(0.0, n->get<double>())));
    if(const auto k = args.find("density"); k != args.end() && k->is_number())
    {
      const float density = std::clamp(k->get<float>(), kLeastHairDensity, 1.f);
      if(density != figure->hairDensity)
      {
        figure->hairDensity        = density;
        figure->hairDensityPending = true;
      }
    }
    // apart from the cloth: dForce stays as it is
    if(const auto on = args.find("on"); on != args.end() && on->is_boolean())
    {
      d.setHairDynamic(on->get<bool>());
      figure->hairDensityPending = true;
    }
    keepHairDensity();
  }
  else
    figure->dforce->resimulate();
  publishDforce(*figure, true);
  return {{"ok", true}};
}
