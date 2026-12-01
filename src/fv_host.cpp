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
// FvHost: the protocol's commands and topics, and the application-thread hooks. The rest of its
// implementation is in the fv_host_<area>.cpp files (fv_host_impl.hpp).
//

#include "fv_host_impl.hpp"
#include "white_balance.hpp"

#include <figure/dson/listing.hpp>
#include <figure/dson/store.hpp>
#include <figure/wardrobe/fit/bases.hpp>

//--------------------------------------------------------------------------------------------------

FvHost::FvHost(HostRenderer* renderer, std::shared_ptr<FvProtocol> protocol, nvutils::ParameterRegistry* registry)
    : m_impl(std::make_unique<Impl>())
{
  Impl& s     = *m_impl;
  s.renderer  = renderer;
  s.protocol  = std::move(protocol);
  s.registry  = registry;
  s.loaders.onError = [impl = m_impl.get()](const std::string& what) { impl->notice(what, "error"); };
  auto& cmds  = s.protocol->commands();
  Impl* impl  = m_impl.get();
  // the figure library's phase timers (loads, wears, glTF builds) go to the log
  fv::timing::setSink([](const std::string& line) { LOGI("%s\n", line.c_str()); });
  // what this build has beyond the protocol, so the app offers only that
#ifdef FV_PHYSICS_GPU
  s.protocol->setFeatures({{"dforceGpu", true}});
#else
  s.protocol->setFeatures({{"dforceGpu", false}});
#endif
  renderer->setMaxTextureExtent(uint32_t(std::max(s.settings.maxTextureSize, 0)));
  renderer->setNoticeSink([impl](const std::string& text) { impl->notice(text); });
  renderer->setMemorySink([impl](const HostRenderer::MemoryReport& r) {
    impl->protocol->events().snapshot("memory", {{"lowered", r.lowered}, {"largest", r.largest}, {"parked", r.parked}, {"spilledBytes", r.spilledBytes},
                                                 {"letGoHidden", r.letGoHidden}, {"settled", r.settled}, {"budgetBytes", r.budget}, {"usedBytes", r.used},
                                                 {"geometryBytes", r.geometry}, {"textureBytes", r.textures}, {"nextToGo", r.nextToGo}});
  });
  renderer->setDetailSink([impl](uint64_t item, bool up) { impl->stepItemDetail(item, up); });

  cmds.add("settings.apply", [impl](const Json& args) {
    std::lock_guard lock(impl->settingsMutex);
    HostSettings&       st = impl->settings;
    // an install or an uninstall: what was read of the library is out of date, or a character loaded
    // right after installing its morphs misses them until a restart
    if(args.value("contentChanged", false))
    {
      fv::dson::Store::clearShared();
      fv::dson::clearListings();
      // a Genesis base installed after a wear found it missing
      fv::wardrobe::clearBaseCages();
    }
    if(args.contains("libraryRoots"))
    {
      st.roots.clear();
      for(const auto& r : args["libraryRoots"])
        st.roots.push_back(pathOf(r.get<std::string>()));
    }
    st.rootId         = args.value("rootId", st.rootId);
    st.texServer      = args.value("texServer", st.texServer);
    st.maxTextureSize = args.value("maxTextureSize", st.maxTextureSize);
    impl->renderer->setMaxTextureExtent(uint32_t(std::max(st.maxTextureSize, 0)));
    st.subdivision    = args.value("subdivision", st.subdivision);
    st.originalTextures = args.value("originalTextures", st.originalTextures);
    // the backdrop's kit: another folder, or the same one filled since (backdropKitChanged), is read again
    if(args.contains("backdropKit") || args.value("backdropKitChanged", false))
    {
      const std::filesystem::path kit = args.contains("backdropKit") && args["backdropKit"].is_string() ? pathOf(args["backdropKit"].get<std::string>()) : st.backdropKit;
      const bool                  reread = kit != st.backdropKit || args.value("backdropKitChanged", false);
      st.backdropKit                     = kit;
      if(reread)
        impl->post([impl] {
          impl->applyBackdrop(true);
          impl->applyLighting(false);
        });
    }
    // the catalogue a planet is settled from: read when its folder is given, or is another
    if(args.contains("placesDir") && args["placesDir"].is_string())
      if(const std::filesystem::path dir = pathOf(args["placesDir"].get<std::string>()); dir != st.placesDir)
      {
        st.placesDir = dir;
        impl->post([impl] { impl->readPlaces(); });
      }
    // where the planets an author made are: one that stands is read again from another folder
    if(args.contains("planetsDir") && args["planetsDir"].is_string())
      if(const std::filesystem::path dir = pathOf(args["planetsDir"].get<std::string>()); dir != st.planetsDir)
      {
        st.planetsDir = dir;
        impl->post([impl] {
          if(impl->backdropSpec.planet.empty())
            return;
          try
          {
            impl->backdropSet(Json::object());
          }
          catch(const std::exception& e)
          {
            LOGW("planet: %s\n", e.what());
          }
        });
      }
    return Json{{"ok", true}};
  });
  // load works out on a worker what the file is, and comes to the application thread for the rest
  cmds.add("load", [impl](const Json& args) { return impl->load(args); });
  cmds.add("prop.add", [impl](const Json& args) {
    if(args.contains("path") || args.contains("rel"))
    {
      Json asProp  = args;
      asProp["as"] = "prop";
      return impl->load(asProp);
    }
    return impl->onApp([impl, args] {
      // a group with what goes in it: one step, journaled as it goes
      if(args.value("kind", "") == "group" && args.contains("props"))
        return impl->groupAdd(args);
      Json added = impl->propAdd(args);
      if(const auto p = impl->findProp(added.value("prop", "")))
        impl->recordAdded(p, "Add " + p->name);
      return added;
    });
  });
  cmds.add("prop.set", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("prop.set", args); }); });
  // several prop.set's as one step: {props: [{prop, ...prop.set's fields}], label?, gesture?}
  cmds.add("prop.setMany", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("prop.setMany", args); }); });
  cmds.add("prop.ungroup", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->propUngroup(args); }); });
  cmds.add("prop.remove", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("prop.remove", args); }); });
  // placing (fv_host_place.cpp): each its own step of the history, as prop.set
  cmds.add("prop.drop", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->propDrop(args); }); });
  cmds.add("prop.aim", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->propAim(args); }); });
  cmds.add("prop.place", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->propPlace(args); }); });
  cmds.add("node.set", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("node.set", args); }); });
  cmds.add("prop.duplicate", [impl](const Json& args) {
    // a figure loads again, which waits on workers: answered with its job
    return impl->onApp([impl, args] { return impl->propDuplicate(args); });
  });
  cmds.add("scene.clear", [impl](const Json& args) {
    return impl->onApp([impl, keepView = args.value("keepView", false)] {
      impl->viewKept = keepView;
      return impl->journaled("scene.clear", Json::object(), [impl] {
        // every prop is kept for the undo, as a removed one is
        for(const auto& p : impl->props)
          impl->parked.emplace_back(p->id, p);
        return impl->sceneClear();
      });
    });
  });
  cmds.add("scene.order", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("scene.order", args); }); });
  // play mode (fv_host_play.cpp): on foot where the view is, a ship brought when none stands
  cmds.add("play.start", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->playStart(args); }); });
  cmds.add("play.stop", [impl](const Json&) { return impl->onApp([impl] { return impl->playStop(); }); });
  cmds.add("view.use", [impl](const Json& args) {
    return impl->onApp([impl, args] {
      fv::timing::Scope t("view.use", 20);
      return impl->edit("view.use", args);
    });
  });
  // the edit history (fv_journal.hpp): the step to undo or redo, applied -> {label}, null when there is none
  cmds.add("history.undo", [impl](const Json&) { return impl->onApp([impl] { return impl->historyStep(true); }); });
  cmds.add("history.redo", [impl](const Json&) { return impl->onApp([impl] { return impl->historyStep(false); }); });
  // a scene file opening is one step: what is recorded from begin to end, under its label (`open`: it
  // is one, which an undo or redo answers with; else a click's edits made one, native/oneStep.ts)
  cmds.add("history.begin", [impl](const Json& args) {
    return impl->onApp([impl, label = args.value("label", std::string("Open scene")), open = args.value("open", false)] {
      impl->journal.begin(label, open);
      impl->publishHistory();
      return Json{{"ok", true}};
    });
  });
  cmds.add("history.end", [impl](const Json&) {
    return impl->onApp([impl] {
      impl->journal.end();
      impl->publishHistory();
      return Json{{"ok", true}};
    });
  });
  // the scene kept on disk for a crash (C5): where, or nowhere; and put back from there
  cmds.add("recovery.file", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->recoveryFile(args); }); });
  cmds.add("recovery.forget", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->recoveryForget(args); }); });
  cmds.add("recovery.peek", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->recoveryPeek(args); }); });
  cmds.add("scene.recover", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->recoverScene(args); }); });
  // the history goes: the scene it was of went (a crash's copy opened in its place)
  cmds.add("history.clear", [impl](const Json&) {
    return impl->onApp([impl] {
      if(impl->historyRun)
        throw std::runtime_error("the last undo or redo is still loading");
      impl->journal.clear();
      impl->pruneParked();
      impl->publishHistory();
      return Json{{"ok", true}};
    });
  });
  for(const char* name : {"select", "play", "pause", "stop", "seek", "speed", "loop", "remove"})
    cmds.add(std::string("anim.") + name, [impl, cmd = std::string(name)](const Json& args) {
      return impl->onApp([impl, cmd, args] { return impl->animationCommand(cmd, args); });
    });
  // a gait made from the figure's skeleton as its animation (fv_host_scene.cpp holdGait)
  cmds.add("anim.gait", [impl](const Json& args) {
    return impl->onApp([impl, args] {
      const auto gait = fv::pose::gaitOf(args.value("gait", std::string()));
      if(!gait)
        throw std::runtime_error("no such gait: idle, walk or run");
      const auto prop = impl->figureProp(args);
      if(!prop)
        throw std::runtime_error("select a DAZ figure first");
      return impl->holdGait(*prop, *gait);
    });
  });
  cmds.add("export.glb", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->exportGlb(args); }); });
  cmds.add("scene.state", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->sceneState(args); }); });
  cmds.add("scene.restore", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->sceneRestore(args); }); });
  cmds.add("wear", [impl](const Json& args) { return impl->wear(args); });
  cmds.add("wardrobe.remove", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("wardrobe.remove", args); }); });
  cmds.add("wardrobe.visible", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("wardrobe.visible", args); }); });
  cmds.add("wardrobe.keepFull", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("wardrobe.keepFull", args); }); });
  cmds.add("wardrobe.collision", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("wardrobe.collision", args); }); });
  cmds.add("figure.contact", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("figure.contact", args); }); });
  cmds.add("figure.rain", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("figure.rain", args); }); });
  cmds.add("physics.set", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("physics.set", args); }); });
  cmds.add("physics.pin", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("physics.pin", args); }); });
  cmds.add("physics.secondary", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("physics.secondary", args); }); });
  cmds.add("physics.soft", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("physics.soft", args); }); });
  cmds.add("wardrobe.cloth", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("wardrobe.cloth", args); }); });
  cmds.add("wardrobe.fit", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("wardrobe.fit", args); }); });
  // answered at once, as morph.set: a slider sends faster than a path traced frame ends, and the steps
  // would queue behind each other. The latest for an item applies in onUpdate
  cmds.add("wardrobe.tight", [impl](const Json& args) {
    std::lock_guard lock(impl->morphMutex);
    const std::string prop = args.value("prop", "");
    if(!impl->morphFigures.count(prop))
      throw std::runtime_error("no such figure");
    impl->pendingTight[{prop, args.at("item").dump()}] = args;
    return Json{{"ok", true}};
  });
  cmds.add("dforce.enable", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("dforce.enable", args); }); });
  cmds.add("dforce.mode", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("dforce.mode", args); }); });
  cmds.add("dforce.light", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("dforce.light", args); }); });
  cmds.add("dforce.hair", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("dforce.hair", args); }); });
  cmds.add("dforce.resimulate", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->dforceCommand("resimulate", args); }); });
  cmds.add("material.set", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("material.set", args); }); });
  cmds.add("material.reset", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("material.reset", args); }); });
  cmds.add("material.eyes", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->materialEyes(args); }); });
  cmds.add("material.shader", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->materialShader(args); }); });
  cmds.add("wardrobe.color", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->wardrobeColor(args); }); });
  cmds.add("material.skin", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->materialSkin(args); }); });
  cmds.add("material.makeup", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->materialMakeup(args); }); });
  cmds.add("material.tattoo", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->materialTattoo(args); }); });
  cmds.add("material.tattoo.set", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->materialTattooSet(args); }); });
  cmds.add("material.tattoo.remove", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->materialTattooRemove(args); }); });
  cmds.add("pose.set", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("pose.set", args); }); });
  cmds.add("pose.eyes", [impl](const Json& args) {
    return impl->onApp([impl, args] { return impl->journaled("pose.eyes", args, [impl, &args] {
      const auto p = impl->figureProp(args);
      if(!p || !p->figure->fig->pose)
        throw std::runtime_error("no such figure");
      auto manip = impl->renderer->getCameraManipulator();
      if(!manip)
        throw std::runtime_error("no camera");
      // the eye in the figure's own space, under its prop root
      const glm::vec3 eye = glm::vec3(glm::inverse(impl->worldOf(*p)) * glm::vec4(glm::vec3(manip->getEye()), 1.f));
      const int       n   = p->figure->fig->pose->aimEyes({eye.x, eye.y, eye.z});
      std::vector<std::string> bones;
      for(const auto& pb : p->figure->fig->pose->bones())
        if(fv::pose::isEyeBone(pb.name))
          bones.push_back(pb.id);
      impl->patchPose(*p->figure, bones);
      return Json{{"aimed", n}};
    }); });
  });
  cmds.add("pose.reset", [impl](const Json& args) {
    return impl->onApp([impl, args] { return impl->journaled("pose.reset", args, [impl, &args] {
      auto figure = impl->figureArg(args);
      if(!figure || !figure->fig->pose)
        throw std::runtime_error("no such figure");
      figure->fig->pose->reset();
      impl->protocol->events().snapshot("pose/" + figure->id, poseSnapshot(*figure));
      return Json{{"changed", 0}};
    }); });
  });
  // answered at once: the values merge with whatever else arrived this frame and apply in onUpdate
  cmds.add("morph.set", [impl](const Json& args) {
    std::lock_guard   lock(impl->morphMutex);
    const std::string fig = args.contains("prop") ? args.value("prop", "") : args.value("figure", "");
    if(!impl->morphFigures.count(fig))
      throw std::runtime_error("no such figure");
    const Json* values = args.contains("values") ? &args["values"] : nullptr;
    if(!values || !values->is_object())
      throw std::runtime_error("morph.set wants values: {name: value}");
    for(auto it = values->begin(); it != values->end(); ++it)
      if(it.value().is_number())
        impl->pendingMorphs[fig][it.key()] = it.value().get<double>();
    if(args.contains("gesture"))
      impl->pendingGestures[fig] = args["gesture"];
    return Json{{"ok", true}};
  });
  cmds.add("morph.reset", [impl](const Json& args) {
    return impl->onApp([impl, args] { return impl->journaled("morph.reset", args, [impl, &args] {
      auto figure = impl->figureArg(args);
      if(!figure || !figure->fig->morphs)
        throw std::runtime_error("no such figure");
      {
        std::lock_guard lock(impl->morphMutex);
        impl->pendingMorphs.erase(figure->id);
      }
      figure->fig->morphs->resetAll();
      return Json{{"ok", true}};
    }); });
  });
  // The skin the path tracer renders; `mode`, when sent, is "rtx": the renderer path traces only
  cmds.add("render.mode", [impl](const Json& args) {
    if(args.value("mode", std::string("rtx")) != "rtx")
      throw std::runtime_error("mode is rtx: the renderer path traces only");
    // skin: a volume of measured human skin (the default), the file's Iray volume, or thin-walled
    // scattering at the surface
    const std::string skin = args.value("skin", std::string("measured"));
    if(skin != "volume" && skin != "thin" && skin != "measured")
      throw std::runtime_error("skin is volume, thin or measured");
    const fv::mat::SkinMode rtxSkin = skin == "thin"       ? fv::mat::SkinMode::eThin :
                                      skin == "measured" ? fv::mat::SkinMode::eMeasured :
                                                           fv::mat::SkinMode::eVolume;
    // solidGlass: Iray Uber's Thin Walled off refracts as a closed solid; left as it is when not sent
    const std::optional<bool> glass = args.contains("solidGlass") ? std::optional<bool>(args.at("solidGlass").get<bool>()) : std::nullopt;
    return impl->onApp([impl, rtxSkin, glass] {
      // the app sends it at every start and scene open: what it has already lowers nothing again
      const bool skinChanged  = impl->skinMode.exchange(rtxSkin) != rtxSkin;
      const bool glassChanged = glass && impl->solidGlass.exchange(*glass) != *glass;
      if(!skinChanged && !glassChanged)
        return Json{{"mode", "rtx"}};
      for(const auto& p : impl->props)
        if(p->figure && p->materials)
        {
          // the feed lowers every material with the new options, then the edits' own lowering goes over it
          if(p->figure->feed)
          {
            p->figure->feed->setOptions(buildOptionsOf(*p->figure, impl->skinMode, impl->solidGlass));
            p->figure->feed->sync(p->figure->fig->loaded.scene, p->figure->fig->loaded.root);
          }
          p->materials->setSkinMode(impl->skinMode);
          p->materials->setSolidGlass(impl->solidGlass);
        }
      return Json{{"mode", "rtx"}};
    });
  });
  // whether the renderer is still refining a still, for an image export that waits for it
  cmds.add("render.status", [impl](const Json&) {
    return impl->onApp([impl] {
      const VkExtent2D size = impl->renderer->renderSize();
      return Json{{"refining", impl->renderer->isRefiningStill()},
                  {"still", impl->renderer->isStill()},
                  {"converged", impl->renderer->isStillConverged()},
                  {"complete", impl->renderer->accumulationComplete()},
                  // samples per pixel so far, and the cap: the viewport's badge counts them
                  {"samples", impl->renderer->accumulatedSamples()},
                  {"maxSamples", impl->renderer->sampleCap()},
                  // the driver's shader cache is full, and every start compiles the path tracer again
                  {"driverCacheFull", impl->renderer->driverCacheFull()},
                  // textures the scene took that are still cooking: the still waits for them
                  {"texturesCooking", impl->texturesCooking()},
                  // the frame's size: a /size lands before the next frame, and until then the rest is the old frame's
                  {"width", size.width},
                  {"height", size.height}};
    });
  });
  // The frame as an image file without its overlays, answered once it is on disk, or an error when it
  // isn't: what the app's exports save (a .hdr gets the path tracer's raw image, an .exr the exposed
  // linear one before tone mapping: saveViewportImage)
  cmds.add("render.save", [impl](const Json& args) {
    const std::filesystem::path path = pathOf(args.at("path").get<std::string>());
    std::string                 ext  = utf8Of(path.extension());
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if(ext != ".png" && ext != ".jpg" && ext != ".jpeg" && ext != ".hdr" && ext != ".exr")
      throw std::runtime_error("render.save writes a .png, .jpg, .hdr or .exr file");
    // a file there already is the one Save as chose to replace: written is a newer one
    std::error_code ignored;
    const auto      before = std::filesystem::last_write_time(path, ignored);
    const bool      had    = !ignored;
    impl->onApp([impl, path] {
      impl->renderer->saveImage(path);
      return Json{};
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while(impl->onApp([impl] { return impl->renderer->imageSavePending(); }))
    {
      if(std::chrono::steady_clock::now() > deadline)
        throw std::runtime_error("render.save: no frame drew in a minute");
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::error_code missing;
    const auto      after = std::filesystem::last_write_time(path, missing);
    if(missing || (had && after == before))
      throw std::runtime_error("could not write " + utf8Of(path) + " (is the folder writable, and the disk not full?)");
    return Json{{"path", utf8Of(path)}};
  });
  // The white balance that makes the frame's light grey (the app's White balance › Auto): read from the
  // next frame drawn, answered once read; the app sets it
  cmds.add("render.whiteBalance", [impl](const Json&) {
    impl->onApp([impl] {
      impl->renderer->readLight();
      return Json{};
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while(impl->onApp([impl] { return impl->renderer->lightReadPending(); }))
    {
      if(std::chrono::steady_clock::now() > deadline)
        throw std::runtime_error("render.whiteBalance: no frame drew in a minute");
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const std::optional<glm::dvec3> light = impl->onApp([impl] { return impl->renderer->lightRead(); });
    const std::optional<white_balance::Setting> s = light ? white_balance::forLight(*light) : std::nullopt;
    if(!s)
      return Json{{"found", false}};
    return Json{{"found", true}, {"temperature", s->temperature}, {"tint", s->tint}, {"clamped", s->clamped}};
  });
  // The frame as a linear .hdr, answered once it is on disk: the path tracer's own image, before tone
  // mapping and any denoiser, for numbers to compare (scripts/fv.py's capture waits for the still first)
  cmds.add("render.capture", [impl](const Json& args) {
    const std::filesystem::path path = pathOf(args.at("path").get<std::string>());
    std::string                 ext  = utf8Of(path.extension());
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if(ext != ".hdr")
      throw std::runtime_error("render.capture writes a .hdr file");
    std::error_code ignored;
    std::filesystem::remove(path, ignored);  // what is found afterwards is this capture's
    const Json answer = impl->onApp([impl, path] {
      impl->renderer->saveImage(path);
      return Json{{"samples", impl->renderer->accumulatedSamples()}, {"converged", impl->renderer->isStillConverged()}};
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while(impl->onApp([impl] { return impl->renderer->imageSavePending(); }))
    {
      if(std::chrono::steady_clock::now() > deadline)
        throw std::runtime_error("render.capture: no frame drew in a minute");
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if(!std::filesystem::exists(path, ignored))
      throw std::runtime_error("render.capture could not write " + utf8Of(path));
    return answer;
  });
  // GPU memory, for the Export dialog: the budget (VK_EXT_memory_budget; `known` false without it)
  // and what a pixel of the frame costs in the mode drawn, so a size is judged before it is asked for
  cmds.add("render.budget", [impl](const Json&) {
    return impl->onApp([impl] {
      const auto       b    = impl->renderer->deviceMemoryBudget();
      const VkExtent2D size = impl->renderer->renderSize();
      Json answer{{"known", b.known},   {"budgetBytes", b.budget},
                  {"usageBytes", b.usage}, {"allocatorBlockBytes", b.allocatorBlocks}, {"allocatorAllocationBytes", b.allocatorAllocations},
                  {"bytesPerPixel", impl->renderer->frameBytesPerPixel()},
                  {"width", size.width},   {"height", size.height}};
      if(const std::optional<int64_t> headroom = impl->renderer->sceneHeadroom())
        answer["headroomBytes"] = *headroom;
      return answer;
    });
  });
  // What the scene holds on the GPU, by who reads it, and per mesh: `meshes` {prop, local, triangles, ...}
  cmds.add("render.ledger", [impl](const Json&) {
    return impl->onApp([impl] {
      const auto classes = [](const rs::GpuBytes& b) {
        return Json{{"drawn", b.drawn},     {"bvh", b.bvh},       {"remake", b.remake}, {"working", b.working},
                    {"unread", b.unread},   {"images", b.images}, {"scene", b.scene},   {"total", b.total()}};
      };
      const rs::MemoryLedger ledger = impl->renderer->memoryLedger();
      Json                   meshes = Json::array();
      for(const rs::MemoryLedger::Mesh& m : ledger.meshes)
      {
        Json entry         = classes(m.bytes);
        entry["prop"]      = m.prop;
        entry["local"]     = m.local;
        entry["triangles"] = m.triangles;
        meshes.push_back(std::move(entry));
      }
      Json hits = Json::array();
      for(const rs::MemoryLedger::MaterialHits& h : ledger.hits)
        hits.push_back({{"prop", h.prop}, {"local", h.local}, {"bins", h.bins}});
      return Json{{"hits", std::move(hits)},
                  {"total", classes(ledger.total)},
                  {"idleImages", ledger.idleImages},
                  {"retiring", ledger.retiring},
                  {"spilled", ledger.spilled},
                  {"staging", {{"heldBytes", ledger.stagingHeld}, {"liveBytes", ledger.stagingLive}}},
                  {"meshes", std::move(meshes)}};
    });
  });
  // An export's whole run: textures stay as they are, so its frames match and its still isn't restarted
  cmds.add("render.hold", [impl](const Json& args) {
    const bool on = args.value("on", false);
    return impl->onApp([impl, on] {
      impl->renderer->holdTextures(on);
      return Json{{"on", on}};
    });
  });
  cmds.add("lighting.set", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("lighting.set", args); }); });
  // the land round the scene (fv_backdrop_state.hpp): a state of its own, and a step of the history
  cmds.add("backdrop.set", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->edit("backdrop.set", args); }); });
  // a map of the planet: an image of a window of latitude and longitude, made on this thread (a few
  // hundred milliseconds), and what stands on it (fv_host_world.cpp)
  cmds.add("planet.map", [impl](const Json& args) { return impl->planetMap(args); });
  // where Go to goes on it, made on this thread (a sweep of the planet for its biomes), and going there
  cmds.add("planet.places", [impl](const Json&) { return impl->planetPlaces(); });
  cmds.add("planet.goto", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->planetGoto(args); }); });
  // how a planet's stream stands, for a measure of a flight (scripts/world-flight.py)
  cmds.add("backdrop.status", [impl](const Json& args) {
    return impl->onApp([impl, args] { return Json{{"state", impl->backdropState}, {"planet", impl->planetStatus(args)}}; });
  });
  // a look shown while the app's pointer is on its chip: no history step, no topic change
  cmds.add("lighting.preview", [impl](const Json& args) { return impl->onApp([impl, args] { return impl->lightingPreview(args); }); });
  // any registered renderer parameter, read or written as nvmcp's parameter tools do
  cmds.add("params.get", [impl](const Json& args) {
    return impl->onApp([impl, args] { return toolJson(nvmcp::detail::getParameters(exposedParameters(impl->registry), args.dump())); });
  });
  // (a value the batch names holds against another parameter's callback: setExposedParameters)
  cmds.add("params.set", [impl](const Json& args) {
    return impl->onApp([impl, args] { return setExposedParameters(impl->registry, args); });
  });
  // the app's own timings (an open's phases, measured where the user waits), into the timing log
  cmds.add("app.timing", [](const Json& args) {
    if(args.contains("lines") && args["lines"].is_array())
      for(const Json& l : args["lines"])
        if(l.is_string())
          fv::timing::line("app: " + l.get<std::string>());
    return Json::object();
  });
  // a clean exit (DLSS/NGX shut down), which the host asks for before it ends the process
  cmds.add("session.shutdown", [impl](const Json&) {
    impl->post([impl] {
      if(impl->app)
        impl->app->close();
    });
    return Json{{"ok", true}};
  });
  s.view = std::make_unique<FvView>(renderer, s.protocol->events(), s.protocol->commands(), [impl](std::function<Json()> f) {
    return impl->onApp(std::move(f));
  });
  s.view->onHelperPick([impl](const glm::vec2& px) { return impl->helperAt(px); });
  // what a drag of the view turns about: a point picked under the pointer, or a double-click's
  s.renderer->setPivotObserver([impl](const std::optional<glm::vec3>& at, bool recentred) { impl->onPivot(at, recentred); });
  // a set is its parts to the pointer (a road, a lamp, a window); anything else is one item, a body
  // with its hair and what it wears. The Scene list's Treat as says which a prop is
  s.view->onOneItem([impl](const std::string& prop) {
    const auto p = impl->findProp(prop);
    return !p || p->kind != PropKind::eSet;
  });
  s.view->onPull([impl](const std::string& phase, const glm::vec2& px) { return impl->pullAt(phase, px); });
  s.view->onSolo([impl](const std::vector<std::string>& ids) { impl->setSolo(ids); });
  s.view->onNodeState([impl](const std::string& prop, int node) {
    const auto p = impl->findProp(prop);
    return p ? impl->nodeState(*p, node) : Json();
  });
  // camera.set edits the lens of the view in use: the camera looked through keeps it, else the free view
  s.view->onLensChange([impl](const FvView::Lens& lens) {
    if(const auto p = impl->findProp(impl->viewCamera))
      impl->journaled("camera.set", {{"prop", p->id}}, [impl, &p, &lens] {
        p->camera.lens = lens;
        impl->publishScene();
        return Json();
      });
    else
      impl->freeView.lens = lens;
  });
  s.protocol->setInputSink([impl](const Json& events) {
    std::lock_guard lock(impl->inputMutex);
    for(const auto& e : events)
      impl->input.push_back(e);
  });
  // the stream stops before this element detaches: its server joins the HTTP threads, which must not wait on this queue
  s.protocol->setStopHook([impl] { impl->stopAccepting(); });
  // The gizmo moves, turns and scales a selected prop (object picking), and poses a figure's bones
  // through its rig (bone picking), so limits and formulas apply.
  auto hasKind = [](const fv::pose::PoseBone& pb, fv::pose::ChannelKind kind) {
    return std::any_of(pb.axes.begin(), pb.axes.end(), [kind](const fv::pose::Axis& a) { return a.kind == kind; });
  };
  renderer->setGizmoHooks({
      .attach = [impl, hasKind](rs::EntityId entity) -> uint32_t {
        if(!impl->view)
          return 0;
        const std::string& pick = impl->view->pickMode();
        if(pick == "object")
        {
          // a prop, or a part of one that node.set can move (a set's lamp)
          if(!impl->view->propOfRoot(entity) && !impl->movableNodeAt(entity).first)
            return 0;
          const std::string& t = impl->view->transformMode();
          return t == "rotate" ? HostRenderer::eGizmoRotation :
                 t == "scale"  ? HostRenderer::eGizmoScale :
                                 HostRenderer::eGizmoTranslation;
        }
        if(pick != "bone")
          return 0;
        const auto [figure, pb] = impl->boneAt(entity);
        uint32_t flags          = 0;
        if(pb && hasKind(*pb, fv::pose::ChannelKind::eRotation))
          flags |= HostRenderer::eGizmoRotation;
        if(pb && hasKind(*pb, fv::pose::ChannelKind::eTranslation))
          flags |= HostRenderer::eGizmoTranslation;
        return flags;
      },
      .edit =
          [impl, hasKind](rs::EntityId entity, const glm::vec3& t, const glm::quat& r, const glm::vec3& scale, bool done) {
            if(const FvView::PropNodes* nodes = impl->view ? impl->view->propOfRoot(entity) : nullptr)
            {
              auto p = impl->findProp(nodes->id);
              if(!p)
                return;
              // the rest of a selection of several go as it goes: what it did in the world, done to
              // each of them (but what rides on another of them, which its carrier takes along)
              std::vector<std::shared_ptr<Prop>> others;
              std::vector<std::string>           selected{p->id};  // judged against the whole selection, not
              for(const std::string& id : impl->view->selectedProps())  // the list erase_if is compacting
                if(auto q = impl->findProp(id); q && q != p)
                {
                  others.push_back(q);
                  selected.push_back(q->id);
                }
              std::erase_if(others, [&](const auto& q) {
                return std::any_of(selected.begin(), selected.end(), [&](const std::string& id) { return id != q->id && impl->ridesOn(*q, id); });
              });
              // one step of the history from press to release
              const Json gesture = {{"id", "gizmo:" + std::to_string(impl->gizmoGesture)}, {"end", done}};
              Json       args    = {{"prop", p->id}, {"transform", Json::object()}, {"gesture", gesture}};
              if(!others.empty())
              {
                Json items = Json::array({{{"prop", p->id}, {"transform", Json::object()}}});
                for(const auto& q : others)
                  items.push_back({{"prop", q->id}, {"transform", Json::object()}});
                args = {{"props", items}, {"gesture", gesture}};
              }
              const auto place = [&](Prop& q, const fv::composer::Trs& trs) {
                q.transform = trs;
                q.euler.reset();
                impl->applyTransform(q);
                impl->movedProps.insert(q.id);
                if(q.id == impl->viewCamera)
                  impl->viewFromCamera(q);
              };
              impl->journaled(others.empty() ? "prop.set" : "prop.setMany", args, [&] {
                const glm::mat4 before = impl->worldOf(*p);
                place(*p, {t, glm::normalize(r), p->kind == PropKind::eCamera ? glm::vec3(1.f) : scale});
                const glm::mat4 delta = impl->worldOf(*p) * glm::inverse(before);
                for(const auto& q : others)
                {
                  const glm::mat4 local = glm::inverse(impl->parentWorld(*q)) * delta * impl->worldOf(*q);
                  fv::composer::Trs         trs;
                  glm::vec3       skew;
                  glm::vec4       perspective;
                  glm::decompose(local, trs.scale, trs.rotation, trs.translation, skew, perspective);
                  if(q->kind == PropKind::eCamera)
                    trs.scale = glm::vec3(1.f);
                  place(*q, trs);
                }
                return Json();
              });
              if(done)
                impl->gizmoGesture++;
              return;
            }
            // a part of a prop, under object picking: its own transform, as node.set writes it
            if(impl->view && impl->view->pickMode() == "object")
              if(const auto [part, node] = impl->movableNodeAt(entity); part)
              {
                impl->gizmoNodeEdit(*part, node, t, r, scale, done);
                return;
              }
            // the release repeats the last move's transform; a click on a handle with no drag has only the release
            if(done)
            {
              impl->gizmoGesture++;
              return;
            }
            const auto [figure, pb] = impl->boneAt(entity);
            if(!pb)
              return;
            impl->gizmoEdit = Impl::GizmoEdit{figure, pb->id, fv::Quat{r.x, r.y, r.z, r.w},
                                              hasKind(*pb, fv::pose::ChannelKind::eTranslation) ?
                                                  std::optional<fv::Vec3>(fv::Vec3{t.x, t.y, t.z}) :
                                                  std::nullopt,
                                              impl->gizmoGesture};
          },
      .pivot = [impl](rs::EntityId entity) { return impl->gizmoPivot(entity); },
  });
}

FvHost::~FvHost() = default;

void FvHost::onAttach(nvapp::Application* app)
{
  m_impl->app = app;
  textureCalls().resume();
  // the renderer draws from now on: the app sends its RTX settings when this comes
  m_impl->protocol->events().snapshot("render", {{"mode", "rtx"}});
  m_impl->publishScene();
  m_impl->publishHistory();
}

void FvHost::onDetach()
{
  Impl& s = *m_impl;
  s.renderer->setNoticeSink({});
  s.renderer->setMemorySink({});
  s.renderer->setDetailSink({});
  s.stopAccepting();
  s.protocol->setStopHook({});
  s.loadGeneration++;  // loads still running drop their result
  textureCalls().stopAll();  // and don't wait out a cook
  s.loaders.joinAll();
  s.queue.clear();
  s.renderer->setGizmoHooks({});
  s.renderer->setPickObserver({});
  s.renderer->setPivotObserver({});
  if(s.view)
    s.view->setProps({});
  for(const auto& p : s.props)
    if(p->materials)
      p->materials->detach();
  // the feeds let go of what they fed while the renderer's scene is still there
  s.releaseFed();
  s.props.clear();
  s.pendingCompose.reset();
  {
    std::lock_guard morphLock(s.morphMutex);
    s.morphFigures.clear();
    s.pendingMorphs.clear();
    s.pendingTight.clear();
  }
}

void FvHost::onUpdate()
{
  Impl&      s           = *m_impl;
  const bool timed       = fv::timing::enabled();
  const auto updateStart = std::chrono::steady_clock::now();
  const auto msSince     = [](std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  };
  if(s.lastUpdateEnd && timed)
    fv::timing::report("frame: renderer between updates", msSince(*s.lastUpdateEnd), 100);
  // a drag frame's loop ends here, recorded and submitted since its update
  if(timed && s.dragFrame && s.lastUpdateStart)
  {
    const HostRenderer::FrameCpu cpu = s.renderer->lastFrameCpu();
    s.dialTiming.addFrame(std::chrono::duration<double, std::milli>(updateStart - *s.lastUpdateStart).count(),
                          cpu.recordMs, cpu.gpuIdleAtSubmit);
  }
  s.lastUpdateStart       = updateStart;
  const uint64_t landedBefore = s.dialTiming.landed;
  // the default look until the app sends its own: the renderer's remembered settings don't apply here
  if(!s.lightingStarted)
  {
    s.lightingStarted = true;
    try
    {
      s.applyLighting(true);
      s.publishBackdrop();  // its topic from the start: none stands
    }
    catch(const std::exception& e)
    {
      LOGW("[fv] lighting: %s\n", e.what());
    }
    // an empty scene from the start, drawn as any other: its sky, its ground and the grid, where the
    // renderer would otherwise clear to a flat colour until the first prop came
    if(!s.renderer->drawsRetainedScene())
      s.requestCompose("Empty scene");
  }
  std::deque<std::function<void()>> work;
  {
    std::lock_guard lock(s.queueMutex);
    work.swap(s.queue);
  }
  // a phase of the frame that holds the application thread up shows in the timing log, and a drag
  // frame's phases go to its line (DialTiming)
  std::optional<fv::timing::Scope>            phase;
  const char*                                 phaseName  = nullptr;
  std::chrono::steady_clock::time_point       phaseStart = updateStart;
  std::vector<std::pair<const char*, double>> phaseMs;
  const auto                                  endPhase = [&] {
    if(timed && phaseName)
      phaseMs.emplace_back(phaseName, msSince(phaseStart));
    phase.reset();
  };
  const auto timePhase = [&](const char* name) {
    endPhase();
    phaseName  = name;
    phaseStart = std::chrono::steady_clock::now();
    phase.emplace(name, 20);
  };
  timePhase("frame: queued work");
  for(auto& f : work)
  {
    try
    {
      fv::timing::Scope task("frame: one queued task", 100);
      f();
    }
    catch(const std::exception& e)
    {
      s.notice(problemOf(e), "error");
    }
  }
  timePhase("frame: compose");
  // what this frame's work changed in the scene's structure, composed once
  if(s.pendingCompose)
  {
    try
    {
      s.compose();
    }
    catch(const std::exception& e)
    {
      s.notice("The scene could not be built: " + problemOf(e), "error");
    }
  }
  timePhase("frame: input and morphs");
  // input first: a gizmo drag poses or moves this frame, and what the gizmo didn't take moves the camera
  std::vector<Json> events;
  {
    std::lock_guard lock(s.inputMutex);
    events.swap(s.input);
  }
  if(!events.empty())
  {
    s.normalizeInput(events);
    s.applyInput(s.view ? s.view->onInput(events) : events);
  }
  s.applyLook();
  s.applyFly();
  s.applyPlay();
  s.applyGizmoEdit();
  // not while a composition settles: the renderer moves the view to a scene camera for a frame or two
  if(!s.viewCamera.empty() && s.frameIn == 0)
    s.cameraFromView();
  s.clearBackdrop();
  s.followBackdrop();
  s.swayBackdrop();
  s.moveWater();
  s.applyPendingMorphs();
  // a figure's animation after the panels' edits, so what it drives shows its frame
  s.applyFigureAnimation();
  // props that moved near a figure poke its contact dents
  s.pokeContacts();
  // the ragdolls of figures in Physics mode, before the figures pump: what they reach is this frame's pose
  timePhase("frame: physics");
  s.stepPhysics();
  s.watchSystemMemory();
  for(const auto& p : s.props)
  {
    if(!p->figure)
      continue;
    try
    {
      Loaded& f = *p->figure;
      timePhase("frame: figure pump");
      fv::Figure::Changes changes = f.fig->pump();
      // this frame's edits first, then a settle or a collision pass that finished writes its result
      // and is drained on its own: its vertices never hide an edit to the same mesh, and are no
      // reason to run again
      // (a catch-up of the drawn vertices to a cage already reported moved nothing new)
      std::vector<int> moved;
      for(const fv::morph::MeshChange& m : changes.meshes)
        if(!m.caughtUp)
          moved.push_back(m.mesh);
      const auto drainInto = [&] {
        fv::Figure::Changes more = f.fig->drain();
        changes.nodes.insert(more.nodes.begin(), more.nodes.end());
        changes.carried.insert(more.carried.begin(), more.carried.end());
        changes.meshes.insert(changes.meshes.end(), std::make_move_iterator(more.meshes.begin()), std::make_move_iterator(more.meshes.end()));
        changes.rebound.insert(changes.rebound.end(), more.rebound.begin(), more.rebound.end());
      };
      timePhase("frame: dForce and collision");
      // its pose or shape changed (before its own dent is written: that is no change to whoever meets it)
      const bool posedOrShaped = !changes.nodes.empty() || !moved.empty();
      // the body's dents first: when they change, the clothes are fitted and draped over them again
      if(f.contact)
      {
        if(!changes.nodes.empty() || !moved.empty())
          f.contact->changed(moved, !changes.nodes.empty());
        if(f.contact->pump())
        {
          drainInto();
          const std::vector<int> body{f.fig->loaded.morphs.meshes[f.fig->loaded.morphs.mainMeshes[0]].mesh};
          if(f.collider)
            f.collider->changed(body, false);
          if(f.dforce)
            f.dforce->changed(body, false);
        }
        if(f.contactVersion != f.contact->version())
          s.publishContact(f);
      }
      // the Transform panel, a gizmo or what it rides on places the figure's entity, not its graph: which
      // way is down for the cloth and the rain
      std::optional<fv::Mat4> placed;
      if((f.dforce || (f.rain && f.rain->enabled())) && s.renderer->feedsHostScene() && s.renderer->hostScene().entity(p->root))
      {
        const glm::mat4 world = s.renderer->hostScene().world(p->root);
        placed.emplace();
        for(int c = 0; c < 4; c++)
          for(int r = 0; r < 4; r++)
            placed->e[size_t(c * 4 + r)] = world[c][r];
      }
      // the rain's drops run again on a pose, a shape or a turn that stopped; its water goes to the feed
      // when a pass lands, and to a new feed
      if(f.rain)
      {
        if(placed)
          f.rain->setPlacement(*placed);
        if(posedOrShaped)
          f.rain->changed(moved, !changes.nodes.empty());
        if((f.rain->pump() || f.rainFed != f.feed) && f.feed)
        {
          f.feed->setWater(f.fig->loaded.scene, f.rain->bodyMesh(), f.rain->layers());
          f.rainFed = f.feed;
        }
        if(f.rainVersion != f.rain->version())
          s.publishRain(f);
      }
      if(f.dforce)
      {
        if(placed)
          f.dforce->setPlacement(*placed);
        // a hidden figure's hair holds still (it cost a hidden figure's whole simulation every frame)
        f.dforce->setHairShown(s.shown(*p) && s.shownNow(*p));
        if(!changes.nodes.empty() || !moved.empty())
          f.dforce->changed(moved, !changes.nodes.empty());
        if(f.dforce->pump())
          drainInto();
        s.feedHairs(f);
        s.publishDforce(f, false);
      }
      if(f.collider)
      {
        if(!changes.nodes.empty() || !moved.empty())
          f.collider->changed(moved, !changes.nodes.empty());
        if(f.collider->pump())
          drainInto();
        // once a drag has settled, not in the middle of it: it takes a composition
        if(!f.collider->busy() && f.fig->refreshTightHidden(f.collider->enabled()))
        {
          s.requestCompose("Fitting", {}, &f);
          s.publishWardrobe(f);
        }
        if(f.collisionVersion != f.collider->version())
          s.publishWardrobe(f);
      }
      timePhase("frame: figure changes applied");
      // a prop's or a person's own pose or shape moved: the bodies it presses into look again
      // (pokeContacts). A prop's clothes count; a person is met by their body, and their dent doesn't.
      if(f.contact ? posedOrShaped
                   : (!changes.nodes.empty() || std::any_of(changes.meshes.begin(), changes.meshes.end(), [](const fv::morph::MeshChange& m) { return !m.caughtUp; })))
        f.contactRev++;
      // the nodes posed, and those carried by what they ride on (a dress's buttons)
      changes.nodes.insert(changes.carried.begin(), changes.carried.end());
      if(!changes.nodes.empty())
      {
        const auto t0 = std::chrono::steady_clock::now();
        s.applyNodes(f, changes.nodes);
        s.dialTiming.add(DialTiming::eApplyNodes, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      }
      if(!changes.meshes.empty())
      {
        const auto t0 = std::chrono::steady_clock::now();
        for(const fv::morph::MeshChange& mesh : changes.meshes)
          s.applyMesh(f, mesh);
        s.dialTiming.add(DialTiming::eApplyMesh, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      }
      if(!changes.rebound.empty())
      {
        const auto t0 = std::chrono::steady_clock::now();
        s.applyRebind(f, changes.rebound);
        s.dialTiming.add(DialTiming::eApplyRebind, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      }
      // the soft flesh, from the skin as it is now posed
      timePhase("frame: flesh");
      s.stepFlesh(f);
      // the tangents of a mesh still for a moment: the whole body's take 15-20 ms, too much for
      // every step of a dial drag
      timePhase("frame: settle tangents");
      if(f.feed)
        f.feed->settleTangents(std::chrono::milliseconds(100));
      timePhase("frame: publish figure");
      for(const std::string& w : f.fig->takeWarnings())
        s.notice(p->name + ": " + w);
      s.publishBusy(f);
      s.publishMorphs(f);
    }
    catch(const std::exception& e)
    {
      s.noticeNowAndThen(p->name + ": " + problemOf(e));
    }
  }
  timePhase("frame: the rest");
  // a still begins once the scene's cooks are in, not again as each one lands
  s.renderer->setTexturesArriving(s.texturesCooking() > 0);
  // and it waits for a drape the GPU's other queue is making, which needs the GPU more than it does
  s.renderer->setStillPaused(s.drapingOnGpu());
  // the exposure follows what a new bake of the sky measured of its clouds
  try
  {
    s.followCloudReading();
  }
  catch(const std::exception& e)
  {
    s.noticeNowAndThen(std::string("lighting: ") + e.what());
  }
  if(fv::timing::enabled())
    if(const std::string line = s.dialTiming.report(std::chrono::steady_clock::now()); !line.empty())
    {
      LOGI("%s\n", line.c_str());
      for(const std::string& phase : fv::timing::takeSummary())
        LOGI("%s\n", phase.c_str());
    }
  // props the gizmo moved: one patch a frame
  if(!s.movedProps.empty())
  {
    Json moved = Json::object();
    for(const std::string& id : s.movedProps)
      if(const auto p = s.findProp(id))
      {
        const Json now = s.propJson(*p);
        moved[id]      = {{"transform", now["transform"]}};
        if(now.contains("camera"))
          moved[id]["camera"] = now["camera"];
      }
    s.movedProps.clear();
    s.protocol->events().patch("scene", {{"props", moved}});
  }
  s.publishAnimation(false);
  // an undo or redo that waits on a restore's load goes on once it is in
  s.pollHistory();
  // the crash copy, a second after the changes pause
  s.writeRecovery();
  // the first thing in an empty scene, framed once it is drawn
  if(s.frameIn > 0 && --s.frameIn == 0)
    s.frameCamera();
  s.drawHelpers();
  s.applyFlash();
  if(s.view)
    s.view->onFrame();
  endPhase();
  s.dragFrame = timed && s.dialTiming.landed != landedBefore;
  if(s.dragFrame)
    s.dialTiming.addHost(msSince(updateStart), phaseMs);
  s.lastUpdateEnd = std::chrono::steady_clock::now();
}
