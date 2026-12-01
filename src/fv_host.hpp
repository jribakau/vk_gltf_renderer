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

#pragma once

//
// The Figure Viewer's scene, hosted in the renderer: a scene of props, any number of DAZ figures,
// models read from glTF, GLB or OBJ files, cameras and lights. Figures load here (figure/) and are
// posed, morphed and dressed here; every prop sits under a prop root node of its own in the
// renderer's one glTF (fv_compose.hpp), which carries where it stands. The UI only sends commands
// and shows the streamed frames (fv_protocol.hpp). One element per renderer.
//
// Threads: a load runs on a worker; everything that touches the renderer's scene or a figure runs
// on the application thread, in onUpdate, before the frame renders. Commands that need the scene
// wait for that (a frame at most); the rest answer on the HTTP thread. A change to the scene's
// structure (a prop added or removed, something worn, a new parent) composes the scene again, once
// a frame however many asked; moving, showing and hiding a prop, dials, poses and material and light
// edits apply in place.
//
// A command for a prop names it as {prop: "p:3"} ({figure} is read the same way); without one it is
// for the selected prop, and a figure command then for the only figure, if there is one.
//
// Commands (args):
//   settings.apply  {libraryRoots: [dir], rootId, texServer, maxTextureSize, subdivision, originalTextures,
//                    backdropKit?: dir, backdropKitChanged?}   (the backdrop's plants, fv_host_backdrop.cpp:
//                    another folder, or the same one filled since, is read again),
//                    placesDir?: dir   (the catalogue a planet is settled from: its places.json,
//                    fv_host_world_places.cpp),
//                    planetsDir?: dir  (where the planets an author made are, <name>.json each:
//                    fv_world_features.hpp)
//   load            {path} or {rel}, prop?, as?, kind?   -> {job}; a DAZ object or a model becomes a new prop
//                                                (the job's end state has its {prop}). A DAZ object's kind
//                                                (FvHost::Impl::classifyDaz): a character (its bones name a
//                                                Genesis, or it is from People), a creature (Animals), a
//                                                vehicle (Vehicles), a set (Environments, Scenes, or a file
//                                                that says it is a scene or a scene subset), else a prop,
//                                                which `kind` (the app's reading of the library) may make
//                                                exact. A wearable goes on the body (`prop`, or the selected
//                                                or only character or creature) unless `as` is "prop";
//                                                a pose, shape or material preset applies to that figure
//                                                (a pose file whose keys run over time is also held as its
//                                                animation, paused at its end); `as` "animation" plays a
//                                                pose file's keys on that figure instead; `as` "vam" plays
//                                                a VaM scene's Timeline clip ({path} a scene's .json or a
//                                                .var package, person?, clip?, scene?: the package's) on it,
//                                                in Physics mode, its controllers holding the ragdoll; the
//                                                animation topic's clip carries `vam` {path, scene, person,
//                                                people, clip, clips: [{name, duration}]};
//                                                `prefetch` [rel] names files a figure will wear soon (a
//                                                scene file's worn list), read from the start of its load
//   prop.add        {path|rel} as load; or {kind: "camera"|"light"|"group", type?: point|spot|directional,
//                   name?, camera?, transform?, props?}  -> {prop}; a camera stands where the view is, a
//                                                group (an empty carrier to put props under) where it
//                                                looks, or with `props` at their bottom middle, they on it
//                                                in place (one step)
//   prop.ungroup    {prop}                       what the group carries on what carries it, in place, and
//                                                the group gone (one step)
//   prop.setMany    {props: [{prop, ...prop.set's fields}], label?, gesture?}   prop.set for each, one step
//                                                (the gizmo's drag of several selected is one)
//   prop.set        {prop, kind?: a DAZ kind (the object treated as one: a body gains or loses its
//                   collider, dForce and, for a character, contact and Physics mode; what it wears stays),
//                   name?, visible?, offCamera?: the camera looks through it and what rides on it, while it
//                   still shades, bounces light and shows in mirrors (a wall between the camera and a
//                   room, a softbox in frame; a click and prop.place pass it too),
//                   transform?: {t, e (degrees XYZ) | r (quaternion xyzw), s},
//                   parent?: prop id | null, bone?: a posable bone of the parent figure (id or name) |
//                   null (with a new parent, none unless given; alone, another bone of the same figure):
//                   it rides on the bone, posed with it, its transform relative to the bone,
//                   order?, camera?: {focalLength, dof, fStop, focusMode,
//                   focusDistance, locked, targetDistance}, light?: {type, color, intensity, radius, inner, outer,
//                   litMode?: all | only | except, litProps?: [prop id] (what it lights: everything, only
//                   the props listed with what rides on them and a group's members, or all but them),
//                   shadowMode?, shadowProps? (likewise what casts its shadows; three lights at once can
//                   have shadows of their own, a fourth is told so in a notice),
//                   group?: 0 | 1 | 2 (its light group among the lamps' three, which the lighting's mix
//                   scales and tints as one: mix.lamps, lamps2, lamps3)}}
//   prop.remove     {prop}                       what rode on it stays where it was in the world
//   prop.duplicate  {prop}                       -> {prop}, or {job} for a figure (loaded again, its state put back)
//   prop.drop       {prop | props: [id]}?        (the selection without either) down, or up out of what it
//                                                is sunk in, until its lowest point rests on what is under it
//                                                (rays down from above it against the triangles the contact
//                                                pass keeps, fv_host_place.cpp), else on the ground; one step.
//                                                -> {ok, moved: metres}, or {job} while a set is indexed first
//   prop.place      {prop | props?, x, y, w?, h?, gesture?}   (the selection without either) put where the
//                                                pointer's ray (x, y in a frame of w by h, as /input's; else
//                                                render pixels) meets the scene but itself,
//                                                its bottom middle on the surface, else on the ground ahead;
//                                                the moves of a drag under one gesture are one step.
//                                                -> {ok, hit}: whether it met a surface
//   prop.aim        {prop, at: prop id | [x, y, z]}   turned so its -Z looks at the prop's middle or the
//                                                point, once (it doesn't follow); a step of the history
//   node.set        {prop, node, visible?: bool | null, offCamera?: bool | null, transform?: {t (metres), e | r, s}
//                   | null}                      a node
//                                                of the prop's "nodes/<prop>" topic hidden, shown or moved
//                                                in its parent's space, or hidden from the camera alone
//                                                (prop.set's offCamera, for the node and what is under
//                                                it); null puts the field back as the
//                                                file has it. Kept over every step of the feed (a pose, a
//                                                dial), in scene.state's `nodes` ({"<node>": {visible?,
//                                                offCamera?, transform?}}) and the history. Refused for a figure's root
//                                                (the prop's Transform) and what it wears (the Wardrobe's);
//                                                a posable bone or a skinned mesh hides but doesn't move
//                                                (the selection's state.moves)
//   scene.clear     {}                           every prop goes
//   scene.order     {order: [prop]}              the props in this order (the ones it leaves out after them), one composition
//   play.start      {ship?: path, cars?: [path], eye?: bool, figure?: prop}  play mode (fv_host_play.cpp): on foot where the view is,
//                                                the keys and the mouse from /input's `play` events; B (kShipHere) puts
//                                                the scene's nearest ship (a model with an fv_seat node) down ahead, or
//                                                with none loads `ship` there; N (kCarHere) the nearest car (fv_seat and
//                                                wheel_fl/fr/rl/rr pivots), or with none the next of `cars`; L (kTorch)
//                                                the torch in hand on or off; the view's exposure the walker's eye's
//                                                (HostRenderer::setPlayEye) unless `eye` is false, X (kEye) turning it
//                                                on or off. `figure`: that DAZ figure walked from behind instead (its
//                                                gaits mixed by its speed, the camera behind it); refused for one with no
//                                                legs to walk on
//   play.stop       {}                           the view free again; each ship flown or car driven or moved stays where
//                                                it was left, one step of the history ("Fly <name>", "Drive <name>"); a
//                                                figure walked stands as it was posed where it was walked to ("Walk <name>"). The
//                                                "play" topic: {active, mode (walk|enter|fly|drive|exit|figure), figure (its name), prompt, ship (the
//                                                ship's or car's prop), vehicle (ship|car|null), ships, cars, view
//                                                (chase|cockpit), range (m/s at full throttle here), speed (m/s), height,
//                                                throttle (a share of the range), boost, gear (D|R|null), handbrake, torch, eye}
//   pose.set        {prop, values: {"bone/kind/axis": value}, gesture?}
//   pose.reset      {prop}
//   pose.eyes       {prop}                       aim the eyeballs at the camera
//   morph.set       {prop, values: {name: value}, gesture?}   coalesced, one setMany per frame
//   morph.reset     {prop}                                    every dial back to where its file rests it
//   render.mode     {mode?: "rtx", skin?: "measured" | "volume" | "thin"}   the skin the path tracer
//                                                renders; the topic `render` {mode: "rtx"} comes once
//                                                the renderer draws
//   render.status   {}  -> {refining, still, converged, complete, samples, maxSamples, driverCacheFull,
//                                                texturesCooking, width, height}   where the still is, and the
//                                                frame's size (a /size lands before the next frame);
//                                                texturesCooking: textures the scene took on a cold cache
//                                                that are still cooking, which a still waits for
//   render.save     {path}  -> {path}             the frame without its overlays, answered once on disk: .png or .jpg as
//                                                the screen shows it, .hdr the path tracer's raw image, .exr the exposed
//                                                linear image before tone mapping (GltfRenderer::saveExr)
//   render.capture  {path}  -> {samples, converged}   the frame as a linear .hdr (path tracer), answered once saved
//   render.whiteBalance {}  -> {found, temperature?, tint?, clamped?}   the white balance (tonemap.temperature
//                                                and tint) that makes the light the next frame was lit by grey
//                                                (white_balance.hpp); found false for a frame with no usable
//                                                pixels. Changes nothing: the app sets what it answers. Protocol 63
//   render.ledger   {}  -> {hits, total, idleImages, retiring, spilled, meshes}   what the scene holds on the GPU, by who reads it, and what first hits last wanted of it
//   wardrobe.keepFull {prop, item, on}            short of GPU memory, its textures come down only when nothing else can
//   render.budget   {}  -> {known, budgetBytes, usageBytes, allocatorBlockBytes, allocatorAllocationBytes, headroomBytes?, bytesPerPixel, width, height}   GPU
//                                                memory: the driver's budget, what is free beyond what is kept
//                                                back, and what a pixel of the frame costs, so an export size
//                                                is judged before /size refuses it (507)
//   render.hold     {on}  -> {on}   an export is running: textures don't follow GPU memory until it ends,
//                                                unless it runs past the budget
//   material.set    {prop, material, values, gesture?}   edit a surface (fv_materials.hpp); material.reset {prop, material?}
//                                                `gesture` {id, end?, label?}: a slider's drag, one step of the history
//                                                however long it takes, until the message that ends it; the
//                                                commands sent under one id are one step whichever they are (a
//                                                face capture's morph.set and pose.set), under `label` if given
//   material.shader {prop, material, rel: string | null}   -> {job}: a shader preset (DAZ's "Metal - Gold", a fabric
//                                                pack's) on those surfaces of a figure or DAZ prop, whatever
//                                                their names. A whole one replaces each surface; an option
//                                                (a tiling, a colour) goes over it; null takes it all off.
//                                                material.reset takes it off too, and an item's colour replaces
//                                                it. The surface's item says it as shaderPreset {rel, options}.
//                                                The job ends {state: "done", shader: rel | null, changed: n},
//                                                or "failed" for a preset that names a shader of its own (an
//                                                MDL brick, 3Delight) or only switches shader (fv::dson::shaderPresetKind)
//   material.eyes   {prop, rel: string | null}   -> {job}: a figure's eyes become the eye preset `rel` (null: the
//                                                character's own, its file's and its add-ons' presets). Each
//                                                choice starts from the character's own, so eyes don't stack,
//                                                takes only the preset's eye surfaces (kind eye, corneas but
//                                                the tear film) and drops the panel's edits of them. Read on a
//                                                worker, applied once the add-ons are on. The job ends {state:
//                                                "done", eyes: rel | null, changed: n}, or "failed" with the
//                                                error for a prop that is no figure, a figure without eyes, or
//                                                a preset none of whose surfaces are its eyes. A material
//                                                preset opened with `load` that is only eyes goes this way too;
//                                                one that also sets other surfaces is recorded as the eyes'
//                                                `preset`. Material presets wait for the add-ons as well.
//                                                "materials/<prop>".eyes = {rel, preset, own: [rel] (the add-on
//                                                presets), ready (the add-ons are on), surfaces: ["m:N"]}
//   material.skin   {prop, rel: string | null}   -> {job}: the same for the character's skin: its surfaces
//                                                but the eyes and those of worn clothing, props and hair (a
//                                                hair's brows and lashes are the character's; skin_materials.hpp).
//                                                Drops the panel's colours on them (base colour, tone, recolour,
//                                                makeup) and the makeup chosen. The job ends {state: "done",
//                                                skin, changed}. A material preset that reaches the skin is
//                                                recorded as the skin's `preset`
//   material.tattoo {prop, rel}                  -> {job}: a tattoo (a preset, layered or not) on the list of those
//                                                on the skin, over the skin and makeup, on top of the others; the
//                                                same one again moves it there. Ends {state: "done", tattoo,
//                                                changed}, or "failed" when none of it reaches the skin. A layered
//                                                image preset opened with `load` that reaches the skin goes this way.
//   material.tattoo.set {prop, rel, on?, opacity?}   shows, hides or fades one (opacity 0..1, layered ones);
//                                                each is laid again, so a fade cooks the skin's maps again
//   material.tattoo.remove {prop, rel?}          takes one off, or with no rel all of them. A skin or makeup choice
//                                                keeps them. "materials/<prop>".skin.tattoos = [{rel, on, opacity,
//                                                layered}], bottom up; kept in the scene file (tattoos)
//   material.makeup {prop, rel: string | null}   -> {job}: makeup laid over the skin on now: the channels the
//                                                last makeup set go back (null: only that), then the preset's
//                                                part on the skin; drops the panel's makeup colours. Ends {state:
//                                                "done", makeup, changed}. "materials/<prop>".skin = {rel, preset,
//                                                makeup, ready, surfaces: ["m:N"]}
//   wear            {prop, rel | path}           put a wearable on a figure -> {job}
//   wardrobe.remove {prop, item}, wardrobe.visible {prop, item, visible}   hidden in place; a removed item
//                                                leaves the renderer's scene at once, and a geograft composes
//   wardrobe.color  {prop, item | [item...], rel: string | null}   -> {job}: the item's colour becomes the
//                                                material preset `rel` (null: the item as it was worn). Each
//                                                choice starts from the item as it was worn, so colours don't
//                                                stack, takes only the preset's part on the item's surfaces and
//                                                drops the panel's edits of them but the tiling, fabric and
//                                                sheen (uv*, fabric*, sheen*). Several items go as one (a hair
//                                                worn as three pieces). The job ends {state: "done", color, changed},
//                                                or "failed" when nothing of the preset lands on the items. Kept
//                                                in the scene file (worn[].color); a preset opened later that
//                                                reaches the item becomes its colour
//   wardrobe.collision {prop, on}                 worn conforming meshes are pushed out of the posed body
//                                                (figure/wardrobe/collider.hpp), on by default
//   figure.contact  {prop, on?, self?, softness?, bulge?, reach?, gesture?}   the body dents where a prop
//                                                presses into it and bulges around the dent by the volume
//                                                pushed in (figure/physics/contact/contact.hpp): on for a
//                                                person's body, off for one from a scene file without the
//                                                block; `self` where its own parts press on one another (a
//                                                kneel's calf on its thigh), on by default, off for a scene
//                                                file's block without it;
//                                                bulge 0-1 (0.7), reach 1-10 cm (3), softness 0-1 (0.5, the
//                                                share of an overlap with another figure, not used yet)
//   figure.rain     {prop, on?, amount?, time?, dried?, seed?, gesture?}   rain on a person's skin
//                                                (figure/physics/rain/rain.hpp), its drops run down the
//                                                pose: off by default and for a scene file without the
//                                                block; amount 0.05-1 (0.6), time it rained 1-120 s (30),
//                                                dried 0-300 s since it stopped (0), seed (1)
//   wardrobe.cloth  {prop, item, on?: bool | null, strength?, volume?}   dForce on one item: true drapes it (at the
//                                                defaults when its file has no simulation settings), false
//                                                holds it, null leaves it to the file; `strength` scales
//                                                the weights (figure.hpp, clothSettings)
//   wardrobe.tight  {prop, item, amount}          how skin tight one item is, 0 as made to 1 on the skin;
//                                                the collider applies it (figure/wardrobe/collider.hpp)
//   wardrobe.fit    {prop, item, fit: "common" | "old"}   how an item made for another generation takes the
//                                                figure's shape (wardrobe::FitPath): put on again that
//                                                way, as it was; the wardrobe topic's item has `fit`
//                                                {by: "" | "old" | "common", able, common} (protocol 56)
//   dforce.enable   {prop, on}; dforce.resimulate {prop}   cloth drapes over the body (figure/physics/cloth)
//   dforce.mode     {prop, mode: "settle" | "live" | "gpu"}   one settle once the pose stops (on the GPU solver
//                                                where there is one), a step every frame, or that on the GPU
//                                                solver (FV_PHYSICS_GPU builds; the "session" topic's
//                                                features.dforceGpu says, and a scene file's "gpu" restores as
//                                                live without it). The Wardrobe tab offers settle and live on
//                                                the GPU
//   dforce.light    {prop, on}                   the cloth simulates as a light copy of itself, faces 2 cm wide
//                                                (FV_DFORCE_LIGHT=<cm> another width), its own vertices riding on
//                                                it (figure/physics/cloth/coarse.hpp): a fine garment drapes and
//                                                follows a clip in a fraction of the time, a little stiffer
//   dforce.hair     {prop, on?, stiffness?, damping?, density?, strands?}   dynamic hair (experimental, figure/physics/hair/dynamic.hpp):
//                                                the figure's strand hair simulated every frame, so it trails,
//                                                swings and settles back as the figure is moved, posed or
//                                                played, whether dForce drapes the cloth or not (it leaves
//                                                dForce as it is). stiffness 0..4 (1 as tuned), damping 0..1
//                                                (protocol 90); density 0.1..1, the share of its strands drawn
//                                                while it is on, each wider; strands 512..8192, how many are
//                                                simulated (protocol 91)
//   scene.state / scene.restore {prop}           a scene file's part of a prop: source, kind, worn, dials, pose,
//                                                material presets, skin, eyes and makeup (rel | null, once
//                                                chosen), material edits, collision and dForce on/off, dForce's
//                                                mode, light cloth and dynamic hair; restored after the add-ons: presets (eye-only ones as
//                                                eyes), skin, eyes, makeup, worn items' colours, edits. A worn
//                                                item's `id` is the "i:N" it goes back on under; the edits name
//                                                the surfaces in use, so a taken-off item's count for nothing. A prop's id is
//                                                never given out twice, scene.clear or not
//   anim.select|play|pause|stop|seek|speed|loop  the clips in the scene (glTF and OBJ models', and a DAZ
//                                                animation opened onto a figure), by the number the
//                                                "animation" topic gives each: it stays the clip's while its
//                                                prop is in the scene, never reused. Stop puts a figure back
//                                                in the pose its animation found
//   anim.remove     {clip}                       a figure's animation taken off it, its pose put back
//   anim.gait       {prop?, gait}                one of a DAZ figure's gaits (idle|walk|run, figure/pose/gait.hpp) made from
//                                                its skeleton and held as its animation, looping from its start -> {clip,
//                                                duration}; a scene file keeps it as {gait}. Refused for a figure with no legs
//   export.glb      {prop, path} or {scene: true, path}   a GLB of a figure -> {job}; of a model, or of the
//                                                whole scene, written at once -> {ok}
//   lighting.set    a merge patch of the Light tab (fv_lighting.hpp) -> the whole state
//   backdrop.set    a merge patch of the backdrop, the land round the scene or the planet under it
//                   (fv_backdrop_state.hpp; kind planet, radius, sea: fv_world.hpp, fv_host_world.cpp;
//                   its `bodies`, the moons and planets in its sky: shaders/world_bodies.h.slang;
//                   `waves`, how its sea runs, protocol 80: shaders/world_sea.h.slang;
//                   `planet`, the name of a planet file, protocol 83: its seed, radius, sea and relief
//                   are then the file's, and its land has what the file puts on it. A name no file
//                   has, or a file with a mistake, is refused with what is wrong)
//                                                -> the whole state, as the "backdrop" topic has it
//   planet.map      {west, east, south, north, width, height, rivers?, roads?}  protocol 85: a map of the
//                                                planet that stands (fv_world_chart.hpp), degrees and pixels ->
//                                                {image: a PNG in base64, width, height, metres (a pixel, north to
//                                                south), radius (km), site: [latitude, longitude] where the figures
//                                                stand, features and regions as its file has them (from, to,
//                                                width in km, name), places: [{at, kind, name?}] those a road is
//                                                led to, unplaced: what the file asked that could not stand}.
//                                                No planet: an error
//   planet.places   {}                           protocol 88: where the World tab's Go to goes on the planet
//                                                that stands -> {places: [{name, kind, at: [latitude, longitude],
//                                                distance (m from the figures), site?}]}: where the figures stand
//                                                (kind home), what its file names (place, region, a feature's kind),
//                                                the nearest ground of each biome and a beach (ground). A sweep of
//                                                the planet, made on this thread. No planet: an error
//   planet.goto     {at?, site?, kind?}          protocol 88: the view to a place of planet.places: over `at`
//                                                looking north, before a named place's `site`, or kind home the
//                                                figures; while walking in play the walker is put there (in a ship:
//                                                an error)
//   backdrop.status {at?: [x, y, z]}             -> {state, planet: null | {wanted, shown, arrived, waiting, late,
//                                                busy, standing, tiled, eye, at, follow}}: a planet's stream, its quads
//                                                asked for and drawn and how late the latest is (0..1), its plants,
//                                                and what it is under the camera and at `at` ({biome, share,
//                                                elevation, water, height: the point's over its ground}); `follow`
//                                                {frames, ms, slow}: what following the camera has cost the host
//                                                since the planet stood, and its frames of over 4 ms
//   params.get     {names?}                     registered renderer parameters, as nvmcp reads them
//   params.set      {values: {name: value}}      validated as a batch, then written; callbacks fire, and a
//                                                value the batch names holds against another's callback
//                                                (setExposedParameters)
//   history.undo / history.redo {}  -> {label, problems?}, or {label, job} while a prop it puts back loads:
//                                                the step undone or redone, its label null when there is
//                                                none; another waits for the job ("history".busy). A step is
//                                                a prop added (load, prop.add, prop.duplicate), removed
//                                                (prop.remove, scene.clear: it comes back under its id, its
//                                                objects kept or, past the few kept, loaded again from its
//                                                scene-file part), an item put on (wear, load) or taken off
//                                                (wardrobe.remove: worn again under its id, as it was), a
//                                                preset or a look chosen (load of a pose, shape, property,
//                                                material or environment preset, material.skin/eyes/makeup,
//                                                wardrobe.color: the figure's look kept, surfaces and all), or a
//                                                panel edit (prop.set, morph.*,
//                                                pose.*, material.set/reset, wardrobe.visible/collision/cloth,
//                                                dforce.enable/mode, lighting.set, backdrop.set, scene.order, view.use, and
//                                                camera.set looking through a camera prop), captured as it
//                                                applies (fv_host_journal.cpp); a slider's edits merge into one.
//                                                A gizmo drag of a prop or a bone, and a drag of the view
//                                                looking through a camera prop, are one step from press to release
//   history.begin {label} / history.end {}      what is recorded between them is one step under `label` (a
//                                                scene file opening), its undo the other way round; undo
//                                                waits for the end ("history".busy)
//   history.clear {}                             the history goes (the app's settings applied at the start)
//   recovery.file {path | null}                  where the scene is kept for a crash from now on: the ops
//                                                that put every prop back under its id (records, as
//                                                scene.clear's undo has them), the order, the lighting, the
//                                                backdrop and the view, rewritten on a worker a second after the changes
//                                                pause, whole then renamed into place. null: kept no more,
//                                                and the copy goes (the scene closed as meant). `keepAs`: the
//                                                copy there goes to that path first (it didn't all come back)
//   recovery.peek {path}                         -> {props, at}: what a kept scene holds (props 0: none;
//                                                `unreadable`: a file that can't be read), `at` when it was
//                                                kept (ms since 1970)
//   recovery.forget {path}                       a copy set aside goes
//   scene.recover {path}                         a kept scene put back into an empty one, as an undo runs its
//                                                ops -> {label, problems?}, or {label, job} while its props load
//   session.shutdown {}                          a clean exit, before the host ends the process
//
// The scene: the host feeds the renderer's retained scene itself (HostRenderer::hostScene): a prop
// root per prop, a figure through its feed (fv_figure_feed.hpp), a model imported from its file, a
// camera or a light as a record, and the sun. A composition feeds the props' changes as deltas
// (fv_prop_feed.hpp); what didn't change keeps its handles.
//
// Lighting: the environment, tone mapping and the ground are renderer
// parameters; the sun is a directional light the host adds to every scene it composes, marked as the
// sky's sun. Light props are lights of their own beside it. An HDR decodes on a worker (a "jobs"
// entry) and uploads on the application thread. An environment preset .duf sets the HDR from its
// library and turns the sun off.
//
// Camera, selection and display commands live in fv_view.hpp.
//
// Topics: "session", "jobs", "notices", "render", "memory" ({lowered, largest, parked, spilledBytes, letGoHidden, budgetBytes, usedBytes, geometryBytes, textureBytes, nextToGo}: the textures below what Max
// texture size allows to fit GPU memory, and the long edge of the largest), "lighting", "history" ({undo: [label], redo: [label], busy},
// the next to undo or redo first), "animation" ({clips: {number: {name,
// duration, order, prop}}, current: number | null, playing, time, speed, loop}), "selection", "camera",
// "scene" ({props: {id: {kind, name, parent, bone, visible, offCamera, order, transform: {t, r, e, s}, stats?, source?,
// format?, generation?, posable?, morphs?, body?, camera?, light?}}, order: [id], solo: [id]}; `morphs` a
// DAZ object with dials, `body` a character or creature, `solo` what Isolate shows, empty for all), and per
// prop "nodes/<prop>"
// (its hierarchy; `hidden` on a node node.set hid, `offCamera` on one it hid from the camera alone), "materials/<prop>" (fv_materials.hpp), "pose/<prop>", "morphs/<prop>",
// "wardrobe/<prop>" ({figure, items: {id: {label, kind, rel, visible, own, channels, collision,
// cloth: {able, native, on, strength}, meshes: [scene mesh], color?: rel | null}}, collision: {enabled,
// busy, corrected}}; `color` is the colour preset on the item, from wardrobe.color or the last preset that
// reached it, null for its own; absent, it is as it was worn), "dforce/<prop>"
// ({figure, enabled, mode, light, active, busy, draped, hair: {available, on, awake, stiffness, damping, density, strands}}), "contact/<prop>" ({enabled, busy, patches, softness, bulge,
// reach}, for a figure with body contact), "rain/<prop>" ({enabled, busy, amount, time, dried, seed, beads,
// tracks, landed, runs, dripped}, for a person); a prop's topics
// are dropped when it leaves the scene. "lighting" is the lighting.set shape, plus read-only
// env.name, env.size, env.loading. "backdrop" is the backdrop.set shape, plus read-only state (off,
// missing, loading, ready), plants and latitude (where on a planet the figures stand). "pose/<prop>" carries `eyes` (whether the figure can look at
// the camera). "morphs/<prop>" is the visible channels ({label, group, value, min, max, weight,
// order}, and what a file says of its dial when that has been read: path, region, kind, helper, rest
// when it isn't 0, inert when it holds nothing; reach {cm, deg, morphs, bones, scales} a little after
// the load, and never on a dial no file holds, which counts as unknown; items, the worn items it moves
// through something of their own);
// a new channel list replaces it, and value or weight changes arrive as a merge patch. A
// figure's busy() line is a "jobs" entry, and takeWarnings() goes to "notices". "jobs" and
// "notices" keep only the latest finished jobs and notices (kKeptJobs, kKeptNotices); older ones
// leave with a null in a later patch.
//

#include <memory>
#include <string>

#include <nvapp/application.hpp>

class HostRenderer;
class FvProtocol;
namespace nvutils {
class ParameterRegistry;
}

class FvHost : public nvapp::IAppElement
{
public:
  // `registry` holds the renderer's parameters, which lighting and params.* write.
  FvHost(HostRenderer* renderer, std::shared_ptr<FvProtocol> protocol, nvutils::ParameterRegistry* registry);
  ~FvHost() override;

  void onAttach(nvapp::Application* app) override;
  void onDetach() override;
  void onUpdate() override;

private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};
