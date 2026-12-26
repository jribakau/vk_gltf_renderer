# Test executable
set(TEST_NAME ${PROJECT_NAME}_tests)

# Common test utilities
set(TEST_COMMON_SOURCES
    common/test_utils.hpp
    common/test_utils.cpp
    common/fake_gpu_backend.hpp
    common/fake_gpu_backend.cpp
    common/residency_oracle.hpp
    common/residency_oracle.cpp
    common/failing_allocations.hpp
    common/failing_allocations.cpp
    test_main.cpp
)

# Test sources (will grow in each phase)
set(TEST_SOURCES
    ${TEST_COMMON_SOURCES}
    # Phase 2A: Validation and round-trip tests
    # Phase 2B: Model-primary architecture tests
    # Phase 2C: Basic editing operations tests
    # Phase 2D.1: Basic index remapping tests
    # Phase 2D.2: Advanced index remapping tests
    # Dirty flags and RenderNodes/RenderPrimitives
    # Node hierarchy operations (add, duplicate, reparent, delete)
    # Children order preservation test
    # Animation and validation (empty sampler, compact, validator)
    # Error paths and edge cases (bounds checks, merger failures, load failures)
    # MaterialCache conversion, incremental updates, topology change detection
    test_material_cache.cpp
    # Animation update, time advancement, wrapping, stability
    # Compute animation: deferred CPU allocation, CPU skinning, CPU morph targets
    # Top-level extensionsUsed / extensionsRequired reconciliation on save
    test_extensions_metadata.cpp
    # KHR_materials_scatter host-side contract (defaults, clamping, legacy alias, round-trip)
    test_materials_scatter.cpp
    # KHR_materials_diffuse_transmission property names (spec key, legacy fallback, round-trip)
    test_materials_diffuse_transmission.cpp
    # Procedural primitives (plane/cube/sphere) + new/empty-scene workflow
    # Tangents made side by side match the serial loop bit for bit
    test_tangents.cpp
    # Geometry compaction preserves EXT_mesh_opacity_micromap payload
    # AnimationPointerSystem: partial texture-extension writes preserve sibling fields
    # glTF 2.1 conformance against the generated fixtures in gltf_2_1/
    # glTF 2.1 uid: copies, merge collisions, validator
    # Image decoding (WebP path of the shared loader)
    test_image_loader.cpp
    # Phase 1 (env pipeline): CPU-only unit test for nvvk::buildEnvAliasmap (Vose)
    test_alias_table.cpp
    # An EXR dome's NaN, infinite and negative texels made fit to light by (header only)
    test_env_texels.cpp
    # --stream frame pacing: paced, except a still being refined
    test_frame_pacing.cpp
    test_present_hdr.cpp
    test_present_pacing.cpp
    test_present_policy.cpp
    test_present_slots.cpp
    # Figure Viewer scene logic (figure/)
    figure/test_gzip.cpp
    figure/test_material_gltf.cpp
    figure/test_dson_parse.cpp
    figure/test_jobs.cpp
    figure/test_catmark.cpp
    figure/test_hd_edits.cpp
    figure/test_formulas.cpp
    figure/test_erc.cpp
    figure/test_morph_set.cpp
    figure/test_shape_sliders.cpp
    figure/test_figure_driver.cpp
    figure/test_morph_reach.cpp
    figure/test_eyes.cpp
    figure/test_pose_gizmo.cpp
    figure/test_presets.cpp
    figure/test_pose_clip.cpp
    figure/test_materials.cpp
    figure/test_materials_looks.cpp
    figure/test_materials_procedural.cpp
    figure/test_materials_coat_volume.cpp
    figure/test_materials_clothes.cpp
    figure/test_materials_shaders.cpp
    figure/test_materials_channels.cpp
    figure/test_material_closure.cpp
    figure/test_material_views.cpp
    figure/test_wardrobe.cpp
    figure/test_rig_spec.cpp
    figure/test_bodymap.cpp
    figure/test_bodymap_fit.cpp
    figure/test_garment.cpp
    figure/test_nif.cpp
    figure/test_bind_cache.cpp
    figure/test_hair_strands.cpp
    figure/test_hair_dynamic.cpp
    figure/test_collider.cpp
    figure/test_contact.cpp
    figure/test_rain.cpp
    figure/test_rigid.cpp
    figure/test_ragdoll.cpp
    figure/test_flesh.cpp
    figure/test_retarget.cpp
    figure/test_gait.cpp
    figure/test_vam.cpp
    figure/test_export.cpp
    figure/test_dforce.cpp
    figure/test_cloth.cpp
    figure/test_scene_load.cpp
    figure/test_skin.cpp
    # Figure Viewer host protocol: commands and the event stream, without a server
    test_fv_protocol.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_events.cpp
    # Figure Viewer scene of props composed into the renderer's one glTF
    test_fv_compose.cpp
    test_scene_merger.cpp
    test_camera_controls.cpp
    ${PROJECT_SOURCE_DIR}/src/camera_controls.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_compose.cpp
    ${PROJECT_SOURCE_DIR}/src/gltf_meshopt.cpp
    # A model prop's material with its edits, for the scene and for an export
    test_fv_model_material.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_model_material.cpp
    # A prop's nodes topic: taken-off items left out, a model's own names
    test_fv_view_describe.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_view_describe.cpp
    # The retained scene (daz-viewer docs/retained-scene-plan.md): store, importer
    test_retained_scene.cpp
    ${PROJECT_SOURCE_DIR}/src/scene_retained.cpp
    test_retained_import.cpp
    ${PROJECT_SOURCE_DIR}/src/scene_import_gltf.cpp
    ${PROJECT_SOURCE_DIR}/src/ies_profile.cpp
    test_retained_export.cpp
    ${PROJECT_SOURCE_DIR}/src/scene_export_gltf.cpp
    # Its shader features, counted, against the detector on its export
    test_retained_features.cpp
    ${PROJECT_SOURCE_DIR}/src/scene_feature_detection.cpp
    # The figure feed: a figure straight into the retained scene, held to the import of its build and to
    # the scene's own bytes (checkFeed, header only)
    test_fv_figure_feed.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_figure_feed.cpp
    # The host's props fed into the retained scene as deltas, what stayed keeping its handles
    test_fv_prop_feed.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_prop_feed.cpp
    # Tangents remade over the one-ring of moved vertices, held to a full recompute
    test_retained_tangents.cpp
    # Clips played and skins posed on the store, held to AnimationSystem
    test_retained_animation.cpp
    ${PROJECT_SOURCE_DIR}/src/scene_clip_player.cpp
    # Incremental equals fresh (oracle 2a): seeded random ops on the store and the feed, checked after each
    test_retained_fuzz.cpp
    # Figure Viewer texture sources outside the cooked set, Original textures (header only)
    test_fv_textures.cpp
    # OMI_environment_sky serializer: round-trip incl. unmodelled-key passthrough
    test_environment_sky.cpp
    # Phase 5c: .sky.json presets -- round trip, the sun angle OMI has no field for, strangers' keys
    test_sky_preset.cpp
    ${PROJECT_SOURCE_DIR}/src/sky_preset.cpp
    # Phase 5a: NOAA sun position, checked against astronomy rather than recorded output
    test_sun_position.cpp
    ${PROJECT_SOURCE_DIR}/src/sun_position.cpp
    # The physical sky's moon: its light by phase, its face's shading
    test_moon.cpp
    # Rain in the air: the drops a rate holds, their fall, their cells, the shelter map
    test_rain.cpp
    # The night sky: the stars' catalogue, colours and grid, the sky turned by the clock, the Milky Way, the glow
    test_night_sky.cpp
    ${PROJECT_SOURCE_DIR}/src/night_stars.cpp
    # Native P4a: the Light tab's state and unit conversions
    test_fv_lighting.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_lighting.cpp
    # The backdrop's ground and planting: flat underfoot, a seed's every time, plants where their layer says;
    # and its state over the protocol (backdrop.set), checked and clamped
    test_fv_backdrop.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_backdrop.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_backdrop_state.cpp
    # The planet: a seed's every time, as much sea as asked for, level where the figures stand, quads that
    # cover the sphere once from any height, meshes whose edges meet
    test_fv_world.cpp
    test_world_bodies.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_world.cpp
    # The light of a planet's other bodies: faces summed against the closed forms, crescents, eclipses
    test_fv_world_light.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_world_light.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_world_map.cpp
    # What is put on a planet by hand: a feature's reach from its point or its arc, each kind in its
    # stage's measure, a planet file read and its mistakes named
    test_fv_world_features.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_world_features.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_world_plants.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_world_sea.cpp
    # What people left on a planet: a catalogue read, places on level dry ground the same for a seed
    # whatever the threads, roads between them that cross no lake and step nowhere, bridges over the rivers
    # they do not ford, their surfaces on the ground as a quad draws it, nothing planted on them; their
    # asphalt's maps
    test_fv_world_places.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_world_places.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_world_roads.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_world_asphalt.cpp
    # A map of a planet: a pixel where its latitude and longitude are, the sea as sea, the rivers and roads over it
    test_fv_world_chart.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_world_chart.cpp
    # What grows on a planet: a quad's plants are its children's, none in the water or where the figures
    # stand, more in a wood than on a steppe; the grass's tiles on the ground, none twice
    test_fv_world_plants.cpp
    # The planet's base map: the cube's grids across their edges, water that all runs to the sea or a lake,
    # rivers that never rise, their beds under their water
    test_fv_world_map.cpp
    # Play mode's controllers: someone on foot against floors, steps and walls; a ship's throttle, flight
    # assist, turn and landing; a car's suspension, tyres, brakes and steering; the chase and seat cameras
    test_fv_play.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_play.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_play_car.cpp
    # Where the rasterizer's sun shadow map goes
    test_shadow_fit.cpp
    test_light_clusters.cpp
    # The emitters as the boxes the rasterizer lights with, against a sum over their sides
    test_glow_lights.cpp
    test_gi_probes.cpp
    # Auto white balance: the light in a frame, and the white balance that makes it grey
    test_white_balance.cpp
    ${PROJECT_SOURCE_DIR}/src/white_balance.cpp
    # The still denoiser's auto-denoise schedule: interval multiples and the final image (header only)
    test_denoiser_schedule.cpp
    # DLSS-RR's network presets as the settings number them, the still's default (header only)
    test_rr_presets.cpp
    # Path tracer samples per frame: ending on stops, the Auto SPP controller (header only)
    test_sample_schedule.cpp
    # A pipeline built before that compiles again: the driver's shader cache is full (header only)
    test_pipeline_build_record.cpp
    # When a frame traces the selection image: a still's frame 0, a DLSS frame only while it is read (header only)
    test_selection_write.cpp
    # A still's per-pixel stop: the convergence rule and its exposure (shader header compiled as C++)
    test_adaptive_stop.cpp
    # What the path tracer throws away as not finite: a frame's block and the tally (header only)
    test_invalid_samples.cpp
    test_hit_signal.cpp
    # A shader variant built off the application thread, with a fake compiler (header only)
    test_variant_compile_job.cpp
    # nvslang's compiler: no global session until it compiles, names looked up then
    test_slang_compiler.cpp
    # The structs the host and the shaders share: each field where both put it, by the SPIR-V's offsets
    test_struct_layout.cpp
    # What a lost device leaves in the log: the frames kept, what each says
    test_gpu_crash_trail.cpp
    ${PROJECT_SOURCE_DIR}/src/gpu_crash_trail.cpp
    # The app's resource free ring: a free runs once the frames that could use it have completed (header only)
    test_resource_free_ring.cpp
    # The tlasPolicy setting: when a TLAS sync builds rather than updates (header only)
    # What a selected node puts in selectedRenderNodes, whether or not the UI pass runs (header only)
    # The retained scene's GPU seam without a GPU (rs::GpuBackend): the fake's own tests
    test_fake_gpu_backend.cpp
    # What a material decides for its draws: TLAS flags and mask, the raster lists (header only)
    test_material_bits.cpp
    # Lights and the emissive alias table, as both scenes derive them
    test_scene_gpu_tables.cpp
    # The emitters' light tree: its layout and its walks (shaders/light_tree.h.slang compiled as C++)
    test_light_tree.cpp
    # When textures follow GPU memory: the policy (header only)
    test_memory_watch.cpp
    # Textures decoded away from the render thread: tickets, cancels, what a take hands over
    test_image_decode_pool.cpp
    ${PROJECT_SOURCE_DIR}/src/image_decode_pool.cpp
    # The retained scene on the fake GPU, every sync held to ResidencyOracle (oracles 1 and 2b)
    test_retained_residency.cpp
    # Skinned and morphed meshes drawn through their drawers, the passes run on the fake (I22), DLSS motion (I10)
    test_retained_deform.cpp
    ${PROJECT_SOURCE_DIR}/src/scene_residency.cpp
    ${PROJECT_SOURCE_DIR}/src/scene_gpu_tables.cpp
    # The water table: a grid per material slot over the UVs its domes reach
    test_scene_water.cpp
    ${PROJECT_SOURCE_DIR}/src/scene_water.cpp
    # What the Vulkan backend converts and plans without a device: BLAS scratch batches (I8), TLAS rows, samplers
    test_residency_vk_util.cpp
    ${PROJECT_SOURCE_DIR}/src/scene_residency_vk_util.cpp
    # The host's addressing on its retained scene: entities and picks map back to props (oracle 8)
    test_fv_scene_map.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_scene_map.cpp
    # The host's commands without a GPU, over FakeHostRenderer, and its edit history
    # (daz-viewer docs/command-journal-plan.md, C0 and C1)
    test_fv_host.cpp
    test_fv_journal.cpp
    test_fv_host_timing.cpp
    test_fv_host_params.cpp
    test_fv_host_morph_list.cpp
    test_fv_host_kit.cpp
    common/fake_host_renderer.hpp
    ${PROJECT_SOURCE_DIR}/src/fv_host.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_host_backdrop.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_host_world.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_host_world_places.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_host_figure.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_host_journal.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_journal.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_host_lighting.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_host_live.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_host_physics.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_host_play.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_host_looks.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_host_props.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_host_place.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_host_scene.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_host_support.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_host_vam.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_host_wardrobe.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_view.cpp
    # The Time view's sums read back and its breakdown by share
    test_pixel_time.cpp
    ${PROJECT_SOURCE_DIR}/src/pixel_time.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_materials.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_protocol.cpp
    ${PROJECT_SOURCE_DIR}/src/env_image_loader.cpp
    # Need tinygltf implementation
    ${PROJECT_SOURCE_DIR}/src/tiny_stb_implementation.cpp
    # Optional external generation bridge
    # Local glTF scene implementation
    ${PROJECT_SOURCE_DIR}/src/gltf_environment_sky.cpp
    ${PROJECT_SOURCE_DIR}/src/gltf_material_cache.cpp
    # evaluateMaterial as C++ (phase M1 of the material plan)
    ${PROJECT_SOURCE_DIR}/figure/tools/closure_probe.cpp
    ${PROJECT_SOURCE_DIR}/src/gltf_image_loader.cpp
    ${PROJECT_SOURCE_DIR}/src/image_prefetch.cpp
    ${PROJECT_SOURCE_DIR}/src/gltf_scene_merger.cpp
    ${PROJECT_SOURCE_DIR}/src/tinygltf_converter.cpp
    ${PROJECT_SOURCE_DIR}/src/tinygltf_utils.cpp
    # Phase-specific tests added here as we progress
)

# Create test executable
add_executable(${TEST_NAME} ${TEST_SOURCES})

# The host's files hold its commands as lambdas: more sections than an object file allows by
# default; and so do its tests, a rig and its lambdas a test
if(MSVC)
  file(GLOB FV_HOST_TEST_SOURCES ${PROJECT_SOURCE_DIR}/src/fv_host*.cpp)
  set_source_files_properties(${FV_HOST_TEST_SOURCES} test_fv_host.cpp TARGET_DIRECTORY ${TEST_NAME} PROPERTIES COMPILE_OPTIONS /bigobj)
endif()
# The host sets parameters through nvmcp, and includes the cpp-httplib that ships inside cpp-mcp
target_link_libraries(${TEST_NAME} PRIVATE nvpro2::nvmcp)
if(TARGET mcp)
  get_target_property(_mcp_includes mcp INTERFACE_INCLUDE_DIRECTORIES)
  target_include_directories(${TEST_NAME} PRIVATE ${_mcp_includes})
endif()

# glTF 2.1 fixtures: generated into the build tree by gltf_2_1/generate_fixtures.py, never committed.
# Without Python the folder stays empty and test_gltf_2_1.cpp skips.
set(GLTF_2_1_FIXTURES_DIR ${CMAKE_CURRENT_BINARY_DIR}/gltf_2_1)
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    set(GLTF_2_1_GENERATOR ${CMAKE_CURRENT_SOURCE_DIR}/gltf_2_1/generate_fixtures.py)
    add_custom_command(
        OUTPUT ${GLTF_2_1_FIXTURES_DIR}/.generated
        COMMAND ${CMAKE_COMMAND} -E rm -rf ${GLTF_2_1_FIXTURES_DIR}
        COMMAND ${Python3_EXECUTABLE} -I ${GLTF_2_1_GENERATOR} ${GLTF_2_1_FIXTURES_DIR}
        DEPENDS ${GLTF_2_1_GENERATOR}
        COMMENT "Generating glTF 2.1 test fixtures"
        VERBATIM)
    add_custom_target(gltf_2_1_fixtures DEPENDS ${GLTF_2_1_FIXTURES_DIR}/.generated)
    set_target_properties(gltf_2_1_fixtures PROPERTIES FOLDER "Tests")
    add_dependencies(${TEST_NAME} gltf_2_1_fixtures)
else()
    message(WARNING "Python 3 not found: glTF 2.1 test fixtures are not generated and their tests will skip.")
endif()

# Add compile definitions for tinygltf
target_compile_definitions(${TEST_NAME} PRIVATE
    GLTF_SAMPLE_ASSETS_PATH="${GLTF_SAMPLE_ASSETS_PATH}"
    # the figure library's fixtures (DAZ library, subdivision references)
    FV_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/figure/data"
    GLTF_2_1_FIXTURES_DIR="${GLTF_2_1_FIXTURES_DIR}"
    FV_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden"
    FV_SHADER_DIR="${PROJECT_SOURCE_DIR}/shaders"
    FV_NVSHADERS_DIR="${NVSHADERS_DIR}"
)

# Add Draco support if enabled
if(USE_DRACO)
    target_include_directories(${TEST_NAME} PRIVATE
        ${draco_SOURCE_DIR}/src
        ${CMAKE_BINARY_DIR}
        ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(${TEST_NAME} PRIVATE draco::draco)
    target_compile_definitions(${TEST_NAME} PRIVATE TINYGLTF_ENABLE_DRACO)
endif()

# Link with main project libraries + gtest
target_link_libraries(${TEST_NAME} PRIVATE
    GTest::gtest
    GTest::gtest_main
    fv_figure
    zlib
    # Same libraries as main project
    nvpro2::nvutils
    nvpro2::nvvk
    nvpro2::nvapp
    nvpro2::nvgui
    nvpro2::nvslang
    nvpro2::nvshaders_host
    nvpro2::nvaftermath
    # Additional dependencies for local gltf implementation
    tinygltf
    stb
    fmt
    glm
    nvimageformats
    webp
    tinyobjloader
    meshoptimizer
)

# RapidJSON (needed for tinygltf) - tinygltf expects rapidjson headers directly
# Main project uses: ${RapidJSON_SOURCE_DIR}/rapidjson-master/include/rapidjson
set(TEST_RAPIDJSON_INCLUDE_DIR ${CMAKE_BINARY_DIR}/_deps/RapidJSON-master/rapidjson-master/include/rapidjson)

# Include directories
target_include_directories(${TEST_NAME} PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/src
    ${CMAKE_BINARY_DIR}/${PROJECT_NAME}
    ${PROJECT_SOURCE_DIR}/third_party/MikkTSpace
    ${TEST_RAPIDJSON_INCLUDE_DIR}
)

# Copy test resources
file(COPY ${PROJECT_SOURCE_DIR}/resources DESTINATION ${CMAKE_CURRENT_BINARY_DIR})

# Register with CTest
include(GoogleTest)
gtest_discover_tests(${TEST_NAME})

# Add to build
set_target_properties(${TEST_NAME} PROPERTIES
    FOLDER "Tests"
)

# Shader code compiled as C++ (nvshaders' BSDF, the aperture sampler, the light pick and its resampling, the ground, the thin scatter lobe, a
# woven cutout, metallic flakes, the sky's clouds, the sky over a small planet, a curved mirror's image, what a skin map means to its walk, the vertex streams' packed
# normals and tangents, the Display views' colours, the roulette by contribution, the bounce cache, the DLSS jitter, the lens): its own executable, since the BSDF
# header needs GLM's swizzles
set(BSDF_TEST_NAME ${PROJECT_NAME}_bsdf_tests)
add_executable(${BSDF_TEST_NAME} test_bsdf_lobes.cpp test_aperture.cpp test_light_pick.cpp test_light_ris.cpp test_sobol.cpp test_ground.cpp test_walk_guide.cpp
               test_thin_scatter.cpp test_hair_bsdf.cpp test_hdr_output.cpp test_woven_opacity.cpp test_flake_noise.cpp
               test_sky_clouds.cpp test_mirror_image.cpp test_skin_albedo.cpp test_haze.cpp test_bloom.cpp
               test_local_exposure.cpp test_unit_vector_pack.cpp test_debug_colors.cpp test_contribution_roulette.cpp test_path_roulette.cpp test_still_keep.cpp test_medium_stack.cpp
               test_radiance_cache.cpp test_dlss_jitter.cpp test_lens.cpp test_sky_world.cpp test_light_mix.cpp test_exposure_adapt.cpp test_cutout_cell.cpp ${PROJECT_SOURCE_DIR}/src/sky_ground.cpp)
target_link_libraries(${BSDF_TEST_NAME} PRIVATE GTest::gtest GTest::gtest_main glm)
target_include_directories(${BSDF_TEST_NAME} PRIVATE ${NVSHADERS_DIR})
gtest_discover_tests(${BSDF_TEST_NAME})
set_target_properties(${BSDF_TEST_NAME} PROPERTIES FOLDER "Tests")

# The cornea's caustic: the walk through an eye's tear film arrives on Snell's ray, a flat film moves
# no light, and over an iris it puts the light where a beam traced through the same film lands it
target_sources(${BSDF_TEST_NAME} PRIVATE test_eye_caustic.cpp)

#####################################################################################
# Benchmark executable (separate from tests)
set(BENCHMARK_NAME ${PROJECT_NAME}_benchmarks)

add_executable(${BENCHMARK_NAME}
    benchmark_main.cpp
    common/test_utils.cpp
    # Need tinygltf implementation
    ${PROJECT_SOURCE_DIR}/src/tiny_stb_implementation.cpp
    # Local glTF scene implementation
    ${PROJECT_SOURCE_DIR}/src/gltf_environment_sky.cpp
    ${PROJECT_SOURCE_DIR}/src/gltf_image_loader.cpp
    ${PROJECT_SOURCE_DIR}/src/gltf_scene_merger.cpp
    ${PROJECT_SOURCE_DIR}/src/tinygltf_converter.cpp
    ${PROJECT_SOURCE_DIR}/src/tinygltf_utils.cpp
    # The retained scene (daz-viewer docs/retained-scene-plan.md): store, importer, figure feed
    ${PROJECT_SOURCE_DIR}/src/scene_retained.cpp
    ${PROJECT_SOURCE_DIR}/src/scene_import_gltf.cpp
    ${PROJECT_SOURCE_DIR}/src/ies_profile.cpp
    ${PROJECT_SOURCE_DIR}/src/scene_export_gltf.cpp
    ${PROJECT_SOURCE_DIR}/src/scene_clip_player.cpp
    ${PROJECT_SOURCE_DIR}/src/scene_feature_detection.cpp
    ${PROJECT_SOURCE_DIR}/src/fv_figure_feed.cpp
)

# the Box Figure the retained-scene benchmarks feed
target_compile_definitions(${BENCHMARK_NAME} PRIVATE FV_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/figure/data")

# Add Draco support if enabled
if(USE_DRACO)
    target_include_directories(${BENCHMARK_NAME} PRIVATE
        ${draco_SOURCE_DIR}/src
        ${CMAKE_BINARY_DIR}
        ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(${BENCHMARK_NAME} PRIVATE draco::draco)
    target_compile_definitions(${BENCHMARK_NAME} PRIVATE TINYGLTF_ENABLE_DRACO)
endif()

target_link_libraries(${BENCHMARK_NAME} PRIVATE
    benchmark::benchmark
    benchmark::benchmark_main
    # Same libraries as test executable
    fv_figure
    zlib
    nvpro2::nvutils
    nvpro2::nvvk
    nvpro2::nvapp
    nvpro2::nvgui
    nvpro2::nvslang
    nvpro2::nvshaders_host
    nvpro2::nvaftermath
    # Additional dependencies for local gltf implementation
    tinygltf
    stb
    fmt
    glm
    nvimageformats
    webp
    tinyobjloader
    meshoptimizer
)

target_include_directories(${BENCHMARK_NAME} PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${CMAKE_BINARY_DIR}/${PROJECT_NAME}
    ${PROJECT_SOURCE_DIR}/third_party/MikkTSpace
    ${TEST_RAPIDJSON_INCLUDE_DIR}
)

set_target_properties(${BENCHMARK_NAME} PROPERTIES
    FOLDER "Tests"
)
