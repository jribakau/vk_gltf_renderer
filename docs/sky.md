# Sky

How this renderer's skies work: what each one models, what units they produce, where the sun comes
from, and what survives a glTF round trip.

This is about the **models**. The pipeline they feed — bake, alias table, the
lighting/background split, preview vs commit — is described in
[developer.md § Environment Lighting](developer.md#environment-lighting), and is the same for every
sky type. Read that first if you are changing the pipeline rather than a sky.

## The sky types

`shaderio::EnvSystem` selects the source; the app's environment picker is the user-facing
list. Three of them are analytic and are **baked** into the same lat-long image an HDR file would
produce:

- **Plain** — one colour. No sun.
- **Gradient** — nadir / horizon / zenith colours with a curve on each half, plus a drawn sun disk.
  Authored decoration: its sun is a colour you pick, not a measurement, so its brightness as a
  *light* is scaled against its own sky ([how bright it is](#how-bright-it-is)).
- **Sky** — a physical atmosphere (below). Its sun is a real sun.

**HDR** is a loaded image and skips the bake. **None** disables the environment.

Plain, gradient and the physical sky are all expressible as `OMI_environment_sky`, which is what a
scene saves and loads; see [glTF](#gltf-omi_environment_sky).

## The physical sky

A port of Eric Bruneton's *Precomputed Atmospheric Scattering* (2008), from the author's own
reference implementation. The maths is copied rather than redesigned — same formulae, same sample
counts, same LUT parameterisation, same function names and order — so the port can be read
side-by-side with upstream. Only the syntax layer moves: GLSL to Slang, fragment passes to compute
dispatches, and upstream's runtime shader-source generation to a uniform block, since Slang here is
compiled at CMake time.

- `shaders/sky_bruneton_functions.h.slang` — the maths, carrying upstream's BSD-3 notice.
- `shaders/sky_bruneton_io.h.slang` — parameters, LUT dimensions, bindings.
- `src/sky_bruneton.*` — the Vulkan half: LUT images, the precompute passes, the runtime
  descriptor set.

### The precompute

Six compute passes run in dependency order — transmittance, direct irradiance, single scattering,
then a loop of scattering density / indirect irradiance / multiple scattering for each order. Each
pass reads what the previous one wrote, so they serialise on a full barrier; there is no
parallelism to recover, the chain *is* the algorithm. The result is four lookup tables that the
bake samples.

The tables depend on the atmosphere, not on the sun or the camera, so this runs once at start-up
and again only when an atmosphere parameter changes — see [Cost](#cost).

The scattering-density pass is most of the bill: it integrates over every incident direction
for each of the ~1M texels of the 3D table, once per order; the multiple-scattering integration is
most of the rest. Along each zenith angle of that integral only `nu` varies, so every lookup lands
on the same row of `nu` slabs: the pass fetches that row once and blends it in registers, instead
of two filtered 3D fetches per sample. Its cost is quadratic in the sample count, which is why that count is a runtime value
rather than a constant — see `SkyBruneton::Quality`, and [Two quality tiers](#two-quality-tiers)
below for what that buys.

### Two quality tiers

Most atmosphere parameters — Rayleigh, Mie, ozone, the planet radii — change *nothing but* the
tables. Rebuilt only on a settle, they would be dead sliders: nothing moves until the mouse comes
up. So a drag rebuilds at preview quality, recorded into the frame rather than submitted and
waited on, and the settle that follows rebuilds at full quality.

`SkyBruneton::Quality` is the two dials that matter, both measured: the sample count of the density
integral and the number of orders. The LUT *dimensions* are deliberately not among them — they are
baked into the parameterisation the sampling functions invert, so changing them at runtime would
mean recompiling shaders, not rebinding a texture.

The preview is dimmer than the reference, because fewer orders means less accumulated light. That
is a real difference and it does step on release; it is the price of the slider moving at all. Both
tiers' numbers, and the measurement that chose them, are in [Cost](#cost).

### Fixed observer

The sky is baked from a fixed point above the planet surface, not from the camera. That is what
makes a single baked image valid for the whole scene: an observer that moved with the camera would
invalidate the image every frame, and with it the alias table. Altitude
is a settable parameter, and raising it visibly thins the horizon haze — the horizon moves farther
away, so there is more air between it and you.

Two things the camera sees are not the fixed observer's:

- **The clouds**: they are near enough for a camera's own place to show, and are drawn from it. See
  [From where the camera is](#from-where-the-camera-is).
- **The sky itself, per ray** (`evalPhysicalSky`, `skyEyeRadius`): the path tracer's observer is the
  camera at its own height over the scene's floor, where the bake's observer stands. By the ground
  that is the bake's height and nothing changes; a camera that climbs sees the horizon sink and
  the haze gather into a band under it. It is the height itself, not the eye aerial perspective
  stands, which a backdrop multiplies (`atmoAerialPerspectiveScale`): the cloud images are baked
  from the real height and carry the air in front of the clouds as a difference from this sky, and
  against a sky from several times that height the difference went below nothing, which drew
  black between the clouds. The lighting field keeps the bake's observer, so from the air the
  sky a rough surface reflects has its horizon a little above the one the camera sees.

What the sky draws under its horizon is the planet's ground: a matte surface of
`atmoGroundAlbedo`, average ground, or of **`atmoLandAlbedo`** when the scene says what its land
reflects (a procedural backdrop's, from its kit), or, when the ground is a body of water
(`groundWaterDepth`), what that water reflects of diffuse light (`groundWaterAlbedo` in
`shaders/water_optics.h.slang`, picked by `src/sky_ground.hpp`): its surface's share and the floor seen
through it, so the open sea is dark and a little blue, and shallow water over a bright floor a
lagoon's cyan. The same albedo is the ground the sky's tables scatter off and the land the clouds'
ground bounce comes from, so cloud bases over a sea are darker than over land, and over a lagoon
tinted as they are over atolls. A change to the water rebuilds the tables (the ground settings'
callback compares the atmosphere by value). A hit's shading gives way to that toward the
land's end (`SceneFrameInfo::landFadeFrom`, `landFadeTo`; `fv_backdrop.hpp`'s `kLandFadeFrom`): the
land's air is a march to the surface, counted several times over under a backdrop and with an
isotropic stand-in for the higher orders of scattering, and the planet's is the tables' whole ray
from the camera's real height. They are not the same sum, and would meet at a line.

### Aerial perspective, and the one function deliberately not ported

The air between the camera and a surface is the one thing a baked lat-long can never supply: it
depends on how far away the surface is. `shaders/aerial_perspective.h.slang` supplies it, and both
render paths call the same function so their haze cannot drift.

Upstream answers this with `GetSkyRadianceToPoint`, in two texture fetches, by subtracting
everything scattered beyond the surface from everything scattered beyond the eye. That function is
**not** ported — it was, and it was removed again. The scattering table is stored in two halves,
rays that meet the planet and rays that escape, and which half to read is decided by where the
*extended* ray goes. A view ray tipping past the horizon switches halves while the air being shaded
has not changed, and the halves do not agree: on a 10 km mountain it draws a hard line across the
rock. Upstream never saw it, because the only thing at its horizon was the ground.

So the segment is **marched** instead — no halves, no branch, and no difference of two large
nearly-equal numbers. Multiple scattering is the approximation that costs: Bruneton's tables
integrate it along whole rays and cannot return the local source term a march needs, so it comes
from the irradiance table as an isotropic term. Over a few kilometres that is a small part of a
small term, and it is smooth.

The march runs per primary hit. A camera-space froxel volume would amortise it across pixels, the
way Unreal and Hillaire do; measured cost is the number to decide on — see [Cost](#cost).

The atmosphere knows nothing of the scene, so the march treats every point of the segment as
sunlit. The path tracer corrects the sun's share: the march also returns the sun's single
scattering on its own and one point on the segment picked in proportion to it, and the path tracer
traces one shadow ray from there (`TraceShadow`, so glass and alpha-cut surfaces transmit as they do
for the sun's NEE). Visibility times that one-sample estimate replaces the unshadowed share — unbiased,
and converging with the rest of the image. The multiple-scattering term is light from the whole sky
and stays unshadowed. The segment is marched in the
environment's frame, like the bake, so a tilted sky tilts its haze.

The bake answers the one case it can on its own — an observer looking at its own planet — with the
ground term in `evalSkyBruneton()` in `shaders/env_bake.slang`.

#### How much air

Two settings say how much of it there is, and they are not the same thing:

- **`atmoVisibility`** (the lighting's `env.skyVisibility`; `src/sky_visibility.hpp`) is the air
  itself: the aerosol scaled until a dark object at that many kilometres keeps 2% of its contrast.
  The sky and the air before a surface are one model, so a hazier air whitens the horizon, widens
  the glow round the sun, dims the sun and veils the distance together. It rebuilds the tables.
  Earth's own air is about 49 km by this measure. Down to some 8 km it reads as a summer haze, and
  under 5 as a mist, at 1 a fog (the app's Air slider stops there). Clearer air than Earth's is less of its
  aerosol; hazier air is its own and the rest water haze, which scatters 99% of what it meets
  (`applyAerosolScale`, `kAddedHazeAlbedo`): Earth's aerosol scaled up was dust absorbing a tenth, through kilometres of
  which the light went brown. The air before a surface or a cloud is marched, the sky's light in it
  taken evenly (`aerialSkyLight`), while the sky's tables keep the forward glow of light scattered
  many times; in a haze that air is raised to the tables' own light along the ray, per unit of its
  opacity (`hazeGlow` in `shaders/aerial_perspective.h.slang`, weighed in by the visibility, none on
  a clear day). A misted wood fades into the sky over it instead of standing dark against it: at 2
  km of visibility, toward a sun 25° up, the tree line reads 0.68 under a sky of 0.98 (0.16 under
  11.7 before any of this, linear). It reads only the tables' half for rays that escape, from where the
  sky the camera sees is seen from, and fades out as the view looks down (see the shader).

  A mist is light bounced many times, and the tables take as many bounces as the air is deep
  (`sky_visibility::scatteringOrders`, `SkyBruneton::finalQuality`): four on a clear day, eleven at 2
  km, a precompute of about 100 ms. More bounces had grown without end in thick air (2 km at ten:
  the sky 20,000 times a clear day's), and four had lit the land under a mist four times a clear
  day's. Three errors of upstream's precompute, each small in a clear air: it integrated each step
  along a ray as a trapezoid, the near end taken at half a 22 km step where a mist's light comes
  from its first half kilometre (now `IntegrateExponentialStep`); its fifty even steps were 1.2 km on
  a ray straight up, as deep as the haze, whose falling light a straight line between a step's ends
  overstates once per bounce (now 64 steps close together at both ends of a ray,
  `RaySampleDistance`); and the transmittance between two points was a ratio of two transmittances
  that a level ray through a mist takes below a float's range (the table holds optical depths now).
  The directions' sum of each phase function is also made exactly 1. Under a 60° sun the ground's
  light at 2 km is now 1.14 times a clear day's (the most any air could give over a ground of albedo
  0.2 is 1.34), 0.75 under a 25° sun; a clear day's sky is 5% darker toward the sun, its land within
  1%. A 1 km fog takes 18 bounces, a precompute of some 200 ms; the lighting goes no lower, and the
  app's slider stops there.
- **`atmoAerialPerspectiveScale`** is how many metres of air a scene unit counts for between the
  eye and a surface, and it leaves the sky alone. A procedural backdrop sets it (`Spec::air`,
  `fv_backdrop.hpp`): its land is some hundreds of metres to its horizon, and through that much
  air of any clearness a far wood is as sharp and dark as a near one. Measured on the meadow: at 8
  km of visibility, which is a milky white sky, the tree line 260 m off has only begun to fade;
  with the land's air counted eight times over under a clear sky it is blue-grey, the hills
  behind it paler still, and the clouds' shadows show in the air as they do on the land. Neither
  costs a frame anything that could be measured (15.2 to 15.9 ms of path tracing on the meadow
  across both settings' ranges).

## Units, and why there is a calibration constant

**Only ratios in an atmosphere model are physical.** The absolute scale is a convention, and every
renderer picks one.

The model produces spectral radiance at three wavelengths. Turning that into a colour requires the
CIE colour-matching integral, and the three resulting factors differ widely — skipping it leaves
the sky not merely dark but the wrong colour. Those factors are physics, derived from upstream's
own tables, and are independently checkable.

What follows them is not physics. This renderer's scale is set by the HDR files people load: they
are authored to look right at exposure 1.0, and their environment integrals — the value
`nvvk::HdrIbl::getIntegral()` reports — cluster in a narrow band. An uncalibrated physical sky
lands about an order of magnitude above that band, which is why an uncalibrated build needs its
exposure pulled to a tenth before it looks like daylight.

`SKY_RADIANCE_TO_LUMINANCE` in `shaders/sky_bruneton_io.h.slang` therefore composes two constants:
the CIE factors, and a calibration that brings them into the renderer's band. **The header states
what to set the calibration to for physical output** — luminance in cd/m² and illuminance in lux —
for anyone who wants absolute units and will carry the exposure themselves.

Everything derived scales with that one constant: sky, ground, the solar disk, and the sun light
built from the disk. No ratio the model computes is affected.

The band is matched by sky and sun together, since an HDR file's integral includes its sun: the
sky alone integrates to about a third of it, and the sun light makes up the rest. Calibrating the
sky alone into the band lit scenes about three times as strongly as a daylight HDR.

> The sky this replaced did the same thing, with two unexplained constants in its parameter block.
> The difference is that this one says so.

## The sun

`OMI_environment_sky` describes a **medium**, not a light source — its own overview says to add
suns with `KHR_lights_punctual`. So a sky that has a sun needs a directional light beside it, and
the renderer has to know *which* light that is.

"The first directional light" is a guess, and a wrong one the moment a scene holds two. Instead the
sun light is **marked**, with `NV_sky_sun` in the node's `extras`:

- **No marked light** → the renderer supplies the sun itself. Nothing is added to the scene:
  choosing an environment is not an edit, so there is no node, no undo entry, and nothing written
  on save that nobody authored.
- **Marking is a user action**, from the Environment panel's *Sun Source* row or the Inspector's
  *Sky's Sun* checkbox on a directional light, through `SetSkySunCommand`. A light the user placed
  can therefore become the sun — before this existed the only sun that could be marked was one a
  save had invented, so an authored directional light was silently inert.
- **A marked light** → that light *is* the sun. The panel aims it through the undo stack like any
  other transform, and the sky follows it wherever it moves.
- **Every other light** → used exactly as authored. A `KHR_lights_punctual` directional light is a
  delta light by specification; nothing about being directional makes one a sun.

### How bright it is

Both skies with a sun end up publishing the same three things — a direction, a solid angle and an
illuminance — but only one of them measured any of it.

The **physical sky** measures its sun. The bake writes the disk's radiance in the renderer's own
units, and radiance times the solid angle the disk subtends is an illuminance. Nothing is invented.

The **gradient sky** measures nothing. `sunColor` is the colour the disk is *drawn* in, in the same
arbitrary linear units as the rest of that sky, where the dome sits near 1. Putting it through the
physical sky's conversion is a category error and a quiet one: a half-degree disk subtends 6.8e-5
sr, so a `sunColor` of 1 became 7e-5 lux beneath a dome delivering about 1.5 — a sun you could see
and could not light by. Its illuminance is **scaled against its own dome** instead, the one
quantity that sky does define, by `kGradientSunToSkyRatio` (`src/renderer_environment.cpp`). `sunColor` keeps
its brightness as well as its hue.

That ratio is fitted to a measured clear day's direct-to-diffuse band rather than picked. It has to
be fitted *across* the band, because this sky cannot follow its shape: a real sky's diffuse half
dims as the sun drops, so direct:diffuse climbs faster than the sun's cosine, while the gradient's
dome does not move with the sun at all. Only a narrow window of the one free scale keeps every
reference elevation inside the band.

Below the horizon the gradient's sun light goes to zero, matching the disk: the gradient draws no
sun there, and a light that keeps shining after its disk has set would light the scene from
underneath. The physical sky needs no such rule — its transmittance takes the disk down on its own.

**Saving with the sky materialises the marked light.** A sky saved without one is half written:
another renderer builds the atmosphere, finds nothing to light it, and shows an unlit sky — a
failure invisible here, since this renderer supplies its own sun, which is why it is fixed where
the file is written. A re-save updates that light rather than adding another.

The marker records **who created the light**, because unmarking and deleting are not the same
thing. Saving a sky with no sun withdraws a light this renderer invented; a light that was already
in the scene merely stops being the sun. Switching between Sky and HDR never costs you a light you
authored.

### Where it points

The panel's azimuth/elevation sliders, the **Time of Day** widget and a preset load all go through
`SkySun::aim`; the transform gizmo on a marked light edits the light directly, and the sky follows
it. `SkySun::aim` answers what each would otherwise answer for itself: whether a marked
light owns the direction (then it is an undoable scene edit) or the renderer does, whether the
reported angles still match, and whether the image needs re-baking. Only the physical sky's bake
depends on the sun.

The angles are a compass bearing (0° north, 90° east, clockwise) and an elevation, in the
environment's frame: north is −Z in a Y-up scene and −Y in a Z-up one, turned by the environment's
rotation. `SkySun::setAngles` / `syncAngles` own that conversion, so the sliders, `--sunAzimuth`
and Time of Day all read the same compass.

Time of Day is the only one that is not an angle. It takes a place, a date and a local clock
reading and computes where the sun actually was, by NOAA's algorithm in `src/sun_position.*` —
pure, self-contained, and tested against astronomy rather than recorded output. The named moments
(sunrise, the golden hours, the blue hour) are *solved* from the same function rather than
tabulated, so they follow the season and report honestly that most of them do not happen inside the
polar circles.

**None of it is serialized.** The extension describes a medium, not a moment, and the sun light's
rotation already captures the result exactly. Place, date and time persist in the `.ini`. When
comparing two runs, pin the sun explicitly — see [Verifying a change](#verifying-a-change).

The disk stops at the horizon, because the planet is in the way below it — the bake publishes where
that line falls for the observer it baked from. Without the cut the sun never sets, it slides down
the picture and sits on the ground.

Its radiance carries the transmittance toward the sun, so it reddens and dims as the sun drops,
sampled **once at the disk's centre** — correct to within the variation across half a degree, and
increasingly approximate the further `Sun Angular Radius` is pushed past the sun's true size.

The light's **intensity is the solar illuminance above the atmosphere**, not the attenuated value
shown here: the atmosphere travels in the same file, so a reader applies it rather than attenuating
twice.

Two consequences worth knowing:

- It has an **angular radius**, so its shadows carry a penumbra. `singleLightContribution` in
  nvpro_core2 already cone-samples any directional light with a non-zero angular size.
- The sun is **never in the baked image**. The bake is the field that lights the scene; a sun in it
  would be counted twice — once when a bounce ray hits it, once when next-event estimation samples
  it. The visible disk is composited by the background field instead. See
  `shaders/sky_background.h.slang`, which states the call rule at its definition because getting it
  wrong is silent and off by about a factor of two.

For the physical sky the disk's radiance is computed **by the bake**, on the GPU, because its colour
is the solar spectrum times the transmittance along the sun's own path through the atmosphere, and
that transmittance lives in a LUT the host never reads back. It is one value per sun and atmosphere,
and the bake already runs exactly when either changes, so it is computed there once rather than per
pixel by every background pass. It is published to a small device buffer and read by the background
passes through an address in `SceneFrameInfo` — no host readback, so a preview during a drag shows a
fresh disk rather than a stale one.

## The moon

The physical sky has a moon: where it stands is the host's to say (the lighting's `moon` section,
protocol 71; the Figure Viewer places it by its sun clock and a phase, on the sun's yearly path as far
from the sun as the phase says), and the renderer draws it and, at night, lights by it.

- **Its light** against the sun's, above the air, is `fv::moon::lightShare` (src/moon.hpp): a full
  moon's 2.5e-6 (0.32 lux against 1.27e5), falling with the phase angle as Allen's lunar magnitude
  does, a quarter about a tenth of it. The phase angle comes from where the two stand.
- **The sky's light.** The renderer has one sky light (the sun's direction, its light, its disk's
  radiance, the clouds' bake, their shadow and shafts, the aerial perspective's sun). When the host
  says the moon is the light (`moon.light`: the app's call, when its light beats what is left of the
  twilight), that light is the moon's: the sun light's entity is aimed at it, and everything the sky
  gives is scaled by its share (`hdrIntensity`), so the moonlit sky, its clouds, their shadows and the
  haze's glow round it are the daylit ones, dimmer. The Sun section's strength is the sun's alone.
- **The other body's sky** is added to the light's (`skySecondDirection`, `skySecondScale`, per ray in
  `evalPhysicalSky` and in the environment bake): the moon's at twilight, and the sun's twilight once
  the moon is the light, so the switch between them changes the sky by the sky's share alone. The
  switch still moves the direct light, from none (the sun under the horizon) to the moon's.
- **Its disk** (`evalMoonDisk` in sky_background.h.slang) is as wide as the sun's, its face lit by the
  sun (Lommel-Seeliger, which keeps a full moon as bright at its edge as in its middle), its maria a
  painted albedo, its dark side lit by the Earth (earthshine, the most at a thin crescent). The face's
  scale (`moonScale`) makes its mean the moon's light, its colour through the air the bake's
  (`SkySunDisk::moonRadiance`). What NEE samples, and what an escaped rough ray is weighed against, is
  the light's even disk (`evalSkyLightDisk`); the drawn face is what the camera and mirrors see.
- **Exposure.** A night is some 400,000 times darker than the day: the app opens the exposure (its
  meter keeps three stops of the dark) and the image reaches DLSS-RR pre-exposed (denoising.md,
  Pre-exposure).

Left out: the moon's 5° tilt to the sun's path, its distance and its libration; its colour (its light is
the sun's, a little whiter than the moon's); the haze's in-scatter of the second body over the
scene's surfaces; the moon's own apparent size (drawn and lighting as the sun's, 3% wider).

## The night sky

Past the air, the physical sky has its night (the lighting's `night` section, protocol 72): the stars,
the Milky Way and the upper air's own glow, turned by the clock. The host says where the sky stands
(`siderealTime`, the right ascension on the meridian; `latitude`; `turn`, the azimuth of the meridian's
south in the scene), and `fv::lighting::celestialAxes` makes that the world directions of the
celestial (J2000 equatorial) axes, `SceneFrameInfo::celestialX`, `Y`, `Z`. All of it is in the sun's
light above the air (shaders/night_sky.h.slang), dimmed by the air on the way in, and scaled against
the sky's light (`nightScale`: the moon's share by moonlight), so a moonlit sky outshines it as it should.

- **The glow** (airglow, with the faint stars and zodiacal light in it): 22 magnitudes a square
  arcsecond at the zenith, 2e-4 cd/m^2, thicker toward the horizon by the layer's slant 90 km up (van
  Rhijn's, 6 at the horizon), a dark site's teal grey. It is in the environment bake too: it lights a
  moonless night, some 6e-4 lux.
- **The Milky Way** (`milkyWay`): a band on the galaxy's plane (its pole and centre, IAU), brightest
  toward the centre in Sagittarius, broken into star clouds and cut by dust (the Great Rift, and
  dark nebulae along the plane), procedural. Its brightest some three times the glow.
- **The stars**: the Yale Bright Star Catalogue to V 6.5, the eye's limit on a dark night (8,404 stars,
  `src/star_catalog.inc`, made by `utils/make_star_catalog.py`), each its light by its magnitude
  (the sun's -26.74) and its colour by its B-V (a black body at Ballesteros' temperature, against the
  sun's). Binned by right ascension and declination two degrees a cell (`NightStarCell`, two buffers
  read through `SceneFrameInfo::nightStars`), and drawn on the rays that see the sky (`evalStars`) as
  a spot a pixel wide, so a star's light lands whole whatever the jitter. DLSS-RR took them for noise
  on the sky's flat 0.5 albedo and smeared a field of them into blobs: the sky's albedo guide marks
  them (`skyGuideAlbedo`), up to 1 where a star is, and it keeps them. Behind clouds, as the sun's disk.

Left out: the planets, the moon's own light on the clouds' undersides at night (the clouds at night are
lit by nothing but what comes through them, so they stand black on the glow), twinkling, light
pollution, the Milky Way's real map (its structure is procedural, its place the galaxy's).

## What you can edit, and what travels with the scene

The whole atmosphere is editable, and every field is registered once through `SettingsRegistry`,
so the command line, benchmark scripts, MCP and the panel all reach the same value. The panel
itself is `src/ui_environment.cpp`; the field list is `atmo*` in `Settings` (`src/resources.hpp`).

The split that matters is **what the glTF carries**, not what can be edited:

- **Scene data** — the whole atmosphere. The scattering coefficients, Mie anisotropy and ground
  albedo go through `OMI_environment_sky`; everything else goes through
  [`NV_environment_sky_atmosphere`](#nv_environment_sky_atmosphere) beside it.
- **Viewer settings** — observer altitude. Where you stand is not a property of the world you are
  standing on, and no extension has a field for it.

All of them persist to the `.ini` regardless, because a scene cannot lose: loading one overwrites
the atmosphere outright, and that happens after the `.ini` is restored. Persistence therefore only
decides what you get when *no* scene carries an atmosphere.

Scattering is edited as a **strength and a tint** rather than three numbers near 0.01 — which is
also exactly how `OMI_environment_sky` stores it, so the panel and the file agree by construction.
Only the vector is stored. The panel splits it into the pair once and keeps the pair while you edit
-- re-deriving it every frame renormalised the tint to a peak of 1 and folded any greyer tint back
into the strength -- and splits it again whenever the vector changes underneath it.

### Atmosphere presets

`atmospherePresets()` in `src/sky_bruneton.cpp` is a table of whole atmospheres, and applying one
overwrites every field. The preset shown in the panel is *computed* from the current values rather
than remembered, so editing any slider drops it to Custom, and a scene that happens to carry
Earth's atmosphere reads as Earth. Resetting the environment applies the Earth preset rather than
copying fields one at a time — that is what stops the reset path drifting as the atmosphere grows.

Earth is upstream's apart from the aerosol. Upstream's Mie scattering is an optical depth of about
0.005 -- cleaner than the cleanest place on Earth -- and it showed: the sun outran the sky by 2-3x
at every elevation. Measured against a real clear day, direct-to-diffuse illuminance on a
horizontal surface:

| sun elevation | 60° | 45° | 30° | 15° |
|---|---|---|---|---|
| upstream's aerosol | 13.4 | 11.1 | 8.0 | 4.0 |
| here | 6.0 | 4.9 | 3.5 | 1.7 |
| measured, clear day | ~6–7 | ~5 | ~3 | ~1.3 |

The value used here is an optical depth of ~0.08, a clear continental day rather than a mountain
observatory. It barely changes how much light reaches the scene — total illuminance moves under 1%
— but it fixes the balance, and with it how contrasty and how blue the result is.

Mars and the alien world are plausible, not authoritative: Mars uses its real radius, solar
distance and scale height with a dust loading in the landers' range; the alien world exists to show
the parameters reach somewhere Earth cannot.

### A small planet

A planet that stands in the scene (the backdrop's `planet` kind, `src/fv_world.hpp`) is the sky's
planet: `worldRadius` takes the atmosphere's radius, and `worldCentre` is where it is. Neither is
kept in a file; the host sets both.

The atmosphere's values describe air 60 km deep over a planet thousands of kilometres across. Over
a planet 20 km in radius that would be three times the planet, so the air is scaled with it
(`sky_world::apply`): `worldAirScale` times as deep (a quarter of the radius, `sky_world::airScale`)
and as many times as dense, every height in it scaled alike, the observer's too. Straight up the
optical depth is unchanged, so the zenith is the one the values describe. What changes is what a
small planet changes: the horizon is a few hundred metres off and the air toward it thinner, and the
sky goes dark a few kilometres up. The tables' lowest sun (`muSMin`) follows the geometry, because
the top of such air sees the sun far below the level.

**The sky has a place.** Without a planet the sky has none: its planet's centre is straight under
whoever looks, and its light is one for the whole scene, measured where the bake's observer stands.
A planet the camera flies round is neither, so with one every question of the sky is asked from a
point of the scene, as kilometres from the planet's centre in the world's own axes
(`shaders/sky_world.h.slang`; the frame carries `worldCentre` and `worldRadiusKm`, and callers
branch on `skyHasWorld`, the other branch being the code as it was):

- **What a ray sees** (`evalWorldSkyUnder`, `evalWorldSkyBehind`): the sky from where the ray set out, in the air or outside
  it. A camera above the air sees black space, the air as a blue rim round the planet, and on its
  night side the sunset as a ring. The sun's and the moon's disks and the stars are dimmed by the
  air along the ray itself and hidden by the planet where it is, not cut at the origin's horizon.
  The background is this whatever the lighting's background mode: a blurred copy of the origin's
  image has the origin's ground across half of it.
- **The air before what the camera hit** is marched over the part of the segment that lies in the
  air, about the planet's true centre, in steps as much shorter as the air is shallower.
- **The sun on a point** is its disk above the air through the air over that point
  (`worldSunLightColor`): it reddens toward the planet's dusk and ends at its edge, so the far side
  is dark. A ray that reaches the disk is weighed against that light with the same value.
- **The sky's light on a point** is still the lighting field baked at the origin (the bake is what
  makes it cheap to sample). Elsewhere it is turned so its zenith is the point's and its sun's
  bearing the sun's, and scaled by what the sky gives a level surface there against at the origin
  (`worldSkyLight`). An approximation: the sun's height in it stays the origin's, and with night at
  the origin the day side's sky light is the night's image scaled up, the right brightness in the
  wrong pattern. The sun's own light is right everywhere.

**Other bodies.** A planet's sky holds up to four moons or planets of its own (the backdrop's
`bodies`; `shaders/world_bodies.h.slang`, which C++ tests too). They are not meshes: a body is a
sphere where it is, tested where a ray would otherwise see the sky, and for the camera and mirrors
before whatever the ray hit, so a body stands before the planet when the camera is beyond it. It is
lit by the sun from where the sun is, which gives it its phase, and by nothing where the planet or
another body stands before the sun, which is an eclipse of it. It is seen through the air like the
stars, so by day it is pale against the sky.

The sun's light at a point is what the bodies leave of its disk there (`worldSunPast`: two disks'
overlap, a penumbra as wide as the sun), so one that passes before the sun darkens the ground under
it. The air knows nothing of the bodies, so under such a shadow the sky a ray sees, the air before
what the camera hit and the sky's light on the ground are all scaled by the shade of the place they
are asked from (`worldEclipseSky`), down to a twilight at totality. That is right for a shadow
kilometres across; the edge of the shadow is not drawn in the air.

The moon of the Light tab (`evalMoonDisk`) is still its own thing beside these: it has no place, only
a direction.

**Their light.** The bodies light the scene as their faces are drawn (`src/fv_world_light.hpp`,
tested in `tests/test_fv_world_light.cpp`). The renderer sums each body's face as the scene's origin
sees it, again whenever the sun or a body moves (`GltfRenderer::worldBodyLightsNow`). That gives the
light on a surface facing it, against the sun's above the air, and the light's mean direction. A giant
60° across gives about a tenth of the sun when full, a night as bright as an overcast day.

- **On the scene.** Each body is one of the lights the path tracer picks from, after the lamps and the
  sky's sun (`worldBodyAsLight` in `pathtrace_functions.h.slang`). The pick scores it as the sphere it
  is. Its sample is drawn evenly over the cone the body fills and takes the face there as drawn
  (`sampleWorldBodyLight`), through the air over the point and the clouds' mean share. So a
  crescent's light and its shadows come from its lit edge. A rough ray that leaves a surface and meets
  a body is weighed against that sample (`sizedLightHits`). The camera and mirrors see the bodies with
  the sky, as before. A body too dim beside the sun or the brightest body
  (`fv::world_light::kLeast`) is none of the lights.
- **On each other.** Each body's dark side is lit by the others' sunlit faces and by the planet's
  (`SceneFrameInfo::worldBodyFill`, one bounce), a wide neighbour's terminator rounded by its width
  (`worldBodyFillShade`). The sums include it, so what a body gives the ground is what is drawn.
- **On the air and the clouds.** The brightest bodies, those bright enough beside the sun
  (`fv::world_light::kAirLeast`, at most `WORLD_AIR_MAX`), light the air as a sun of their light at
  their mean direction would. That covers the sky every ray sees and the lighting field's bake, the
  sky's light at a place (`worldSkyLightAt`), and the air before a surface (`AerialLights`: their
  light scattered once and their sky's, unshadowed). It also lights the clouds: each one's sky and its
  light off the ground, and the brightest through them as the sun does, its own march where its light
  reaches (`SkyCloudsParameters::airToward`). By day a giant's crescent is under that bar, and none of
  it runs.

Setting `worldBodyLights` (not persisted) turns all of it off for a timing or a look against it. The
app's exposure meter counts the bodies' light (`bodyLight` in the app's `sunPath.ts`).

Left out: the cloud shadow's pattern and its shafts in a body's light (the clouds' mean share is
taken); the air before a surface brighter toward a body, and its shadow there; a second bounce between
bodies.

The clouds lie round the planet, scaled to it as its air is: see [Round a planet](#round-a-planet).

What is not there yet: rain and haze on a planet; the night's glow seen from outside the air; orbits.

### What to set white balance to

The tonemapper's temperature names *the illuminant to neutralise* (its default, 6506 K, is the
identity). Measured CCT of what actually lights the scene, sun plus sky on a horizontal surface:

| sun elevation | 80° | 60° | 45° | 30° | 15° |
|---|---|---|---|---|---|
| sun only | 5341 K | 5246 K | 5096 K | 4818 K | 4078 K |
| sky only | 8837 K | 8712 K | 8501 K | 8112 K | 7315 K |
| **combined** | 5653 K | 5593 K | **5501 K** | 5342 K | 4957 K |

So **~5500 K** at the default 45° sun, and roughly 5000–5650 K across the day, which means one
setting stays close all day while a low sun still reads warm.

**D65 is not the target here.** 6504 K approximates *average* daylight with a large sky
contribution; a clear sky with the sun at 45° measures about 5500–6000 K, which is where this
lands. You approach D65 in open shade or under overcast, where the sky dominates — and the sky
alone is 8500 K here, if anything on the blue side.

The tonemapper's default stays at 6506 K, which is the identity. White balance is a photographic
decision, the same default has to serve HDR files with their own colour temperatures, and a
renderer that silently corrects its own output is harder to trust than one that does not. The
number above is the one to type when neutral is what you want.

## glTF: `OMI_environment_sky`

Load and save live in `src/gltf_environment_sky.*`. The parsed descriptor keeps the sky entry
**verbatim** alongside the typed fields, so keys this build does not model — a newer revision,
another vendor's exporter, a type not implemented here — survive a round trip instead of being
silently stripped. An unrecognized `type` is shown as a plain sky but saved as it was authored, until
the user picks a sky of their own (`SkyDescriptor::unknownType`).

The physical type needs one conversion. The extension states scattering as a **magnitude plus a
colour**, in m⁻¹; the model keeps a per-channel coefficient in km⁻¹. The split is on the largest
channel, which is exactly invertible — the property the round trip depends on — and reproduces the
extension's own default shape. Mie extinction is derived rather than read: the extension has no
absorption field, so a scene that sets Mie scattering keeps Earth's single-scattering albedo
instead of inheriting an extinction no longer related to it.

The extension defines no URI for its `panorama` type, so the image path is read from a vendor
sibling, `NV_environment_sky_panorama` — see
[developer.md § Panorama](developer.md#panorama-where-the-image-uri-lives).

### What is not implemented

Two properties are read and written back but never applied:

| Property | Behaviour |
|---|---|
| `ambientLightColor` | preserved, ignored |
| `ambientSkyContribution` | preserved, ignored |

They describe an ambient term separate from the sky, scaled against it. This renderer has no such
term: the scene is lit entirely by the environment the bake produces, plus the scene's own punctual
and emissive lights. There is nothing for these to scale, and a partial implementation — say,
multiplying the whole environment by `ambientSkyContribution` — would make the sky you see and the
sky that lights the scene disagree in a way the property does not actually ask for.

So they are deliberately not modelled. A file carrying them keeps them verbatim, the same way any
other unmodelled key survives, so authoring them in a tool that *does* implement them is safe.
`EnvironmentSky.UnsupportedAmbientTermsSurviveUntouched` pins that.

`rotation` *is* the renderer's orientation — `Settings::envRotation` stores the same quaternion,
tilt included, and every environment lookup goes through it (`SceneFrameInfo::envRotation`). So it
is applied exactly and written back exactly. There is no second rotation: the HDR image, every sky, and the Time of Day compass all
turn with this one. It is applied only when the file states it; a scene that omits `rotation` leaves
the viewer's current orientation alone rather than resetting it — the control is viewer state, and a
file that says nothing about orientation is not saying "identity".

The sun is world space (it is also a light), so loading an orientation does not move it — the
file's marked light already says where it is. The orientation is also where north is, so *editing*
it places the sun again from Time of Day on the turned compass (`GltfRenderer::onEnvironmentRotated`),
as the old North Offset did.

## Sharing presets

One sky per scene is the invariant. A `.sky.json` is how a sky gets to *another* scene, or to
somebody else.

The file is **exactly one entry of the OMI `skies[]` array** -- no wrapper, no version field, no
format of ours -- so anything that can read the extension can read a preset. That is not a
convenience: it is why there is one serializer. `gltf_environment_sky::toValue` / `fromValue` produce
and consume the entry, `write` / `parse` are the glTF document around them, and `src/sky_preset.*` is
the text layer and nothing else. A field added to the extension appears in presets the same day,
without anyone remembering to add it.

The format adds one key OMI has no place for: `sunRotation`, the sun's angle at capture. A sky and
the angle of its sun are one look, and a preset that restored the atmosphere while leaving the sun
where it was would be half the thing you saved. Absence is meaningful -- a file that omits it leaves
the sun alone rather than swinging it to a default nobody chose.

Keys this build does not model survive the trip, the same way they do through a glTF. A preset
written by a newer version, or by another vendor's exporter, comes back out intact.

Load and save from the Environment panel's **Preset** row, by dropping a `.sky.json` on the viewport,
or with `--loadSkyPreset` / `--saveSkyPreset` -- which also makes them reachable from a benchmark
sequence and from MCP, since all four come from one declaration.

A panorama preset names its image relative to the `.sky.json`, the same rule glTF external assets
follow , so a preset and its `.hdr` travel as a pair.

**Not undoable**, deliberately. Everything a preset changes is viewer state, and no environment
control in this renderer is on the undo stack; the exception is aiming a scene's marked sun light,
which is a scene edit and is recorded like any other transform.

## Cost

- **Per frame: next to nothing.** Every sky reaches the shaders as a lat-long image. That is the
  point of the design, and it is why the physical sky is *faster* than the analytic one it
  replaced. The one exception is what the path tracer's camera rays and mirror bounces see of the
  physical sky: that is evaluated per ray from the LUTs, so the horizon stays sharp at any bake
  resolution. Rough bounces and next-event estimation still read the image; see
  `evalPhysicalSkyUnder` in `shaders/gltf_pathtrace.slang`.
- **Per commit:** the bake (with the clouds' pass ahead of it -- see [Clouds](#clouds)), plus the
  alias table and PDF. The alias table is built on the CPU, but
  over a fixed coarse sampling grid rather than the bake's texels, so it costs about as much as the
  bake itself. See `nvvk::HdrIbl::updateFromGpuImage`.
- **Per atmosphere change:** the LUT precompute, on top of a commit. It is the largest single cost
  in the system and does not run at any other time.
- **Per primary hit, when aerial perspective is on:** a march through the segment between the eye
  and the surface, one step per 250 m between one and sixteen (longer segments lengthen the
  sixteen steps), plus, in the path tracer,
  one shadow ray toward the sun. Measured on a 10 km terrain at 1920x1080: **5.6 ms**, against a
  715 ms frame — under 1% there, and the number to weigh if a froxel volume is ever added, since
  that is what a volume would replace. An interior a few metres deep needs a single step; with a
  fixed sixteen it was the most expensive feature of a path-traced room (about 1.6 ms of 9 ms with
  RTX+SER, 2.8 ms of 12 ms without SER).
  The shadow ray goes by a roulette (`contributionTraceChance`, `shaders/contribution_roulette.h.slang`):
  it is traced always once the air's sun term is at least `ptAerialSunShare` (0.05) of what the sample
  holds, and otherwise with the chance term / (share × rest), weighed by one over it. That is unbiased,
  and the noise it adds stays under the share of the pixel. Over a scene a few metres deep the term is a
  sliver, so most paths skip the ray; distant haze is traced every time. On 10TEST at 1920x1080 (sky
  and sun, a figure) the still's 4-sample frame went 188.6 → 185.3 ms (−1.8%, ABBA × 3, one outlier
  of 193.5 left in). The moving frame moved by less than its noise (1.50–1.57 against 1.49–1.65 ms),
  and the image mean was the same. `--ptAerialSunShare 0` traces it on every path, as before.

Edits are previewed and committed on a settle rather than per frame — see
[developer.md § Environment Lighting](developer.md#environment-lighting). For the physical sky the
preview also rebuilds the tables, at the reduced quality described in
[Two quality tiers](#two-quality-tiers); ground albedo and sun angular radius are read directly by
the bake besides, so those two move even before the tables catch up.

Measured on an RTX PRO 4500 Blackwell at 1024×512 bake resolution, sun 5° above the horizon — the hardest
case, since that is where multiple scattering contributes most. Error is against the reference
tier, over the baked lighting field:

| Tier | Precompute | Mean error | Total energy |
|---|---|---|---|
| Reference (settle) | ~34 ms | — | — |
| Preview (drag) | ~6 ms | 8.9% | −8.6% |

Spending more on the preview buys little: doubling the density samples costs ~2.5 ms, doubling
the orders ~8.5 ms, and either still lands at −6%. The remaining gap is inherent to coarse tables, not to the choice between the two dials, which
is why the preview tier is the cheap one. Re-measure and compare the baked
`.hdr` — see [Verifying a change](#verifying-a-change).

## `NV_environment_sky_atmosphere`

OMI's `physical` type says what the air scatters, but nothing about the world it surrounds: there
is no field for the star's spectrum, the planet's size, how fast either gas thins with altitude,
how much the aerosol absorbs, or whether there is an ozone layer. Every one of those changes the
sky visibly, so without them a saved scene reopens as Earth whatever it was.

This block carries exactly those, as a sibling inside the sky entry's `extensions` — the same shape
`NV_environment_sky_panorama` already uses, and for the same reason: a reader that knows only OMI
still gets a coherent sky. It sees the scattering it understands and falls back to its own defaults
for the rest, rather than meeting keys the OMI schema does not allow.

Notes worth knowing:

- **Metres and m⁻¹**, matching OMI's own units so the two blocks agree inside one file. The model
  works in kilometres; the conversion happens at the file boundary. Converting back divides by
  1000 rather than scaling by 0.001 — the reciprocal is not representable, and scaling by it costs
  a few ulps per load, so a scene saved and reopened repeatedly would creep.
- **Written whole, or not at all.** The block is always emitted beside a physical sky, never
  partially. A partial block would make "the file said nothing" and "the file said Earth"
  indistinguishable on load, and that distinction is the point: a scene carrying only the OMI block
  has not said what its planet is, so loading it leaves the current atmosphere alone instead of
  forcing Earth onto it.
- **The two are disjoint**, so there is no precedence to resolve — the overlay is read after the
  OMI block purely for ordering, not to win.
- The sun's angular radius lives here rather than being treated as a viewer setting, because a
  preset has to survive a round trip: Mars' sun is smaller than Earth's, and a file that dropped
  that would reopen as Custom.

Round-tripping is exact, not merely close: a saved scene reloaded and re-saved reproduces every
value bit-for-bit, and stays there across repeated cycles.

### The sun is missing from anything that measures the image

The bake deliberately excludes the sun disk, which means **any quantity derived from the baked
image alone describes the sky and not the scene's dominant light**. For a daylit atmosphere the sky
is the smaller half by a wide margin -- at a 15 degree sun, the sky integrates to ~6 while the sun
delivers ~22 in the same units.

The firefly clamp is the case where that bit: it defaults to the environment's luminance integral,
which is exactly such a quantity. An `.hdr` file has its sun baked in and needs no correction; an
analytic sky with a sun of its own does. `GltfRenderer::defaultFireflyClamp` adds the sun back, in
the integral's own units -- a disk of radiance L covering solid angle W contributes max(L) x W to
that sum, which is its illuminance.

Two things about *which* sun, both learned the hard way:

- **The sun above the atmosphere, not the one currently shining.** The attenuated sun is the
  honest answer to "how much light is there now" and the wrong answer here: it goes to zero at
  dusk and takes the clamp with it. Measured, the attenuated version gave 0.34 at 2 degrees below
  the horizon, 0.03 at 5, and exactly 0 at 10 -- which the shader reads as *disabled*, so it
  flipped from crushing every sample to not clamping at all. The unattenuated value is a property
  of the star rather than the hour, so it holds steady through a time-of-day scrub while still
  following the atmosphere: Mars' sun is dimmer, and editing the solar irradiance moves it.
- **Calibrated once per environment, not per bake.** A commit happens every time the sun moves or
  a slider settles, and the clamp is a starting point rather than a derived quantity -- it has to
  accommodate emissive materials and punctual lights that the environment integral knows nothing
  about. Recomputing it on a gesture as ordinary as dragging the sun would throw away whatever the
  user had set. `GltfRenderer::calibrateFireflyClamp` is the single place that sets it, and it leaves
  a `--ptFireflyClamp` from the command line alone (a scripted run that asks for a clamp, or for none).

Resulting range for Earth: ~27.6 with the sun down, ~39.4 at zenith.

Note what this does *not* fix. The clamp scales with the sun's *illuminance*, while a specular path
carries its *radiance*, and a half-degree disk at physical brightness has an enormous radiance
(~3e5 here) for a modest illuminance. Scenes with sharp speculars may still want it raised by hand
-- which is now something that sticks.

## One camera ray

Whatever reconstructs a camera ray from a pixel calls `getRay` in `shaders/camera_ray.h.slang`. A
background pass the renderer once had kept its own copy, which normalised a world-space point on
the far plane instead of a direction from the eye: identical wherever the camera sat at the origin,
and wrong in proportion to how far away it was. A half-degree sun disk landed about 70 pixels off at
500 units out, while the smooth sky gradient hid the same error completely. A sharp feature is the
test worth running: put the sun in frame and check where the disk lands.

## What a reflection sees

A camera ray and a mirror's (a delta lobe) see the physical sky per ray (`evalPhysicalSkyUnder`, the clouds over it and `evalPhysicalSkyBehind`);
any other bounce reads the lighting field, the baked image at 1024 x 512, 0.35 degrees a texel, its
clouds two mips down. For a lobe narrower than about three of those texels that is a visible blur:
still water showed the field's soft clouds under the sky's sharp ones. So a ray whose sampled pdf is
above `SKY_NARROW_LOBE_PDF` (1000 per steradian, GGX alpha 0.009 at its peak) sees the sky per ray too
(`evalPhysicalSky`, without the disk, which keeps its own MIS against the sun's light sample), and its
MIS weight against the environment's light sample stays: that sample reads the field, which agrees with
the per-ray sky but in sharpness. Wider lobes blur more than the field does, and keep it. Rippled water
is one: at Ripples 0.71 and Waves 0.32 its far surface is alpha 0.057, and seen a degree above it
reflects the sky from 2 to 10 degrees up (a tenth to nine tenths of its light), which at a sunset with
a dark band of cloud on the horizon and bright gaps above makes the far water brighter than the sky
just above the horizon, as wind-roughened water is, each gap a column under it.

Those slopes are Gaussian, as a wind's ripples are (Cox and Munk 1954), and the water's lobe is
Beckmann's since 2026-11-06 (`PbrMaterial::gaussianSlopes`, sampled by GGX's VNDF of the same alpha;
`bsdfGaussianSlopeShare` in nvshaders). GGX's long tail of steep microfacets had that far water reflect
sky up to 18 degrees up, spread it sideways four times as far (90% within 2 degrees, not 0.5), and
reflect a third less at grazing (47% where Beckmann's 66%): the columns were a dull, wide glow. A render
of the same view with every ripple and swell traced in the normal instead of averaged (footprint 0, 1024
samples) is the reference: its far columns' contrast across the view is 20.8, Gaussian 20.9, GGX 17.5.

## Verifying a change

`utils/sky_luminance_factors.py` recomputes the sky and sun spectral constants in
`shaders/sky_bruneton_io.h.slang` from upstream's own CIE and solar-spectrum tables (fetched from
GitHub, or `--upstream` for a local clone) and reports how far the shipped values are from them.
Run it if those constants are ever revisited.

**Reach outside the renderer at least once.** Every gate through phase 4b tested
self-consistency -- bit-exact round trips, bit-identical re-bakes -- and all of them passed
while three separate calibration defects were live, because none of them compared the sky to a
number from the physical world. Comparing the bake's direct-to-diffuse illuminance and colour
temperature against a measured clear day is what found and verified the aerosol and spectral
fixes.

**Pin every viewer-side input before comparing two runs.** Sun angle, observer altitude and bake
resolution all come from the `.ini` unless overridden, so two runs of "the same" command need not
be the same. The sun is the one to watch: `--todHour` and friends compute it, `--sunElevation` sets
it directly, and a scene carrying a marked sun light overrides both.

Two things to know when reading the output:

- The **horizon is a real discontinuity**, not a seam. At a low observer altitude the horizon is
  only a few kilometres away and the air barely attenuates the ground, so the line is genuinely
  sharp. It softens as the observer rises — which is the test that distinguishes it from a LUT
  artifact, since a LUT artifact would not care where the observer stands.
- A **seam** is coherent: it runs the length of a row or column. Compare the wrap column against
  any other adjacent pair; if they are the same magnitude, there is no seam.

## Clouds

Layers of cloud over the physical sky, from clear to overcast: `SkyClouds` (`src/sky_clouds.*`),
with what the clouds *are* in `shaders/sky_clouds.h.slang`. Physical sky only: a gradient is a
painting and an HDR file already has the clouds it was photographed with.

The cloud model is a port of takram's [three-geospatial
clouds](https://github.com/takram-design-engineering/three-geospatial/tree/main/packages/clouds)
(MIT; the notices travel with the code in `shaders/sky_clouds_noise.h.slang`), which is built on
the same Bruneton atmosphere as this renderer's. Ported is the model: the noise, the weather and
coverage, the density, the lighting and the march. Not ported is the way takram runs it every frame
-- a sixteenth of the pixels, reprojected over time, with a shadow map rendered from the sun --
because here the clouds are baked, which neither needs.

### Their shadow on the land

A cumulus is some hundreds of metres across, and so is its shadow. A figure's own scene, metres
across, is in one shadow or in none; a meadow out to its hills is in several, with the sun on the
land between them. One number for the sun, which is what this had until 2026-11-11, puts the
whole land in the shade whenever the scene's origin is, and it is much of why the clouds read as a
picture behind the scene and not as something over it.

- **The shadow image** (`shadowMain` in `sky_clouds_bake.slang`, `CLOUD_SHADOW_SIZE` square): the
  sun's transmittance through the layers from each point of the ground in a square
  `CLOUD_SHADOW_EXTENT` wide round the scene's origin, a march of the clouds alone. Baked with the
  clouds, a drag's preview too, so the light on the scene follows the clouds as they are dragged.
- **Where it is read** (`cloudShadowUv` in `sky_clouds.h.slang`, `cloudSunShare` in
  `gltf_pathtrace.slang`): at the ground point the sun's ray through a place comes up from, so a
  treetop is in the shadow of the same cloud as the ground along that ray. Past the image's edge
  the land's mean share stands in (`SkySunDisk::sunlitGround`).
- **Who reads it.** The disk's published radiance is the clear sun's. A light sample of the sun
  takes the share where it lands (`getPunctualLightAt`), and its pick is weighed by it; a BSDF ray
  that reaches the disk takes it where the ray set out, so the two stay each other's MIS partners.
  The air's sun term (aerial perspective) takes it at the point its shadow ray leaves from, which
  lights the air under a gap and leaves the rest in shade. The disk the camera or a mirror sees is
  dimmed pixel by pixel by the clouds drawn in front of it, so a cloud's edge crosses the disk.

The shadow does not soften by any rule of its own. Behind a thin cloud the light that is left comes
from the bright patch of cloud round the sun, which is in the lighting field like the rest of the sky,
so it lights the scene from a wider source than the disk.

`SkySunDisk::cloudShadow` is still published: the sun's share at the scene's origin, as the cloud
image has it toward the sun, which is what the meter reads (below).

Measured on an RTX 4080: the shadow image adds about 1 ms to a commit of 80 to 100 ms (cumulus 0.4 with cirrus 0.2, the sun 40 degrees up; 22 commits with it and 22 without, their difference within the commits' own spread), and nothing a frame but one read of it per light sample of the sun.

### What the camera's meter reads

The Figure Viewer's exposure follows the physical sky's light by tables it measured under a clear
sky (its `sunPath.ts`); for the clouds it takes what each commit measures. The bake sums, beside
the alias table's importance, the sky above the horizon twice -- clear and with the clouds -- as the
light it puts on a figure standing on a floor: every direction alike, as a ball's mean, and the
floor's bounce of it by the cosine (`meterWeight`, the floor at 20%). With the sun's share past the
clouds it lands in a small host-visible buffer (`meterAddress`) that `EnvBaker::commit` reads once
its submit has waited (`EnvBaker::cloudLight`). The host weighs the two by the clear day's split
the app sends -- of the light on the figure, the sky's share and the sun's at this sun
(`tonemap.skyShare`) -- and gives back what the clouds took (`fv::lighting::cloudExposure`): an
overcast stratus deck at 50° leaves the sky 0.69 of its light and the sun none, about 2.3 stops.
A preview bake leaves the reading as it was, so the exposure catches up when the sky settles.

### The cloud image

The layers are marched once per bake into the **cloud image** (`kCloudImageSize`, RGBA16F, with a
mip chain) for the fixed observer: for every direction above its horizon, what the clouds and the
air in front of them add, and in alpha what is left of the sky behind. `composeClouds` is
`sky * a + rgb`; a texel of `(0, 0, 0, 1)` gives the sky back exactly, so a sky without clouds bakes
and draws bit for bit as it did before clouds existed. The image is cleared to that once when the
cover goes to zero, and the pass does not run.

It is read twice, through `SkyClouds`' runtime set: by the environment bake, which composes it into
the **lighting field** two mips down, at its own resolution, so an overcast sky lights the scene grey
and the alias table follows; and by the path tracer's `skyUnderClouds`, for what the
camera and mirrors see. Its columns run round the horizon as the lat-long's do, its rows from the
horizon to the zenith on a square root, so they crowd where the clouds do. What the camera sees of
the clouds outside the view image (below) is this image, at its sharpness, or the copy of it that follows the camera.

Each texel averages several marches (`SkyCloudsParameters::samples`, 8). The march is jittered --
where it starts within its step, how far the short marches toward the sun go, whether the detail
noise is read -- and takram averages that jitter over frames. A bake is one frame, so with one march
a texel the jitter's crosshatch stays frozen in the clouds' edges, plainly visible when the camera
zooms in. The samples walk the jitter along the golden ratio and spread over the texel's footprint
(Roberts' R2), so a texel is the clouds averaged over it; the texel composes linearly, so the average
is what it draws.

Eight still leave noise where a march's light swings most with its jitter: the shadowed bodies of
clouds, lit through many octaves of what got in, and most under a low sun. Since the jitter is the
texel's interleaved gradient noise, that noise wears its weave, which a camera zoomed in on a sunset
sees as hatching. The settled march therefore goes into a raw image and through a filter into the
cloud image (`filterMain`): each texel averaged with its eight neighbours, a tent's weights, a
neighbour counting less the further its transparency is from the texel's own. Any 3x3 block of the
noise holds the jitter's whole range, so the neighbours' marches are the ones a texel lacked, as
takram's frames are over time. Measured on a sunset at 12 degrees of view: the fine noise in cloud
bodies fell from 0.75-1.0% of their light to 0.40-0.62% (32 marches a texel unfiltered reached
0.62-0.79%, at four times the cost), the clear sky's floor being 0.30%; the filter costs about a
millisecond. The clouds' edges against the sky stay a texel sharp; inside, their light blurs by a
little under a texel. (Takram also dithers by the jitter how many short steps go toward the sun
and whether the detail noise is read. Blending those by their shares instead was tried and changed
nothing measurable: the filter averages that part out too.)

The pass is recorded at the head of `EnvBaker::recordBake`, ahead of the bake that reads it. A
drag's preview bakes a quarter-size **preview image** instead (`kCloudPreviewSize`) at takram's low
quality preset with one march a texel (`cloudWithQuality`), and `SkySunDisk::cloudPreview` tells
the readers which image holds the clouds of the moment; the settle that follows bakes the full one.

### From where the camera is

The cloud image is the clouds as the scene's origin sees them. Drawn like that for every camera they
are a picture at no distance, which is what a skybox is: a camera that crosses a field or climbs a
hill sees the same picture. But the clouds are a place, a base 750 m up over a particular stretch of
land, so a camera 120 m on should see the cloud that was overhead 9 degrees down the sky, and one
that climbs should see the bases come nearer. For what the camera and mirrors see they are drawn
from where the camera is (a scene unit a metre, the scene's origin the bake's observer). The
lighting field keeps the cloud image: the light of a sky kilometres up is the same across a scene.

- **The shift.** An image baked from one place (its anchor) holds each cloud in the direction that
  place saw it. A camera `eye` from the anchor that looks along `dir` at a cloud `depth` km off
  finds it in the image at `normalize(eye + dir * depth)` (`cloudDirFromAnchor`,
  `sky_clouds.h.slang`). The depth comes from each sky image's **depth image** (`depthMain`,
  `CLOUD_DEPTH_WIDTH` x `CLOUD_DEPTH_HEIGHT`): the march's own distance to its clouds, texel by
  texel, averaged over a window some degrees wide by how much of the sky each texel hides. It has
  to hold round a cloud as well as in it: the reader looks the depth up where the camera looks,
  which is where the cloud *will be*, and with no depth there a cloud could not move into sky that
  was clear. Where there is little cloud near, it goes over to the distance of a shell at the lowest
  bases' height, and where a quarter of the window is cloud the shell counts for nothing
  (`kDepthShellFull`): among the clouds the shell is a hundred times further off than the cloud
  beside the camera. `cloudsAlong` (`gltf_pathtrace.slang`) reads the depth twice, where the camera
  looks and where that put the cloud, then the image. The shift takes a cloud as no nearer than a
  few times the camera's distance from the anchor (`cloudShiftDepth`): a nearer one turns through
  tens of degrees for the camera's few metres, and an image with one smoothed depth a texel came
  apart in smears.
- **The follow.** The shift is right for a camera near the anchor. Once the camera has gone
  `kCloudFollowDistance` from where the image it is taking was baked, the sky image is baked again
  from where the camera is (`SkyCloudFollow` and `cloudFollowStep` in `src/sky_cloud_view.hpp`,
  `SkyClouds::follow`), a band of rows a frame over `kCloudFollowFrames` frames, into one of two
  **follow images**, the one the frames are not taking; when it is whole the frames take it
  (`SceneFrameInfo::cloudFront`, with `cloudEye`, the camera from its anchor). The cloud image
  itself is never baked over, and within `kCloudFollowDistance` of the origin the frames take it
  again. A camera put down `kCloudFollowJump` away (a saved view, a jump to a selection) gets its
  image whole in that frame. The march is the cloud image's at 2 marches a texel, its observer
  moved (`SkyCloudsPushConstant::land`, `landXz`): the weather and the noise are read that far on.
  A camera above the clouds' bases has them tens of metres off, and its follow is sooner and over
  fewer frames (`kCloudFollowDistanceAmong`, `kCloudFollowFramesAmong`, `SkyClouds::amongClouds`).
  A bake is from where the camera will be, by its pace (a frame's motion, smoothed): from where it
  began, an image was a bake's flight behind the camera when it was whole and two bakes' when the
  frames gave it up, and a near cloud smeared in a fast flight. It is baked from ahead of where the
  camera will be once it is whole, so the camera passes the image's anchor while the frames take it
  (`SkyCloudFollow::pace`, `kCloudFollowPast`, the reasoning and the numbers at `kCloudFollowPaceShare`).
  A camera put down elsewhere has no pace.
- **Among the clouds and over them.** Under the bases every cloud is above the horizon, and an
  image's rows run from there to the zenith. A follow image baked from above the bases is a
  **whole** one (`cloudImageWhole`, `SkyCloudsPushConstant::whole`, `cloudImageUv`'s `whole`): its
  rows run from straight down to the zenith, crowding at the horizon from both sides, and its march
  takes the rays that go down as well, to the bases, where `cloudLayerSegment` ends them. The frame
  is told by `SceneFrameInfo::cloudImageBase`, and then draws the clouds under the horizon too,
  over the planet's ground, and over whatever the camera's ray hit (`cloudsInFrontOf`, in the
  aerial-perspective step of the finished path): a point under the bases has every cloud of its
  ray in front of it, one up among them by the texel's depth (`cloudShareInFront`). So from inside a
  cloud the land is in the same fog as the sky, and from above the layer the clouds lie over the
  land that carries their shadows. A texel above the image's horizon holds the shade the clouds
  take from the clear sky behind it (below); over a point that is given back. A whole image's
  filter averages its neighbours nearly whatever their transparency
  (`kFilterAlphaSharpnessWhole`): thin cloud seen against dark land showed the marches' noise as a
  grid of dots. The cloud image itself, the origin's, is never whole: the environment bake reads it.
- **The view image** (below) is baked from where the camera stands, and shifted the same way
  while the camera is within `kCloudFollowDistance` of that.
- **The wind** (`cloudDrift`, `cloudDriftFrom`; `cloudDriftVelocity` and `cloudDriftStep` in
  `src/sky_cloud_view.hpp`, `GltfRenderer::updateCloudView`). The whole field drifts over the land,
  every tier alike, by each frame's length. A cloud that drifts is a camera that flies the other
  way under it, so every anchor is a place under the clouds as they have drifted (`cloudEyeOf`'s
  drift, `SkyClouds::setDrift`; a full bake's observer, the origin, too), and the follow carries
  the clouds past a camera at rest as it carries a camera past them. The shadow image lies on the
  land: a reader takes it as far on as the clouds have gone since it was baked
  (`SceneFrameInfo::cloudShadowShift`, `cloudShadowUv`'s shift), which is exact under a sun that
  has not moved, and it is baked again every `kCloudShadowDrift` (`SkyClouds::recordShadow`).
  While they drift every frame is a moving one: the still waits for them to stop. The view image
  is not baked meanwhile (a hitch of tens of milliseconds every second or two in a moving view),
  so the sky image draws the clouds at its own sharpness, and the lighting keeps the sky bake's
  image. When the wind drops they stay where it took them, and the environment is baked again
  there (`m_envCommitOwed`).

So round a figure at the origin nothing is baked: the cloud image, shifted. In flight a band is
baked every frame, and under a wind a band every frame for `kCloudFollowFrames` of each
`kCloudFollowDistance` the clouds go.

Measured (RTX 4080, 1920 x 1080, cumulus 0.4 with cirrus 0.2, the sun 40 degrees up): a flight at 15 m/s bakes a band nearly every frame, 1.2 ms a frame on average, beside 1.1 ms of path tracing for the empty scene under it; the gaps between delivered frames are 17.4 ms at the median, 19.7 at the 99th percentile and 24 at worst, as under a clear sky (17.3, 19.7, 20).
Among the clouds and over them (2026-11-11, the same card and size, cumulus 0.27 under a sun 8 degrees up, over a meadow backdrop): the follow is 2.1 ms a frame at 15 m/s inside the layer and 2.7 ms above it, against 1.0 ms under the bases, in frames of 10.0, 9.7 and 14.3 ms.
Nine metres from where an image was baked, through a 10 mm lens, the shifted image differs from one
baked on the spot by 0.63 of 255 on average (99th percentile 7), where the image unshifted differs
by 1.43 (18).

Marching the view image every moving frame was built first and measured: 10.4 ms a frame at half
the frame's pixels each way and one march a texel, looking up into cumulus, where path tracing an
empty scene is 0.7 ms.

What this leaves as it was: the atmosphere (the sky's own gradient and its horizon are the fixed
observer's, a few hundred metres of climb being little to them); a drag's preview, which is the
origin's; two tiers in one direction, which get one depth between them, the denser cloud's mostly,
so cirrus seen past a cumulus's edge is carried along with it until the next bake; and a camera
above the clouds, since the march drops a ray that meets the ground.

### The view image

The cloud image's columns are 0.088 degrees. Through an 85 mm lens on a view 1395 pixels high, a
pixel is 0.0115 degrees, so a texel is 7.5 pixels, and the march's spread over the texel, the
filter and the bilinear read smear each edge over about 20 pixels: the clouds look upscaled. So the
part of the sky the camera looks at is baked a second time at the screen's resolution, into the
**view image** (`SkyClouds::recordView`, `CLOUD_VIEW_CAPACITY` square, RGBA16F, one level):

- **What it maps.** A perspective map about the camera's forward in the environment's frame
  (`cloudViewDir`, `cloudViewUv` in `sky_clouds.h.slang`), 10% wider each way than the camera's
  view (`kCloudViewMargin`), a texel a pixel up to the capacity: 2048 x 1323 for a 2160 x 1395 view,
  0.86 texels a pixel. `cloudViewFor` (`src/sky_cloud_view.hpp`) builds it from the frame's view
  and projection as `getRay` aims its rays, so every pixel of the frame lands inside it, which a
  test holds. An orthographic camera, or one wider than about 110 degrees, keeps the cloud image.
- **What it holds.** The same march, filter and clouds as the cloud image's last full bake, for the
  view's directions, as seen from where the camera stands (`SkyCloudView::eye`): the noise's level follows a texel's angle (`noiseLod`), so the eddies the
  cloud image averages away are marched here. 4 marches a texel rather than 8, since a texel is a
  pixel. The raw march runs row after row through the cloud image's raw image (`rawTexel`), which
  holds as many texels.
- **When.** `GltfRenderer::updateCloudView`, once the camera has been at rest a tenth of a second
  (a single frame alike is not rest: input that comes slower than the frames leaves such frames all
  through a motion, and each would be a hitch of this bake's length), and again whenever a bake of
  the sky moves `SkyClouds`' generation on; the still restarts. A drag's preview
  turns it off. While the camera moves the view image keeps serving the directions it covers,
  shifted by the clouds' distance from where it was baked, until the camera is
  `kCloudFollowDistance` from there; `cloudsAlong` blends to the sky image over the
  outer 6% of its half-extent (`cloudViewShare`), outside the frame until the camera has turned;
  the two hold the same clouds, so a blend of them is too. `SceneFrameInfo::cloudView*` say where
  it looks, from where (`cloudViewEye`), and whether it holds the clouds of the moment.
- **What it changes.** The clouds' edges sharpen by what resolution gave, which on a fair-weather
  cumulus is modest: a cloud's edge is as soft as its density's rise from clear air, which is the
  noise's, 50-100 m. Steepening that rise (`max(d, min(k d, t))` on the eroded density) crisps the
  edges but fills in the thin parts and moves the cover; it was tried and left out. Mirrors see the
  view image where they look into it. The lighting field keeps the cloud image.

Measured against the cloud image at the same view (85 mm, cumulus 0.2, the sun 20 degrees up): the
two agree within 0.12/255 on average over 16-pixel blocks, the gap at the edges they draw
differently.

### What is cloud

The sky is **three tiers over one another**, as cloud cover is reported -- low, mid and high --
each with its own cover on the panel, so they lie over one another as real ones do: cumulus under a
mackerel sky under cirrus (`cloudSkyParameters`, from `cloudCoverage`, `cloudMidCoverage` and
`cloudHighCoverage`). They share four layers, one to a channel of a weather map that tiles every
~100 km, each kind a set of takram's layer parameters:

| Tier | Kind | Layers | What makes it look so |
| --- | --- | --- | --- |
| Low | Cumulus | 0 and 1: takram's default less its high layer, low cumulus from 750 m and deeper cumulus in larger fields from 1 km | the billows cut the weather's fields fully, the detail erodes the edges |
| Low | Stratocumulus | 0 and 1: one deck from 900 m, 600 m deep, read through both low channels so their fields make one broad deck | the billows still cut it into lumps and rolls (shape amount 0.8), half the detail, softer field edges, half cumulus's density |
| Low | Stratus | 0 and 1: one deck from 500 m, 400 m deep | after takram's fog layer: the billows barely mark it (0.25), no detail, the softest field edges, density nearly even with height, little turbulence |
| Mid | Altocumulus | 3: one deck from 3 km, 400 m deep, the weather map's fourth channel, patches from cells of their own | the noise read at twice takram's frequency (`shapeScales`), so cloudlets a few hundred metres across; a shape amount of 2, so the billows cut it everywhere into dense cloudlets with sky between rather than only at a field's edge |
| High | Cirrus | 2: a sheet from 7.5 km, 500 m deep, takram's high layer in its streaky channel | the billows drawn out sixfold along one way (`shapeStretches`) and cut hard (1.6) into long thin strands; no Beer-Powder, which greys a veil that is all thin edge |

The low tier's kind is the panel's **Type** (`cloudType`), and its **Thickness** the kind's depth,
put on at the kind's own when it is picked (a cumulus's 1.45 km would be a stratus ten times too
deep); under cumulus it scales the two cumulus layers' depth together. The other tiers keep their
depth.

Takram has one coverage, one noise scale and one turbulence for every layer; here each is per layer
(`coverages`, `shapeScales`, `shapeStretches`, `turbulenceDisplacements`, and the powder,
`powderScales`), so each tier keeps its own. The march goes from the lowest base to the highest top
and steps over the gaps between the tiers' spans (`cloudFinishLayers` merges what overlaps: a cumulus
deep enough to reach the altocumulus makes one span of the two). The bake reads each tier's noise
only where its layers have cloud (`noiseAt`), so a point reads the volumes once almost everywhere.
The ground's light reaches the bases of the lowest tier.

**The land varies** on scales past the weather map's (`CloudVariety`). Takram's map repeats every
100 km and the same billows at the same scale cut every cloud in it, so past the nearest few the sky
is one texture, its repeats lining up in rows toward the horizon. The turbulence map (its curl in
rgb, a slow variety noise in a) is read at three far coarser tilings: every 2,500 km it bends where
the weather map is read, by up to 8 km in swirls some 200 km across; every 360 km it bends the
billows, by 1 km in swirls some 30 km across; every 60 km it makes cloud thicker or thinner (density
times 1 +- 0.3) and more or less eroded (the detail times 1 +- 0.6) in patches 15 and 5 km across.
A bend moves things by a quarter of its swirls' size at most -- more folds the noise over on itself,
which reads as smears -- and moves where the weather is read, not how much of it there is. The
patches are smaller than the sky the observer sees, so that sky keeps about the cover the panel
says (a cover moved in fields larger than it put a 60% sky at 80% where one stood, so it is not
varied), and the cover tables are fitted with the variety in.

In every kind, coverage lowers each layer's threshold most at the height its clouds are widest,
Perlin-Worley billows are cut from what the weather allows and rounded off toward the tops, finer
Worley erodes the edges (fluffy above, wispy below), a curl-noise field shreds the bottoms, and a
density profile per layer finishes it. The four noise textures tile and are generated once, at
start-up (`sky_clouds_noise.slang`); the arrangement (`cloudSeed`) is only which stretch of them is
overhead, for every tier at once.

**Coverage means the share of the land a tier shades** with the sun overhead, which is near enough
the share of the sky overhead it hides, the way cloud cover is reported. Cirrus hardly blocks the
sun -- a veil it shines through -- so its cover is the share of the sky it veils at all (an optical
depth of 0.05 or more), of which it shades `CLOUD_CIRRUS_SHADE` (70%). Takram's coverage is none of
these -- under cumulus its default of 0.3 shades about a quarter, and by 0.6 the deck has closed; a
stratus sheet has closed by 0.28 -- so each tier's cover goes through its kind's own table,
measured by marching columns through that kind's layers alone and inverted
(`CLOUD_COVERAGE_FOR_COVER`). `SkyClouds.DISABLED_CoverageCurve` in `tests/test_sky_clouds.cpp`
prints every kind's row, ready to paste, when the model changes, and
`SkyClouds.TheCoverShadesAsMuchOfTheLandAsItSays` holds each to within a few percent. Together the
tiers shade the land as if they lay over one another independently (`cloudSunlitAirOfTiers`), which
is airMain's first guess at the share of the land and the air the sun reaches (below).

### How it is lit

Each point of cloud is lit by the sunlight that reaches it through the atmosphere -- the
transmittance table's, so clouds take a sunset's colour and stay lit after the sun has left the
ground -- and by the sky's irradiance at its height. Takram's terms, all in the bake:

- **Multiple scattering** by Wrenninge's octaves: each a fainter, flatter scattering through less of
  the optical depth to the sun, so thick cloud keeps a glow deep inside, and the forward lobe gives
  the silver lining.
- **The optical depth to the sun** from a short march at the point, for the shadow's edge, and a
  long one for the other clouds and the far side of this one, in steps doubling to 2 km and on at
  that until the ray leaves the layers (`farSunOpticalDepth`, 16 steps: 27 km). Takram reads the long
  part from a shadow map rendered each frame. A high sun leaves the layers within a few steps; a low
  one runs through them for tens of kilometres, and a march that stopped a few kilometres out (as
  this one did) let a sunset's light into every cloud, the clouds between them and the sun casting
  none -- their bodies orange-brown where the sky's cooler light, all that reaches them, should be.
- **Sky light** through the cloud above the point (`skyVisibility`): the optical depth up to the
  layers' top, in steps doubling from 100 m, taken as diffuse light gets through a slab (two-stream,
  `1 / (1 + 3/4 (1 - g) tau)`, g 0.85). Takram's is a gradient, a layer's base lit half as well as
  its top whatever lies above it, which lit a deck's underside alike from end to end; here a thick
  part goes dark and a thin one lets the light through, as overcast decks do (10-30% of the light
  through), and a thin veil takes the whole sky's.
- **Ground bounce** onto the cloud bases: the land lit by the shares of the sun and the sky the
  clouds leave (below), through the cloud below.
- **Beer-Powder**: thin edges darker, where light has not yet built up by scattering.

The air between the observer and the clouds is the same march aerial perspective uses, to where the
clouds are on average, lit by the shares of the sun's and the sky's light the clouds leave (below).

### The air under them

The clear sky (`evalBrunetonSkyRadiance`) holds the light the air scatters along a ray as though the
clouds were not there: every part of it sunlit, and lit by the whole clear sky. Toward a low sun that
light is the brightest part of the sky. Until 2026-11-06 the clouds shaded only the air in front of
themselves, and that by the share of the land they leave open overhead, 1 - cover. So a stratus deck
at 59% with the sun 2 degrees up glowed orange along the horizon, and below it, where nothing
shaded the haze over the distant ground, a closed deck's sky was as bright as a clear one's, which
water then reflected. The sun's own share past the clouds was 0 there.

- **The shares, measured** (`airMain` in `sky_clouds_bake.slang`, one workgroup ahead of each bake,
  into a float2 the march and the environment bake read). The sun's: the mean transmittance toward it
  through the layers from 256 points spread over 60 km around the observer, at its height. Overhead
  that is about the cover's complement (cumulus 0.5: 0.48, stratocumulus 0.3: 0.72; thin stratus
  lets some sun through what counts as cover, 0.59: 0.60); a low sun's light crosses a layer at a
  slant, kilometres of it, where the clouds overlap (stratus 0.59: 0.52 at 45 degrees, 0.27 at 20,
  0.06 at 8, 0.000 at 2.1). The sky's: the sky with the clouds against the sky without, over 256
  cosine-weighted directions from the observer (often 1: lit cloud is as bright as the sky it hides).
  They light the haze in front of clouds, the ground bounce, and the distant ground
  (`SkySunDisk::sunlitGround`); the sky's is `SkySunDisk::cloudSkyShare`. `EnvBaker::commit` logs both.
- **The air seen past them** (`sky_clouds_air.h.slang`). Through the gaps, up to where a ray leaves
  the top of the highest layer, and below the horizon all the air in front of the ground, lies in
  the clouds' shade. Each ray's air is marched (the sun's single scattering and the sky's light, as
  aerial perspective's sources), and the share of it in the shell that the shares leave unlit, times
  the clear sky's own air light (`evalBrunetonSkyInScatter`, the ground left out), comes off: a share
  per channel, never more than the air's light. A share and not an amount, because the sky's tables
  and a march integrate the same air differently, toward a low sun below the horizon by half. The
  cloud bake takes it off each texel by its transparency, in a pass of its own (`airShadeMain`; in the
  march's it slowed the march by half again), so the image composes to the shaded sky, and texels can
  be below zero (`composeClouds` stops at nothing). Below the horizon, where the image does not reach,
  the path tracer's background and the environment bake take it off per ray.

Measured on that sky (stratus 0.59 at 0.4 km, the sun 2.1 degrees up, looking at it; screen values,
tonemapped): the rows just above the horizon 19 / 42 became 7 / 2.4, and the haze below it 49 / 25
became 3.3 / 1.7; under a closed deck below the horizon 49 became 3.4, against the deck's 2.7-9 above
it. A clear sky is untouched (no clouds, no pass). The settled bake costs what it did (95-100 ms
there, against 101).

Left out: the sky's share of the ground's own light under the clouds.

### Light shafts

The air under the clouds is lit where the sun gets through them and shaded elsewhere, and seen through,
the two are light shafts: crepuscular rays, strongest toward a low sun, where the haze scatters most
forward, and fanning out from the gaps by perspective. The bake draws them in the cloud image, so
they cost nothing a frame.

- **The shafts image** (`shaftsMain`, `CLOUD_SHAFTS_SIZE` square over `CLOUD_SHAFTS_EXTENT` km) is
  the shadow image's march over a square twelve times as wide: under a low sun the air the eye looks
  through toward the horizon is tens of kilometres under the bases. It is baked with the shadow image,
  and again with it as the clouds drift.
- **The lit share along a ray** (`shaftShareAlong`): the ray's steps, each weighed by what its air
  scatters the eye's way (Rayleigh and Mie at the ray's phase angle) and what the air before it lets
  through, and lit by the shafts image where the sun's ray through it comes up from the ground
  (`shaftSunShare`; inside the layers it goes to 1 at their top). It replaces the land's mean share
  for the sun's part of the air in front of the clouds (`marchClouds`) and of the air seen through a
  gap (`airShadeMain`), so a beam is as bright as the mean-lit air it replaces is on average. Past
  the image's edge the mean stands in.
- **The scene's haze**: the sun's point of the aerial perspective takes the cloud shadow where it
  stands (`cloudSunShare`), the shadow image near the scene and the shafts image past it, so the air
  over the land and the sea far off falls into shafts as well.

How strong they are is the air's: through clean air (Air at 200 km) they are faint, as they are; a
hazier Air and a low sun ahead show them. Standing in a cloud's shadow, the near air is shaded too,
and the glow round a hidden sun goes with it.

Measured on 6TEST (RTX 4080, cumulus 0.74, 1.45 km thick; 5 commits each, the median): the commit's
bake 72.5 -> 77.7 ms with the scene's sun (33 degrees up, behind the camera), 86.9 -> 87.0 and
84.1 -> 88.8 ms with the sun 7 degrees up ahead and behind, 76.4 -> 81.2 ms 18 degrees up ahead.

Not done: the sky below the horizon, read per ray (`evalPhysicalSky`), keeps the mean share, as the
lighting field does; a whole image's clouds in front of a point get the mean shade back
(`cloudsInFrontOf`), not the shafts'.

### Round a planet

With a planet standing in the scene ([A small planet](#a-small-planet)) the camera flies round the
clouds and, from far enough, sees all of them at once. The march was already a sphere's in its
heights and its light; what was a level land's is not there (`shaders/sky_clouds.h.slang`, "on a
planet"; the bake branches on `SkyCloudsParameters::worldScale`, and with no planet runs as it did):

- **Where the weather is.** A point's weather is read by its place on the planet, on the plane of
  the axis that place faces most squarely (`cloudPlanes`, `cloudPlaneLand`): no pole, and each plane
  and each side of it on a stretch of the map's tiling of its own. Where two axes are near alike the
  two planes' maps are mixed before the cover cuts them into clouds (`cloudAt` in
  `sky_clouds_bake.slang`), keeping the map's spread about its mean, so the band holds whole clouds
  of a weather between the two. Mixed after the cut it held both planes' clouds at half their
  density, a gauze over twice the land. The billows are each plane's own, by its share.
- **Which way is up.** An image is baked in the frame of the place it is baked from, +y that place's
  up (`cloudAnchorFrame`, `SkyCloudsPushConstant::frame`), and a reader takes a direction into the
  frame of the image it reads (`SceneFrameInfo::cloudFrame`). An anchor is then a point of space
  among the clouds, not a place on the land and a height (`cloudAnchorPoint`).
- **Their size.** A planet's clouds are a model's, as its air is: every height and length of them by
  one scale (`sky_world::cloudScale`, `cloudScaled`) and the medium as many times as dense, so from
  the ground they look as they do over a level land and the highest tier still stands inside the
  planet's air. The noise is read in the clouds' own kilometres.
- **The march from far above.** Looking down on the layers from orbit the way through them is a few
  kilometres however far off they are, and a step sized by the distance was longer than a cloud is
  deep: the planet came out dotted. No step there is longer than a share of the way through
  (`marchClouds`' `reach`), and none in cloud than half that (`fine`): a cloud's top is lit by how
  deep the first step lands in it, and with longer ones each texel's jitter chose its brightness.
- **Their shadow.** The shafts image holds the whole planet's: the sun's transmittance from each
  point of its sphere, laid out by the point's direction as an octahedron unfolded (`cloudGlobeUv`).
  The shadow image is still the land round the scene's origin, finer. A point is read where the
  sun's ray through it meets the sphere (`cloudSunGroundOn`), and one above the layers that shade
  the ground is in the sun (`SceneFrameInfo::cloudShadowSpan`). `cloudSunShare` reads each image
  once, a level land's or a planet's, and the escaped ray reads the clouds once whichever sky it has
  (`skyUnderClouds`): both are inlined wherever they stand, and a read apiece for each kind of land
  took the path tracer's cold build from 60 s to 81-91.
- **The wind** turns the clouds about the planet's centre, all as one (`cloudTurnStep`): over the
  scene's origin they go as the wind blows there. The anchors and the two shadow images are in the
  clouds' frame, so as on a level land clouds that drift are a camera that goes the other way among
  them, and a reader turns its point into that frame first (`SceneFrameInfo::cloudTurn`). The turn
  is kept free of twist about the origin's up, so the sky image, which the environment bake reads,
  stays in the scene's own frame.

Not there round a planet: the view image (the sky images draw the clouds at their own sharpness),
light shafts in the air (the march takes the land's mean share), and the lighting field's clouds
anywhere but at the origin: the field is the origin's, turned to each place.

### Off the card, and back

A host whose camera is underground says so with `Renderer::setSkyWanted(false)`. `SkyAway` (`src/sky_away.*`) then copies the clouds'
images and the air's finished tables to system memory, some of them each frame, and frees them; `true` makes them again and copies them
back, so nothing is baked twice. Meanwhile their descriptor sets hold images of one texel, frames draw with no environment
(`Resources::skyAway`; the user's setting itself isn't changed) and the sun's shadow map is one texel as well. A bake of the environment
that falls due waits until they are back. The clouds then follow the camera in bands and not at once, though it has
jumped as far as they can tell (`cloudFollowStep`'s `atOnce`): done whole that is some 45 ms in one frame.
`Renderer::skyLeft` says whether they are still on the way.

### What it leaves out

- Clouds that change as they drift: the wind carries the field whole (above), and no cloud builds
  or dissolves on the way; the tiers all go at one speed and from one direction.
- A still under a wind: the frames stay moving ones while the clouds drift, and the light from the
  sky's clouds stays the last bake's.
- Takram's haze, and rain.
- A fast flight through a cloud: the image is some metres old while the cloud is some tens of
  metres off, so near cloud holds its place for a few frames and then steps (`cloudShiftDepth`),
  and at speed it smears. At rest it is the view image, baked where the camera stands.
- A thing up among the clouds with a cloud both in front of it and behind: the texel holds the
  whole ray's clouds and one depth, and the thing gets all of them or none (`cloudShareInFront`).
  The land is under the bases, where this cannot happen; a ridge raised into the layer can show it.
- The lighting of a scene that is itself above the bases: the lighting field is the origin's.
  (From inside the layer the sky between the clouds was black until 2026-11-11: a clear ray came
  out of `marchClouds` as a cloud no distance off, whose air has no direction.)
- Saving: the clouds are viewer settings (`cloud*` in `Settings`), not yet in `OMI_environment_sky`
  or a `.sky.json`. The Figure Viewer keeps them in its own scene files.

### Cost

Measured on an RTX 4080 with the sun 25° up, from `EnvBaker::commit`'s log line (it submits and
waits, so these are wall-clock):

| What | Time |
| --- | --- |
| Noise, once at start-up (`SkyClouds::generateNoise`) | 4.5 ms |
| The commit's bake, clear sky (the environment alone) | ~0.4 ms |
| The commit's bake with the clouds at 4096×1024, 8 marches a texel, cumulus at cover 0.1 / 0.5 / 1.0 | 59 / 53 / 38 ms |
| ... the other kinds alone: stratocumulus 0.6, stratus 0.9, altocumulus 0.4 / 0.7, cirrus 0.6 | ~90, ~75, 57 / 64, 18 ms |
| ... all three tiers: cumulus 0.3, altocumulus 0.3, cirrus 0.5 | 72 ms |
| The same at one march a texel (the crosshatch) | 6.2 / 7.0 / 4.5 ms |
| The whole commit (bake, alias table, PDF), cover 0.5 | 56 ms |
| The bake at sunset (the sun 1° up), cumulus 0.4, altocumulus 0.4, cirrus 0.3, 8 marches a texel: before the long march toward the sun and the sky's light through the cloud / with them (the rows above are from before them, by day, where the march toward the sun leaves the layers within a few steps) | 73 / 143 ms |
| The view image, 2048 × 1323 at 4 marches a texel, 85 mm looking 14° up: cumulus 0.2 with the sun 20° up / stratocumulus 0.6, altocumulus 0.3, cirrus 0.3 with the sun 2° up (the sky bake 145 ms there) | 16 / 49 ms |

Overcast is the cheapest cover because every ray ends at the deck's near side, once transmittance
falls below `minTransmittance`; scattered cloud marches the furthest. The cost is the marches a
texel times the single march's, so `samples` is the dial: 4 would halve it and leave some grain.
The settle pays it once, as a hitch of that length, and the view image when the camera stops; a
follow image is a quarter of it by its marches, spread over `kCloudFollowFrames` frames; the preview image has a sixteenth of the texels,
one march each, at the low preset, so a drag's cloud pass is under a millisecond by that count (not
measured on its own). Per frame the clouds cost one texture read in
`cloudsAlong` and nothing in the lighting field, which is baked.

Memory: the shadow image half a megabyte, the noise about 4 MB with its mips, the cloud image 43 MB with its chain, the raw image the
filter reads 32 MB, the view image 32 MB, the preview 2 MB, the two follow images 32 MB each, the
march's depth 8 MB and the three depth images 128 KB each.

## Rain

Rain falling in the air (`src/rain.hpp`, the physics in `shaders/rain.h.slang`; the lighting's `rain`
section, protocol 73), under any environment. Drawn over the image the tone mapper takes, after DLSS
and the still's denoiser, so neither smears a thin moving streak, and before the lens and the bloom,
so a backlit drop glows. An `.exr` keeps it.

- **The drops.** A rate in mm/h gives Marshall and Palmer's sizes (`rainSlope`,
  `rainDropsPerCubicMetre`): hundreds of drops a cubic metre from half a millimetre up, falling at
  their size's terminal speed (`rainFallSpeed`, Atlas 1973). Together they carry the rate back within a
  fifth (`tests/test_rain.cpp`). The wind slants them.
- **Where they are.** Cells a metre across, the world's, sheared along the fall, so a drop keeps its
  cell and falls through it, coming in again at the top (`rainDropAt`). Each frame the host lists the
  cells round the camera within `rainReach` its frustum sees (`src/rain_cells.hpp`).
- **What each shows.** A streak: the drop's fall while the camera's shutter is open (`rainShutter`,
  the app's physical camera's). It covers a point of it for its diameter over the streak's length,
  and a pixel for its width when narrower. Its light is the environment round the way the eye looks
  through it (a cosine-weighted mean, `rainLight`, nine tenths of it, a few hundredths reflected from
  in front; Garg and Nayar 2006) and the sun's through it, forward-scattered (`rainSunPhase`), under
  the clouds' shadow. So rain is faint against a bright sky and plain against a dark wall, and glows
  toward a low sun, as it does.
- **Sheltered.** A shelter map (`shaders/rain_shelter.slang`, traced every frame along the slant
  over a square round the camera) holds the first surface a drop falling there meets; none is drawn
  below it, so no rain falls under a roof, a tree or a figure. Drops behind the scene are hidden by
  the path tracer's depth.
- **Cost.** `rainCull` takes each of a cell's slots once, keeps the drops that fall and are seen,
  lights them and counts them into an indirect draw; a faint one (far, under a pixel) at a chance of
  its coverage over `Rain::kMinCoverage`, that much stronger. 1080p, 6TEST from its street, best of
  60 frames: moderate rain (5 mm/h) shelter 0.10 ms, cull 0.23, drops 0.26; a downpour (50 mm/h)
  0.23, 0.63, 0.96.
- **Falling.** While `rainFalling`, the pass's clock runs in real time and each frame is presented
  anew (`Rain::version`, in `GltfRenderer::shownVersion`); off, the drops hold where they are.
- **Where it lands.** The shelter map is traced before the path tracer (`Rain::cmdPrepare`), which
  reads it through the frame info (`rainShelter`, `rainWet`, `rainPuddles`). A surface takes the rain
  by `rainExposureAt` (rain.h.slang): none under what the map holds over it (read a little out from
  the surface, so a wall's own top doesn't shelter its face), none facing down, half on a wall, more
  into the wind. Where it does, `rainWetMaterial` wets it as the ground's Wet does: a porous surface
  (a rough dielectric, not metal, glass or skin) darkens by `groundWetAlbedo`, every surface's top
  layer turns water's (smoother, water's index on a dielectric), and flat upward faces gather puddles
  where the ground's field has them (`groundWaterAt`), rippled as the floor's. The infinite floor
  likewise, dry under a roof. How wet is the rate's steady state (`rainWetness`: a drizzle 0.6, light
  rain 0.9; `rainPuddleShare`: from 1 mm/h, all from 10), not how long it has rained. A change of
  the rate or the wind restarts the still.
- **Rings.** Where it lands on standing water (puddles, the floor's, the ground's body of water) the
  drops' rings tilt its surface (`rainRingsAt`): capillary waves at their slowest speed and wavelength
  spreading from each impact and dying within a second, as many as land (`rainImpactRate`, drops from
  a millimetre), four grids of cells a ring each. Rings finer than a pixel's footprint go into the
  water's roughness, so a far rainy sea turns matte. They show the rain's clock when the accumulation
  began (`SceneFrameInfo::rainTime`): a still holds one moment, a moving view's frames move them.
- **Splashes.** `rainSplash` throws a few droplets up and out of each drop that lands within
  `Rain::kSplashReach` (`rainSplashDroplet`: 1 to 2.2 m/s, a few centimetres up, back within tenths of
  a second), on the first surface the shelter map holds or the floor (or its water); drawn as the
  drops are. 0.03 ms.

Left out: the rain's haze past `rainReach` (the drops there are a veil, not streaks: the Haze
section's job, not tied to the rate); a splash's crown and the craters drops make in water; wetness that builds and
dries over time, water running down walls, wet hair's clumping; the drops' depth of field, and their
lighting by the scene's own lights; the rainbow (the drops' 138° bow is not in `rainSunPhase`).

## References

- Eric Bruneton and Fabrice Neyret, *Precomputed Atmospheric Scattering*, EGSR 2008, and the
  author's reference implementation at
  <https://github.com/ebruneton/precomputed_atmospheric_scattering>. The port tracks the
  implementation, which differs from the paper in its LUT parameterisation.
- [`OMI_environment_sky`](https://github.com/omigroup/gltf-extensions/tree/main/extensions/2.0/OMI_environment_sky)
