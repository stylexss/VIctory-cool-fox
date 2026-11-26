# VIctory cool_fox — progress and milestones

This document tracks the local `cool_fox` fork used for Xbox Series X GTA VI work on Windows. It contains source-level progress only. No game archives, executables, shaders, textures, dumps, logs, screenshots, or other proprietary material are stored in this repository.

## Project goals

- Sustain playable gameplay rather than only menus or transient world entry.
- Fix visual corruption, missing pipelines, descriptor overflow, and shader-translation failures.
- Pre-translate shaders and cache decoded texture blocks to reduce runtime stalls.
- Keep all rendering work enabled; do not use draw/shader skip lists or fake success objects.
- Treat allocation failures and device removals as bugs.

## Milestones

### 1. Stable platform profile and diagnostics

- Selected the Xbox Series X profile for this host and title.
- Built the diagnostics runner and added a dedicated Series X launcher.
- Added info-level logging and automated Enter input through menus/loading screens.
- Established a repeatable log-based regression workflow.

### 2. Shader precompilation coverage

- Added read-only Windows file mapping for offline scans, removing the 2 GiB file cap.
- Fixed raw DXBC extraction so cache hashes cover only the container, not the remaining archive bytes.
- Precompiled 25,756 shader containers successfully.
- Confirmed that large compressed RPF archives do not expose additional raw DXBC containers to the offline scanner.

### 3. Texture decode cache

- Added an on-disk BCPack block cache with sharding, oldest-first trimming, and statistics.
- Enabled a 4 GiB cache in the Series X launcher.
- Verified that decoded blocks are reused across runs.

### 4. Watchdog and stall diagnosis

- Identified the title's dedicated watchdog thread and its two fatal paths:
  - a live waiter older than 300 seconds;
  - 30 consecutive one-second samples without title activity.
- Decoded the waiter table, registration/unregistration pair, QPC scale, and shutdown behavior.
- Confirmed that severe host commit/VRAM pressure can starve the title activity path and trigger the watchdog.

### 5. Gameplay performance profile

- Measured that late-game collapse was dominated by CPU texture/descriptor work and host memory pressure, not raw GPU shader cost.
- Tuned texture admission, eviction, staging, snapshot retention, and submission retention.
- Confirmed ray tracing was already disabled in this fork.
- Added a true 1080p console display mode and a dedicated fast launcher.
- Successful Test 6 reached 23.6–25.5 FPS in sustained gameplay, ran for about 36 minutes, and exited without a watchdog crash or GPU device removal.

### 6. Pipeline deserialization restoration

- Identified device slot `0x218` as `DeserializeComputePipelineStateX`.
- Identified device slot `0x1c8` as `DeserializeGraphicsPipelineStateX`.
- Implemented checked FSPX/ACCC reconstruction for compute pipelines.
- Ported shader-pack/SGD5 state support and implemented graphics stream reconstruction through the existing `create_stream` path.
- Both slots now create real host pipelines or fail with a null output; no placeholder success objects remain.
- Added synthetic descriptor, FSPX, pack, stream, and device-slot tests.

### 7. Portable view-heap remapping

- Confirmed that a second shader-visible view heap is not viable because D3D12 permits only one bound `CBV_SRV_UAV` heap and the shader handle model has no heap selector.
- Added a GPU-resident title-index to physical-slot remap table and cache-key mode.
- Split title-index bookkeeping from physical descriptor-slot allocation.
- Added shader-side remapping for resource heaps and original tables, with tagged bypass for fresh dynamic tables.
- Added internal root SRV binding for the remap table.
- Host-side mirror/retirement integration is the current completion stage.

### 8. Wave64 compute lowering

- Added safe automatic acyclic widening for single 64-thread guest waves.
- Preserved explicit override behavior and refused automatic backward-loop widening.
- Six widening tests pass.
- Exact LDS analysis, half-local allocation, and lane-63 handling for the remaining compute programs are in progress.

## Current stage status

| Stage | Status |
|---|---|
| Series X launcher and diagnostics | Complete |
| Shader precompile scan fixes | Complete |
| Texture block cache | Complete |
| Watchdog diagnosis | Complete |
| 20–40 FPS gameplay profile | Complete on the tested host/profile |
| Compute pipeline deserialization `0x218` | Implemented and unit-tested |
| Graphics pipeline deserialization `0x1c8` | Implemented and unit-tested |
| View remap shader/cache infrastructure | Complete |
| View remap host mirror/retirement integration | Complete |
| Wave64 acyclic water-shader widening | Complete |
| Wave64 LDS / half-local / lane-63 lowering | Complete |
| Full title regression run after visual fixes | Pending |

## Validation baseline

- `victory-shader`: 304 tests passed, 4 ignored.
- `victory-gpu`: 357 tests passed, 2 pre-existing WARP failures, 34 ignored.
- `victory-game`: 15 tests passed.
- `victory` diagnostics tests: 15 passed.
- Pipeline deserialization synthetic suites pass.
- View-remap DXIL/D3D12 tests pass on hardware; WARP does not accept the new remapped pipelines.
- All four required Wave64 compute programs translate to wave32 and pass DXIL validation without approximate fallback.
- `scripts/check_visual_regressions.py` summarizes gameplay logs and fails on missing pipelines, untranslated shaders, capped/null view heaps, exceptions, or GPU failures.

## Remaining work

1. Validate the completed view-remap host integration under a full title run.
2. Run the complete visual-fix gameplay regression with remapping, restored pipelines, and exact Wave64 lowering enabled.
3. Require zero missing-pipeline, untranslated-shader, capped-view, map-exhaustion, exception, and device-removal reports.
4. Compare sustained FPS and visual warnings against Test 6.

## Running

Set `VICTORY_GAME_DIR` to a user-supplied game directory, then use:

- `Play-SeriesX.cmd` — standard Series X profile.
- `Play-SeriesX-Fast.cmd` — tested 1080p memory/performance profile.

The fast profile keeps ray tracing off and all world rendering enabled.

## Asset policy

See [docs/asset-policy.md](docs/asset-policy.md). Only source code, synthetic tests, format constants allowed by that policy, build identities, hook offsets, and interoperability signatures belong here.
