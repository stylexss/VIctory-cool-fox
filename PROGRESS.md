# VIctory cool_fox — restored known-good profile

This checkout has been restored to the configuration used by the successful Test 6 run.

## Restored behavior

- Xbox Series X profile.
- 1080p console display mode.
- Ray tracing disabled, as in the original fork.
- Shader precompile scan uses memory-mapped files and hashes only the DXBC container.
- On-disk BCPack texture block cache remains enabled.
- Texture memory, staging, snapshot, and submission limits use the Test 6 values.
- Experimental view remapping, serialized compute pipelines, and exact Wave64 LDS lowering are not active in this checkout.

## Experimental work

The later visual-fix work is preserved locally on the `visual-fixes-experimental` branch. It is not part of the restored gameplay profile.

## Validation

The restored profile previously reached 23.6–25.5 FPS in sustained gameplay and exited without a watchdog crash or GPU device removal.

## Asset policy

No game archives, executables, shaders, textures, dumps, logs, or build output belong in this repository. See `docs/asset-policy.md`.
