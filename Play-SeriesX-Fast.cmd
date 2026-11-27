@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem Proven Series X profile for the RTX 3060 / 16 GB host.
rem Keeps all world rendering enabled; ray tracing stays off.

if not defined VICTORY_BVH_BUILDER set "VICTORY_BVH_BUILDER=0"
rem Experimental visual fixes stay opt-in until a full title regression passes.
if not defined VICTORY_VIEW_REMAP set "VICTORY_VIEW_REMAP=0"
if not defined VICTORY_DESERIALIZE_COMPUTE set "VICTORY_DESERIALIZE_COMPUTE=0"
if not defined VICTORY_DISPLAY_MODE set "VICTORY_DISPLAY_MODE=1920x1080"
if not defined VICTORY_TEXTURE_KEEP set "VICTORY_TEXTURE_KEEP=0"
if not defined VICTORY_TEXTURE_BUDGET_MB set "VICTORY_TEXTURE_BUDGET_MB=4096"
if not defined VICTORY_TEXTURE_ROOM_PERCENT set "VICTORY_TEXTURE_ROOM_PERCENT=80"
if not defined VICTORY_CARD_ROOM_FOR_TARGETS_MB set "VICTORY_CARD_ROOM_FOR_TARGETS_MB=2048"
if not defined VICTORY_MEMORY_CARD_MB set "VICTORY_MEMORY_CARD_MB=2048"
if not defined VICTORY_TEXTURE_STAGE_MB set "VICTORY_TEXTURE_STAGE_MB=64"
if not defined VICTORY_TEXTURE_STAGE_MS set "VICTORY_TEXTURE_STAGE_MS=100"
if not defined VICTORY_SNAPSHOT_POOL set "VICTORY_SNAPSHOT_POOL=256"
if not defined VICTORY_BURY_LAG set "VICTORY_BURY_LAG=8"
if not defined VICTORY_TEXTURE_CATCHUP set "VICTORY_TEXTURE_CATCHUP=0"

call "%~dp0Play-SeriesX.cmd"
exit /b %errorlevel%
