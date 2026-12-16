# Format notes

## Authority and implementation boundary

The complete local `replay-format.md` was read before implementation. It identifies the unofficial v40+, record format 3 layout. `pie-names.json` and `registries-1.16.1.json` are under `reference/`; the format document is `docs/replay-format.md`. Phase 1 consulted no TypeScript. In Phase 2, only the PIE name encoding ambiguity required consultation of the permitted TypeScript reference; no implementation was translated. The Python parser is independently structured around declarative layouts and typed reads.

## Phase 1 decisions and ambiguities

- UUID byte order is not explicitly stated. Interpret the 16 bytes as canonical UUID network order and compare against normalized metadata UUIDs. All 1,199 chunks across the four supplied samples match a metadata player under this interpretation.
- The document describes one zstd frame per length-prefixed chunk. Require one complete frame with no trailing bytes; reject concatenated frames within a chunk instead of silently discarding bytes. Synthetic tests cover incomplete frames and trailing bytes.
- An empty record body is not explicitly prohibited. Accept a decompressed chunk consisting of the UUID and marker only; reject chunks shorter than 17 bytes. A replay containing no chunks is also structurally accepted. Record-level validity is deferred to Phase 2.
- Record counts cannot be recovered from framing because records lack lengths. Phase 1 info reports `record_count: null` with an explanation, not an inferred count.
- The document associates encryption with versions below 40. Apply the stricter requested policy: reject either version below 40 or any non-null symmetricKey independently.
- ZIP member names must occur exactly once for meta.json, timelines.json, and replay.rpd. Extra members are ignored and nothing is extracted. Original JSON bytes are retained in the container object for later verbatim export.
- Resource limits are implementation safeguards, not format claims: 16 MiB per JSON member, 2 GiB replay.rpd, 64 MiB compressed/decompressed per chunk, 8 GiB total decompressed chunks, and 100,000 chunks. Incremental zstd decoding does not require declared content size, verifies end-of-frame, and enforces cumulative limits. These bounds may need explicit adjustment for unusually long replays.

## Pending later-phase investigations

- Per-player entity and block state persistence across consecutive chunks must be tested against real decoded records in Phases 2–3; framing alone cannot establish it.
- Absolute float-to-fixed-point conversion will use round-to-nearest as requested; tie handling and sensitivity will be documented and tested during state implementation.
- Unnamed record fields remain explicitly unnamed (`value`, `value_1`, etc.). Phase 2 resolves record boundaries but does not claim semantic meaning where the document provides none. PIE name encoding is resolved below; registry/name enrichment and world/position state are Phase 3 work.

## Phase 1 sample results

| Sample | Chunks | Per-player chunks |
| --- | ---: | --- |
| 14182329.rrf | 313 | cyoshi 156; Chavron 157 |
| 14232012.rrf | 352 | cyoshi 176; nei1019 176 |
| 14234287.rrf | 378 | cyoshi 188; OliverSR 190 |
| 99999999.rrf | 156 | cyoshi 156 |

All 1,199 chunks decompress to complete frames, contain a UUID matching metadata, and have marker 0x83. These were Phase 1 structural checks; Phase 2 results follow.

## Phase 2 decisions and ambiguities

- **PIE_CHART (21), nonstandard name id encoding:** The document says varint and two bytes for ids at least 128 but does not specify the bit arrangement. A standard LEB128 interpretation failed on every sample. Consulted only to resolve this ambiguity: https://github.com/himetau/stratas/blob/main/src/core/replay/decode.ts (Git blob SHA d6c6a2f23aeb9c8924e032a704e713d4ffcd34e1) (`pieName`). The first byte's high bit signals a second byte; id = ((first & 127) << 8) | second, and the second byte may have its high bit set. Synthetic fixtures include ids 128 (80 80), 511 (81 ff), an inline UTF-8 name, and an empty chart. This interpretation consumes every sample chunk exactly. The reference was fetched from main with the content SHA reported by the GitHub API; only its PIE name behavior was used as an ambiguity resolution.
- **Booleans (7, 17, 29):** The document states bool but not an allowed byte domain. Preserve the original unsigned byte in the raw payload rather than replacing it with a normalized Boolean. Derived Boolean meaning can be added separately without losing bytes.
- **Unnamed fields (0, 8, 21 row trailers, 47, 50, 51, 80–91):** Preserve ordered typed values under neutral field names. Do not guess names such as velocity or rotation where unspecified. All signedness and conditional layouts follow the document. Small-delta angles remain signed i8; no unsupported angle scaling is imposed.
- **AREA_EFFECT_CLOUD (101):** Only its 27-byte length is documented. Preserve all bytes as opaque_hex and raw_hex; do not invent a field layout. This is fully consumed but not semantically interpreted.
- **Names:** Keep delta-specific type names distinct rather than collapsing them into their absolute counterparts. Type 84 uses the document's DRAGON_CRYSTAL label. Player movement/look records carry entity_key -2147483647; entity-specific records carry their stored entity id. No guessed dragon entity key is assigned.
- **Losslessness:** Each record includes original raw_hex, raw tick_delta, chunk index and decompressed byte offset, in addition to decoded payload, tick, and ms. This preserves float bit patterns (including signed zero or NaN), all flag bits, and original framing. Payload coordinates and angles are not normalized. Registry ids remain raw integers; enrichment is Phase 3.
- **Tick order:** Absolute signed ticks may decrease; the format does not prohibit this. All samples contain one-tick regressions (65, 45, 293, 44 respectively). Report counts and maximum regression per player as warnings, not unknown types or malformed payloads. Preserve source order for future state reconstruction; never sort raw deltas before applying them. Per-tick track generation must define a stable policy after resolving records in recording order.
- **Lenient record recovery:** Internal inspection can retain the successfully decoded prefix of a failed chunk, record the structured failure, and continue only at the next validated chunk. It never searches for a plausible type inside damaged bytes. CLI verify remains strict; unpack --lenient belongs to Phase 3. Header/framing/zstd failures still fail rather than bypass validation.
- **Structured record errors:** Include file, player UUID, chunk index, record start, decompressed failure offset, type id, last known tick, and up to 32 bytes of surrounding hex (fewer only if the whole chunk is smaller). Every successful chunk consumes its full record body exactly. The first record must have an absolute tick even if an earlier chunk established a tick.

## Phase 2 sample results

| Sample | Records | Per-player records | Unknown types / leftover bytes |
| --- | ---: | --- | --- |
| 14182329.rrf | 151,988 | Chavron 71,416; cyoshi 80,572 | 0 / 0 |
| 14232012.rrf | 178,212 | cyoshi 79,732; nei1019 98,480 | 0 / 0 |
| 14234287.rrf | 162,251 | OliverSR 87,897; cyoshi 74,354 | 0 / 0 |
| 99999999.rrf | 80,572 | cyoshi 80,572 | 0 / 0 |

Total: 573,023 decoded records in 1,199 chunks. Decoder version 0.2.0 passes 368 pytest cases. The installed CLI verifies all four files, with source SHA-256 unchanged before/after verification. All 63 documented type ids have synthetic layout coverage, including types absent from these samples. These results establish complete documented byte-layout decoding, not yet resolved per-tick state, timeline-coordinate validation, or exported training data.

## Meta version 41 (MCSR Ranked update, observed 2026-11-10)

- Downloads after the update carry meta `version` 41 (37 of the 42 downloads 272–313; the other five, e.g. 284 and 289, are older matches still at version 40). ZIP layout, chunk framing, marker 0x83 and every other record layout are unchanged: all 37 v41 files decode strictly with exact chunk consumption and no new type ids.
- **DRAGON_ZERO (88) flag 2:** new in v41 and absent from all 264 v40 files. The documented rule (any flag other than 1 carries f32, u8, 3 × f32, u8 — 18 bytes) misaligned the stream: 273, 274 and 279 failed with spurious unknown types 119/156/246, and 277 silently misdecoded until it realigned by chance. Empirically, flag 2 carries exactly one f32. In all four occurrences the following byte starts a valid record (PLAYER_POSITION, SWING, DRAGON_MOVE_DELTA, PLAYER_POS_DELTA) and the chunk is consumed exactly. The value (87.0–97.5) is stored as unnamed `value_1`; its meaning is unknown. The reference decoder (stratas, main) does not handle flag 2 either. Decoder 0.3.1 implements this; flags other than 1 and 2 retain the documented layout.
- EMPTY (0) and WORLD_TIME (102) occur in v40 (18 files and 1 file respectively) but not yet in v41. Given their rarity this is not evidence of removal.

## Training data integrity observations

The concatenated uncompressed record bodies for cyoshi in 14182329.rrf and 99999999.rrf have identical SHA-256 f430cd234f2cb4ad1c215d2fcc1f46a14fc61ee7fcac3814555ff9ddfc15a438. They are duplicate player sequences despite different match metadata. Do not allow these copies to cross train/validation/test boundaries. Seed-grouped splitting should also be considered to separate behavioral identification from memorization of shared environments. No training pipeline or split policy has been implemented in this phase.
