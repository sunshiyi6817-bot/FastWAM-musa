# 官方资产清单

下载目录均位于 `.`，不纳入 Git（见 `.gitignore`）。

| 资产 | 来源/修订 | 大小校验 |
|---|---|---:|
| FastWAM source | GitHub `yuantianyuan01/FastWAM`, `7faa71108368fbb3b6885649f112af607427a2d4` | tar SHA-256 `d6c7b71565361aca19ccc51c6fbed6a5840d7bcfb422f18624387e3f445b1689` |
| Wan2.2 DiT shard 1 | `Wan-AI/Wan2.2-TI2V-5B`, HF/ModelScope official mirror | 9,825,014,472 bytes; SHA-256 `720b06c4ade5e87c1246bba8ac95b664c638749cd9b102cf84d823bb44c026a1` |
| Wan2.2 DiT shard 2 | same | 9,995,661,736 bytes; SHA-256 `09ec5ef720d8396f6cfa51fbdcbdb2327e37722afd6e89fd38f1e7e5e782c283` |
| Wan2.2 DiT shard 3 | same | 178,558,176 bytes; SHA-256 `6306f7894c345de9093ad588771c2abfaeb668a81f7a6d9a918bd26ba3568e49` |
| Wan2.2 VAE | same | 2,818,839,170 bytes |
| Wan2.2 UMT5 encoder | same | 11,361,920,418 bytes |
| Wan2.1 tokenizer | `Wan-AI/Wan2.1-T2V-1.3B`, ModelScope | four files under `google/umt5-xxl/` |
| FastWAM release checkpoint | `yuanty/fastwam`, revision `8eaceeb24c3cc92ff2a9c9a9d266a4941b836705` | `libero_uncond_2cam224.pt`, 12,041,735,140 bytes; SHA-256 `9b4af6eb71d1491429674182456398d3562be9486b43c462a12336c9168e5dc2` |
| LIBERO data | `yuanty/LIBERO-fastwam`, official mirror | LeRobot 2.1 archives; extracted spatial/object data used for real verification |

The archive files in this release are LeRobot 2.1 despite the repository's newer v3 config. The acceptance runner therefore uses `configs/data/libero_2cam.yaml`, records the format explicitly, and does not silently claim v3 validation.
