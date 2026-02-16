# NetEase Cloud Music Crawler

English | [简体中文](README_zh.MD)

An efficient music data crawler based on the NetEase Cloud Music API Service, supporting batch retrieval of artist information, song metadata, and audio files.

## Features

- 🎤 **Artist Crawling**: Filter by region and type to get all matching artists
- 🎵 **Song ID Collection**: Batch collect song lists filtered by artist fan count
- 📊 **Metadata Collection**: Flexibly configure required fields, supporting lyrics, BPM, genre tags, etc.
- 🎧 **Audio Download**: Resume from breakpoint, VIP song download, multiple download modes

## Requirements

- Node.js 14+

## Installation

```bash
cd CloudMusicApiCrawler
npm install
```

> [!NOTE]
> Python dependencies are managed centrally in the SingCrawl root directory. See the [global README](../README.md#environment-setup).

## Usage

### Step 1: Get Artist List

Run `getAllSinger.js` to get all artist IDs.

```bash
node crawler/getAllSinger.js
```

**Config file**: `crawler/config/singerConfig.json`

```json
{
    "areas": {
        "7": "Chinese"
    },
    "types": {
        "1": "Male Singer",
        "2": "Female Singer",
        "3": "Band/Group"
    },
    "hotLimit": 1000,
    "initialLimit": 500
}
```

**Available regions** (see `crawler/dictionary/areaList.json`):
| ID | Region |
|----|--------|
| 7 | Chinese |
| 96 | Western |
| 8 | Japanese |
| 16 | Korean |
| 0 | Other |

**Output**: `singer-date.json`

---

### Step 2: Get Song List

Run `getSingerAllSong.js` to read artist IDs from the artist file and get all songs for each artist.

```bash
node crawler/getSingerAllSong.js
```

**Config file**: `crawler/config/songConfig.json`

```json
{
    "singer_filter": {
        "target_areas": ["Chinese"],
        "target_types": ["Male Singer", "Female Singer"],
        "min_fans_count": 1000
    },
    "concurrency": {
        "max_workers": 10,
        "page_delay_ms": 100,
        "singer_delay_ms": 100
    }
}
```

| Parameter | Description |
|-----------|-------------|
| `target_areas` | Target regions; `null` or empty array means no restriction |
| `target_types` | Artist types; `null` or empty array means no restriction |
| `min_fans_count` | Minimum fan count threshold |

**Output**: `all-songs-date.json`

---

### Step 3: Get Song Metadata

Run `getSongMeta.js` to get detailed metadata based on song IDs.

```bash
node crawler/getSongMeta.js
```

**Config file**: `crawler/config/songMetaConfig.json`

Main configuration options:

| Option | Description |
|--------|-------------|
| `smart_deduplication` | Smart dedup: identify covers and replace with originals |
| `require_yrc` | Only keep songs with word-level lyrics |
| `quality_filter.min_pop` | Minimum popularity threshold |
| `quality_filter.min_red_count` | Minimum favorite count threshold |
| `artist_count_filter` | Artist count filter (1 = solo songs only) |

**Field selection** (`field_selection`):

```json
{
    "song_detail": {
        "id": true,
        "name": true,
        "artist_name": true,
        "duration": true,
        "popularity": true
    },
    "lyric_new": {
        "lrc": true,
        "yrc": true
    },
    "song_wiki_summary": {
        "style_tags": true,
        "language": true,
        "bpm": true
    }
}
```

**Output**: `song-meta-date.jsonl`

---

### Step 4: Download Audio Files

Run `getAudio.js` to download audio files.

```bash
node crawler/getAudio.js
```

**Config file**: `crawler/config/audioConfig.json`

```json
{
    "mode": "new",
    "outputRoot": "/path/to/output",
    "targetLevel": "exhigh",
    "maxSongs": 50000,
    "maxWorkers": 10,
    "downloadCookie": "your_vip_cookie_here",
    "filters": {
        "languages": ["国语", "华语"],
        "styleTreePath": "./allowStyleTree.json"
    }
}
```

**Download modes**:

| Mode | Description | Use Case |
|------|-------------|----------|
| `new` | Only download untried songs | First-time download of free songs |
| `retry` | Only retry previously failed songs | Download VIP songs after configuring cookie |

**Recommended download workflow**:
1. Use `new` mode to download all free songs
2. Configure `downloadCookie` with a VIP account cookie
3. Use `retry` mode to download previously failed VIP songs

**Genre filtering**: Configure allowed music genres via `allowStyleTree.json`

---

## Workflow

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  getAllSinger   │───▶│ getSingerAllSong │───▶│   getSongMeta   │───▶│    getAudio     │
│  Get artists   │    │  Get song IDs    │    │  Get metadata   │    │  Download audio │
└─────────────────┘    └──────────────────┘    └─────────────────┘    └─────────────────┘
        │                      │                       │                      │
        ▼                      ▼                       ▼                      ▼
  singer-date.json     all-songs-date.json    song-meta-date.jsonl      audio files
```

## Running the API Service

The crawler depends on the NetEase Cloud Music API service. Start it before use:

```bash
node app.js
```

Default port is 3000. Change via environment variable:

```bash
PORT=4000 node app.js
```

## Acknowledgements

- [Binaryify/NeteaseCloudMusicApi](https://gitlab.com/Binaryify/NeteaseCloudMusicApi) — NetEase Cloud Music API
- [LindiaC/music163-mining](https://github.com/LindiaC/music163-mining)

## License

[GNU Affero General Public License v3.0 (AGPL-3.0)](../LICENSE)
