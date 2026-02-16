# 网易云音乐爬虫工具

[English](README.MD) | 简体中文

基于网易云音乐 API Service 的高效音乐数据爬虫工具，支持批量抓取歌手信息、歌曲元数据和音频文件。

## 功能特性

- 🎤 **歌手抓取**: 按地区、类型筛选，获取所有符合条件的歌手
- 🎵 **歌曲ID获取**: 根据歌手粉丝数过滤，批量获取歌曲列表
- 📊 **元数据采集**: 灵活配置需要的字段，支持歌词、BPM、风格标签等
- 🎧 **音频下载**: 支持断点续传，VIP歌曲下载，多种下载模式

## 环境要求

- Node.js 14+

## 安装

```bash
cd CloudMusicApiCrawler
npm install
```

> [!NOTE]
> Python 依赖由 SingCrawl 根目录统一管理，参见[全局 README](../README_zh.md#环境配置)。

## 使用流程

### 第一步：获取歌手列表

运行 `getAllSinger.js` 获取所有歌手ID。

```bash
node crawler/getAllSinger.js
```

**配置文件**: `crawler/config/singerConfig.json`

```json
{
    "areas": {
        "7": "华语"
    },
    "types": {
        "1": "男歌手",
        "2": "女歌手",
        "3": "组合/乐队"
    },
    "hotLimit": 1000,
    "initialLimit": 500
}
```

**可选地区** (参考 `crawler/dictionary/areaList.json`)：
| ID | 地区 |
|----|------|
| 7 | 华语 |
| 96 | 欧美 |
| 8 | 日本 |
| 16 | 韩国 |
| 0 | 其他 |

**输出**: `singer-date.json`

---

### 第二步：获取歌曲列表

运行 `getSingerAllSong.js`，从歌手文件中读取歌手ID，获取每位歌手的所有歌曲。

```bash
node crawler/getSingerAllSong.js
```

**配置文件**: `crawler/config/songConfig.json`

```json
{
    "singer_filter": {
        "target_areas": ["华语"],
        "target_types": ["男歌手", "女歌手"],
        "min_fans_count": 1000
    },
    "concurrency": {
        "max_workers": 10,
        "page_delay_ms": 100,
        "singer_delay_ms": 100
    }
}
```

| 参数 | 说明 |
|------|------|
| `target_areas` | 目标地区，`null` 或空数组表示不限 |
| `target_types` | 歌手类型，`null` 或空数组表示不限 |
| `min_fans_count` | 最小粉丝数阈值 |

**输出**: `all-songs-date.json`

---

### 第三步：获取歌曲元数据

运行 `getSongMeta.js`，根据歌曲ID获取详细元数据。

```bash
node crawler/getSongMeta.js
```

**配置文件**: `crawler/config/songMetaConfig.json`

主要配置项：

| 配置项 | 说明 |
|--------|------|
| `smart_deduplication` | 智能去重，识别翻唱并替换为原曲 |
| `require_yrc` | 仅保留有逐字歌词的歌曲 |
| `quality_filter.min_pop` | 最小热度阈值 |
| `quality_filter.min_red_count` | 最小红心数阈值 |
| `artist_count_filter` | 歌手数量过滤 (1=仅单人歌曲) |

**字段选择** (`field_selection`)：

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

**输出**: `song-meta-date.jsonl`

---

### 第四步：下载音频文件

运行 `getAudio.js` 下载音频文件。

```bash
node crawler/getAudio.js
```

**配置文件**: `crawler/config/audioConfig.json`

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

**下载模式**:

| 模式 | 说明 | 使用场景 |
|------|------|----------|
| `new` | 仅下载未尝试过的歌曲 | 首次下载免费歌曲 |
| `retry` | 仅重试下载失败的歌曲 | 配置Cookie后下载VIP歌曲 |

**推荐下载流程**:
1. 使用 `new` 模式下载所有免费歌曲
2. 配置 `downloadCookie` (VIP账号Cookie)
3. 使用 `retry` 模式下载之前失败的VIP歌曲

**风格过滤**: 通过 `allowStyleTree.json` 配置允许的音乐风格树

---

## 工作流程图

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  getAllSinger   │───▶│ getSingerAllSong │───▶│   getSongMeta   │───▶│    getAudio     │
│  获取歌手列表   │    │   获取歌曲ID     │    │   获取元数据    │    │   下载音频      │
└─────────────────┘    └──────────────────┘    └─────────────────┘    └─────────────────┘
        │                      │                       │                      │
        ▼                      ▼                       ▼                      ▼
  singer-date.json     all-songs-date.json    song-meta-date.jsonl      audio files
```

## 运行 API 服务

爬虫依赖网易云音乐 API 服务，使用前需先启动：

```bash
node app.js
```

默认端口 3000，可通过环境变量修改：

```bash
PORT=4000 node app.js
```

## 致谢

- [Binaryify/NeteaseCloudMusicApi](https://gitlab.com/Binaryify/NeteaseCloudMusicApi) — 网易云音乐 API
- [LindiaC/music163-mining](https://github.com/LindiaC/music163-mining)

## License

[GNU Affero General Public License v3.0 (AGPL-3.0)](../LICENSE)
