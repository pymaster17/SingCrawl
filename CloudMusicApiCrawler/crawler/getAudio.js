const fs = require('fs');
const path = require('path');
const axios = require('axios');
const api = require('./utils/api');

// === 从配置文件加载 ===
const configPath = path.resolve(__dirname, 'config/audioConfig.json');
const userConfig = JSON.parse(fs.readFileSync(configPath, 'utf-8'));

const CONFIG = {
    OUTPUT_ROOT: path.resolve(__dirname, userConfig.outputRoot || 'cloudmusic'),
    HISTORY_FILE: path.resolve(__dirname, 'results', 'download_history.json'),
    FAILED_FILE: path.resolve(__dirname, 'results', 'download_failed.json'),
    MODE: userConfig.mode || 'new',                    // "new" 或 "retry"
    TARGET_LEVEL: userConfig.targetLevel || 'exhigh', // 目标音质
    MAX_SONGS: userConfig.maxSongs || 50000,
    MAX_WORKERS: userConfig.maxWorkers || 5,
    REQUEST_DELAY: userConfig.requestDelay || 100,    // ms
    DOWNLOAD_COOKIE: userConfig.downloadCookie || null,
    FILTERS: userConfig.filters || null,              // 筛选条件
};

const LEVEL_WEIGHT = {
    "none": 0,
    "standard": 1,
    "higher": 2,
    "exhigh": 3,
    "lossless": 4,
    "hires": 5,
    "jyeffect": 6,  // 高清环绕声
    "sky": 7,       // 沉浸环绕声
    "jymaster": 8   // 超清母带
};

/**
 * 递归提取树结构中所有 allow: true 的 ID
 * @param {Array} tree 树形结构（如 styleTree）
 * @returns {Set<number>} 所有允许的 ID 集合
 */
function extractAllowedIds(tree) {
    const ids = new Set();
    if (!tree || !Array.isArray(tree)) return ids;

    for (const node of tree) {
        // 只有 allow === true 的节点才加入白名单
        if (node.id !== undefined && node.allow === true) {
            ids.add(node.id);
        }
        if (node.children && Array.isArray(node.children)) {
            const childIds = extractAllowedIds(node.children);
            childIds.forEach(id => ids.add(id));
        }
    }
    return ids;
}

// 加载 styleTree（支持从外部文件加载）
function loadStyleTree() {
    if (CONFIG.FILTERS?.styleTreePath) {
        const treePath = path.resolve(__dirname, 'config', CONFIG.FILTERS.styleTreePath);
        if (fs.existsSync(treePath)) {
            return JSON.parse(fs.readFileSync(treePath, 'utf-8'));
        }
    }
    return CONFIG.FILTERS?.styleTree || null;
}

// 预构建允许的曲风 ID 集合（程序启动时）
const STYLE_TREE = loadStyleTree();
const ALLOWED_STYLE_IDS = STYLE_TREE ? extractAllowedIds(STYLE_TREE) : null;

if (ALLOWED_STYLE_IDS) {
    console.log(`✅ 已加载曲风白名单，共 ${ALLOWED_STYLE_IDS.size} 个允许的曲风 ID`);
}

/**
 * 简单并发限制器
 */
async function asyncPool(poolLimit, array, iteratorFn) {
    const ret = [];
    const executing = [];
    for (const item of array) {
        const p = Promise.resolve().then(() => iteratorFn(item));
        ret.push(p);
        if (poolLimit <= array.length) {
            const e = p.then(() => executing.splice(executing.indexOf(e), 1));
            executing.push(e);
            if (executing.length >= poolLimit) {
                await Promise.race(executing);
            }
        }
    }
    return Promise.all(ret);
}

/**
 * 检查歌曲是否符合筛选条件
 * @param {object} song 歌曲元数据
 * @param {object} filters 筛选条件
 * @returns {boolean} 是否通过筛选
 */
function matchesFilters(song, filters) {
    if (!filters) return true;

    // 语言筛选
    if (filters.languages && filters.languages.length > 0) {
        if (!song.language || !filters.languages.includes(song.language)) return false;
    }

    // 曲风白名单筛选（正向筛选）
    // 当配置了 allowedStyleTree 时，歌曲的所有 styleTags 必须都在白名单中
    if (ALLOWED_STYLE_IDS && ALLOWED_STYLE_IDS.size > 0) {
        // 如果歌曲没有 styleTags，根据策略可以选择拒绝或接受
        // 这里选择拒绝（没有标签的歌曲不通过）
        if (!song.styleTags || !Array.isArray(song.styleTags) || song.styleTags.length === 0) {
            return false;
        }
        // 检查是否所有 styleTags 都在白名单中
        const allAllowed = song.styleTags.every(tagId => ALLOWED_STYLE_IDS.has(tagId));
        if (!allAllowed) {
            return false;
        }
    }

    // 排除业务标签 (BizTags 黑名单)
    if (filters.excludeBizTags && filters.excludeBizTags.length > 0 && song.bizTags && Array.isArray(song.bizTags)) {
        if (song.bizTags.some(tag => filters.excludeBizTags.includes(tag))) {
            return false;
        }
    }

    return true;
}

class BatchDownloader {
    constructor() {
        this.history = this.loadJson(CONFIG.HISTORY_FILE);
        this.failed = this.loadJson(CONFIG.FAILED_FILE);
        this.successCount = 0;
        this.failCount = 0;
        this.skipCount = 0;

        if (!fs.existsSync(CONFIG.OUTPUT_ROOT)) fs.mkdirSync(CONFIG.OUTPUT_ROOT, { recursive: true });
    }

    loadJson(file) {
        if (fs.existsSync(file)) {
            try { return JSON.parse(fs.readFileSync(file, 'utf-8')); } catch (e) { return {}; }
        }
        return {};
    }

    saveJson(file, data) {
        fs.writeFileSync(file, JSON.stringify(data, null, 4), 'utf-8');
    }

    async downloadFile(url, dest) {
        const writer = fs.createWriteStream(dest);
        const response = await axios({
            url, method: 'GET', responseType: 'stream', timeout: 30000
        });
        response.data.pipe(writer);
        return new Promise((resolve, reject) => {
            writer.on('finish', resolve);
            writer.on('error', reject);
        });
    }

    /**
     * 处理单首歌曲下载
     * @param {string} songId 歌曲ID
     * @param {object} songMeta 歌曲元数据 (new模式时有值)
     * @param {boolean} isRetry 是否为retry模式
     */
    async processSong(songId, songMeta = null, isRetry = false) {
        const cookie = CONFIG.DOWNLOAD_COOKIE || '';
        const targetLevel = CONFIG.TARGET_LEVEL;
        const targetWeight = LEVEL_WEIGHT[targetLevel] || 3;

        try {
            let song, plLevel;

            if (songMeta && songMeta.name && songMeta.plLevel) {
                // 兼容新格式 (artists 数组) 和旧格式 (artistId/artistName)
                let ar;
                if (songMeta.artists && Array.isArray(songMeta.artists)) {
                    ar = songMeta.artists;
                } else {
                    ar = [{ id: songMeta.artistId, name: songMeta.artistName }];
                }
                song = {
                    id: songMeta.id,
                    name: songMeta.name,
                    ar: ar,
                    al: { id: songMeta.albumId, name: songMeta.albumName },
                    dt: songMeta.duration
                };
                plLevel = songMeta.plLevel;
            } else {
                // retry模式下可能没有完整元数据，需要请求
                const detailRes = await api.song_detail({ ids: songId, cookie });
                if (!detailRes.body.songs || detailRes.body.songs.length === 0) {
                    throw new Error("Metadata error");
                }
                song = detailRes.body.songs[0];
                const priv = detailRes.body.privileges[0];
                plLevel = priv.plLevel || 'none';
            }

            const name = song.name;
            const artists = song.ar.map(a => a.name).join('/');
            const fullName = `${artists} - ${name}`;
            const plWeight = LEVEL_WEIGHT[plLevel] || 0;

            // === NEW模式：检查权限 ===
            if (!isRetry) {
                if (plWeight < targetWeight) {
                    // 权限不足，直接记录失败
                    this.skipCount++;
                    this.failed[songId] = {
                        reason: `insufficient privilege (plLevel: ${plLevel}, target: ${targetLevel})`,
                        time: new Date().toISOString()
                    };
                    this.saveJson(CONFIG.FAILED_FILE, this.failed);
                    console.log(`    ⊘ [${this.skipCount}] Skip: ${fullName} - insufficient privilege (${plLevel} < ${targetLevel})`);
                    return false;
                }
            }

            // === 请求下载URL ===
            const urlRes = await api.song_url_v1({ id: songId, level: targetLevel, cookie });
            const track = urlRes.body.data[0];

            if (!track || !track.url) {
                throw new Error("No URL returned");
            }

            // === 音质校验 ===
            const actualLevel = track.level;
            if (actualLevel !== targetLevel) {
                throw new Error(`inconsistent level (actual: ${actualLevel}, target: ${targetLevel})`);
            }

            // === 下载音频 ===
            const safeTitle = fullName.replace(/[\\\/\:\*\?\"\<\>\|]/g, ' ').trim();
            const songDir = path.join(CONFIG.OUTPUT_ROOT, `${songId}_${safeTitle}`);
            if (!fs.existsSync(songDir)) fs.mkdirSync(songDir, { recursive: true });

            console.log(`  Processing: ${fullName} (target: ${targetLevel}, actual: ${actualLevel})`);

            const ext = (track.type || 'mp3').toLowerCase();
            await this.downloadFile(track.url, path.join(songDir, `audio.${ext}`));

            // === 成功：写入历史 ===
            this.history[songId] = actualLevel;
            this.saveJson(CONFIG.HISTORY_FILE, this.history);
            delete this.failed[songId];
            this.saveJson(CONFIG.FAILED_FILE, this.failed);
            this.successCount++;
            console.log(`    ✓ [${this.successCount}] Success: ${fullName} [${actualLevel}]`);
            return true;

        } catch (e) {
            // 🚨 检查严重封控错误 (Code -462)
            if (e.body && e.body.code === -462) {
                console.error(`\n🛑 [CRITICAL] Detected Network Blocking (Code: -462)`);
                console.error(`Status: ${e.body.message || 'Network environment risk detected'}`);
                console.error(`Process terminated immediately to prevent further risks.`);
                process.exit(1);
            }

            this.failCount++;
            // 优化错误信息提取
            let errorMsg = e.message;
            if (!errorMsg && e.body) {
                errorMsg = `Status ${e.status} (Code ${e.body.code}): ${e.body.message}`;
            } else if (!errorMsg) {
                errorMsg = JSON.stringify(e);
            }

            this.failed[songId] = { reason: errorMsg, time: new Date().toISOString() };
            this.saveJson(CONFIG.FAILED_FILE, this.failed);
            console.error(`    ✗ [${this.failCount}] Failed: ${songId} - ${errorMsg}`);
            return false;
        }
    }

    /**
     * NEW模式：从jsonl文件获取待下载歌曲（流式读取）
     */
    async getSongsFromInput() {
        const resultsDir = path.join(__dirname, 'results');
        if (!fs.existsSync(resultsDir)) return [];

        const files = fs.readdirSync(resultsDir)
            .filter(f => f.startsWith('song-meta-') && f.endsWith('.jsonl'))
            .map(f => ({ name: f, time: fs.statSync(path.join(resultsDir, f)).mtimeMs }));

        if (files.length === 0) return [];
        const latestFile = files.sort((a, b) => b.time - a.time)[0].name;
        const filePath = path.join(resultsDir, latestFile);
        console.log(`📖 Reading input metadata: ${latestFile}`);

        const readline = require('readline');
        const songs = [];
        const targetWeight = LEVEL_WEIGHT[CONFIG.TARGET_LEVEL] || 3;
        let totalRead = 0;
        let filteredOut = 0;

        const rl = readline.createInterface({
            input: fs.createReadStream(filePath),
            crlfDelay: Infinity
        });

        for await (const line of rl) {
            if (!line.trim()) continue;
            try {
                const data = JSON.parse(line);
                totalRead++;

                // 跳过已在 history 或 failed 中的条目
                if (this.history[data.id] || this.failed[data.id]) continue;

                // 应用筛选条件
                if (!matchesFilters(data, CONFIG.FILTERS)) {
                    filteredOut++;
                    continue;
                }

                if (data.id) {
                    songs.push(data);
                }

                // 如果已收集足够数量，可以提前停止
                if (songs.length >= CONFIG.MAX_SONGS * 2) break;
            } catch (e) {
                // 跳过解析失败的行
            }
        }

        console.log(`  📊 Total read: ${totalRead}, Filtered out: ${filteredOut}, Passed: ${songs.length}`);

        // 优先级排序：plLevel 权重大的排在前面
        songs.sort((a, b) => {
            const weightA = LEVEL_WEIGHT[a.plLevel] || 0;
            const weightB = LEVEL_WEIGHT[b.plLevel] || 0;
            return weightB - weightA;
        });

        return songs;
    }

    /**
     * RETRY模式：从failed文件获取待重试歌曲
     * 优先处理 insufficient privilege 的条目，同类内部按时间升序排序
     */
    getFailedSongs() {
        const getPriority = (reason) => {
            if (reason.includes('insufficient privilege')) return 0;
            if (reason.includes('inconsistent level')) return 1;
            if (reason.includes('No URL returned')) return 2;
            return 3;
        };

        const failedEntries = Object.entries(this.failed)
            .map(([id, info]) => ({
                id,
                reason: info.reason || '',
                time: info.time ? new Date(info.time).getTime() : 0
            }))
            .sort((a, b) => {
                const pA = getPriority(a.reason);
                const pB = getPriority(b.reason);
                if (pA !== pB) return pA - pB;
                return a.time - b.time;
            });

        // 统计各类失败原因
        const counts = [0, 0, 0, 0];
        failedEntries.forEach(e => counts[getPriority(e.reason)]++);

        console.log(`📖 Reading failed records: ${failedEntries.length} songs`);
        console.log(`  📊 Priority Stats:`);
        console.log(`    1. Insufficient privilege: ${counts[0]}`);
        console.log(`    2. Inconsistent level:     ${counts[1]}`);
        console.log(`    3. No URL returned:        ${counts[2]}`);
        console.log(`    4. Other reasons:          ${counts[3]}`);

        return failedEntries.map(entry => ({ id: entry.id }));
    }

    async run() {
        console.log(`\n${'='.repeat(50)}`);
        console.log(`🎵 Audio Downloader`);
        console.log(`  Mode: ${CONFIG.MODE}`);
        console.log(`  Target Level: ${CONFIG.TARGET_LEVEL}`);
        console.log(`  Cookie: ${CONFIG.DOWNLOAD_COOKIE ? 'Set' : 'Not Set'}`);
        if (CONFIG.FILTERS) {
            console.log(`  Filters:`);
            if (CONFIG.FILTERS.languages?.length) console.log(`    - Languages: ${CONFIG.FILTERS.languages.join(', ')}`);
            if (ALLOWED_STYLE_IDS?.size) console.log(`    - Allowed StyleTags: ${ALLOWED_STYLE_IDS.size} IDs from allowedStyleTree`);
            if (CONFIG.FILTERS.excludeBizTags?.length) console.log(`    - Exclude BizTags: ${CONFIG.FILTERS.excludeBizTags.join(', ')}`);
        }
        console.log(`${'='.repeat(50)}\n`);

        let pending = [];
        let isRetry = false;

        if (CONFIG.MODE === 'retry') {
            // RETRY模式：必须有Cookie
            if (!CONFIG.DOWNLOAD_COOKIE) {
                console.error('❌ RETRY mode requires downloadCookie to be set in config!');
                return;
            }
            pending = this.getFailedSongs();
            isRetry = true;
        } else {
            // NEW模式
            pending = await this.getSongsFromInput();
        }

        pending = pending.slice(0, CONFIG.MAX_SONGS);

        console.log(`Found ${pending.length} songs to process.`);
        if (pending.length === 0) return;

        console.log(`🚀 Starting download (Workers: ${CONFIG.MAX_WORKERS})...`);
        const startTime = Date.now();

        await asyncPool(CONFIG.MAX_WORKERS, pending, async (songMeta) => {
            await this.processSong(String(songMeta.id), songMeta, isRetry);
            await new Promise(r => setTimeout(r, CONFIG.REQUEST_DELAY));
        });

        const elapsed = (Date.now() - startTime) / 1000;
        console.log(`\n${'='.repeat(50)}`);
        console.log(`✅ Mission Accomplished!`);
        console.log(`  ✓ Success: ${this.successCount}`);
        console.log(`  ✗ Failed:  ${this.failCount}`);
        if (CONFIG.MODE === 'new') {
            console.log(`  ⊘ Skipped: ${this.skipCount} (insufficient privilege)`);
        }
        console.log(`⏱️ Total Time: ${elapsed.toFixed(2)}s`);
    }
}

const downloader = new BatchDownloader();
downloader.run();
