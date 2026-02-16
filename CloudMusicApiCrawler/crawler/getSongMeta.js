/**
 * 歌曲元信息爬取脚本
 * 
 * 功能：
 * 1. 读取 all-songs-*.json 获取所有歌曲ID
 * 2. 内存去重（基础去重）
 * 3. 智能去重（翻唱识别与原曲替换）
 * 4. 爬取详细元信息
 */

const fs = require('fs');
const path = require('path');
const api = require('./utils/api');

const LEVEL_WEIGHT = {
    "none": 0, "standard": 1, "higher": 2, "exhigh": 3, "lossless": 4, "hires": 5
};
const WEIGHT_TO_LEVEL = Object.fromEntries(Object.entries(LEVEL_WEIGHT).map(([k, v]) => [v, k]));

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

class SongMetaCrawler {
    constructor(configPath = './config/songMetaConfig.json') {
        this.configPath = path.resolve(__dirname, configPath);
        this.loadConfig();

        this.allSongIds = new Set(); // 所有的待处理ID（初始加载）
        this.finalSongIds = new Set(); // 经过智能去重后的最终ID列表
        this.processedSongs = new Set(); // 已经爬取完成的ID

        this.stats = {
            totalOriginalIds: 0,
            skippedCovers: 0,
            replacedWithOriginal: 0,
            skippedByPop: 0,
            skippedByRedCount: 0,
            skippedByArtistCount: 0,
            skippedByNoYrc: 0,
            metaSuccess: 0,
            metaFailed: 0
        };
    }

    loadConfig() {
        try {
            const rawConfig = fs.readFileSync(this.configPath, 'utf-8');
            const config = JSON.parse(rawConfig);
            // Remove comments
            Object.keys(config).forEach(key => {
                if (key.startsWith('//')) delete config[key];
            });

            this.config = config;
            this.concurrency = config.concurrency || {
                song_workers: 5,
                request_delay_ms: 100
            };
            this.apiRequests = config.api_requests || {};
            this.fieldSelection = config.field_selection || {};
            this.smartDeduplication = config.smart_deduplication || false;
            this.qualityFilter = config.quality_filter || { min_pop: 0, min_red_count: 0 };
            this.artistCountFilter = config.artist_count_filter || null; // null 表示不过滤
            this.requireYrc = config.require_yrc || false; // 是否要求有逐字歌词
            this.statsInterval = config.stats_interval || 10000; // 每处理多少首统计一次通过率

            console.log(`✅ 已加载配置`);
            console.log(`   - 智能去重: ${this.smartDeduplication ? '开启' : '关闭'}`);
            console.log(`   - 质量过滤: pop >= ${this.qualityFilter.min_pop}, red >= ${this.qualityFilter.min_red_count}`);
            if (this.artistCountFilter !== null) {
                console.log(`   - 歌手数量过滤: 仅保留 ${this.artistCountFilter} 位歌手的歌曲`);
            }
            if (this.requireYrc) {
                console.log(`   - 逐字歌词过滤: 仅保留有 YRC 的歌曲`);
            }
        } catch (e) {
            console.error(`❌ 加载配置失败: ${e.message}`);
            process.exit(1);
        }
    }

    getLatestAllSongsFile() {
        const resultsDir = path.resolve(__dirname, 'results');
        if (!fs.existsSync(resultsDir)) return null;

        const files = fs.readdirSync(resultsDir)
            .filter(f => f.startsWith('all-songs-') && f.endsWith('.json'))
            .map(f => ({ name: f, time: fs.statSync(path.join(resultsDir, f)).mtimeMs }));
        if (files.length === 0) return null;
        return files.sort((a, b) => b.time - a.time)[0].name;
    }

    initFiles(allSongsFile) {
        const dateMatch = allSongsFile.match(/all-songs-(\d{4}-\d{2}-\d{2})\.json/);
        const dateStr = dateMatch ? dateMatch[1] : 'latest';

        const resultsDir = path.resolve(__dirname, 'results');
        if (!fs.existsSync(resultsDir)) fs.mkdirSync(resultsDir, { recursive: true });

        this.outputFile = path.join(resultsDir, `song-meta-${dateStr}.jsonl`);
        this.progressFile = path.join(resultsDir, `song_meta_done-${dateStr}.txt`);

        // 加载已完成进度
        if (fs.existsSync(this.progressFile)) {
            const content = fs.readFileSync(this.progressFile, 'utf-8');
            content.split('\n').filter(l => l.trim()).forEach(id => this.processedSongs.add(id));
            console.log(`✅ 断点续传: 已跳过 ${this.processedSongs.size} 首已完成歌曲`);
        }
    }

    /**
     * 加载并合并所有歌曲ID
     */
    loadAndConsolidateSongs(filename) {
        console.log(`📂 读取歌曲文件: ${filename}`);
        const resultsDir = path.resolve(__dirname, 'results');
        const content = fs.readFileSync(path.join(resultsDir, filename), 'utf-8');
        const lines = content.split('\n').filter(l => l.trim());

        let loadedCount = 0;
        lines.forEach(line => {
            try {
                const data = JSON.parse(line);
                Object.values(data).forEach(ids => {
                    ids.forEach(id => this.allSongIds.add(String(id)));
                });
                loadedCount++;
            } catch (e) {
                // ignore errors
            }
        });

        console.log(`📊 原始关联数据行数: ${loadedCount}`);
        console.log(`🔍 唯一 Song ID 总数 (基础去重): ${this.allSongIds.size}`);

        // 移除已经处理过的 ID
        // 注意：如果是智能过滤模式，processedSongs 里存的是最终的原曲ID
        // 所以我们不能简单地在这里过滤 allSongIds，因为 allSongIds 里可能包含翻唱ID
        // 逻辑：
        // 1. 如果不开智能去重：直接过滤 processedSongs
        // 2. 如果开智能去重：需要重新过一遍智能检查逻辑，但在 fetchMeta 阶段过滤已存在的
        // 为了简单起见，我们在具体处理时再判断 processed
    }

    delay(ms) {
        return new Promise(r => setTimeout(r, ms + Math.random() * 50));
    }

    /**
     * 核心逻辑：批量检查歌曲详情并进行智能筛选
     * 返回结果：Map<Id, DetailObject | null>
     * - 如果 id 应该保留，值为 detail object
     * - 如果 id 应该丢弃（无信息的翻唱），值为 null
     * - 如果 id 是翻唱且找到了原曲，会把原曲ID加入待处理，当前ID值为 null
     */
    async processBatchForFiltering(ids) {
        const result = new Map(); // id -> meta
        const newOriginalIds = new Set();
        const batchStats = {
            total: ids.length,
            popSkipped: 0,
            artistCountSkipped: 0,
            coverSkipped: 0,
            replaced: 0
        };

        try {
            const idStr = ids.join(',');
            const detailRes = await api.song_detail({ ids: idStr });

            if (detailRes.body.code === 200 && detailRes.body.songs) {
                const privilegesMap = new Map();
                if (detailRes.body.privileges) {
                    detailRes.body.privileges.forEach(p => privilegesMap.set(String(p.id), p));
                }

                for (const song of detailRes.body.songs) {
                    const currentId = String(song.id);
                    const privilege = privilegesMap.get(currentId);
                    if (privilege) song.plLevel = privilege.plLevel;

                    // 0. 歌手数量过滤 - 放在最前面以快速过滤
                    if (this.artistCountFilter !== null) {
                        const artistCount = song.ar?.length || 0;
                        if (artistCount !== this.artistCountFilter) {
                            this.stats.skippedByArtistCount++;
                            batchStats.artistCountSkipped++;
                            result.set(currentId, null);
                            continue;
                        }
                    }

                    // 1. 基础质量过滤 (pop) - 放在最前面以节省后续逻辑
                    if (this.qualityFilter.min_pop > 0 && song.pop < this.qualityFilter.min_pop) {
                        this.stats.skippedByPop++;
                        batchStats.popSkipped++;
                        result.set(currentId, null);
                        continue;
                    }

                    if (!this.smartDeduplication) {
                        // 不开启智能去重，直接保留
                        result.set(currentId, song);
                        continue;
                    }

                    // 2. 智能去重逻辑
                    // originCoverType: 0 or 1 = Original, 2 = Cover
                    const isCover = song.originCoverType === 2;

                    if (!isCover) {
                        // 原唱，保留
                        result.set(currentId, song);
                    } else {
                        // 翻唱，检查是否有原曲信息
                        const originData = song.originSongSimpleData;
                        if (originData && originData.songId) {
                            const originId = String(originData.songId);
                            newOriginalIds.add(originId);
                            this.stats.replacedWithOriginal++;
                            batchStats.replaced++;
                            result.set(currentId, null); // 丢弃当前翻唱ID
                        } else {
                            // 翻唱且无原曲信息 -> 丢弃
                            this.stats.skippedCovers++;
                            batchStats.coverSkipped++;
                            result.set(currentId, null);
                        }
                    }
                }
            }
        } catch (e) {
            console.error(`  ❌ 批量获取详情失败: ${e.message}`);
        }

        return { result, newOriginalIds, batchStats };
    }

    /**
     * 获取补充元信息 (歌词, Wiki等)
     * 复用已经获取到的 song detail，避免重复请求
     */
    async fetchAdditionalMeta(songDetail) {
        const meta = {};
        const songId = songDetail.id;
        const fields = this.fieldSelection.song_detail || {};

        // 1. 填充 song_detail 信息
        if (fields.id) meta.id = songDetail.id;
        if (fields.name) meta.name = songDetail.name;
        if (fields.artist_id) meta.artists = songDetail.ar?.map(a => ({ id: a.id, name: a.name })) || [];
        if (fields.album_id) meta.albumId = songDetail.al?.id;
        if (fields.album_name) meta.albumName = songDetail.al?.name;
        if (fields.duration) meta.duration = songDetail.dt;
        if (fields.popularity) meta.popularity = songDetail.pop;
        if (this.fieldSelection.song_red_count?.count && songDetail.redCount !== undefined) {
            meta.redCount = songDetail.redCount;
        }
        if (fields.publish_time) meta.publishTime = songDetail.publishTime;
        if (fields.fee) meta.fee = songDetail.fee;
        if (fields.mv_id && songDetail.mv) meta.mvId = songDetail.mv;
        if (fields.pl_level) meta.plLevel = songDetail.plLevel;

        // 2. Song URL (v1)
        if (this.apiRequests.song_url_v1) {
            try {
                const plLevel = songDetail.plLevel || 'none';
                const targetWeight = LEVEL_WEIGHT[plLevel] || 0;
                const targetLevel = WEIGHT_TO_LEVEL[targetWeight] || 'standard';

                if (targetWeight > 0) {
                    const urlRes = await api.song_url_v1({ id: songId, level: targetLevel });
                    const track = urlRes.body.data?.[0];
                    if (track && track.url) {
                        const f = this.fieldSelection.song_url_v1 || {};
                        if (f.url) meta.url = track.url;
                        if (f.quality) meta.quality = track.level;
                    }
                }
                await this.delay(this.concurrency.request_delay_ms);
            } catch (e) { }
        }

        // 3. Wiki Summary
        if (this.apiRequests.song_wiki_summary) {
            try {
                const wiki = await api.song_wiki_summary({ id: songId });
                if (wiki.body.code === 200 && wiki.body.data?.blocks) {
                    const f = this.fieldSelection.song_wiki_summary || {};
                    const basicBlock = wiki.body.data.blocks.find(b => b.code === 'SONG_PLAY_ABOUT_SONG_BASIC');
                    if (basicBlock?.creatives) {
                        for (const c of basicBlock.creatives) {
                            if (c.creativeType === 'songTag' && f.style_tags) {
                                meta.styleTags = c.resources?.map(r => {
                                    // 从 targetUrl 中提取 tagId 参数
                                    const targetUrl = r.uiElement?.mainTitle?.action?.clickAction?.targetUrl;
                                    if (targetUrl) {
                                        const match = targetUrl.match(/tagId=(\d+)/);
                                        if (match) return parseInt(match[1], 10);
                                    }
                                    return null;
                                }).filter(Boolean);
                            }
                            if (c.creativeType === 'songBizTag' && f.biz_tags) meta.bizTags = c.resources?.map(r => r.uiElement?.mainTitle?.title).filter(Boolean);
                            if (c.creativeType === 'language' && f.language) meta.language = c.uiElement?.textLinks?.[0]?.text;
                            if (c.creativeType === 'bpm' && f.bpm) meta.bpm = parseInt(c.uiElement?.textLinks?.[0]?.text || '0');
                        }
                    }
                }
                await this.delay(this.concurrency.request_delay_ms);
            } catch (e) { }
        }

        // 3. New Lyric (yrc etc.) - 复用已获取的歌词数据，避免重复请求
        if (this.apiRequests.lyric_new) {
            const f = this.fieldSelection.lyric_new || {};
            // 初始化为 "None"
            if (f.lrc) meta.lrc = "None";
            if (f.yrc) meta.yrc = "None";
            if (f.tlyric) meta.tlyric = "None";

            // 优先复用已获取的歌词数据
            if (songDetail.lyricData) {
                if (f.lrc && songDetail.lyricData.lrc) meta.lrc = songDetail.lyricData.lrc;
                if (f.yrc && songDetail.lyricData.yrc) meta.yrc = songDetail.lyricData.yrc;
                if (f.tlyric && songDetail.lyricData.tlyric) meta.tlyric = songDetail.lyricData.tlyric;
            } else {
                // 如果没有预获取的歌词数据，才发起请求
                try {
                    const lyric = await api.lyric_new({ id: songId });
                    if (lyric.body.code === 200) {
                        if (f.lrc && lyric.body.lrc?.lyric) meta.lrc = lyric.body.lrc.lyric;
                        if (f.yrc && lyric.body.yrc?.lyric) meta.yrc = lyric.body.yrc.lyric;
                        if (f.tlyric && lyric.body.tlyric?.lyric) meta.tlyric = lyric.body.tlyric.lyric;
                    }
                    await this.delay(this.concurrency.request_delay_ms);
                } catch (e) { }
            }
        }

        return meta;
    }

    markProcessed(id) {
        this.processedSongs.add(String(id));
        fs.appendFileSync(this.progressFile, `${id}\n`, 'utf-8');
    }

    saveMeta(meta) {
        fs.appendFileSync(this.outputFile, JSON.stringify(meta) + '\n', 'utf-8');
    }

    /**
     * 统计文件行数（高效方式）
     */
    countFileLines(filePath) {
        if (!fs.existsSync(filePath)) return 0;
        try {
            const content = fs.readFileSync(filePath, 'utf-8');
            return content.split('\n').filter(l => l.trim()).length;
        } catch (e) {
            return 0;
        }
    }

    /**
     * 打印综合通过率统计
     */
    printOverallStats() {
        const totalAttempted = this.countFileLines(this.progressFile);
        const totalSaved = this.countFileLines(this.outputFile);

        if (totalAttempted === 0) {
            console.log(`\n📊 综合统计: 尚无数据`);
            return;
        }

        const overallPassRate = ((totalSaved / totalAttempted) * 100).toFixed(2);
        const skipRate = (100 - parseFloat(overallPassRate)).toFixed(2);

        console.log(`\n${'─'.repeat(50)}`);
        console.log(`📊 综合通过率统计`);
        console.log(`   尝试总数: ${totalAttempted.toLocaleString()} 首`);
        console.log(`   成功保存: ${totalSaved.toLocaleString()} 首`);
        console.log(`   通过率: ${overallPassRate}% | 跳过率: ${skipRate}%`);
        console.log(`${'─'.repeat(50)}\n`);
    }

    async run() {
        const allSongsFile = this.getLatestAllSongsFile();
        if (!allSongsFile) {
            console.error("❌ 未找到 all-songs-*.json 文件");
            return;
        }

        this.initFiles(allSongsFile);
        this.loadAndConsolidateSongs(allSongsFile);

        // 如果开启智能去重，我们需要把所有ID过一遍筛选逻辑
        // 我们采用“边筛选边处理”的策略，维护一个待处理队列
        // 初始队列 = allSongIds
        let workingQueue = Array.from(this.allSongIds);

        console.log(`\n🚀 开始处理... (总数: ${workingQueue.length})`);

        // 分批处理 (每批 500 个 ID 用于 song_detail)
        const BATCH_SIZE = 500;
        let processedCount = 0;
        let lastStatsCount = 0; // 上次统计时的处理数量

        while (workingQueue.length > 0) {
            // 取出一批
            // 注意：因为 newOriginalIds 可能会加入新 ID，所以我们不能简单的 for 循环
            // 这里我们只从 workingQueue 取出当前批次，新的 ID 会 加到 workingQueue 末尾吗？
            // 更好的方式：把 newOriginalIds 加到 workingQueue，去重

            // 为了防止无限循环（比如A翻唱B，B翻唱A，虽然不太可能），我们用 processedSongs 集合防御
            const currentBatchIds = [];

            while (currentBatchIds.length < BATCH_SIZE && workingQueue.length > 0) {
                const id = workingQueue.shift();
                if (!this.processedSongs.has(id)) {
                    currentBatchIds.push(id);
                }
            }

            if (currentBatchIds.length === 0) continue;

            console.log(`🔄 处理批次: ${currentBatchIds.length} 首 (剩余队列: ${workingQueue.length})`);

            // 1. 批量获取详情并筛选
            const { result, newOriginalIds, batchStats } = await this.processBatchForFiltering(currentBatchIds);

            // 打印批次统计
            const passedCount = result.size - batchStats.popSkipped - batchStats.artistCountSkipped - batchStats.coverSkipped - batchStats.replaced;
            const passRate = ((passedCount / batchStats.total) * 100).toFixed(1);
            console.log(`    📉 筛选统计: ${batchStats.total} -> ${passedCount} (通过率: ${passRate}%) [跳过: 歌手数(${batchStats.artistCountSkipped}) POP(${batchStats.popSkipped}) 翻唱(${batchStats.coverSkipped}) 替换(${batchStats.replaced})]`);

            // 2. 将新发现的原曲 ID 加入队列 (如果是新的)
            for (const newId of newOriginalIds) {
                if (!this.allSongIds.has(newId) && !this.processedSongs.has(newId)) {
                    // 这是一个全新的所有文件中都没出现过的原曲ID
                    // console.log(`    ➕ 添加新发现的原曲: ${newId}`);
                    workingQueue.push(newId);
                    this.allSongIds.add(newId); // 防止重复加入队列
                }
            }

            // 3. 处理有效的歌曲 (result value != null)
            const validDetails = [];
            for (const [id, detail] of result.entries()) {
                if (detail) {
                    validDetails.push(detail);
                } else {
                    // 被过滤掉的翻唱，也标记为已处理，防止后续重复
                    this.markProcessed(id);
                }
            }

            // 4. 并发获取补充信息并保存 (Valid Songs)
            if (validDetails.length > 0) {
                console.log(`    ⚡️ 正在获取 ${validDetails.length} 首歌曲的详细元数据...`);
                await asyncPool(this.concurrency.song_workers, validDetails, async (detail) => {
                    const songId = String(detail.id);

                    // 1. 歌词请求 - 放在最前面，用于 YRC 过滤
                    if (this.apiRequests.lyric_new) {
                        try {
                            const lyric = await api.lyric_new({ id: songId });
                            if (lyric.body.code === 200) {
                                detail.lyricData = {
                                    lrc: lyric.body.lrc?.lyric || null,
                                    yrc: lyric.body.yrc?.lyric || null,
                                    tlyric: lyric.body.tlyric?.lyric || null
                                };
                            } else {
                                detail.lyricData = { lrc: null, yrc: null, tlyric: null };
                            }
                            await this.delay(this.concurrency.request_delay_ms);
                        } catch (e) {
                            detail.lyricData = { lrc: null, yrc: null, tlyric: null };
                        }

                        // YRC 过滤逻辑
                        if (this.requireYrc) {
                            const hasYrc = detail.lyricData.yrc && detail.lyricData.yrc.trim() !== '';
                            if (!hasYrc) {
                                this.stats.skippedByNoYrc++;
                                this.markProcessed(songId);
                                return;
                            }
                        }
                    }

                    // 2. 红心数量请求 (用于过滤或保存)
                    if (this.apiRequests.song_red_count) {
                        try {
                            const redRes = await api.song_red_count({ id: songId });
                            const count = redRes.body?.data?.count || 0;

                            // 保存到对象中供后续 fetchAdditionalMeta 使用
                            detail.redCount = count;

                            // 质量过滤逻辑
                            if (this.qualityFilter.min_red_count > 0 && count < this.qualityFilter.min_red_count) {
                                this.stats.skippedByRedCount++;
                                this.markProcessed(songId);
                                return;
                            }
                            await this.delay(this.concurrency.request_delay_ms);
                        } catch (e) {
                            console.error(`  ❌ [${songId}] 获取红心数失败: ${e.message}`);
                        }
                    }

                    // 3. 获取其余元数据
                    const meta = await this.fetchAdditionalMeta(detail);
                    this.saveMeta(meta);
                    this.markProcessed(songId);
                    this.stats.metaSuccess++;
                });
            }

            processedCount += currentBatchIds.length;

            // 定期统计综合通过率
            if (processedCount - lastStatsCount >= this.statsInterval) {
                this.printOverallStats();
                lastStatsCount = processedCount;
            }

            // 避免频繁请求封禁
            await this.delay(500);
        }

        console.log(`\n✅ 全部完成！`);
        console.log(`📊 统计结果:`);
        console.log(`   - 因歌手数量跳过: ${this.stats.skippedByArtistCount}`);
        console.log(`   - 智能替换回原曲数: ${this.stats.replacedWithOriginal}`);
        console.log(`   - 丢弃无效翻唱数: ${this.stats.skippedCovers}`);
        console.log(`   - 因 POP 值低跳过: ${this.stats.skippedByPop}`);
        console.log(`   - 因无逐字歌词跳过: ${this.stats.skippedByNoYrc}`);
        console.log(`   - 因红心值低跳过: ${this.stats.skippedByRedCount}`);
        console.log(`   - 成功保存元信息: ${this.stats.metaSuccess}`);
        console.log(`   - 结果文件: ${this.outputFile}`);

        // 打印最终综合通过率
        this.printOverallStats();
    }
}

// 运行
if (require.main === module) {
    const crawler = new SongMetaCrawler();
    crawler.run();
}

module.exports = SongMetaCrawler;
