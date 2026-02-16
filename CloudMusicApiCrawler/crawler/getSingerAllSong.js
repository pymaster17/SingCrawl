const fs = require('fs');
const path = require('path');
const api = require('./utils/api');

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

class AllSongsCrawler {
    constructor(configPath = './config/songConfig.json', maxWorkers = 5) {
        this.configPath = path.resolve(__dirname, configPath);
        this.maxWorkers = maxWorkers;
        this.processedSingers = new Set();
        this.totalSongs = 0;

        this.loadConfig();
    }

    loadConfig() {
        try {
            const config = JSON.parse(fs.readFileSync(this.configPath, 'utf-8'));

            // 加载歌手筛选条件
            const singerFilter = config.singer_filter || {};
            this.targetAreas = singerFilter.target_areas && singerFilter.target_areas.length > 0
                ? new Set(singerFilter.target_areas)
                : null;
            this.targetTypes = singerFilter.target_types && singerFilter.target_types.length > 0
                ? new Set(singerFilter.target_types)
                : null;
            this.minFansCount = singerFilter.min_fans_count || 0;

            // 兼容旧版分类配置
            this.targetCategories = new Set();
            for (const [cat, enabled] of Object.entries(config.target_categories || {})) {
                if (enabled) this.targetCategories.add(cat);
            }

            console.log(`✅ 已加载配置:`);
            console.log(`   - 目标地区: ${this.targetAreas ? [...this.targetAreas].join(', ') : '全部'}`);
            console.log(`   - 目标类型: ${this.targetTypes ? [...this.targetTypes].join(', ') : '全部'}`);
            console.log(`   - 最小粉丝数: ${this.minFansCount.toLocaleString()}`);
        } catch (e) {
            console.warn(`⚠️ 加载配置失败: ${e.message}，将爬取所有歌手`);
            this.targetAreas = null;
            this.targetTypes = null;
            this.minFansCount = 0;
            this.targetCategories = null;
        }
    }

    /**
     * 根据筛选条件判断歌手是否符合要求
     */
    filterSinger(singer) {
        // 检查地区
        if (this.targetAreas && !this.targetAreas.has(singer.area)) {
            return false;
        }
        // 检查类型
        if (this.targetTypes && !this.targetTypes.has(singer.type)) {
            return false;
        }
        // 检查粉丝数
        if (singer.fansCnt < this.minFansCount) {
            return false;
        }
        return true;
    }

    getLatestSingerFile() {
        const resultsDir = path.resolve(__dirname, 'results');
        if (!fs.existsSync(resultsDir)) return null;

        const files = fs.readdirSync(resultsDir)
            .filter(f => f.startsWith('singer-') && f.endsWith('.json'))
            .map(f => ({ name: f, time: fs.statSync(path.join(resultsDir, f)).mtimeMs }));

        if (files.length === 0) return null;
        return files.sort((a, b) => b.time - a.time)[0].name;
    }

    initFiles(singerFile) {
        const dateMatch = singerFile.match(/singer-(\d{4}-\d{2}-\d{2})\.json/);
        const dateStr = dateMatch ? dateMatch[1] : 'latest';
        const resultsDir = path.resolve(__dirname, 'results');
        if (!fs.existsSync(resultsDir)) fs.mkdirSync(resultsDir, { recursive: true });

        this.outputFile = path.join(resultsDir, `all-songs-${dateStr}.json`);
        this.progressFile = path.join(resultsDir, `singer_all_songs_done-${dateStr}.txt`);

        if (fs.existsSync(this.progressFile)) {
            const content = fs.readFileSync(this.progressFile, 'utf-8');
            content.split('\n').filter(l => l.trim()).forEach(id => this.processedSingers.add(id));
            console.log(`✅ 断点续传: 已跳过 ${this.processedSingers.size} 位已同步全量歌曲的歌手`);
        }
    }

    /**
     * 获取歌手的所有歌曲列表（分页获取）
     */
    async fetchAllSongs(singer) {
        const allSongIds = [];
        let offset = 0;
        const limit = 100;
        let hasMore = true;

        try {
            while (hasMore) {
                const result = await api.artist_songs({
                    id: singer.id,
                    offset: offset,
                    limit: limit
                });

                if (result.body.code === 200) {
                    const songs = result.body.songs || [];
                    songs.forEach(s => allSongIds.push(String(s.id)));

                    hasMore = result.body.more;
                    offset += limit;

                    // 如果歌曲太多，输出一下单个歌手的进度
                    if (allSongIds.length > 500 && allSongIds.length % 500 === 0) {
                        console.log(`    [${singer.name}] 正在获取全量中... 已获取 ${allSongIds.length} 首`);
                    }

                    if (hasMore) {
                        await new Promise(r => setTimeout(r, 100)); // 分页间稍微延迟
                    }
                } else {
                    console.error(`  ❌ [${singer.name}] 分页请求异常 (offset: ${offset}): ${result.body.code}`);
                    break;
                }
            }
            return { id: singer.id, name: singer.name, songIds: allSongIds };
        } catch (e) {
            console.error(`  ❌ [${singer.name}] 严重请求异常: ${e.message}`);
        }
        return { id: singer.id, name: singer.name, songIds: allSongIds.length > 0 ? allSongIds : null };
    }

    saveSongs(singerId, songIds) {
        if (!songIds || songIds.length === 0) return;
        const data = JSON.stringify({ [singerId]: songIds }) + '\n';
        fs.appendFileSync(this.outputFile, data, 'utf-8');
    }

    markAsDone(singerId) {
        this.processedSingers.add(String(singerId));
        fs.appendFileSync(this.progressFile, `${singerId}\n`, 'utf-8');
    }

    async run() {
        const singerFile = this.getLatestSingerFile();
        if (!singerFile) {
            console.error("❌ 未找到 singer-*.json 文件，请先运行 getAllSinger.js");
            return;
        }

        this.initFiles(singerFile);

        const resultsDir = path.resolve(__dirname, 'results');
        const content = fs.readFileSync(path.join(resultsDir, singerFile), 'utf-8');
        const allSingers = content.split('\n')
            .filter(l => l.trim())
            .map(l => JSON.parse(l));

        // 应用歌手筛选条件
        const filteredSingers = allSingers.filter(s => this.filterSinger(s));
        console.log(`📊 歌手筛选: 总数 ${allSingers.length} -> 符合条件 ${filteredSingers.length}`);

        const pendingSingers = filteredSingers.filter(s => !this.processedSingers.has(String(s.id)));
        console.log(`目标歌手: ${filteredSingers.length}, 待同步全量: ${pendingSingers.length}`);

        if (pendingSingers.length === 0) {
            console.log("✅ 全量任务已全部完成！");
            return;
        }

        console.log(`🚀 开始全量爬取 (并发数: ${this.maxWorkers}) ...`);
        const startTime = Date.now();
        let completedCount = 0;

        await asyncPool(this.maxWorkers, pendingSingers, async (singer) => {
            const { id, name, songIds } = await this.fetchAllSongs(singer);
            if (songIds !== null) {
                this.saveSongs(id, songIds);
                this.totalSongs += songIds.length;
                this.markAsDone(id);
                completedCount++;

                const elapsed = (Date.now() - startTime) / 1000;
                const speed = (completedCount / elapsed).toFixed(2);
                console.log(`  进度: ${completedCount}/${pendingSingers.length} | 歌手: ${name} (${songIds.length}首) | 累计总数: ${this.totalSongs} | 速度: ${speed} 歌手/秒`);
            }
            // 防止单歌手请求频率过高
            await new Promise(r => setTimeout(r, 100 + Math.random() * 100));
        });

        const totalElapsed = (Date.now() - startTime) / 1000;
        console.log(`\n${'='.repeat(50)}`);
        console.log(`✅ 全量爬取完成！`);
        console.log(`🎵 累计获取全量歌曲ID: ${this.totalSongs}`);
        console.log(`⏱️ 总耗时: ${totalElapsed.toFixed(2)} 秒`);
        console.log(`📄 结果文件: ${this.outputFile}`);
    }
}

const crawler = new AllSongsCrawler();
crawler.run();
