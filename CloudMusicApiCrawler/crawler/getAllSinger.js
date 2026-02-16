const fs = require('fs');
const path = require('path');
const api = require('./utils/api');

/**
 * 歌手爬取器 - 基于 NeteaseCloudMusicApi
 */
class SingerCrawler {
    constructor(configFile = './config/singerConfig.json') {
        this.configFile = path.resolve(__dirname, configFile);
        this.resultsDir = path.resolve(__dirname, 'results');
        if (!fs.existsSync(this.resultsDir)) fs.mkdirSync(this.resultsDir, { recursive: true });

        this.cacheFile = path.resolve(this.resultsDir, 'metadata_cache.json');
        this.stats = {};
        this.seenIds = new Set();
        this.cache = {};

        const dateStr = new Date().toISOString().split('T')[0];
        this.outputFile = path.resolve(this.resultsDir, `singer-${dateStr}.json`);

        this.loadConfig();
        this.loadCache();
        this.loadHistory();
    }

    loadConfig() {
        try {
            const config = JSON.parse(fs.readFileSync(this.configFile, 'utf-8'));
            this.config = config;
            this.areas = config.areas || {};
            this.types = config.types || {};
            console.log(`✅ 加载配置完成，共 ${Object.keys(this.areas).length} 个地区 × ${Object.keys(this.types).length} 个分类`);
        } catch (e) {
            console.error(`❌ 加载配置失败: ${e.message}`);
            this.config = {};
            this.areas = {};
            this.types = {};
        }
    }

    loadCache() {
        if (fs.existsSync(this.cacheFile)) {
            try {
                this.cache = JSON.parse(fs.readFileSync(this.cacheFile, 'utf-8'));
                console.log(`✅ 加载了 ${Object.keys(this.cache).length} 条粉丝数缓存`);
            } catch (e) {
                console.warn(`⚠️ 缓存文件读取失败: ${e.message}`);
            }
        }
    }

    saveCache() {
        try {
            fs.writeFileSync(this.cacheFile, JSON.stringify(this.cache, null, 2), 'utf-8');
        } catch (e) {
            console.error(`❌ 保存缓存失败: ${e.message}`);
        }
    }

    loadHistory() {
        if (fs.existsSync(this.outputFile)) {
            console.log(`发现已有文件 ${this.outputFile}，正在加载历史数据...`);
            const lines = fs.readFileSync(this.outputFile, 'utf-8').split('\n');
            for (const line of lines) {
                if (!line.trim()) continue;
                try {
                    const item = JSON.parse(line);
                    this.seenIds.add(String(item.id));
                    const statsKey = `${item.area}-${item.type}`;
                    this.stats[statsKey] = (this.stats[statsKey] || 0) + 1;
                } catch (e) { }
            }
            console.log(`已加载 ${this.seenIds.size} 个历史 ID`);
        }
    }

    async getArtistList(type, area, initial = -1, limit = 100, offset = 0) {
        try {
            const result = await api.artist_list({
                type: String(type),
                area: String(area),
                initial: initial === -1 ? '' : (initial === 0 ? '0' : String.fromCharCode(initial)),
                limit,
                offset
            });
            if (result.body.code === 200) {
                return result.body.artists || [];
            }
        } catch (e) {
            console.error(`  ❌ 请求失败: ${e.message}`);
        }
        return [];
    }

    /**
     * 并发获取一批歌手的粉丝数
     */
    async fetchFansCounts(artists) {
        const CONCURRENCY = 5;
        let index = 0;
        const results = {};

        const worker = async () => {
            while (index < artists.length) {
                const artist = artists[index++];
                if (!artist) break;

                const sid = String(artist.id);
                if (this.cache[sid]) {
                    results[sid] = this.cache[sid].fansCnt;
                    continue;
                }

                try {
                    const res = await api.artist_follow_count({ id: sid });
                    if (res.body.code === 200) {
                        const fansCnt = res.body.data.fansCnt;
                        results[sid] = fansCnt;
                        this.cache[sid] = {
                            name: artist.name,
                            fansCnt,
                            timestamp: Date.now()
                        };
                    }
                } catch (e) {
                    console.error(`  ⚠️ 获取粉丝数失败 [${artist.name}]: ${e.message}`);
                    results[sid] = 0;
                }
                await new Promise(r => setTimeout(r, 100 + Math.random() * 200));
            }
        };

        const workers = Array(CONCURRENCY).fill(null).map(() => worker());
        await Promise.all(workers);
        return results;
    }

    async saveArtist(artists, areaName, typeName) {
        const newArtists = artists.filter(a => !this.seenIds.has(String(a.id)));
        if (newArtists.length === 0) return 0;

        const fansMap = await this.fetchFansCounts(newArtists);

        const newItems = newArtists.map(artist => {
            const sid = String(artist.id);
            this.seenIds.add(sid);
            const statsKey = `${areaName}-${typeName}`;
            this.stats[statsKey] = (this.stats[statsKey] || 0) + 1;
            return {
                id: sid,
                name: artist.name,
                area: areaName,
                type: typeName,
                fansCnt: fansMap[sid] || 0
            };
        });

        const data = newItems.map(item => JSON.stringify(item)).join('\n') + '\n';
        fs.appendFileSync(this.outputFile, data, 'utf-8');
        this.saveCache();

        return newItems.length;
    }

    async crawlCategory(areaCode, areaName, typeCode, typeName, hotLimit = 1000, initialLimit = 100) {
        console.log(`\n${'='.repeat(50)}`);
        console.log(`开始爬取: ${areaName} / ${typeName}`);
        console.log('='.repeat(50));

        const initials = [-1, ...Array.from({ length: 26 }, (_, i) => i + 65), 0];

        for (const initial of initials) {
            const isHot = initial === -1;
            const initialName = isHot ? "热门" : (initial === 0 ? "其他" : String.fromCharCode(initial));
            let offset = 0;
            let hasMore = true;
            const limit = 100;
            let totalInInitial = 0;

            const maxOffset = isHot ? hotLimit : initialLimit;

            while (hasMore) {
                const artists = await this.getArtistList(typeCode, areaCode, initial, limit, offset);

                if (artists.length === 0) {
                    hasMore = false;
                    break;
                }

                const savedCount = await this.saveArtist(artists, areaName, typeName);
                totalInInitial += savedCount;

                console.log(`  [${initialName}] Offset:${offset.toString().padEnd(4)} -> 获取:${artists.length} -> 新增:${savedCount}`);

                if (artists.length < limit || offset + limit >= maxOffset) {
                    hasMore = false;
                } else {
                    offset += limit;
                    await new Promise(r => setTimeout(r, 300));
                }
            }

            if (totalInInitial > 0) {
                console.log(`  ✅ [${initialName}] 抓取完毕，共新增 ${totalInInitial} 位歌手`);
            }
        }
    }

    printStats() {
        console.log(`\n${'='.repeat(50)}`);
        console.log(`📊 爬取结果统计`);
        console.log('='.repeat(50));
        Object.entries(this.stats)
            .sort((a, b) => b[1] - a[1])
            .forEach(([cat, count]) => {
                console.log(`${cat.padEnd(20)} | ${count}`);
            });
        console.log('-'.repeat(35));
        console.log(`${'总计'.padEnd(20)} | ${this.seenIds.size}`);
        console.log('='.repeat(50));
    }

    async run() {
        console.log(`爬虫启动，结果将保存至: ${this.outputFile}`);
        const hotLimit = this.config.hotLimit || 1000;
        const initialLimit = this.config.initialLimit || 100;

        for (const [areaCode, areaName] of Object.entries(this.areas)) {
            for (const [typeCode, typeName] of Object.entries(this.types)) {
                await this.crawlCategory(areaCode, areaName, typeCode, typeName, hotLimit, initialLimit);
            }
        }
        this.printStats();
        console.log(`✅ 全量爬取完成！`);
    }
}

const crawler = new SingerCrawler();
crawler.run();
