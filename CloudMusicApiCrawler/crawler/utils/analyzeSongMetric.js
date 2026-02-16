const fs = require('fs');
const path = require('path');
const api = require('./api');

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

class SongMetricAnalyzer {
    constructor(sampleRate = 0.01, maxWorkers = 10) {
        this.sampleRate = sampleRate;
        this.maxWorkers = maxWorkers;
        this.results = new Map(); // id -> { count: number, pop: number }
        this.resultsDir = path.resolve(__dirname, '../results');
    }

    /**
     * 查找最新的缓存统计文件
     */
    getLatestCacheFile() {
        if (!fs.existsSync(this.resultsDir)) return null;

        const files = fs.readdirSync(this.resultsDir)
            .filter(f => f.startsWith('song-metrics-stats-') && f.endsWith('.json'))
            .map(f => ({ name: f, time: fs.statSync(path.join(this.resultsDir, f)).mtimeMs }));

        if (files.length === 0) return null;
        return files.sort((a, b) => b.time - a.time)[0].name;
    }

    /**
     * 加载缓存数据
     */
    loadCache(cacheFile) {
        const filePath = path.join(this.resultsDir, cacheFile);
        console.log(`📦 检测到缓存文件: ${cacheFile}`);
        console.log(`📖 正在加载缓存数据...`);

        try {
            const data = JSON.parse(fs.readFileSync(filePath, 'utf-8'));
            console.log(`✅ 缓存加载成功`);
            console.log(`   - 采样率: ${(data.sampleRate * 100).toFixed(1)}%`);
            console.log(`   - 总歌曲数: ${data.totalSongsInPool.toLocaleString()}`);
            console.log(`   - 采样数量: ${data.sampleSize.toLocaleString()}`);
            console.log(`   - 生成时间: ${data.timestamp}`);

            // 恢复 results Map
            data.results.forEach(r => {
                this.results.set(r.id, { count: r.count, pop: r.pop });
            });

            return true;
        } catch (e) {
            console.error(`❌ 缓存加载失败: ${e.message}`);
            return false;
        }
    }

    getLatestSongFile() {
        if (!fs.existsSync(this.resultsDir)) return null;

        const files = fs.readdirSync(this.resultsDir)
            .filter(f => f.startsWith('all-songs-') && f.endsWith('.json'))
            .map(f => ({ name: f, time: fs.statSync(path.join(this.resultsDir, f)).mtimeMs }));

        if (files.length === 0) return null;
        return files.sort((a, b) => b.time - a.time)[0].name;
    }

    loadSongs(songFile) {
        console.log(`📖 正在加载歌曲列表: ${songFile}...`);
        const resultsDir = path.resolve(__dirname, '../results');
        const filePath = path.join(resultsDir, songFile);
        const lines = fs.readFileSync(filePath, 'utf-8').split('\n').filter(l => l.trim());

        const allSongIds = new Set();
        for (const line of lines) {
            try {
                const data = JSON.parse(line);
                for (const singerId in data) {
                    data[singerId].forEach(id => allSongIds.add(String(id)));
                }
            } catch (e) {
                // ignore
            }
        }

        const songArray = Array.from(allSongIds);
        console.log(`✅ 共加载 ${songArray.length} 首唯一歌曲`);
        return songArray;
    }

    sample(songs) {
        const sampleSize = Math.floor(songs.length * this.sampleRate);
        console.log(`🎲 随机采样 ${this.sampleRate * 100}%: 目标数量 ${sampleSize}`);

        // Fisher-Yates shuffle
        for (let i = songs.length - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            [songs[i], songs[j]] = [songs[j], songs[i]];
        }

        return songs.slice(0, sampleSize);
    }

    async fetchRedCounts(songIds) {
        console.log(`🚀 开始请求红心数量 (并发数: ${this.maxWorkers})...`);
        const startTime = Date.now();
        let completed = 0;
        const total = songIds.length;

        await asyncPool(this.maxWorkers, songIds, async (id) => {
            try {
                const result = await api.song_red_count({ id });
                if (result.body.code === 200 && result.body.data) {
                    const count = result.body.data.count || 0;
                    this.results.set(id, { count, pop: 0 });
                } else {
                    console.warn(`  ⚠️ [${id}] 红心请求异常: ${result.body.code}`);
                }
            } catch (e) {
                console.error(`  ❌ [${id}] 红心请求失败: ${e.message}`);
            }

            completed++;
            if (completed % 100 === 0 || completed === total) {
                const elapsed = (Date.now() - startTime) / 1000;
                const speed = (completed / elapsed).toFixed(2);
                console.log(`  [红心] 进度: ${completed}/${total} | 速度: ${speed} 首/秒`);
            }

            await new Promise(r => setTimeout(r, 30));
        });
    }

    async fetchPopValues(songIds) {
        console.log(`🚀 开始批量获取 pop 值 (每批 500 首)...`);
        const startTime = Date.now();
        const batchSize = 500;
        let completed = 0;
        const total = songIds.length;

        for (let i = 0; i < songIds.length; i += batchSize) {
            const batch = songIds.slice(i, i + batchSize);
            try {
                const result = await api.song_detail({ ids: batch.join(',') });
                if (result.body.code === 200) {
                    const songs = result.body.songs || [];
                    songs.forEach(s => {
                        const id = String(s.id);
                        if (this.results.has(id)) {
                            this.results.get(id).pop = s.pop || 0;
                        }
                    });
                } else {
                    console.warn(`  ⚠️ 批量详情请求异常: ${result.body.code}`);
                }
            } catch (e) {
                console.error(`  ❌ 批量详情请求失败: ${e.message}`);
            }

            completed += batch.length;
            const elapsed = (Date.now() - startTime) / 1000;
            const speed = (completed / elapsed).toFixed(2);
            console.log(`  [详情] 进度: ${completed}/${total} | 速度: ${speed} 首/秒`);

            await new Promise(r => setTimeout(r, 200));
        }
    }

    printStats() {
        const data = Array.from(this.results.values());
        if (data.length === 0) {
            console.log("❌ 没有获取到任何数据");
            return;
        }

        // 统计红心 (细分 1-999 区间)
        this.printMetricStats('红心 (Hearts)', data.map(r => r.count), [
            { label: '0', range: [0, 0] },
            { label: '1 - 9', range: [1, 9] },
            { label: '10 - 49', range: [10, 49] },
            { label: '50 - 99', range: [50, 99] },
            { label: '100 - 299', range: [100, 299] },
            { label: '300 - 499', range: [300, 499] },
            { label: '500 - 999', range: [500, 999] },
            { label: '1k - 9.9k', range: [1000, 9999] },
            { label: '10k - 99.9k', range: [10000, 99999] },
            { label: '100k+', range: [100000, Infinity] }
        ]);

        // 统计 POP (细分 0-19 区间)
        this.printMetricStats('热度 (POP)', data.map(r => r.pop), [
            { label: '0', range: [0, 0] },
            { label: '1 - 4', range: [1, 4] },
            { label: '5 - 9', range: [5, 9] },
            { label: '10 - 14', range: [10, 14] },
            { label: '15 - 19', range: [15, 19] },
            { label: '20 - 39', range: [20, 39] },
            { label: '40 - 59', range: [40, 59] },
            { label: '60 - 79', range: [60, 79] },
            { label: '80 - 89', range: [80, 89] },
            { label: '90 - 100', range: [90, 100] }
        ]);
    }

    printMetricStats(title, values, distribution) {
        values.sort((a, b) => a - b);
        const sum = values.reduce((a, b) => a + b, 0);
        const avg = sum / values.length;
        const min = values[0];
        const max = values[values.length - 1];
        const median = values[Math.floor(values.length / 2)];

        console.log(`\n${'='.repeat(60)}`);
        console.log(`📊 ${title} 分布统计 (采样数: ${values.length})`);
        console.log('='.repeat(60));
        console.log(`最小值:   ${min.toLocaleString().padEnd(15)} 最大值:   ${max.toLocaleString()}`);
        console.log(`平均值:   ${avg.toFixed(2).padEnd(15)} 中位数:   ${median.toLocaleString()}`);
        console.log('-'.repeat(60));

        distribution.forEach(d => {
            const count = values.filter(v => v >= d.range[0] && v <= d.range[1]).length;
            const percentage = ((count / values.length) * 100).toFixed(2);
            const bar = '█'.repeat(Math.round(percentage / 2));
            console.log(`${d.label.padEnd(15)}: ${String(count).padStart(6)} (${percentage}%) ${bar}`);
        });
        console.log(`${'='.repeat(60)}\n`);
    }

    async run() {
        // 检查是否存在缓存
        const cacheFile = this.getLatestCacheFile();
        if (cacheFile) {
            const loaded = this.loadCache(cacheFile);
            if (loaded) {
                console.log(`\n🔄 使用缓存数据进行统计分析...\n`);
                this.printStats();
                return;
            }
        }

        console.log(`\n📡 未找到缓存，开始从 API 获取数据...\n`);

        const songFile = this.getLatestSongFile();
        if (!songFile) {
            console.error("❌ 未找到 all-songs-*.json 文件");
            return;
        }

        const allSongs = this.loadSongs(songFile);
        if (allSongs.length === 0) return;

        const sampledSongs = this.sample(allSongs);

        // 顺序执行两波获取
        await this.fetchRedCounts(sampledSongs);
        await this.fetchPopValues(sampledSongs);

        this.printStats();

        const dateStr = new Date().toISOString().split('T')[0];
        if (!fs.existsSync(this.resultsDir)) fs.mkdirSync(this.resultsDir, { recursive: true });
        const resultFile = path.join(this.resultsDir, `song-metrics-stats-${dateStr}.json`);
        fs.writeFileSync(resultFile, JSON.stringify({
            timestamp: new Date().toISOString(),
            sampleRate: this.sampleRate,
            totalSongsInPool: allSongs.length,
            sampleSize: sampledSongs.length,
            results: Array.from(this.results.entries()).map(([id, metrics]) => ({ id, ...metrics }))
        }, null, 2));
        console.log(`📄 详细数据已保存至: ${resultFile}`);
    }
}

// For test, use 0.001 instead of 0.01
const isTest = process.argv.includes('--test');
const rate = isTest ? 0.001 : 0.01;
const workers = 10;
const analyzer = new SongMetricAnalyzer(rate, workers);
analyzer.run();

