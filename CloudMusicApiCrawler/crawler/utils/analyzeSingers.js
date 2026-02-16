const fs = require('fs');
const path = require('path');

const RESULTS_DIR = path.resolve(__dirname, '../results');

function getLatestSingerFile() {
    if (!fs.existsSync(RESULTS_DIR)) return null;
    const files = fs.readdirSync(RESULTS_DIR)
        .filter(f => f.startsWith('singer-') && f.endsWith('.json'))
        .map(f => ({ name: f, time: fs.statSync(path.join(RESULTS_DIR, f)).mtimeMs }));
    if (files.length === 0) return null;
    return path.join(RESULTS_DIR, files.sort((a, b) => b.time - a.time)[0].name);
}

const INPUT_FILE = getLatestSingerFile() || path.resolve(RESULTS_DIR, 'singer-2026-01-04.json');

class SingerAnalyzer {
    constructor() {
        this.singers = [];
        this.stats = { S: 0, A: 0, B: 0, C: 0, Other: 0 };
    }

    loadSingers() {
        if (!fs.existsSync(INPUT_FILE)) {
            console.error(`❌ 输入文件不存在: ${INPUT_FILE}`);
            process.exit(1);
        }
        const lines = fs.readFileSync(INPUT_FILE, 'utf-8').split('\n');
        this.singers = lines
            .filter(line => line.trim())
            .map(line => JSON.parse(line));
        console.log(`✅ 加载了 ${this.singers.length} 名歌手`);
    }

    getTier(fansCnt) {
        if (fansCnt > 1000000) return 'S';
        if (fansCnt > 100000) return 'A';
        if (fansCnt > 10000) return 'B';
        if (fansCnt > 1000) return 'C';
        return 'Other';
    }

    async analyze() {
        this.loadSingers();

        this.stats = { S: 0, A: 0, B: 0, C: 0, Other: 0 };

        for (const singer of this.singers) {
            // 直接从文件中读取已经爬取好的 fansCnt (由 getAllSinger 写入)
            const fansCnt = singer.fansCnt || 0;
            const tier = this.getTier(fansCnt);
            this.stats[tier]++;
        }

        this.printFinalStats();
    }

    printFinalStats() {
        console.log(`\n${'='.repeat(40)}`);
        console.log(`📊 歌手质量等级分布统计 (基于爬取数据)`);
        console.log('='.repeat(40));
        console.log(`S级 (粉丝 > 100万):  ${String(this.stats.S).padEnd(6)}`);
        console.log(`A级 (粉丝 > 10万):   ${String(this.stats.A).padEnd(6)}`);
        console.log(`B级 (粉丝 > 1万):    ${String(this.stats.B).padEnd(6)}`);
        console.log(`C级 (粉丝 > 1000):   ${String(this.stats.C).padEnd(6)}`);
        console.log(`其他 (粉丝 <= 1000): ${String(this.stats.Other).padEnd(6)}`);
        console.log('-'.repeat(40));
        console.log(`总计:               ${this.singers.length}`);
        console.log('='.repeat(40));
    }
}

const analyzer = new SingerAnalyzer();
analyzer.analyze();
