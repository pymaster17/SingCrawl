/**
 * 歌曲元信息标签统计脚本
 * 
 * 功能：
 * 1. 读取 song-meta-*.jsonl 文件
 * 2. 统计所有 styleTags, bizTags, language 的可能值
 * 3. 输出统计结果到 dictionary/tag-language-stats.json
 */

const fs = require('fs');
const path = require('path');
const readline = require('readline');

class TagAnalyzer {
    constructor() {
        this.crawlerDir = path.resolve(__dirname, '..');
        this.resultsDir = path.resolve(this.crawlerDir, 'results');
        this.dictionaryDir = path.resolve(this.crawlerDir, 'dictionary');

        // 使用 Map 统计每个值的出现次数
        this.styleTags = new Map();
        this.bizTags = new Map();
        this.languages = new Map();

        this.stats = {
            totalSongs: 0,
            songsWithStyleTags: 0,
            songsWithBizTags: 0,
            songsWithLanguage: 0
        };

        // 加载 styleTag id -> name 映射表
        this.styleTagNameMap = this.loadStyleTagNameMap();
    }

    /**
     * 加载 musicStyleTree.json 并构建 id -> name 映射
     */
    loadStyleTagNameMap() {
        const styleTreePath = path.join(this.dictionaryDir, 'musicStyleTree.json');
        const nameMap = new Map();

        if (!fs.existsSync(styleTreePath)) {
            console.warn('⚠️ 未找到 musicStyleTree.json，将直接显示编号');
            return nameMap;
        }

        try {
            const styleTree = JSON.parse(fs.readFileSync(styleTreePath, 'utf-8'));

            // 递归遍历树形结构
            const traverse = (nodes) => {
                for (const node of nodes) {
                    if (node.id && node.name) {
                        nameMap.set(node.id, node.name);
                    }
                    if (node.children && Array.isArray(node.children)) {
                        traverse(node.children);
                    }
                }
            };

            traverse(styleTree);
            console.log(`📖 已加载 ${nameMap.size} 个 styleTag 名称映射`);
        } catch (e) {
            console.warn(`⚠️ 加载 musicStyleTree.json 失败: ${e.message}`);
        }

        return nameMap;
    }

    /**
     * 将 styleTag id 转换为名称
     */
    getStyleTagName(id) {
        const numId = typeof id === 'string' ? parseInt(id, 10) : id;
        return this.styleTagNameMap.get(numId) || String(id);
    }

    /**
     * 获取最新的 song-meta-*.jsonl 文件
     */
    getLatestMetaFile() {
        if (!fs.existsSync(this.resultsDir)) return null;

        const files = fs.readdirSync(this.resultsDir)
            .filter(f => f.startsWith('song-meta-') && f.endsWith('.jsonl'))
            .map(f => ({ name: f, time: fs.statSync(path.join(this.resultsDir, f)).mtimeMs }));

        if (files.length === 0) return null;
        return files.sort((a, b) => b.time - a.time)[0].name;
    }

    /**
     * 增加计数
     */
    incrementCount(map, key) {
        if (key && key !== 'None' && key !== '') {
            map.set(key, (map.get(key) || 0) + 1);
        }
    }

    /**
     * 逐行读取并处理 JSONL 文件（内存友好）
     */
    async processFile(filename) {
        const filePath = path.join(this.resultsDir, filename);
        console.log(`📂 正在分析文件: ${filename}`);
        console.log(`📍 文件路径: ${filePath}`);

        const fileStream = fs.createReadStream(filePath, { encoding: 'utf-8' });
        const rl = readline.createInterface({
            input: fileStream,
            crlfDelay: Infinity
        });

        for await (const line of rl) {
            if (!line.trim()) continue;

            try {
                const data = JSON.parse(line);
                this.stats.totalSongs++;

                // 处理 styleTags (数组)
                if (data.styleTags && Array.isArray(data.styleTags) && data.styleTags.length > 0) {
                    this.stats.songsWithStyleTags++;
                    data.styleTags.forEach(tag => this.incrementCount(this.styleTags, tag));
                }

                // 处理 bizTags (数组)
                if (data.bizTags && Array.isArray(data.bizTags) && data.bizTags.length > 0) {
                    this.stats.songsWithBizTags++;
                    data.bizTags.forEach(tag => this.incrementCount(this.bizTags, tag));
                }

                // 处理 language (字符串)
                if (data.language && data.language !== 'None') {
                    this.stats.songsWithLanguage++;
                    this.incrementCount(this.languages, data.language);
                }

                // 每处理 10000 行打印进度
                if (this.stats.totalSongs % 10000 === 0) {
                    process.stdout.write(`\r   已处理: ${this.stats.totalSongs} 条记录...`);
                }
            } catch (e) {
                // 忽略解析错误
            }
        }

        console.log(`\n✅ 处理完成！共 ${this.stats.totalSongs} 条记录`);
    }

    /**
     * 将 Map 转换为按计数降序排列的数组
     */
    sortMapByCount(map) {
        return Array.from(map.entries())
            .sort((a, b) => b[1] - a[1])
            .map(([value, count]) => ({ value, count }));
    }

    /**
     * 格式化输出结果
     */
    formatResults() {
        const styleTagsSorted = this.sortMapByCount(this.styleTags);
        const bizTagsSorted = this.sortMapByCount(this.bizTags);
        const languagesSorted = this.sortMapByCount(this.languages);

        const results = {
            summary: {
                totalSongs: this.stats.totalSongs,
                songsWithStyleTags: this.stats.songsWithStyleTags,
                songsWithBizTags: this.stats.songsWithBizTags,
                songsWithLanguage: this.stats.songsWithLanguage,
                uniqueStyleTagsCount: this.styleTags.size,
                uniqueBizTagsCount: this.bizTags.size,
                uniqueLanguagesCount: this.languages.size
            },
            styleTags: styleTagsSorted,
            bizTags: bizTagsSorted,
            languages: languagesSorted
        };

        return results;
    }

    /**
     * 打印到控制台
     */
    printResults(results) {
        console.log('\n' + '='.repeat(60));
        console.log('📊 统计结果');
        console.log('='.repeat(60));

        console.log('\n📈 总体统计:');
        console.log(`   - 总歌曲数: ${results.summary.totalSongs}`);
        console.log(`   - 有 styleTags 的歌曲: ${results.summary.songsWithStyleTags} (${(results.summary.songsWithStyleTags / results.summary.totalSongs * 100).toFixed(2)}%)`);
        console.log(`   - 有 bizTags 的歌曲: ${results.summary.songsWithBizTags} (${(results.summary.songsWithBizTags / results.summary.totalSongs * 100).toFixed(2)}%)`);
        console.log(`   - 有 language 的歌曲: ${results.summary.songsWithLanguage} (${(results.summary.songsWithLanguage / results.summary.totalSongs * 100).toFixed(2)}%)`);

        console.log('\n' + '-'.repeat(60));
        console.log(`🏷️  styleTags (共 ${results.summary.uniqueStyleTagsCount} 种):`);
        console.log('-'.repeat(60));
        results.styleTags.forEach(({ value, count }) => {
            const percentage = (count / results.summary.songsWithStyleTags * 100).toFixed(2);
            const name = this.getStyleTagName(value);
            const displayName = name !== String(value) ? `${name} (${value})` : String(value);
            console.log(`   ${displayName.padEnd(35)} : ${count.toString().padStart(6)} (${percentage}%)`);
        });

        console.log('\n' + '-'.repeat(60));
        console.log(`🔖 bizTags (共 ${results.summary.uniqueBizTagsCount} 种):`);
        console.log('-'.repeat(60));
        results.bizTags.forEach(({ value, count }) => {
            const percentage = (count / results.summary.songsWithBizTags * 100).toFixed(2);
            console.log(`   ${String(value).padEnd(30)} : ${count.toString().padStart(6)} (${percentage}%)`);
        });

        console.log('\n' + '-'.repeat(60));
        console.log(`🌐 language (共 ${results.summary.uniqueLanguagesCount} 种):`);
        console.log('-'.repeat(60));
        results.languages.forEach(({ value, count }) => {
            const percentage = (count / results.summary.songsWithLanguage * 100).toFixed(2);
            console.log(`   ${String(value).padEnd(30)} : ${count.toString().padStart(6)} (${percentage}%)`);
        });

        console.log('\n' + '='.repeat(60));
    }

    /**
     * 保存结果到文件
     */
    saveResults(results) {
        // 确保 dictionary 目录存在
        if (!fs.existsSync(this.dictionaryDir)) {
            fs.mkdirSync(this.dictionaryDir, { recursive: true });
        }

        const outputFile = path.join(this.dictionaryDir, 'tag-language-stats.json');
        fs.writeFileSync(outputFile, JSON.stringify(results, null, 2), 'utf-8');
        console.log(`\n💾 结果已保存到: ${outputFile}`);
    }

    /**
     * 运行分析
     */
    async run() {
        console.log('🔍 歌曲元信息标签统计工具');
        console.log('='.repeat(60));

        const metaFile = this.getLatestMetaFile();
        if (!metaFile) {
            console.error('❌ 未找到 song-meta-*.jsonl 文件');
            process.exit(1);
        }

        await this.processFile(metaFile);

        const results = this.formatResults();
        this.printResults(results);
        this.saveResults(results);
    }
}

// 运行
if (require.main === module) {
    const analyzer = new TagAnalyzer();
    analyzer.run().catch(console.error);
}

module.exports = TagAnalyzer;
