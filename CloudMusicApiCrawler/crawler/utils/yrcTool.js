/**
 * YRC 歌词转换工具
 * 
 * 功能：将 song-meta-*.jsonl 中的 yrc 字段内容转换为易读的 LRC 格式或纯文本格式
 */

const fs = require('fs');
const path = require('path');
const readline = require('readline');

/**
 * 将毫秒转换为 [mm:ss.ms] 格式
 */
function formatTime(ms) {
    const minutes = Math.floor(ms / 60000);
    const seconds = Math.floor((ms % 60000) / 1000);
    const milliseconds = ms % 1000;
    return `[${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}.${milliseconds.toString().padStart(3, '0')}]`;
}

/**
 * 解析 YRC 内容
 * @param {string} yrcText 
 * @param {boolean} plainText 是否只输出纯文本
 * @returns {string}
 */
function parseYrc(yrcText, plainText = false) {
    if (!yrcText || yrcText === 'None') return '(无歌词内容)';

    const lines = yrcText.split('\n').map(l => l.trim()).filter(Boolean);
    const result = [];

    for (const line of lines) {
        if (line.startsWith('{')) {
            // 处理 JSON 元数据行 (作词/作曲等)
            try {
                const data = JSON.parse(line);
                const timePrefix = plainText ? '' : formatTime(data.t || 0) + ' ';
                const content = data.c.map(item => item.tx).join('');
                result.push(timePrefix + content);
            } catch (e) {
                // 解析失败则跳过
            }
        } else if (line.startsWith('[')) {
            // 处理逐字歌词行
            // 格式: [行开始时间,持续时间](字1开始时间,持续时间,0)字1...

            // 1. 提取行时间
            const lineTimeMatch = line.match(/^\[(\d+),\d+\]/);
            const lineTime = lineTimeMatch ? parseInt(lineTimeMatch[1], 10) : 0;
            const timePrefix = plainText ? '' : formatTime(lineTime) + ' ';

            // 2. 去除字级时间标签 (xxxx,xxxx,0)
            const cleanContent = line.replace(/\[\d+,\d+\]/g, '') // 移除行时间
                .replace(/\(\d+,\d+,\d+\)/g, '') // 移除字时间
                .trim();

            if (cleanContent) {
                result.push(timePrefix + cleanContent);
            }
        }
    }

    return result.join('\n');
}

/**
 * 获取最新的 song-meta 文件
 */
function getLatestMetaFile() {
    const resultsDir = path.resolve(__dirname, '../results');
    if (!fs.existsSync(resultsDir)) return null;

    const files = fs.readdirSync(resultsDir)
        .filter(f => f.startsWith('song-meta-') && f.endsWith('.jsonl'))
        .map(f => ({ name: f, time: fs.statSync(path.join(resultsDir, f)).mtimeMs }));

    if (files.length === 0) return null;
    return path.join(resultsDir, files.sort((a, b) => b.time - a.time)[0].name);
}

// === CLI 逻辑 ===
async function main() {
    const args = process.argv.slice(2);
    const songId = args.find(arg => !arg.startsWith('--'));
    const isPlainText = args.includes('--plain');

    if (!songId) {
        console.log('用法: node crawler/utils/yrcTool.js [songId] [--plain]');
        console.log('示例: node crawler/utils/yrcTool.js 123456');
        console.log('      node crawler/utils/yrcTool.js 123456 --plain');
        return;
    }

    const metaFile = getLatestMetaFile();
    if (!metaFile) {
        console.error('❌ 未找到数据文件');
        return;
    }

    console.log(`🔍 正在从 ${path.basename(metaFile)} 中查找歌曲 ID: ${songId}...`);

    const rl = readline.createInterface({
        input: fs.createReadStream(metaFile),
        crlfDelay: Infinity
    });

    let found = false;
    for await (const line of rl) {
        const song = JSON.parse(line);
        if (String(song.id) === String(songId)) {
            found = true;
            console.log('\n' + '='.repeat(40));
            console.log(`歌曲: ${song.name} (ID: ${song.id})`);
            console.log('='.repeat(40) + '\n');

            const formatted = parseYrc(song.yrc, isPlainText);
            console.log(formatted);
            console.log('\n' + '='.repeat(40));
            break;
        }
    }

    if (!found) {
        console.log('❌ 未找到该歌曲。');
    }
}

if (require.main === module) {
    main().catch(console.error);
}
