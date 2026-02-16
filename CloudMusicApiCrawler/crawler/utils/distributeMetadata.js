/**
 * 元数据分发脚本
 * 
 * 功能：根据 download_history.json 中记录的成功下载歌曲，
 * 将对应的元信息从 song-meta-*.jsonl 中提取并分发到每个歌曲文件夹中，
 * 与音频文件放在同一路径下，命名为 metadata.json。
 * 
 * 用法: node crawler/utils/distributeMetadata.js
 */

const fs = require('fs');
const path = require('path');
const readline = require('readline');

// === 配置 ===
const configPath = path.resolve(__dirname, '../config/audioConfig.json');
const userConfig = JSON.parse(fs.readFileSync(configPath, 'utf-8'));

const CONFIG = {
    OUTPUT_ROOT: path.resolve(__dirname, '..', userConfig.outputRoot || 'cloudmusic'),
    HISTORY_FILE: path.resolve(__dirname, '../results', 'download_history.json'),
    RESULTS_DIR: path.resolve(__dirname, '../results'),
    // 是否覆盖已存在的 metadata.json
    OVERWRITE_EXISTING: true,
    // 是否输出详细日志
    VERBOSE: false
};

/**
 * 加载下载历史记录
 * @returns {Object} 下载成功的歌曲 ID 映射
 */
function loadDownloadHistory() {
    if (!fs.existsSync(CONFIG.HISTORY_FILE)) {
        console.error('❌ 下载历史文件不存在:', CONFIG.HISTORY_FILE);
        return {};
    }
    try {
        const data = JSON.parse(fs.readFileSync(CONFIG.HISTORY_FILE, 'utf-8'));
        console.log(`📖 已加载下载历史: ${Object.keys(data).length} 首歌曲`);
        return data;
    } catch (e) {
        console.error('❌ 解析下载历史文件失败:', e.message);
        return {};
    }
}

/**
 * 获取最新的 song-meta JSONL 文件
 * @returns {string|null} 文件路径
 */
function getLatestMetaFile() {
    if (!fs.existsSync(CONFIG.RESULTS_DIR)) {
        console.error('❌ results 目录不存在:', CONFIG.RESULTS_DIR);
        return null;
    }

    const files = fs.readdirSync(CONFIG.RESULTS_DIR)
        .filter(f => f.startsWith('song-meta-') && f.endsWith('.jsonl'))
        .map(f => ({
            name: f,
            path: path.join(CONFIG.RESULTS_DIR, f),
            time: fs.statSync(path.join(CONFIG.RESULTS_DIR, f)).mtimeMs
        }));

    if (files.length === 0) {
        console.error('❌ 未找到 song-meta-*.jsonl 文件');
        return null;
    }

    // 按修改时间排序，返回最新的
    files.sort((a, b) => b.time - a.time);
    console.log(`📖 使用元数据文件: ${files[0].name}`);
    return files[0].path;
}

/**
 * 构建歌曲 ID 到元数据的映射（流式读取）
 * @param {string} metaFilePath JSONL 文件路径
 * @param {Set<string>} targetIds 需要提取的歌曲 ID 集合
 * @returns {Promise<Map<string, Object>>} 歌曲 ID 到元数据的映射
 */
async function buildMetadataMap(metaFilePath, targetIds) {
    const metaMap = new Map();

    const rl = readline.createInterface({
        input: fs.createReadStream(metaFilePath),
        crlfDelay: Infinity
    });

    let lineCount = 0;
    let matchCount = 0;

    for await (const line of rl) {
        if (!line.trim()) continue;
        lineCount++;

        try {
            const data = JSON.parse(line);
            const songId = String(data.id);

            if (targetIds.has(songId)) {
                metaMap.set(songId, data);
                matchCount++;

                // 如果已找到所有目标，提前结束
                if (matchCount >= targetIds.size) {
                    break;
                }
            }
        } catch (e) {
            // 跳过解析失败的行
            if (CONFIG.VERBOSE) {
                console.warn(`  ⚠️ 第 ${lineCount} 行解析失败: ${e.message}`);
            }
        }
    }

    console.log(`  📊 扫描行数: ${lineCount}, 匹配歌曲: ${matchCount}`);
    return metaMap;
}

/**
 * 预先构建歌曲 ID 到文件夹路径的映射
 * @returns {Map<string, string>} 歌曲 ID 到文件夹路径的映射
 */
function buildFolderMap() {
    const folderMap = new Map();

    if (!fs.existsSync(CONFIG.OUTPUT_ROOT)) {
        console.error('❌ 输出目录不存在:', CONFIG.OUTPUT_ROOT);
        return folderMap;
    }

    console.log('📂 正在扫描歌曲文件夹...');
    const entries = fs.readdirSync(CONFIG.OUTPUT_ROOT, { withFileTypes: true });

    for (const entry of entries) {
        if (entry.isDirectory()) {
            // 歌曲文件夹格式: {songId}_{artistName} - {songName}
            const underscoreIndex = entry.name.indexOf('_');
            if (underscoreIndex > 0) {
                const songId = entry.name.substring(0, underscoreIndex);
                folderMap.set(songId, path.join(CONFIG.OUTPUT_ROOT, entry.name));
            }
        }
    }

    console.log(`  📊 找到 ${folderMap.size} 个歌曲文件夹`);
    return folderMap;
}
/**
 * 将元数据写入歌曲文件夹
 * @param {string} folderPath 歌曲文件夹路径
 * @param {Object} metadata 歌曲元数据
 * @returns {boolean} 是否成功写入
 */
function writeMetadata(folderPath, metadata) {
    const metadataPath = path.join(folderPath, 'metadata.json');

    // 检查是否已存在
    if (fs.existsSync(metadataPath) && !CONFIG.OVERWRITE_EXISTING) {
        return false; // 跳过已存在的
    }

    try {
        fs.writeFileSync(
            metadataPath,
            JSON.stringify(metadata, null, 2),
            'utf-8'
        );
        return true;
    } catch (e) {
        console.error(`  ❌ 写入失败 [${metadata.id}]: ${e.message}`);
        return false;
    }
}

/**
 * 主函数
 */
async function main() {
    console.log('\n' + '='.repeat(60));
    console.log('🎵 元数据分发工具');
    console.log('='.repeat(60) + '\n');

    // 1. 加载下载历史
    const downloadHistory = loadDownloadHistory();
    const successfulIds = new Set(Object.keys(downloadHistory));

    if (successfulIds.size === 0) {
        console.log('⚠️ 没有找到成功下载的歌曲记录');
        return;
    }

    // 2. 获取最新的元数据文件
    const metaFilePath = getLatestMetaFile();
    if (!metaFilePath) {
        return;
    }

    // 3. 构建元数据映射
    console.log('\n📦 正在读取元数据...');
    const metaMap = await buildMetadataMap(metaFilePath, successfulIds);

    if (metaMap.size === 0) {
        console.log('⚠️ 未找到匹配的元数据');
        return;
    }

    // 4. 预加载歌曲文件夹映射
    const folderMap = buildFolderMap();
    if (folderMap.size === 0) {
        console.log('⚠️ 未找到任何歌曲文件夹');
        return;
    }

    // 5. 分发元数据到各个歌曲文件夹
    console.log('\n📤 正在分发元数据...');

    let successCount = 0;
    let skipCount = 0;
    let notFoundCount = 0;
    let errorCount = 0;

    for (const [songId, metadata] of metaMap) {
        const folderPath = folderMap.get(songId);

        if (!folderPath) {
            notFoundCount++;
            if (CONFIG.VERBOSE) {
                console.log(`  ⚠️ 未找到文件夹: ${songId}`);
            }
            continue;
        }

        const metadataPath = path.join(folderPath, 'metadata.json');

        // 检查是否已存在
        if (fs.existsSync(metadataPath) && !CONFIG.OVERWRITE_EXISTING) {
            skipCount++;
            if (CONFIG.VERBOSE) {
                console.log(`  ⏭️ 已存在，跳过: ${songId}`);
            }
            continue;
        }

        // 写入元数据
        if (writeMetadata(folderPath, metadata)) {
            successCount++;
            if (CONFIG.VERBOSE || successCount % 1000 === 0) {
                console.log(`  ✓ [${successCount}] ${metadata.name || songId}`);
            }
        } else {
            errorCount++;
        }
    }

    // 6. 输出统计结果
    console.log('\n' + '='.repeat(60));
    console.log('✅ 分发完成!');
    console.log(`  📊 下载历史中的歌曲: ${successfulIds.size}`);
    console.log(`  📊 找到元数据的歌曲: ${metaMap.size}`);
    console.log(`  ✓ 成功写入: ${successCount}`);
    console.log(`  ⏭️ 已存在跳过: ${skipCount}`);
    console.log(`  ⚠️ 未找到文件夹: ${notFoundCount}`);
    if (errorCount > 0) {
        console.log(`  ❌ 写入失败: ${errorCount}`);
    }
    console.log('='.repeat(60) + '\n');
}

// 运行主函数
main().catch(console.error);
