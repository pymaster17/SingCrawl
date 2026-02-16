/**
 * 数据集验证工具
 * 
 * 功能：验证数据集中每个歌曲文件夹是否完整，检查：
 * 1. 是否存在音频文件 (audio.mp3, audio.flac 等)
 * 2. 是否存在 metadata.json
 * 3. 文件大小是否过小（可能损坏）
 * 
 * 用法: node crawler/utils/validateDataset.js
 */

const fs = require('fs');
const path = require('path');

// === 配置 ===
const configPath = path.resolve(__dirname, '../config/audioConfig.json');
const userConfig = JSON.parse(fs.readFileSync(configPath, 'utf-8'));

const CONFIG = {
    OUTPUT_ROOT: path.resolve(__dirname, '..', userConfig.outputRoot || 'cloudmusic'),
    // 音频文件最小大小 (bytes) - 小于此值视为损坏
    MIN_AUDIO_SIZE: 50 * 1024,  // 50KB
    // 元数据文件最小大小 (bytes)
    MIN_METADATA_SIZE: 100,     // 100 bytes
    // 支持的音频格式
    AUDIO_EXTENSIONS: ['.mp3', '.flac', '.m4a', '.wav', '.ogg', '.aac'],
    // 是否输出详细日志
    VERBOSE: false,
    // 是否输出问题文件夹列表到文件
    EXPORT_ISSUES: true,
    ISSUES_FILE: path.resolve(__dirname, '../results', 'validation_issues.json')
};

/**
 * 验证结果统计
 */
class ValidationStats {
    constructor() {
        this.total = 0;
        this.valid = 0;
        this.totalDuration = 0;
        this.issues = {
            missingAudio: [],
            missingMetadata: [],
            smallAudio: [],
            smallMetadata: [],
            emptyFolder: []
        };
    }

    get totalIssues() {
        return Object.values(this.issues).reduce((sum, arr) => sum + arr.length, 0);
    }
}

/**
 * 查找文件夹中的音频文件
 * @param {string} folderPath 文件夹路径
 * @returns {object|null} 音频文件信息 {name, path, size} 或 null
 */
function findAudioFile(folderPath) {
    try {
        const files = fs.readdirSync(folderPath);

        for (const file of files) {
            const ext = path.extname(file).toLowerCase();
            if (CONFIG.AUDIO_EXTENSIONS.includes(ext) || file.startsWith('audio.')) {
                const filePath = path.join(folderPath, file);
                const stats = fs.statSync(filePath);
                if (stats.isFile()) {
                    return {
                        name: file,
                        path: filePath,
                        size: stats.size
                    };
                }
            }
        }
    } catch (e) {
        // 忽略错误
    }
    return null;
}

/**
 * 获取文件信息
 * @param {string} filePath 文件路径
 * @returns {object|null} 文件信息 {path, size} 或 null
 */
function getFileInfo(filePath) {
    try {
        if (fs.existsSync(filePath)) {
            const stats = fs.statSync(filePath);
            if (stats.isFile()) {
                return {
                    path: filePath,
                    size: stats.size
                };
            }
        }
    } catch (e) {
        // 忽略错误
    }
    return null;
}

/**
 * 格式化文件大小
 * @param {number} bytes 字节数
 * @returns {string} 格式化后的大小
 */
function formatSize(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/**
 * 格式化时长
 * @param {number} ms 毫秒
 * @returns {string} 格式化后的时长 (HH:MM:SS)
 */
function formatDuration(ms) {
    const totalSeconds = Math.floor(ms / 1000);
    const hours = Math.floor(totalSeconds / 3600);
    const minutes = Math.floor((totalSeconds % 3600) / 60);
    const seconds = totalSeconds % 60;
    return `${hours}h ${minutes}m ${seconds}s`;
}

/**
 * 验证单个歌曲文件夹
 * @param {string} folderPath 文件夹路径
 * @param {string} folderName 文件夹名称
 * @param {ValidationStats} stats 统计对象
 */
function validateFolder(folderPath, folderName, stats) {
    stats.total++;

    const issues = [];

    // 检查音频文件
    const audioFile = findAudioFile(folderPath);
    if (!audioFile) {
        issues.push('缺少音频文件');
        stats.issues.missingAudio.push({
            folder: folderName,
            path: folderPath
        });
    } else if (audioFile.size < CONFIG.MIN_AUDIO_SIZE) {
        issues.push(`音频文件过小 (${formatSize(audioFile.size)})`);
        stats.issues.smallAudio.push({
            folder: folderName,
            path: folderPath,
            file: audioFile.name,
            size: audioFile.size,
            sizeStr: formatSize(audioFile.size)
        });
    }

    // 检查元数据文件
    // 检查元数据文件
    const metadataPath = path.join(folderPath, 'metadata.json');
    const metadataFile = getFileInfo(metadataPath);
    let duration = 0;

    if (!metadataFile) {
        issues.push('缺少 metadata.json');
        stats.issues.missingMetadata.push({
            folder: folderName,
            path: folderPath
        });
    } else if (metadataFile.size < CONFIG.MIN_METADATA_SIZE) {
        issues.push(`metadata.json 过小 (${formatSize(metadataFile.size)})`);
        stats.issues.smallMetadata.push({
            folder: folderName,
            path: folderPath,
            size: metadataFile.size,
            sizeStr: formatSize(metadataFile.size)
        });
    } else {
        // 读取时长
        try {
            const content = fs.readFileSync(metadataPath, 'utf-8');
            const meta = JSON.parse(content);
            if (meta && typeof meta.duration === 'number') {
                duration = meta.duration;
            }
        } catch (e) {
            // 忽略读取错误
        }
    }

    // 检查是否为空文件夹
    try {
        const files = fs.readdirSync(folderPath);
        if (files.length === 0) {
            issues.push('空文件夹');
            stats.issues.emptyFolder.push({
                folder: folderName,
                path: folderPath
            });
        }
    } catch (e) {
        // 忽略
    }

    // 判断是否有效
    // 判断是否有效
    if (issues.length === 0) {
        stats.valid++;
        stats.totalDuration += duration;
    } else if (CONFIG.VERBOSE) {
        console.log(`  ❌ ${folderName}: ${issues.join(', ')}`);
    }
}

/**
 * 主函数
 */
async function main() {
    console.log('\n' + '='.repeat(60));
    console.log('🔍 数据集验证工具');
    console.log('='.repeat(60) + '\n');

    // 检查输出目录
    if (!fs.existsSync(CONFIG.OUTPUT_ROOT)) {
        console.error('❌ 数据集目录不存在:', CONFIG.OUTPUT_ROOT);
        return;
    }

    console.log(`📂 数据集路径: ${CONFIG.OUTPUT_ROOT}`);
    console.log(`📏 音频最小大小: ${formatSize(CONFIG.MIN_AUDIO_SIZE)}`);
    console.log(`📏 元数据最小大小: ${formatSize(CONFIG.MIN_METADATA_SIZE)}`);
    console.log('\n🔄 正在验证...\n');

    const stats = new ValidationStats();
    const startTime = Date.now();

    // 遍历所有歌曲文件夹
    const entries = fs.readdirSync(CONFIG.OUTPUT_ROOT, { withFileTypes: true });

    for (const entry of entries) {
        if (entry.isDirectory()) {
            const folderPath = path.join(CONFIG.OUTPUT_ROOT, entry.name);
            validateFolder(folderPath, entry.name, stats);

            // 进度提示
            if (stats.total % 5000 === 0) {
                console.log(`  📊 已验证: ${stats.total} 个文件夹...`);
            }
        }
    }

    const elapsed = ((Date.now() - startTime) / 1000).toFixed(2);

    // 输出统计结果
    console.log('\n' + '='.repeat(60));
    console.log('📊 验证结果');
    console.log('='.repeat(60));
    console.log(`  📁 总文件夹数: ${stats.total}`);
    console.log(`  ✅ 完整有效:   ${stats.valid} (${(stats.valid / stats.total * 100).toFixed(2)}%)`);
    console.log(`  ⏱️  有效总时长:  ${formatDuration(stats.totalDuration)}`);
    console.log(`  ❌ 存在问题:   ${stats.totalIssues}`);
    console.log('');
    console.log('📋 问题详情:');
    console.log(`  🔇 缺少音频文件:    ${stats.issues.missingAudio.length}`);
    console.log(`  📝 缺少元数据文件:  ${stats.issues.missingMetadata.length}`);
    console.log(`  ⚠️  音频文件过小:    ${stats.issues.smallAudio.length}`);
    console.log(`  ⚠️  元数据文件过小:  ${stats.issues.smallMetadata.length}`);
    console.log(`  📭 空文件夹:        ${stats.issues.emptyFolder.length}`);
    console.log('');
    console.log(`⏱️  验证用时: ${elapsed}s`);

    // 导出问题列表
    if (CONFIG.EXPORT_ISSUES && stats.totalIssues > 0) {
        const issuesData = {
            timestamp: new Date().toISOString(),
            datasetPath: CONFIG.OUTPUT_ROOT,
            summary: {
                total: stats.total,
                valid: stats.valid,
                totalIssues: stats.totalIssues
            },
            issues: stats.issues
        };

        // 确保目录存在
        const issuesDir = path.dirname(CONFIG.ISSUES_FILE);
        if (!fs.existsSync(issuesDir)) {
            fs.mkdirSync(issuesDir, { recursive: true });
        }

        fs.writeFileSync(CONFIG.ISSUES_FILE, JSON.stringify(issuesData, null, 2), 'utf-8');
        console.log(`📄 问题列表已导出: ${CONFIG.ISSUES_FILE}`);
    }

    console.log('='.repeat(60) + '\n');

    // 显示部分问题示例
    if (stats.issues.missingAudio.length > 0 && stats.issues.missingAudio.length <= 10) {
        console.log('🔇 缺少音频文件的文件夹:');
        stats.issues.missingAudio.forEach(item => {
            console.log(`   - ${item.folder}`);
        });
        console.log('');
    }

    if (stats.issues.smallAudio.length > 0 && stats.issues.smallAudio.length <= 10) {
        console.log('⚠️  音频文件过小的文件夹:');
        stats.issues.smallAudio.forEach(item => {
            console.log(`   - ${item.folder} (${item.sizeStr})`);
        });
        console.log('');
    }
}

// 运行
main().catch(console.error);
