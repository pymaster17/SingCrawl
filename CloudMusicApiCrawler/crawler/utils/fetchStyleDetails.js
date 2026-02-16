/**
 * 曲风详情获取工具
 * 
 * 功能：获取每个 styleTag 的详细描述信息
 * 使用方法: node crawler/utils/fetchStyleDetails.js
 */

const fs = require('fs');
const path = require('path');
const api = require('./api');

// 加载曲风树
const styleTreePath = path.resolve(__dirname, '../config/allowStyleTree.json');
const styleTree = JSON.parse(fs.readFileSync(styleTreePath, 'utf-8'));

// 输出文件
const outputPath = path.resolve(__dirname, '../dictionary/styleDetails.json');

/**
 * 递归提取所有节点的 id
 */
function extractAllNodes(tree, result = []) {
    for (const node of tree) {
        result.push({ id: node.id, name: node.name });
        if (node.children && Array.isArray(node.children)) {
            extractAllNodes(node.children, result);
        }
    }
    return result;
}

/**
 * 获取单个曲风的详情
 */
async function fetchStyleDetail(tagId) {
    try {
        const result = await api.style_detail({ tagId });
        if (result.body?.code === 200 && result.body?.data) {
            const data = result.body.data;
            return {
                tagId,
                name: data.tagName || null,
                enName: data.enTagName || null,
                desc: data.desc || null,
                shortDesc: data.shortDesc || null,
                coverUrl: data.tagCoverUrl || null,
            };
        }
        return { tagId, error: 'no data' };
    } catch (e) {
        return { tagId, error: e.message };
    }
}

/**
 * 延迟函数
 */
function delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

async function main() {
    console.log('='.repeat(60));
    console.log('🎵 曲风详情获取工具');
    console.log('='.repeat(60));

    // 提取所有节点
    const allNodes = extractAllNodes(styleTree);
    console.log(`📋 共 ${allNodes.length} 个曲风标签需要获取\n`);

    const results = {};
    let successCount = 0;
    let failCount = 0;

    for (let i = 0; i < allNodes.length; i++) {
        const node = allNodes[i];
        process.stdout.write(`\r⏳ 进度: ${i + 1}/${allNodes.length} - ${node.name}`);

        const detail = await fetchStyleDetail(node.id);

        if (detail.desc || detail.shortDesc) {
            results[node.id] = {
                id: node.id,
                name: detail.name || node.name,
                enName: detail.enName,
                desc: detail.desc,
                shortDesc: detail.shortDesc,
            };
            successCount++;
        } else {
            results[node.id] = {
                id: node.id,
                name: node.name,
                desc: null,
                shortDesc: null,
                error: detail.error || 'no description'
            };
            failCount++;
        }

        // 避免请求过快
        await delay(100);
    }

    // 保存结果
    fs.writeFileSync(outputPath, JSON.stringify(results, null, 2), 'utf-8');

    console.log('\n\n' + '='.repeat(60));
    console.log('📊 获取结果统计');
    console.log('='.repeat(60));
    console.log(`   成功获取描述: ${successCount}`);
    console.log(`   无描述/失败:  ${failCount}`);
    console.log(`   输出文件: ${outputPath}`);
    console.log('='.repeat(60));

    // 显示前几个有描述的曲风作为示例
    console.log('\n📝 示例（前5个有描述的曲风）:');
    let shown = 0;
    for (const id in results) {
        if (results[id].desc && shown < 5) {
            console.log(`\n【${results[id].name}】`);
            console.log(`   ${results[id].shortDesc || results[id].desc.substring(0, 100)}...`);
            shown++;
        }
    }
}

main().catch(console.error);
