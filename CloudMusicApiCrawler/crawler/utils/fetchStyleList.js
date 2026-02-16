const fs = require('fs');
const path = require('path');
const api = require('./api'); // 注意这里的路径变更为 utils 内部引用

/**
 * 递归构建曲风树状结构
 */
function buildStyleTree(tags) {
    return tags.map(tag => {
        const node = {
            id: tag.tagId,
            name: tag.tagName,
            enName: tag.enName,
            level: tag.level
        };

        if (tag.childrenTags && tag.childrenTags.length > 0) {
            node.children = buildStyleTree(tag.childrenTags);
        }

        return node;
    });
}

async function fetchStyleList() {
    console.log("🔍 正在获取网易云曲风树状列表...");
    try {
        const res = await api.style_list({});
        if (res.body.code === 200) {
            const rawTags = res.body.data || [];

            const styleTree = buildStyleTree(rawTags);

            // 保持保存路径在 crawler 根目录下，方便配置文件查阅
            const resultsDir = path.resolve(__dirname, '../results');
            if (!fs.existsSync(resultsDir)) fs.mkdirSync(resultsDir, { recursive: true });
            const outputFile = path.resolve(resultsDir, 'music_style_tree.json');
            fs.writeFileSync(outputFile, JSON.stringify(styleTree, null, 4), 'utf-8');

            console.log(`\n✅ 抓取完成！`);
            console.log(`📊 已生成层级化曲风树`);
            console.log(`📄 结果已保存至: ${outputFile}`);

        } else {
            console.error(`❌ 获取失败: ${res.body.message || res.body.code}`);
        }
    } catch (e) {
        console.error(`❌ 请求异常: ${e.message}`);
    }
}

fetchStyleList();
